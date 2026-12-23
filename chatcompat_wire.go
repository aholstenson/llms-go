package llms

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/http"
	"strconv"
	"strings"
)

// This file holds the wire format of the OpenAI Chat Completions API as the
// OpenAI-compatible providers serve it, and a small HTTP client for it. The
// package uses its own types, not an SDK, because each provider adds fields
// to requests and responses (thinking controls, reasoning_content, content
// chunks), and a dialect must be able to read and write them.

// ccRequest is a Chat Completions request body. Extra holds fields that only
// some providers accept; they are written at the top level of the body.
type ccRequest struct {
	Model           string            `json:"model"`
	Messages        []ccMessage       `json:"messages"`
	Tools           []ccTool          `json:"tools,omitempty"`
	Temperature     *float64          `json:"temperature,omitempty"`
	MaxTokens       int               `json:"max_tokens,omitempty"`
	ResponseFormat  *ccResponseFormat `json:"response_format,omitempty"`
	ReasoningEffort string            `json:"reasoning_effort,omitempty"`
	Stream          bool              `json:"stream,omitempty"`
	StreamOptions   *ccStreamOptions  `json:"stream_options,omitempty"`

	Extra map[string]any `json:"-"`

	// toolCallID, when it is set, changes each tool call ID in the
	// messages when the request is written (see chatDialect.toolCallID).
	// The history in Messages is not changed.
	toolCallID func(id string) string
}

// MarshalJSON writes the request with its Extra fields at the top level. A
// standard field wins over an Extra field with the same name.
func (r ccRequest) MarshalJSON() ([]byte, error) {
	if r.toolCallID != nil {
		r.Messages = mapToolCallIDs(r.Messages, r.toolCallID)
	}
	type plain ccRequest
	data, err := json.Marshal(plain(r))
	if err != nil || len(r.Extra) == 0 {
		return data, err
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(data, &fields); err != nil {
		return nil, err
	}
	for key, value := range r.Extra {
		if _, ok := fields[key]; ok {
			continue
		}
		encoded, err := json.Marshal(value)
		if err != nil {
			return nil, fmt.Errorf("encoding request field %s: %w", key, err)
		}
		fields[key] = encoded
	}
	return json.Marshal(fields)
}

// mapToolCallIDs returns a copy of messages with each tool call ID changed
// by fn. The messages and tool calls in the argument are not changed.
func mapToolCallIDs(messages []ccMessage, fn func(string) string) []ccMessage {
	out := make([]ccMessage, len(messages))
	for i, msg := range messages {
		if msg.ToolCallID != "" {
			msg.ToolCallID = fn(msg.ToolCallID)
		}
		if len(msg.ToolCalls) > 0 {
			calls := make([]ccToolCall, len(msg.ToolCalls))
			for j, call := range msg.ToolCalls {
				if call.ID != "" {
					call.ID = fn(call.ID)
				}
				calls[j] = call
			}
			msg.ToolCalls = calls
		}
		out[i] = msg
	}
	return out
}

// setExtra sets a provider-specific top-level request field.
func (r *ccRequest) setExtra(key string, value any) {
	if r.Extra == nil {
		r.Extra = make(map[string]any)
	}
	r.Extra[key] = value
}

// clone returns a copy of the request that can be changed without changing
// r. The messages are shared, because a turn only appends to them.
func (r ccRequest) clone() ccRequest {
	r.Extra = maps.Clone(r.Extra)
	return r
}

type ccStreamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

// ccMessage is one message of a request. Content is a string, a
// []ccContentPart or nil.
type ccMessage struct {
	Role             string       `json:"role"`
	Content          any          `json:"content,omitempty"`
	ReasoningContent string       `json:"reasoning_content,omitempty"`
	ToolCalls        []ccToolCall `json:"tool_calls,omitempty"`
	ToolCallID       string       `json:"tool_call_id,omitempty"`
	Name             string       `json:"name,omitempty"`
}

// ccContentPart is one part of a multi-part user message. DocumentURL and
// DocumentName are the document_url form of a PDF that Mistral uses.
type ccContentPart struct {
	Type         string      `json:"type"`
	Text         string      `json:"text,omitempty"`
	ImageURL     *ccImageURL `json:"image_url,omitempty"`
	File         *ccFile     `json:"file,omitempty"`
	DocumentURL  string      `json:"document_url,omitempty"`
	DocumentName string      `json:"document_name,omitempty"`
}

type ccImageURL struct {
	URL string `json:"url"`
}

type ccFile struct {
	Filename string `json:"filename,omitempty"`
	FileData string `json:"file_data,omitempty"`
}

type ccToolCall struct {
	// Index is set only in streaming deltas.
	Index    *int           `json:"index,omitempty"`
	ID       string         `json:"id,omitempty"`
	Type     string         `json:"type,omitempty"`
	Function ccFunctionCall `json:"function"`
}

type ccFunctionCall struct {
	Name      string `json:"name,omitempty"`
	Arguments string `json:"arguments"`
}

// UnmarshalJSON accepts arguments as a JSON string, as the API documents, and
// also as a JSON object, which some providers send.
func (f *ccFunctionCall) UnmarshalJSON(data []byte) error {
	var raw struct {
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	f.Name = raw.Name
	f.Arguments = ""
	trimmed := bytes.TrimSpace(raw.Arguments)
	switch {
	case len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")):
	case trimmed[0] == '"':
		if err := json.Unmarshal(trimmed, &f.Arguments); err != nil {
			return err
		}
	default:
		f.Arguments = string(trimmed)
	}
	return nil
}

type ccTool struct {
	Type     string     `json:"type"`
	Function ccFunction `json:"function"`
}

type ccFunction struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"`
}

type ccResponseFormat struct {
	Type       string        `json:"type"`
	JSONSchema *ccJSONSchema `json:"json_schema,omitempty"`
}

type ccJSONSchema struct {
	Name   string         `json:"name"`
	Schema map[string]any `json:"schema"`
	Strict bool           `json:"strict,omitempty"`
}

// ccResponse is a whole response, or one chunk of a streamed response. Error
// is set when the provider failed after it sent status 200.
type ccResponse struct {
	ID      string     `json:"id"`
	Model   string     `json:"model"`
	Choices []ccChoice `json:"choices"`
	Usage   *ccUsage   `json:"usage"`
	Error   *ccErrBody `json:"error"`
}

type ccChoice struct {
	Index        int           `json:"index"`
	Message      ccRespMessage `json:"message"`
	Delta        ccRespMessage `json:"delta"`
	FinishReason string        `json:"finish_reason"`
}

// ccRespMessage is the assistant message of a response, or the delta of a
// chunk. Text and Thinking are filled from Content by UnmarshalJSON.
type ccRespMessage struct {
	Role             string          `json:"role"`
	Content          json.RawMessage `json:"content"`
	ReasoningContent string          `json:"reasoning_content"`
	Reasoning        string          `json:"reasoning"`
	ToolCalls        []ccToolCall    `json:"tool_calls"`
	Refusal          string          `json:"refusal"`

	// Text is the visible text of Content.
	Text string `json:"-"`
	// Thinking is the reasoning text: reasoning_content, reasoning, or the
	// thinking chunks of Content.
	Thinking string `json:"-"`
	// Segments holds the text and the reasoning in the order they came.
	Segments []ccSegment `json:"-"`
}

// UnmarshalJSON reads the message and splits its content. Content is a
// string, or an array of typed chunks: "text" chunks are visible text and
// "thinking" chunks (as Mistral sends them) are reasoning.
func (m *ccRespMessage) UnmarshalJSON(data []byte) error {
	type plain ccRespMessage
	if err := json.Unmarshal(data, (*plain)(m)); err != nil {
		return err
	}
	content, err := splitContent(m.Content)
	if err != nil {
		return err
	}
	reasoning := m.ReasoningContent
	if reasoning == "" {
		reasoning = m.Reasoning
	}
	m.Segments = nil
	if reasoning != "" {
		m.Segments = append(m.Segments, ccSegment{Kind: ccSegmentReasoningField, Text: reasoning})
	}
	m.Segments = append(m.Segments, content...)
	m.Text = segmentText(m.Segments)
	m.Thinking = segmentThinking(m.Segments)
	return nil
}

// ccSegmentKind is what a ccSegment holds.
type ccSegmentKind int

const (
	// ccSegmentText is visible text.
	ccSegmentText ccSegmentKind = iota
	// ccSegmentThinking is a thinking chunk of the content.
	ccSegmentThinking
	// ccSegmentReasoningField is reasoning from the reasoning_content or
	// reasoning field. The field has no position relative to the content.
	ccSegmentReasoningField
)

// ccSegment is one part of the content of an assistant message. Some
// providers sign each thinking chunk, so the limits and the order of the
// segments must stay the same when the message is sent back.
type ccSegment struct {
	Kind      ccSegmentKind
	Text      string
	Signature string
}

// segmentText returns the visible text of segments.
func segmentText(segments []ccSegment) string {
	var b strings.Builder
	for _, s := range segments {
		if s.Kind == ccSegmentText {
			b.WriteString(s.Text)
		}
	}
	return b.String()
}

// segmentThinking returns the reasoning text of segments.
func segmentThinking(segments []ccSegment) string {
	var b strings.Builder
	for _, s := range segments {
		if s.Kind != ccSegmentText {
			b.WriteString(s.Text)
		}
	}
	return b.String()
}

// thinkingBlocks returns the reasoning of segments, one block for each
// segment.
func thinkingBlocks(segments []ccSegment) []ThinkingBlock {
	var out []ThinkingBlock
	for _, s := range segments {
		if s.Kind != ccSegmentText {
			out = append(out, ThinkingBlock{Text: s.Text, Signature: s.Signature})
		}
	}
	return out
}

// ccSegmentAcc joins the segments of stream deltas.
type ccSegmentAcc struct {
	parts []*ccSegmentPart
}

type ccSegmentPart struct {
	kind      ccSegmentKind
	text      strings.Builder
	signature string
}

// add adds a segment of a delta. It continues an open segment or starts a
// new one.
func (a *ccSegmentAcc) add(s ccSegment) {
	part := a.open(s)
	if part == nil {
		part = &ccSegmentPart{kind: s.Kind}
		a.parts = append(a.parts, part)
	}
	part.text.WriteString(s.Text)
	if s.Signature != "" {
		part.signature = s.Signature
	}
}

// open returns the segment that s continues, or nil. A signature ends a
// thinking segment: only a delta with the same signature continues it. The
// reasoning field always continues the same segment.
func (a *ccSegmentAcc) open(s ccSegment) *ccSegmentPart {
	if s.Kind == ccSegmentReasoningField {
		for _, part := range a.parts {
			if part.kind == s.Kind {
				return part
			}
		}
		return nil
	}
	if len(a.parts) == 0 {
		return nil
	}
	last := a.parts[len(a.parts)-1]
	if last.kind != s.Kind || (last.signature != "" && last.signature != s.Signature) {
		return nil
	}
	return last
}

// segments returns the joined segments.
func (a *ccSegmentAcc) segments() []ccSegment {
	out := make([]ccSegment, 0, len(a.parts))
	for _, part := range a.parts {
		out = append(out, ccSegment{Kind: part.kind, Text: part.text.String(), Signature: part.signature})
	}
	return out
}

// ccContentChunk is one chunk of an array-valued content field. A thinking
// chunk holds its text in nested chunks, and can have a signature that the
// provider uses to check the reasoning when it is sent back.
type ccContentChunk struct {
	Type      string           `json:"type"`
	Text      string           `json:"text"`
	Thinking  []ccContentChunk `json:"thinking"`
	Signature string           `json:"signature"`
}

// splitContent splits a content field into its text and thinking segments.
// Empty segments without a signature are left out.
func splitContent(raw json.RawMessage) ([]ccSegment, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return nil, nil
	}
	if trimmed[0] == '"' {
		var text string
		if err := json.Unmarshal(trimmed, &text); err != nil || text == "" {
			return nil, err
		}
		return []ccSegment{{Kind: ccSegmentText, Text: text}}, nil
	}
	var chunks []ccContentChunk
	if err := json.Unmarshal(trimmed, &chunks); err != nil {
		return nil, fmt.Errorf("decoding message content: %w", err)
	}
	var out []ccSegment
	for _, c := range chunks {
		switch c.Type {
		case "text":
			if c.Text != "" {
				out = append(out, ccSegment{Kind: ccSegmentText, Text: c.Text})
			}
		case "thinking":
			var b strings.Builder
			for _, inner := range c.Thinking {
				b.WriteString(inner.Text)
			}
			if b.Len() > 0 || c.Signature != "" {
				out = append(out, ccSegment{Kind: ccSegmentThinking, Text: b.String(), Signature: c.Signature})
			}
		}
	}
	return out, nil
}

// ccUsage is the token usage of a response. prompt_tokens includes the cached
// tokens. Providers report the cached count as
// prompt_tokens_details.cached_tokens, or (DeepSeek) as
// prompt_cache_hit_tokens.
type ccUsage struct {
	PromptTokens         int64 `json:"prompt_tokens"`
	CompletionTokens     int64 `json:"completion_tokens"`
	PromptCacheHitTokens int64 `json:"prompt_cache_hit_tokens"`
	PromptTokensDetails  *struct {
		CachedTokens int64 `json:"cached_tokens"`
	} `json:"prompt_tokens_details"`
	CompletionTokensDetails *struct {
		ReasoningTokens int64 `json:"reasoning_tokens"`
	} `json:"completion_tokens_details"`
}

// turnUsage converts the usage to the disjoint TurnUsage form, or returns nil
// when no tokens are reported.
func (u *ccUsage) turnUsage() *TurnUsage {
	if u == nil || (u.PromptTokens == 0 && u.CompletionTokens == 0) {
		return nil
	}
	cached := u.PromptCacheHitTokens
	if u.PromptTokensDetails != nil && u.PromptTokensDetails.CachedTokens > cached {
		cached = u.PromptTokensDetails.CachedTokens
	}
	out := &TurnUsage{
		InputTokens:      uncachedInputTokens(u.PromptTokens, cached),
		OutputTokens:     u.CompletionTokens,
		CachedReadTokens: cached,
	}
	if u.CompletionTokensDetails != nil {
		out.ThinkingTokens = u.CompletionTokensDetails.ReasoningTokens
	}
	return out
}

// ccErrBody is the error object of an error response. Code is a string
// because providers send it as a string or as a number.
type ccErrBody struct {
	Message string
	Type    string
	Code    string
	Param   string
}

// UnmarshalJSON accepts code and param as strings or numbers.
func (e *ccErrBody) UnmarshalJSON(data []byte) error {
	var raw struct {
		Message any `json:"message"`
		Type    any `json:"type"`
		Code    any `json:"code"`
		Param   any `json:"param"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		// A bare string, as some servers send in "error".
		var s string
		if json.Unmarshal(data, &s) == nil {
			e.Message = s
			return nil
		}
		return err
	}
	e.Message = jsonScalar(raw.Message)
	e.Type = jsonScalar(raw.Type)
	e.Code = jsonScalar(raw.Code)
	e.Param = jsonScalar(raw.Param)
	return nil
}

// jsonScalar returns a decoded JSON string or number as a string. Other
// values give "".
func jsonScalar(v any) string {
	switch t := v.(type) {
	case string:
		return t
	case float64:
		return strconv.FormatFloat(t, 'f', -1, 64)
	}
	return ""
}

// ccAPIError is an error response of a Chat Completions endpoint. StatusCode
// is 0 for an error that came inside an open stream or in a response with
// status 200.
type ccAPIError struct {
	StatusCode int
	Header     http.Header
	ccErrBody
	// Body is the raw response body, kept for errors that have no known
	// shape.
	Body string
}

func (e *ccAPIError) Error() string {
	var b strings.Builder
	if e.StatusCode != 0 {
		fmt.Fprintf(&b, "status %d", e.StatusCode)
	} else {
		b.WriteString("error in response")
	}
	if e.Code != "" {
		fmt.Fprintf(&b, ", code %s", e.Code)
	}
	switch {
	case e.Message != "":
		fmt.Fprintf(&b, ": %s", e.Message)
	case e.Body != "":
		fmt.Fprintf(&b, ": %s", e.Body)
	}
	return b.String()
}

// maxErrorBody is the most bytes of an error response that are read.
const maxErrorBody = 64 << 10

// newCCAPIError reads an error response. It understands the OpenAI shape
// {"error":{...}}, a flat {"message":...,"code":...} object, and the
// {"detail":...} shape of validation errors. Other bodies are kept as text.
func newCCAPIError(resp *http.Response) *ccAPIError {
	body, _ := io.ReadAll(io.LimitReader(resp.Body, maxErrorBody))
	e := &ccAPIError{StatusCode: resp.StatusCode, Header: resp.Header.Clone()}
	parseCCErrorBody(body, e)
	return e
}

func parseCCErrorBody(body []byte, e *ccAPIError) {
	e.Body = strings.TrimSpace(string(body))
	var wrapped struct {
		Error  *ccErrBody      `json:"error"`
		Detail json.RawMessage `json:"detail"`
	}
	if json.Unmarshal(body, &wrapped) != nil {
		return
	}
	if wrapped.Error != nil {
		e.ccErrBody = *wrapped.Error
		return
	}
	var flat ccErrBody
	if json.Unmarshal(body, &flat) == nil && (flat.Message != "" || flat.Code != "") {
		e.ccErrBody = flat
		return
	}
	if len(wrapped.Detail) > 0 {
		var s string
		if json.Unmarshal(wrapped.Detail, &s) == nil {
			e.Message = s
		} else {
			e.Message = string(wrapped.Detail)
		}
	}
}

// ccClient sends Chat Completions requests to one base URL. Authentication
// and stall detection are done by the http.Client.
type ccClient struct {
	http    *http.Client
	baseURL string
	headers http.Header
}

// endpoint returns the URL of the chat completions path.
func (c *ccClient) endpoint() string {
	return strings.TrimRight(c.baseURL, "/") + "/chat/completions"
}

func (c *ccClient) newRequest(ctx context.Context, body ccRequest) (*http.Request, error) {
	data, err := json.Marshal(body)
	if err != nil {
		return nil, fmt.Errorf("encoding request: %w", err)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.endpoint(), bytes.NewReader(data))
	if err != nil {
		return nil, err
	}
	for name, values := range c.headers {
		req.Header[name] = append([]string(nil), values...)
	}
	req.Header.Set("Content-Type", "application/json")
	if body.Stream {
		req.Header.Set("Accept", "text/event-stream")
	} else {
		req.Header.Set("Accept", "application/json")
	}
	return req, nil
}

// create sends a request without streaming and decodes the response. A
// response with status 200 that has an error object gives a *ccAPIError
// with status 0; the usage it reports is returned with it.
func (c *ccClient) create(ctx context.Context, body ccRequest) (*ccResponse, error) {
	body.Stream = false
	body.StreamOptions = nil
	req, err := c.newRequest(ctx, body)
	if err != nil {
		return nil, err
	}
	resp, err := c.http.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close() //nolint:errcheck
	if resp.StatusCode < 200 || resp.StatusCode > 299 {
		return nil, newCCAPIError(resp)
	}
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}
	var out ccResponse
	if err := json.Unmarshal(data, &out); err != nil {
		return nil, fmt.Errorf("decoding response: %w", err)
	}
	if out.Error != nil {
		return &out, &ccAPIError{ccErrBody: *out.Error, Header: resp.Header.Clone(), Body: string(data)}
	}
	return &out, nil
}

// ccStream reads the chunks of a streamed response.
type ccStream struct {
	body   io.ReadCloser
	reader *bufio.Reader
	header http.Header
	done   bool
}

// stream sends a streaming request and returns the open stream.
func (c *ccClient) stream(ctx context.Context, body ccRequest) (*ccStream, error) {
	body.Stream = true
	req, err := c.newRequest(ctx, body)
	if err != nil {
		return nil, err
	}
	resp, err := c.http.Do(req)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode < 200 || resp.StatusCode > 299 {
		defer resp.Body.Close() //nolint:errcheck
		return nil, newCCAPIError(resp)
	}
	return &ccStream{body: resp.Body, reader: bufio.NewReaderSize(resp.Body, 64<<10), header: resp.Header}, nil
}

// errStreamDone is returned by recv after the [DONE] marker.
var errStreamDone = errors.New("stream done")

// recv returns the next chunk. It returns errStreamDone after the [DONE]
// marker, io.EOF when the body ends without the marker, and a *ccAPIError
// for a chunk that carries an error object. Comments (keep-alive lines) and
// event names are skipped. A chunk can span more than one data line, as the
// server-sent events format allows.
func (s *ccStream) recv() (*ccResponse, error) {
	if s.done {
		return nil, errStreamDone
	}
	var data []byte
	for {
		line, err := s.reader.ReadBytes('\n')
		if len(line) == 0 && err != nil {
			if len(data) > 0 && errors.Is(err, io.EOF) {
				return s.decode(data)
			}
			return nil, err
		}
		line = bytes.TrimRight(line, "\r\n")
		switch {
		case len(line) == 0:
			if len(data) > 0 {
				return s.decode(data)
			}
		case line[0] == ':':
			// A comment, such as a keep-alive.
		case bytes.HasPrefix(line, []byte("data:")):
			payload := bytes.TrimPrefix(bytes.TrimPrefix(line, []byte("data:")), []byte(" "))
			if bytes.Equal(payload, []byte("[DONE]")) {
				s.done = true
				// A chunk that has no blank line after it ends at the
				// marker.
				if len(data) > 0 {
					return s.decode(data)
				}
				return nil, errStreamDone
			}
			if len(data) > 0 {
				data = append(data, '\n')
			}
			data = append(data, payload...)
		default:
			// event:, id: and retry: lines carry nothing the client uses.
		}
		if err != nil {
			if len(data) > 0 && errors.Is(err, io.EOF) {
				return s.decode(data)
			}
			return nil, err
		}
	}
}

func (s *ccStream) decode(data []byte) (*ccResponse, error) {
	var chunk ccResponse
	if err := json.Unmarshal(data, &chunk); err != nil {
		return nil, fmt.Errorf("decoding stream chunk: %w", err)
	}
	if chunk.Error != nil {
		return &chunk, &ccAPIError{ccErrBody: *chunk.Error, Header: s.header, Body: string(data)}
	}
	return &chunk, nil
}

func (s *ccStream) close() error {
	return s.body.Close()
}
