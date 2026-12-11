package llms

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"strings"
	"time"

	"github.com/aholstenson/llms-go/jsonstream"
)

// chatCompatModel is a model served by an OpenAI-compatible Chat Completions
// endpoint. The provider-specific behavior (reasoning controls, structured
// output, error codes) comes from its chatDialect.
type chatCompatModel struct {
	logger            *slog.Logger
	metrics           *Metrics
	recorder          MetricsRecorder
	client            *ccClient
	dialect           *chatDialect
	system            GenAISystem
	statsModel        string
	model             string
	info              modelInfoRef
	subParserRegistry map[string]SubParserConfig
}

// chatCompatConfig is what newChatCompatModel needs to know about a provider.
type chatCompatConfig struct {
	// provider is the provider name, the prefix of qualified model names.
	provider string
	baseURL  string
	// headers are sent with every request.
	headers http.Header
	dialect *chatDialect
	// creds resolves the API key per request. A credential with an empty key
	// sends no Authorization header.
	creds CredentialSource
}

func newChatCompatModel(logger *slog.Logger, metrics *Metrics, cfg chatCompatConfig, model string, registry map[string]SubParserConfig, info modelInfoRef) *chatCompatModel {
	dialect := cfg.dialect
	if dialect == nil {
		dialect = genericDialect
	}
	return &chatCompatModel{
		logger:  logger.With(slog.String("provider", cfg.provider)),
		metrics: metrics,
		client: &ccClient{
			http:    newAuthHTTPClient(nil, cfg.creds, cfg.provider, applyBearerCredential),
			baseURL: cfg.baseURL,
			headers: cfg.headers,
		},
		dialect:           dialect,
		system:            GenAISystem(cfg.provider),
		statsModel:        cfg.provider + "/" + model,
		model:             model,
		info:              info,
		subParserRegistry: registry,
	}
}

func (m *chatCompatModel) GenerateContent(ctx context.Context, options ...GenerateOption) (Result, error) {
	s, err := m.newSession(ctx, options...)
	if err != nil {
		return nil, err
	}
	return runSession(ctx, s)
}

// gateInfo returns the qualified model name and the ModelInfo that gates
// requests. It makes no network call.
func (m *chatCompatModel) gateInfo() (string, ModelInfo) {
	return m.statsModel, m.info.get()
}

func (m *chatCompatModel) setRecorder(recorder MetricsRecorder) {
	m.recorder = recorder
}

// jsonObjectInstruction is added to the system prompt when a provider takes
// only a JSON object response format and not a schema. It contains the word
// "json" in lower case, because some providers (DeepSeek) refuse the JSON
// object format without it.
const jsonObjectInstruction = "Reply with one json object and no other text. The object must match this JSON schema:\n"

func (m *chatCompatModel) newSession(ctx context.Context, options ...GenerateOption) (*Session, error) {
	opts, err := resolveGenerateContentOptions(m.subParserRegistry, options...)
	if err != nil {
		return nil, err
	}

	opts.Tools, err = filterAvailableTools(ctx, opts.Tools)
	if err != nil {
		return nil, err
	}

	info := m.info.get()
	if err := checkRequestCapabilities(m.statsModel, info, opts); err != nil {
		return nil, err
	}

	if opts.WebSearch {
		m.logger.Warn("Web search is not available for this provider; ignoring WithWebSearch")
	}

	systemPrompt := opts.SystemPrompt
	req := ccRequest{Model: m.model, toolCallID: m.dialect.toolCallID}

	if opts.ResponseSchema != nil {
		schema, err := responseSchemaJSON(opts.ResponseSchema)
		if err != nil {
			return nil, err
		}
		switch m.dialect.structured {
		case ccStructuredJSONObject:
			encoded, err := json.Marshal(schema)
			if err != nil {
				return nil, fmt.Errorf("failed to marshal response schema: %w", err)
			}
			if systemPrompt != "" {
				systemPrompt += "\n\n"
			}
			systemPrompt += jsonObjectInstruction + string(encoded)
			req.ResponseFormat = &ccResponseFormat{Type: "json_object"}
		default:
			req.ResponseFormat = &ccResponseFormat{
				Type: "json_schema",
				JSONSchema: &ccJSONSchema{
					Name:   opts.ResponseSchema.Name,
					Schema: schema,
					Strict: true,
				},
			}
		}
	}

	messages, err := m.convertMessages(systemPrompt, opts.Messages)
	if err != nil {
		return nil, err
	}
	req.Messages = messages

	tools, toolMap, err := m.convertTools(opts.Tools)
	if err != nil {
		return nil, err
	}
	req.Tools = tools

	if opts.Temperature != 0 && info.allowsTemperature() {
		temperature := opts.Temperature
		req.Temperature = &temperature
	}

	maxOutput := info.resolveMaxOutputTokens(opts.MaxOutputTokens, 0)
	route := resolveReasoningRoute(opts, info, false, m.logger)
	m.dialect.applyReasoning(&req, route, info, m.logger)
	// The providers count reasoning tokens against max_tokens. A
	// WithMaxThinkingTokens value cannot control reasoning here (warned in
	// resolveReasoningRoute) but still reserves room for it.
	if opts.MaxThinkingTokens > 0 && maxOutput > 0 {
		maxOutput += opts.MaxThinkingTokens
	}
	if maxOutput > 0 {
		if clamped, didClamp := info.clampMaxOutputTokens(maxOutput); didClamp {
			m.logger.Warn("Clamping max tokens to model output limit",
				slog.Int("requested", maxOutput), slog.Int("limit", clamped))
			maxOutput = clamped
		}
		req.MaxTokens = maxOutput
	}

	if m.dialect.prepare != nil {
		m.dialect.prepare(&req, opts, info)
	}

	var jsParser *jsonstream.Parser
	if opts.StructuredStreamingFunc != nil && opts.StructuredStreamingSchema != nil {
		jsParser = jsonstream.New(opts.StructuredStreamingSchema)
	}

	turn := &chatCompatTurn{
		m:        m,
		info:     info,
		opts:     opts,
		req:      req,
		jsParser: jsParser,
	}
	return newSession(turn, newTracker(opts), toolMap, opts, m.logger), nil
}

// userParts converts neutral message parts into Chat Completions content
// parts. Images become image_url parts, PDFs become file parts, and text
// files become text parts (see expandFileParts). A dialect can convert a
// part in its own way first.
func (m *chatCompatModel) userParts(parts []MessagePart) ([]ccContentPart, error) {
	parts = expandFileParts(parts, true)
	out := make([]ccContentPart, 0, len(parts))
	for _, part := range parts {
		if m.dialect.userPart != nil {
			converted, ok, err := m.dialect.userPart(part)
			if err != nil {
				return nil, err
			}
			if ok {
				out = append(out, converted)
				continue
			}
		}
		switch p := part.(type) {
		case *TextPart:
			out = append(out, ccContentPart{Type: "text", Text: p.Text})
		case *ImagePart:
			out = append(out, ccContentPart{Type: "image_url", ImageURL: &ccImageURL{URL: p.URL}})
		case *BinaryPart:
			switch partModality(p) {
			case "image":
				out = append(out, ccContentPart{Type: "image_url", ImageURL: &ccImageURL{URL: dataURL(p)}})
			case "pdf":
				out = append(out, ccContentPart{Type: "file", File: &ccFile{Filename: partFilename(p), FileData: dataURL(p)}})
			default:
				return nil, fmt.Errorf("%w for %s: %s", ErrUnsupportedMediaType, m.system, p.MediaType)
			}
		default:
			return nil, fmt.Errorf("unsupported part type for %s: %T", m.system, part)
		}
	}
	return out, nil
}

// dataURL returns the data of a binary part as a base64 data URL.
func dataURL(p *BinaryPart) string {
	return fmt.Sprintf("data:%s;base64,%s", p.MediaType, base64.StdEncoding.EncodeToString(p.Data))
}

// userMessage returns a user message with the given parts. A message with one
// text part is sent as a plain string, which every provider accepts.
func (m *chatCompatModel) userMessage(parts []MessagePart) (ccMessage, error) {
	if len(parts) == 1 {
		if text, ok := parts[0].(*TextPart); ok {
			return ccMessage{Role: "user", Content: text.Text}, nil
		}
	}
	converted, err := m.userParts(parts)
	if err != nil {
		return ccMessage{}, err
	}
	return ccMessage{Role: "user", Content: converted}, nil
}

// toolMessage returns the tool message for one tool result.
func (m *chatCompatModel) toolMessage(id, name, text string) ccMessage {
	msg := ccMessage{Role: "tool", ToolCallID: id, Content: text}
	if m.dialect.toolMessageName {
		msg.Name = name
	}
	return msg
}

// assistantMessage returns the assistant message for a model turn, in the
// form the dialect replays.
func (m *chatCompatModel) assistantMessage(text string, thinking []ThinkingBlock, calls []ccToolCall) ccMessage {
	if m.dialect.assistantMessage != nil {
		return m.dialect.assistantMessage(text, thinking, calls)
	}
	msg := ccMessage{Role: "assistant", ToolCalls: calls}
	if text != "" || len(calls) == 0 {
		msg.Content = text
	}
	if m.dialect.replayReasoning {
		var b strings.Builder
		for _, block := range thinking {
			b.WriteString(block.Text)
		}
		msg.ReasoningContent = b.String()
	}
	return msg
}

func (m *chatCompatModel) convertMessages(systemPrompt string, messages []*Message) ([]ccMessage, error) {
	result := make([]ccMessage, 0, len(messages)+1)
	if systemPrompt != "" {
		result = append(result, ccMessage{Role: "system", Content: systemPrompt})
	}

	for _, msg := range messages {
		switch msg.Role {
		case RoleUser:
			if len(msg.Parts) == 0 {
				return nil, errors.New("user message has no parts")
			}

			// Tool results map to the separate tool role, one message per
			// result.
			if _, isToolResult := msg.Parts[0].(*ToolResultPart); isToolResult {
				var trailing []MessagePart
				for _, part := range msg.Parts {
					trp, ok := part.(*ToolResultPart)
					if !ok {
						return nil, fmt.Errorf("cannot mix tool-result and %T parts for %s", part, m.system)
					}
					text := trp.Text
					if trp.Error != "" {
						text = trp.Error
					}
					result = append(result, m.toolMessage(trp.ID, trp.Name, text))
					if trp.Error == "" {
						trailing = appendToolAttachment(trailing, trp.Name, trp.ID, trp.Attachments)
					}
				}
				// The tool message is text only, so rich attachments go in
				// a trailing, labeled user message.
				if len(trailing) > 0 {
					userMsg, err := m.userMessage(trailing)
					if err != nil {
						return nil, err
					}
					result = append(result, userMsg)
				}
				continue
			}

			userMsg, err := m.userMessage(msg.Parts)
			if err != nil {
				return nil, err
			}
			result = append(result, userMsg)

		case RoleAssistant:
			var text strings.Builder
			var thinking []ThinkingBlock
			var calls []ccToolCall
			for _, part := range msg.Parts {
				switch p := part.(type) {
				case *ThinkingPart:
					if !p.Redacted && p.Text != "" {
						thinking = append(thinking, ThinkingBlock{Text: p.Text, Signature: p.Signature})
					}
				case *TextPart:
					text.WriteString(p.Text)
				case *ToolCallPart:
					args := p.Arguments
					if strings.TrimSpace(args) == "" {
						args = "{}"
					}
					calls = append(calls, ccToolCall{
						ID:       p.ID,
						Type:     "function",
						Function: ccFunctionCall{Name: p.Name, Arguments: args},
					})
				default:
					return nil, fmt.Errorf("unsupported assistant part type for %s: %T", m.system, part)
				}
			}
			result = append(result, m.assistantMessage(text.String(), thinking, calls))

		default:
			return nil, fmt.Errorf("unsupported message role for %s: %s", m.system, msg.Role)
		}
	}
	return result, nil
}

func (m *chatCompatModel) convertTools(tools []ToolDef) ([]ccTool, map[string]ToolDef, error) {
	toolMap := make(map[string]ToolDef, len(tools))
	if len(tools) == 0 {
		return nil, toolMap, nil
	}
	result := make([]ccTool, 0, len(tools))
	for _, tool := range tools {
		if _, exists := toolMap[tool.Name()]; exists {
			continue
		}
		schema := jsonSchemaReflector.Reflect(tool.Schema())
		schemaBytes, err := json.Marshal(schema)
		if err != nil {
			return nil, nil, fmt.Errorf("failed to marshal tool schema: %w", err)
		}
		result = append(result, ccTool{
			Type: "function",
			Function: ccFunction{
				Name:        tool.Name(),
				Description: tool.Description(),
				Parameters:  schemaBytes,
			},
		})
		toolMap[tool.Name()] = tool
	}
	return result, toolMap, nil
}

// chatCompatTurn is the Turn of a chatCompatModel. It owns the native message
// history in req.
type chatCompatTurn struct {
	m    *chatCompatModel
	info ModelInfo
	opts *generateContentOptions

	req ccRequest

	jsParser                 *jsonstream.Parser
	structuredContentBuilder strings.Builder

	pending []*Message

	started   bool
	callCount int
	finalText string

	// assistantMsg is the assistant message of the last Next, which Observe
	// appends to the history.
	assistantMsg ccMessage
}

func (t *chatCompatTurn) Inject(msgs ...*Message) {
	t.pending = append(t.pending, msgs...)
}

func (t *chatCompatTurn) FinalText() string {
	return t.finalText
}

func (t *chatCompatTurn) Observe(ctx context.Context, _ TurnOutput, outcomes []ToolOutcome) error {
	t.req.Messages = append(t.req.Messages, t.assistantMsg)
	return t.ObserveToolResults(ctx, nil, outcomes)
}

func (t *chatCompatTurn) ObserveToolResults(_ context.Context, _ []ToolCall, outcomes []ToolOutcome) error {
	var trailing []MessagePart
	for _, o := range outcomes {
		result := o.Text
		if o.Error != nil {
			result = o.ModelError()
		}
		t.req.Messages = append(t.req.Messages, t.m.toolMessage(o.ID, o.Name, result))
		if o.Error == nil {
			trailing = appendToolAttachment(trailing, o.Name, o.ID, o.Attachments)
		}
	}
	if len(trailing) > 0 {
		userMsg, err := t.m.userMessage(trailing)
		if err != nil {
			return err
		}
		t.req.Messages = append(t.req.Messages, userMsg)
	}
	return nil
}

func (t *chatCompatTurn) Next(ctx context.Context) (TurnOutput, error) {
	m := t.m

	if !t.started {
		m.metrics.RecordGenerateRequest(ctx, m.system, GenAIOperationChat, GenAIModel(m.model))
		t.started = true
	}

	if len(t.pending) > 0 {
		conv, err := m.convertMessages("", t.pending)
		if err != nil {
			return TurnOutput{}, err
		}
		t.req.Messages = append(t.req.Messages, conv...)
		t.pending = nil
	}

	t.callCount++
	start := time.Now()

	collector := NewCollector()
	collector.Counter("calls").Add(1)
	if t.callCount == 1 {
		collector.Counter("requests").Add(1)
	}

	if t.opts.StreamingFunc != nil || t.opts.StructuredStreamingFunc != nil {
		return t.nextStreaming(ctx, start, collector)
	}
	return t.nextNonStreaming(ctx, start, collector)
}

// ccFinishError is a response that the provider ended with a finish reason
// that means it failed, for example "network_error" or
// "insufficient_system_resource".
type ccFinishError struct {
	reason string
	// transient is true when another attempt can succeed.
	transient bool
}

func (e *ccFinishError) Error() string {
	return fmt.Sprintf("response ended with finish_reason %q", e.reason)
}

// classifyRetry reports whether err is a failure that another attempt can
// fix, with the status code and the Retry-After hint.
func (m *chatCompatModel) classifyRetry(err error) (bool, int, time.Duration, bool) {
	if err == nil {
		return false, 0, 0, false
	}
	if isStallError(err) || isStreamEnded(err) {
		return true, 0, 0, false
	}
	var fe *ccFinishError
	if errors.As(err, &fe) {
		return fe.transient, 0, 0, false
	}
	var ae *ccAPIError
	if !errors.As(err, &ae) {
		return false, 0, 0, false
	}
	if m.dialect.classifyError(ae) != ccErrorUnavailable {
		return false, ae.StatusCode, 0, false
	}
	ra, hasRA := parseRetryAfterHeaders(ae.Header)
	return true, ae.StatusCode, ra, hasRA
}

// recordUsage adds the usage of a call to the collector and the metrics.
func (t *chatCompatTurn) recordUsage(ctx context.Context, collector Collector, u TurnUsage) {
	m := t.m
	collector.Counter("input_tokens").Add(int(u.InputTokens))
	collector.Counter("output_tokens").Add(int(u.OutputTokens))
	collector.Counter("cached_read_tokens").Add(int(u.CachedReadTokens))
	collector.Counter("cached_write_tokens").Add(int(u.CachedWriteTokens))
	recordTierUsage(collector, t.info, u)
	m.metrics.RecordCall(ctx,
		m.system, GenAIOperationChat, GenAIModel(m.model),
		u.InputTokens, u.OutputTokens, u.CachedReadTokens, u.CachedWriteTokens,
	)
}

// checkFinish returns the error for a finish reason that means the response
// was blocked or failed, or nil.
func (m *chatCompatModel) checkFinish(reason string) error {
	switch m.dialect.finishKind(reason) {
	case ccFinishPolicy:
		return &ContentPolicyError{Code: reason, Message: "the response was stopped by a content filter"}
	case ccFinishTransient:
		return &ccFinishError{reason: reason, transient: true}
	case ccFinishFailed:
		return &ccFinishError{reason: reason}
	}
	return nil
}

func (t *chatCompatTurn) nextNonStreaming(ctx context.Context, start time.Time, collector Collector) (TurnOutput, error) {
	m := t.m

	attempts := 0
	var lastUsage *TurnUsage
	response, err := retryLoop(withLiveness(ctx, m.model, t.opts), t.opts, string(m.system), m.model, m.classifyRetry,
		func(ctx context.Context) (*ccResponse, error) {
			attempts++
			resp, err := m.client.create(ctx, t.req)
			if resp != nil {
				lastUsage = resp.Usage.turnUsage()
			}
			if err != nil {
				return nil, err
			}
			if len(resp.Choices) == 0 {
				return resp, nil
			}
			// A failed finish is checked here, so a transient one is
			// retried.
			if ferr := m.checkFinish(resp.Choices[0].FinishReason); ferr != nil {
				var pe *ContentPolicyError
				if errors.As(ferr, &pe) {
					return resp, nil
				}
				return nil, ferr
			}
			return resp, nil
		})
	if err != nil {
		return t.reportError(ctx, err, start, collector, false, lastUsage, attempts)
	}

	if len(response.Choices) == 0 {
		recordFailure(ctx, m.recorder, m.statsModel, collector)
		m.metrics.RecordCallDuration(ctx, m.system, GenAIOperationChat, GenAIModel(m.model), time.Since(start), GenAIErrorTypeEmptyResponse)
		return TurnOutput{}, fmt.Errorf("no completion choices returned from %s (model %s)", m.system, m.model)
	}

	choice := response.Choices[0]
	usagePtr := response.Usage.turnUsage()
	if ferr := m.checkFinish(choice.FinishReason); ferr != nil {
		return t.reportError(ctx, ferr, start, collector, false, usagePtr, attempts)
	}
	message := choice.Message

	toolCalls := make([]ToolCall, 0, len(message.ToolCalls))
	nativeCalls := make([]ccToolCall, 0, len(message.ToolCalls))
	for i, tc := range message.ToolCalls {
		id, args := t.normalizeToolCall(i, tc.ID, tc.Function.Arguments)
		toolCalls = append(toolCalls, ToolCall{ID: id, Name: tc.Function.Name, Arguments: args})
		nativeCalls = append(nativeCalls, ccToolCall{ID: id, Type: "function", Function: ccFunctionCall{Name: tc.Function.Name, Arguments: args}})
	}

	var thinking []ThinkingBlock
	if message.Thinking != "" {
		thinking = append(thinking, ThinkingBlock{Text: message.Thinking, Signature: message.ThinkingSignature})
	}
	t.assistantMsg = m.assistantMessage(message.Text, thinking, nativeCalls)

	var usage TurnUsage
	if usagePtr != nil {
		usage = *usagePtr
		t.recordUsage(ctx, collector, usage)
	}

	stopReason := m.stopReason(choice.FinishReason, len(toolCalls) > 0)
	if message.Text == "" && len(toolCalls) == 0 && message.Refusal != "" {
		stopReason = StopReasonRefusal
	}

	content := message.Text
	if t.jsParser != nil {
		content = t.structuredContentBuilder.String()
	}
	t.finalText = content

	recordSuccess(ctx, m.recorder, m.statsModel, collector)
	m.metrics.RecordCallDuration(ctx, m.system, GenAIOperationChat, GenAIModel(m.model), time.Since(start), GenAIErrorTypeNoError)

	return TurnOutput{
		Text:       message.Text,
		Thinking:   thinking,
		ToolCalls:  toolCalls,
		StopReason: stopReason,
		Usage:      usage,
	}, nil
}

// normalizeToolCall returns the ID and the arguments of the nth tool call of
// a turn, in a form that every provider accepts when it is sent back: a call
// without an ID (some local servers send none) gets a unique ID, and empty
// arguments become an empty JSON object.
func (t *chatCompatTurn) normalizeToolCall(n int, id, args string) (string, string) {
	if id == "" {
		id = fmt.Sprintf("call_%d_%d", t.callCount, n)
	}
	if strings.TrimSpace(args) == "" {
		args = "{}"
	}
	return id, args
}

// stopReason maps a finish reason to a StopReason.
func (m *chatCompatModel) stopReason(reason string, hasToolCalls bool) StopReason {
	if hasToolCalls {
		return StopReasonToolUse
	}
	switch m.dialect.finishKind(reason) {
	case ccFinishToolUse:
		return StopReasonToolUse
	case ccFinishLength:
		return StopReasonMaxTokens
	default:
		return StopReasonEndTurn
	}
}

// ccToolCallAcc accumulates one streamed tool call across deltas.
type ccToolCallAcc struct {
	// index is the index that the provider gave the call, or -1.
	index     int
	ID        string
	Name      string
	Arguments strings.Builder
}

// ccStreamResult is what one stream attempt produced. handling and parseErr
// are failures of the turn, not of the connection, so they travel beside the
// transport error.
type ccStreamResult struct {
	text     string
	thinking string
	// thinkingSignature is the last signature of the thinking chunks.
	thinkingSignature string
	toolCalls         map[int]*ccToolCallAcc
	toolCallOrder     []int
	finishReason      string
	usage             *ccUsage
	// handling is true when a streaming callback failed, so the rest of the
	// stream was ignored.
	handling bool
	// parseErr is a structured-output parse or dispatch failure.
	parseErr error
}

// toolCallFor returns the accumulator that a tool call delta continues, or a
// new one. A delta continues a call when it has the call's index, or, without
// an index, when it has no ID or the call's ID. A delta with the index of a
// call but another ID starts a new call: some servers send index 0 for each
// call.
func (out *ccStreamResult) toolCallFor(tc ccToolCall) *ccToolCallAcc {
	key := len(out.toolCallOrder)
	if last := len(out.toolCallOrder) - 1; last >= 0 {
		lastKey := out.toolCallOrder[last]
		switch {
		case tc.Index != nil:
			// Find the latest call with this index.
			for i := last; i >= 0; i-- {
				k := out.toolCallOrder[i]
				if out.toolCalls[k].index == *tc.Index {
					if tc.ID == "" || out.toolCalls[k].ID == "" || out.toolCalls[k].ID == tc.ID {
						key = k
					}
					break
				}
			}
		case tc.ID == "" || tc.ID == out.toolCalls[lastKey].ID:
			key = lastKey
		}
	}
	acc, ok := out.toolCalls[key]
	if !ok {
		acc = &ccToolCallAcc{index: -1}
		if tc.Index != nil {
			acc.index = *tc.Index
		}
		out.toolCalls[key] = acc
		out.toolCallOrder = append(out.toolCallOrder, key)
	}
	return acc
}

// runStream sends the request and reads the response to the end. It retries
// the whole attempt while nothing has reached the caller: a failure before
// the first event is as safe to send again as one before the stream opened.
// When an event has reached a streaming callback, the attempt is final. On
// failure it returns the partial result of the last attempt, so usage
// reported before the failure is not lost.
func (t *chatCompatTurn) runStream(ctx context.Context, req ccRequest, start time.Time, hasRecordedFirstToken, streamingEmitted *bool) (ccStreamResult, int, error) {
	m := t.m

	classify := func(err error) (bool, int, time.Duration, bool) {
		if *streamingEmitted {
			_, status, _, _ := m.classifyRetry(err)
			return false, status, 0, false
		}
		return m.classifyRetry(err)
	}

	attempts := 0
	var partial ccStreamResult
	result, err := retryLoop(ctx, t.opts, string(m.system), m.model, classify,
		func(ctx context.Context) (ccStreamResult, error) {
			attempts++
			// Each attempt receives the whole response from the start, so
			// no structured output state of an earlier attempt can stay.
			if t.jsParser != nil {
				t.jsParser.Reset()
			}
			t.structuredContentBuilder.Reset()
			partial = ccStreamResult{}

			res, streamErr := t.streamAttempt(ctx, req, start, hasRecordedFirstToken, streamingEmitted)
			partial = res
			// A parse or handling failure is the answer of the turn,
			// whatever the transport did after it.
			if streamErr != nil && res.parseErr == nil && !res.handling {
				return ccStreamResult{}, streamErr
			}
			if streamErr == nil && res.parseErr == nil && !res.handling {
				if ferr := m.checkFinish(res.finishReason); ferr != nil {
					var pe *ContentPolicyError
					if !errors.As(ferr, &pe) {
						return ccStreamResult{}, ferr
					}
				}
			}
			return res, nil
		})
	if err != nil {
		return partial, attempts, err
	}
	return result, attempts, nil
}

// emitThinking sends reasoning text to the streaming callback.
func (t *chatCompatTurn) emitThinking(ctx context.Context, out *ccStreamResult, text string, streamingEmitted *bool) {
	if t.opts.StreamingFunc == nil || out.handling {
		return
	}
	*streamingEmitted = true
	if err := t.opts.StreamingFunc(ctx, StreamingEventThinking{Text: text}); err != nil {
		t.m.logger.Error("Error handling reasoning", slog.Any("error", err))
		out.handling = true
	}
}

// emitText sends visible text to the streaming callbacks and feeds the
// structured output parser.
func (t *chatCompatTurn) emitText(ctx context.Context, out *ccStreamResult, text string, structuredErr *error, streamingEmitted *bool) {
	if out.handling {
		return
	}
	if *structuredErr == nil && t.jsParser != nil && t.opts.StructuredStreamingFunc != nil {
		t.structuredContentBuilder.WriteString(text)
		events, err := t.jsParser.Feed(text)
		if err != nil {
			*structuredErr = fmt.Errorf("%w: %w", ErrStructuredStreamParse, err)
		} else {
			for _, event := range events {
				*streamingEmitted = true
				if err := t.opts.StructuredStreamingFunc(ctx, event); err != nil {
					*structuredErr = err
					break
				}
			}
		}
	}
	if t.opts.StreamingFunc != nil {
		*streamingEmitted = true
		if err := t.opts.StreamingFunc(ctx, StreamingEventTextChunk{Text: text}); err != nil {
			t.m.logger.Error("Error handling response", slog.Any("error", err))
			out.handling = true
		}
	}
}

// chunkKind names the content of a stream chunk for diagnostics.
func chunkKind(chunk *ccResponse) string {
	if len(chunk.Choices) == 0 {
		if chunk.Usage != nil {
			return "usage"
		}
		return "empty"
	}
	delta := chunk.Choices[0].Delta
	switch {
	case len(delta.ToolCalls) > 0:
		return "tool_calls"
	case delta.Text != "":
		return "content"
	case delta.Thinking != "":
		return "reasoning"
	}
	return "delta"
}

// streamAttempt opens one stream and reads it to the end. The returned error
// is the transport error, if any.
func (t *chatCompatTurn) streamAttempt(ctx context.Context, req ccRequest, start time.Time, hasRecordedFirstToken, streamingEmitted *bool) (ccStreamResult, error) {
	m := t.m
	out := ccStreamResult{toolCalls: make(map[int]*ccToolCallAcc)}

	stream, err := m.client.stream(ctx, req)
	if err != nil {
		return out, err
	}
	defer stream.close() //nolint:errcheck

	var structuredErr error
	var text, thinking strings.Builder
	var ended streamEndedError

	for {
		chunk, recvErr := stream.recv()
		if chunk != nil && chunk.Usage != nil {
			out.usage = chunk.Usage
		}
		if errors.Is(recvErr, errStreamDone) {
			break
		}
		if errors.Is(recvErr, io.EOF) || errors.Is(recvErr, io.ErrUnexpectedEOF) {
			// Some servers close the stream without the [DONE] marker after
			// the last chunk. A stream that has a finish reason is complete.
			// A connection that closes in the middle of a response gives
			// io.ErrUnexpectedEOF, which is the same cut.
			if out.finishReason == "" {
				err = &ended
			}
			break
		}
		if recvErr != nil {
			err = recvErr
			break
		}

		ended.events++
		ended.lastEvent = chunkKind(chunk)
		if chunk.ID != "" {
			ended.responseID = chunk.ID
		}
		if len(chunk.Choices) == 0 {
			continue
		}

		choice := chunk.Choices[0]
		delta := choice.Delta
		if choice.FinishReason != "" {
			out.finishReason = choice.FinishReason
		}

		if delta.Thinking != "" {
			thinking.WriteString(delta.Thinking)
			t.emitThinking(ctx, &out, delta.Thinking, streamingEmitted)
		}
		// A signature is not text that streams in parts: the last one
		// that arrives is kept.
		if delta.ThinkingSignature != "" {
			out.thinkingSignature = delta.ThinkingSignature
		}

		if delta.Text != "" {
			if !*hasRecordedFirstToken {
				m.metrics.RecordTimeToFirstToken(ctx, m.system, GenAIOperationChat, GenAIModel(m.model), time.Since(start))
				*hasRecordedFirstToken = true
			}
			text.WriteString(delta.Text)
			t.emitText(ctx, &out, delta.Text, &structuredErr, streamingEmitted)
		}

		for _, tc := range delta.ToolCalls {
			acc := out.toolCallFor(tc)
			if tc.ID != "" {
				acc.ID = tc.ID
			}
			if tc.Function.Name != "" {
				acc.Name = tc.Function.Name
			}
			acc.Arguments.WriteString(tc.Function.Arguments)
		}
	}

	out.text = text.String()
	out.thinking = thinking.String()

	if err != nil {
		if cerr := ctx.Err(); cerr != nil && isStreamEnded(err) {
			err = cerr
		}
		// The structured output is not complete, so it is not flushed: the
		// parser error would hide the transient failure.
		out.parseErr = structuredErr
		return out, err
	}

	if structuredErr == nil && t.jsParser != nil && t.opts.StructuredStreamingFunc != nil {
		events, ferr := t.jsParser.Flush()
		if ferr != nil {
			structuredErr = fmt.Errorf("%w: %w", ErrStructuredStreamParse, ferr)
		} else {
			for _, event := range events {
				*streamingEmitted = true
				if ferr := t.opts.StructuredStreamingFunc(ctx, event); ferr != nil {
					structuredErr = ferr
					break
				}
			}
		}
	}
	out.parseErr = structuredErr
	return out, nil
}

func (t *chatCompatTurn) nextStreaming(ctx context.Context, start time.Time, collector Collector) (TurnOutput, error) {
	m := t.m

	req := t.req.clone()
	req.Stream = true
	if m.dialect.streamUsage {
		req.StreamOptions = &ccStreamOptions{IncludeUsage: true}
	}
	if m.dialect.prepareStream != nil {
		m.dialect.prepareStream(&req)
	}

	hasRecordedFirstToken := false
	streamingEmitted := false

	result, attempts, err := t.runStream(withLiveness(ctx, m.model, t.opts), req, start, &hasRecordedFirstToken, &streamingEmitted)
	partialUsage := result.usage.turnUsage()

	if result.parseErr != nil {
		recordFailure(ctx, m.recorder, m.statsModel, collector)
		m.metrics.RecordCallDuration(ctx, m.system, GenAIOperationChat, GenAIModel(m.model), time.Since(start), GenAIErrorTypeStreamProcessing)
		if streamingEmitted {
			return TurnOutput{}, errors.Join(ErrStreamingPartialOutput, result.parseErr)
		}
		return TurnOutput{}, result.parseErr
	}
	if result.handling {
		recordFailure(ctx, m.recorder, m.statsModel, collector)
		m.metrics.RecordCallDuration(ctx, m.system, GenAIOperationChat, GenAIModel(m.model), time.Since(start), GenAIErrorTypeStreamProcessing)
		return TurnOutput{}, fmt.Errorf("stream handling failed for %s (model %s)", m.system, m.model)
	}
	if err != nil {
		return t.reportError(ctx, err, start, collector, streamingEmitted, partialUsage, attempts)
	}
	if ferr := m.checkFinish(result.finishReason); ferr != nil {
		return t.reportError(ctx, ferr, start, collector, streamingEmitted, partialUsage, attempts)
	}

	toolCalls := make([]ToolCall, 0, len(result.toolCallOrder))
	nativeCalls := make([]ccToolCall, 0, len(result.toolCallOrder))
	for i, idx := range result.toolCallOrder {
		acc := result.toolCalls[idx]
		id, args := t.normalizeToolCall(i, acc.ID, acc.Arguments.String())
		acc.ID = id
		toolCalls = append(toolCalls, ToolCall{ID: acc.ID, Name: acc.Name, Arguments: args})
		nativeCalls = append(nativeCalls, ccToolCall{
			ID:       acc.ID,
			Type:     "function",
			Function: ccFunctionCall{Name: acc.Name, Arguments: args},
		})
	}

	var thinking []ThinkingBlock
	if result.thinking != "" {
		thinking = append(thinking, ThinkingBlock{Text: result.thinking, Signature: result.thinkingSignature})
	}
	t.assistantMsg = m.assistantMessage(result.text, thinking, nativeCalls)

	var usage TurnUsage
	if partialUsage != nil {
		usage = *partialUsage
		t.recordUsage(ctx, collector, usage)
	}

	content := result.text
	if t.jsParser != nil {
		content = t.structuredContentBuilder.String()
	}
	t.finalText = content

	recordSuccess(ctx, m.recorder, m.statsModel, collector)
	m.metrics.RecordCallDuration(ctx, m.system, GenAIOperationChat, GenAIModel(m.model), time.Since(start), GenAIErrorTypeNoError)

	return TurnOutput{
		Text:       result.text,
		Thinking:   thinking,
		ToolCalls:  toolCalls,
		StopReason: m.stopReason(result.finishReason, len(toolCalls) > 0),
		Usage:      usage,
	}, nil
}

// reportError records a failed call and returns the error in the shape that
// callers check: ContentPolicyError, UnavailableError or
// InvalidRequestError.
func (t *chatCompatTurn) reportError(ctx context.Context, err error, start time.Time, collector Collector, partialEmitted bool, partialUsage *TurnUsage, attempts int) (TurnOutput, error) {
	m := t.m
	recordFailure(ctx, m.recorder, m.statsModel, collector)
	if partialUsage != nil {
		t.recordUsage(ctx, collector, *partialUsage)
	}
	duration := time.Since(start)
	recordDuration := func(errType GenAIErrorType) {
		m.metrics.RecordCallDuration(ctx, m.system, GenAIOperationChat, GenAIModel(m.model), duration, errType)
	}
	withPartial := func(e error) error {
		if partialEmitted {
			return errors.Join(e, ErrStreamingPartialOutput)
		}
		return e
	}

	var ae *ccAPIError
	hasAPIError := errors.As(err, &ae)

	// A content policy block, from a finish reason or an error response.
	var pe *ContentPolicyError
	if !errors.As(err, &pe) && hasAPIError && m.dialect.classifyError(ae) == ccErrorPolicy {
		pe = &ContentPolicyError{StatusCode: ae.StatusCode, Code: ae.Code, Message: ae.Message, Cause: err}
	}
	if pe != nil {
		pe.Provider = string(m.system)
		pe.Model = m.model
		pe.PartialOutput = partialEmitted
		pe.PartialUsage = partialUsage
		recordDuration(GenAIErrorTypeContentPolicy)
		return TurnOutput{}, contentPolicyFailure(pe)
	}

	// retryLoop wrapped the errors it retried in UnavailableError, with the
	// attempt count on them.
	var ue *UnavailableError
	if errors.As(err, &ue) {
		ue.PartialOutput = partialEmitted
		ue.PartialUsage = partialUsage
		recordDuration(transientErrorType(err))
		return TurnOutput{}, withPartial(ue)
	}

	// A transient failure that was not retried because output had reached
	// the caller. It has the same shape, so callers see one error type for
	// "try again later".
	if retryable, status, ra, hasRA := m.classifyRetry(err); retryable {
		if hasRA && t.opts.RetryAfterCap > 0 && ra > t.opts.RetryAfterCap {
			ra = t.opts.RetryAfterCap
		}
		recordDuration(transientErrorType(err))
		return TurnOutput{}, withPartial(&UnavailableError{
			Provider:      string(m.system),
			Model:         m.model,
			StatusCode:    status,
			RetryAfter:    ra,
			HasRetryAfter: hasRA,
			Attempts:      attempts,
			PartialOutput: partialEmitted,
			PartialUsage:  partialUsage,
			Cause:         err,
		})
	}

	if hasAPIError && m.dialect.classifyError(ae) == ccErrorInvalid {
		recordDuration(GenAIErrorTypeInvalidRequest)
		return TurnOutput{}, &InvalidRequestError{
			Provider:   string(m.system),
			Model:      m.model,
			StatusCode: ae.StatusCode,
			Code:       ae.Code,
			Param:      ae.Param,
			Message:    ae.Message,
			Cause:      err,
		}
	}

	recordDuration(GenAIErrorTypeInternal)
	return TurnOutput{}, withPartial(fmt.Errorf("error from %s (model %s): %w", m.system, m.model, err))
}
