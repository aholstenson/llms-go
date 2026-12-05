package llms

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/aholstenson/llms-go/jsonstream"
	"github.com/invopop/jsonschema"
	"google.golang.org/genai"
)

// lastCapturedHeaders returns the most recent response headers seen by the
// transport, or nil if no response has been observed yet.
func (m *googleModel) lastCapturedHeaders() http.Header {
	if m.headerCapture == nil {
		return nil
	}
	return m.headerCapture.LastHeaders()
}

// googleErrorDetails inspects an error from the genai SDK and reports
// (retryAfter, retryable, statusCode). retryAfter is the duration parsed
// from the SDK error (Details), if any. retryable is true when the status
// is one of the codes that isUnavailableStatusCode accepts. statusCode is 0 when no
// APIError is found in the chain.
func googleErrorDetails(err error) (time.Duration, bool, int) {
	if err == nil {
		return 0, false, 0
	}
	var apiErr genai.APIError
	if !errors.As(err, &apiErr) {
		return 0, false, 0
	}
	d, _ := googleRetryDelayFromError(err)
	return d, isUnavailableStatusCode(apiErr.Code), apiErr.Code
}

// googleRetryDelayFromError walks genai.APIError.Details looking for a
// google.rpc.RetryInfo entry and decodes its retryDelay field.
func googleRetryDelayFromError(err error) (time.Duration, bool) {
	if err == nil {
		return 0, false
	}
	var apiErr genai.APIError
	if !errors.As(err, &apiErr) {
		return 0, false
	}
	for _, d := range apiErr.Details {
		t, _ := d["@type"].(string)
		if !strings.HasSuffix(t, "google.rpc.RetryInfo") {
			continue
		}
		delay, ok := d["retryDelay"].(string)
		if !ok {
			continue
		}
		if dur, perr := time.ParseDuration(delay); perr == nil {
			return dur, true
		}
	}
	return 0, false
}

// googleInvalidRequest returns an *InvalidRequestError when err is an API
// error from Google with status 400, 413 or 422, or nil otherwise. Param is
// the field of the first google.rpc.BadRequest field violation, if any.
func googleInvalidRequest(model string, err error) *InvalidRequestError {
	var apiErr genai.APIError
	if !errors.As(err, &apiErr) || !isInvalidRequestStatusCode(apiErr.Code) {
		return nil
	}
	var param string
	for _, d := range apiErr.Details {
		t, _ := d["@type"].(string)
		if !strings.HasSuffix(t, "google.rpc.BadRequest") {
			continue
		}
		violations, _ := d["fieldViolations"].([]any)
		for _, v := range violations {
			if fv, ok := v.(map[string]any); ok {
				if field, ok := fv["field"].(string); ok && field != "" {
					param = field
					break
				}
			}
		}
		if param != "" {
			break
		}
	}
	return &InvalidRequestError{
		Provider:   string(GenAISystemGoogle),
		Model:      model,
		StatusCode: apiErr.Code,
		Code:       apiErr.Status,
		Param:      param,
		Message:    apiErr.Message,
		Cause:      err,
	}
}

type googleModel struct {
	logger            *slog.Logger
	metrics           *Metrics
	recorder          MetricsRecorder
	client            *genai.Client
	statsModel        string
	model             string
	info              modelInfoRef
	subParserRegistry map[string]SubParserConfig
	headerCapture     *headerCapturingTransport
}

// newGoogleModel creates a new Google Gemini model. creds is consulted on every
// request so rotating credentials take effect without rebuilding the model.
// info supplies model metadata used to gate request parameters; an unknown
// model is treated permissively.
func newGoogleModel(ctx context.Context, logger *slog.Logger, metrics *Metrics, creds CredentialSource, model string, registry map[string]SubParserConfig, info modelInfoRef) (Model, error) {
	transport := newHeaderCapturingTransport(sharedTransport())
	// Auth wraps the header capture so x-goog-api-key is set per request. The
	// SDK rejects an empty APIKey, so it gets the placeholder — which also
	// keeps the real key out of genai errors that dump the whole config.
	httpClient := newAuthHTTPClient(transport, creds, "google", applyGoogleCredential)
	client, err := genai.NewClient(ctx, &genai.ClientConfig{
		APIKey:     credentialPlaceholder,
		Backend:    genai.BackendGeminiAPI,
		HTTPClient: httpClient,
	})
	if err != nil {
		return nil, err
	}
	return &googleModel{
		logger:            logger.With(slog.String("provider", "google")),
		metrics:           metrics,
		client:            client,
		statsModel:        "google/" + model,
		model:             model,
		info:              info,
		subParserRegistry: registry,
		headerCapture:     transport,
	}, nil
}

func (m *googleModel) GenerateContent(ctx context.Context, options ...GenerateOption) (Result, error) {
	s, err := m.newSession(ctx, options...)
	if err != nil {
		return nil, err
	}
	return runSession(ctx, s)
}

// gateInfo returns the qualified model name and the ModelInfo that gates
// requests. It makes no network call.
func (m *googleModel) gateInfo() (string, ModelInfo) {
	return m.statsModel, m.info.get()
}

func (m *googleModel) newSession(ctx context.Context, options ...GenerateOption) (*Session, error) {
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

	messages, err := m.convertMessages(opts.Messages)
	if err != nil {
		return nil, err
	}

	config := &genai.GenerateContentConfig{}

	if opts.SystemPrompt != "" {
		config.SystemInstruction = &genai.Content{
			Parts: []*genai.Part{
				{
					Text: opts.SystemPrompt,
				},
			},
		}
	}

	if opts.Temperature != 0 && info.allowsTemperature() {
		if googleFixedSampling(m.model, info) {
			m.logger.Warn("Model does not accept a custom temperature; using the model default")
		} else {
			t := float32(opts.Temperature)
			config.Temperature = &t
		}
	}

	maxOutput := info.resolveMaxOutputTokens(opts.MaxOutputTokens, 0)

	// Resolve reasoning. Gemini 3 and later take a thinking level (the
	// model's effort tiers); Gemini 2.5 takes a thinking budget. Newer
	// Gemini models reject a thinking budget. Only budget models accept an
	// explicit WithMaxThinkingTokens budget.
	levels := googleTakesThinkingLevel(m.model, info)
	switch route := resolveReasoningRoute(opts, info, !levels, m.logger); route.Kind {
	case reasoningKindBudget:
		thinkingBudget := int32(route.Budget) //nolint:gosec
		config.ThinkingConfig = &genai.ThinkingConfig{
			ThinkingBudget:  &thinkingBudget,
			IncludeThoughts: true,
		}
		// Gemini counts thinking tokens against the max output tokens, so add
		// the budget before clamping below.
		if maxOutput > 0 {
			maxOutput += route.Budget
		}
	case reasoningKindEffort:
		switch {
		case route.Effort == "":
			// Reasoning on at the model's default depth.
			config.ThinkingConfig = &genai.ThinkingConfig{IncludeThoughts: true}
		case levels:
			config.ThinkingConfig = &genai.ThinkingConfig{
				ThinkingLevel:   googleThinkingLevel(route.Effort),
				IncludeThoughts: true,
			}
		default:
			budget := effortToBudget(route.Effort, info)
			thinkingBudget := int32(budget) //nolint:gosec
			config.ThinkingConfig = &genai.ThinkingConfig{
				ThinkingBudget:  &thinkingBudget,
				IncludeThoughts: true,
			}
			if maxOutput > 0 {
				maxOutput += budget
			}
		}
	case reasoningKindDisable:
		// Gemini 3 has no off switch; the minimal level is its lowest.
		// Gemini 2.5 turns thinking off with a zero budget.
		if levels {
			config.ThinkingConfig = &genai.ThinkingConfig{
				ThinkingLevel: genai.ThinkingLevelMinimal,
			}
		} else {
			zero := int32(0)
			config.ThinkingConfig = &genai.ThinkingConfig{
				ThinkingBudget: &zero,
			}
		}
	case reasoningKindDefault, reasoningKindMandatory, reasoningKindSkip:
		// Send nothing: the model's default applies, the model always reasons
		// and has no lower level to fall back to, or it cannot reason.
	}

	if maxOutput > 0 {
		if clamped, didClamp := info.clampMaxOutputTokens(maxOutput); didClamp {
			m.logger.Warn("Clamping max tokens to model output limit",
				slog.Int("requested", maxOutput), slog.Int("limit", clamped))
			maxOutput = clamped
		}
		config.MaxOutputTokens = int32(maxOutput) //nolint:gosec
	}

	var toolMap map[string]ToolDef
	if len(opts.Tools) > 0 {
		var tools []*genai.Tool
		tools, toolMap = m.convertTools(opts.Tools)
		config.Tools = tools
	}

	// Configure structured output if ResponseSchema is set
	if opts.ResponseSchema != nil {
		config.ResponseMIMEType = "application/json"
		config.ResponseSchema = ConvertToGenaiSchema(opts.ResponseSchema.Schema.(*jsonschema.Schema))
	}

	var jsParser *jsonstream.Parser
	if opts.StructuredStreamingFunc != nil && opts.StructuredStreamingSchema != nil {
		jsParser = jsonstream.New(opts.StructuredStreamingSchema)
	}

	turn := &googleTurn{
		m:        m,
		info:     info,
		opts:     opts,
		config:   config,
		messages: messages,
		jsParser: jsParser,
	}

	return newSession(turn, newTracker(opts), toolMap, opts, m.logger), nil
}

func (m *googleModel) handleStreaming(
	ctx context.Context,
	config *genai.GenerateContentConfig,
	messages []*genai.Content,
	streamingFunc StreamingFunc,
	structuredStreamingFunc StructuredStreamingFunc,
	jsParser *jsonstream.Parser,
	structuredContentBuilder *strings.Builder,
	start time.Time,
	hasRecordedFirstToken *bool,
	streamingEmitted *bool,
) (*genai.GenerateContentResponse, error) {
	var lastResponse *genai.GenerateContentResponse
	var structuredStreamErr error
	// ended describes the stream for the error when it ends before its final
	// chunk. sawFinal is true when a chunk with a finish reason or a prompt
	// block arrived.
	var ended streamEndedError
	sawFinal := false

	for resp, err := range m.client.Models.GenerateContentStream(ctx, m.model, messages, config) {
		if err != nil {
			// Preserve whatever usage / partial content we accumulated before
			// the stream errored so the caller can surface it (see
			// UnavailableError.PartialUsage). lastResponse may still be nil
			// if the stream errored before yielding any chunk.
			return lastResponse, err
		}

		ended.events++
		ended.lastEvent = googleChunkKind(resp)
		if resp.ResponseID != "" {
			ended.responseID = resp.ResponseID
		}
		if googleFinalChunk(resp) {
			sawFinal = true
		}

		if len(resp.Candidates) > 0 && resp.Candidates[0].Content != nil {
			for _, p := range resp.Candidates[0].Content.Parts {
				if p.Text == "" {
					continue
				}

				if p.Thought {
					if streamingFunc != nil {
						if streamingEmitted != nil {
							*streamingEmitted = true
						}
						if err := streamingFunc(ctx, StreamingEventThinking{Text: p.Text}); err != nil {
							return nil, err
						}
					}
				} else {
					if !*hasRecordedFirstToken {
						m.metrics.RecordTimeToFirstToken(ctx, GenAISystemGoogle, GenAIOperationChat, GenAIModel(m.model), time.Since(start))
						*hasRecordedFirstToken = true
					}

					// Handle structured streaming
					if structuredStreamErr == nil && structuredStreamingFunc != nil && jsParser != nil {
						structuredContentBuilder.WriteString(p.Text)
						events, err := jsParser.Feed(p.Text)
						if err != nil {
							structuredStreamErr = fmt.Errorf("%w: %w", ErrStructuredStreamParse, err)
						} else {
							for _, evt := range events {
								if streamingEmitted != nil {
									*streamingEmitted = true
								}
								if err := structuredStreamingFunc(ctx, evt); err != nil {
									structuredStreamErr = err
									break
								}
							}
						}
					}

					if streamingFunc != nil {
						if streamingEmitted != nil {
							*streamingEmitted = true
						}
						if err := streamingFunc(ctx, StreamingEventTextChunk{Text: p.Text}); err != nil {
							return nil, err
						}
					}
				}
			}
		}

		// Update lastResponse to keep track of the full context (usage, function calls)
		// Note: GenerateContentStream responses are separate chunks.
		// However, the GenAI SDK's GenerateContentResponse objects from a stream
		// are designed to be used as chunks. To get the final text or function calls,
		// we may need to merge them.
		if lastResponse == nil {
			lastResponse = resp
			// Clean the first candidate's parts of any empty parts
			if len(lastResponse.Candidates) > 0 && lastResponse.Candidates[0].Content != nil {
				var cleanParts []*genai.Part
				for _, p := range lastResponse.Candidates[0].Content.Parts {
					if !m.isPartEmpty(p) {
						cleanParts = append(cleanParts, p)
					}
				}
				lastResponse.Candidates[0].Content.Parts = cleanParts
			}
		} else {
			// Merge candidates from chunks
			if len(resp.Candidates) > 0 && len(lastResponse.Candidates) > 0 {
				if resp.Candidates[0].Content != nil && lastResponse.Candidates[0].Content != nil {
					for _, p := range resp.Candidates[0].Content.Parts {
						if m.isPartEmpty(p) {
							continue
						}
						lastResponse.Candidates[0].Content.Parts = append(lastResponse.Candidates[0].Content.Parts, p)
					}
				}

				finishReason := resp.Candidates[0].FinishReason
				if finishReason != "" && finishReason != genai.FinishReasonUnspecified {
					lastResponse.Candidates[0].FinishReason = finishReason
				}
				if msg := resp.Candidates[0].FinishMessage; msg != "" {
					lastResponse.Candidates[0].FinishMessage = msg
				}
			}

			// Merge usage metadata
			if resp.UsageMetadata != nil {
				lastResponse.UsageMetadata = resp.UsageMetadata
			}
		}
	}

	// The stream ended without an error but before a chunk with a finish
	// reason, so it was cut. The structured output is not complete, so it is
	// not flushed: the parser error would hide the transient failure.
	if !sawFinal {
		if err := ctx.Err(); err != nil {
			return lastResponse, err
		}
		return lastResponse, fmt.Errorf("streaming error from Google: %w", &ended)
	}

	// Flush jsonstream parser
	if structuredStreamErr == nil && structuredStreamingFunc != nil && jsParser != nil {
		events, err := jsParser.Flush()
		if err != nil {
			structuredStreamErr = fmt.Errorf("%w: %w", ErrStructuredStreamParse, err)
		} else {
			for _, evt := range events {
				if streamingEmitted != nil {
					*streamingEmitted = true
				}
				if err := structuredStreamingFunc(ctx, evt); err != nil {
					structuredStreamErr = err
					break
				}
			}
		}
	}

	if structuredStreamErr != nil {
		if streamingEmitted != nil && *streamingEmitted {
			return nil, errors.Join(ErrStreamingPartialOutput, structuredStreamErr)
		}
		return nil, structuredStreamErr
	}

	if lastResponse == nil {
		return nil, fmt.Errorf("no response from Google (model %s)", m.model)
	}

	return lastResponse, nil
}

// googleFinalChunk reports whether a stream chunk ends the response: it has a
// finish reason, or the prompt was blocked. Gemini sends the finish reason in
// the last chunk of a complete response.
func googleFinalChunk(resp *genai.GenerateContentResponse) bool {
	if pf := resp.PromptFeedback; pf != nil && pf.BlockReason != "" && pf.BlockReason != genai.BlockedReasonUnspecified {
		return true
	}
	if len(resp.Candidates) == 0 || resp.Candidates[0] == nil {
		return false
	}
	reason := resp.Candidates[0].FinishReason
	return reason != "" && reason != genai.FinishReasonUnspecified
}

// googleChunkKind names the content of a stream chunk for diagnostics.
// Gemini chunks have no event type, so the name comes from the last part of
// the first candidate.
func googleChunkKind(resp *genai.GenerateContentResponse) string {
	if len(resp.Candidates) == 0 || resp.Candidates[0] == nil {
		switch {
		case resp.PromptFeedback != nil:
			return "prompt_feedback"
		case resp.UsageMetadata != nil:
			return "usage"
		}
		return "empty"
	}
	c := resp.Candidates[0]
	if c.Content == nil || len(c.Content.Parts) == 0 {
		return "candidate"
	}
	p := c.Content.Parts[len(c.Content.Parts)-1]
	switch {
	case p == nil:
		return "candidate"
	case p.FunctionCall != nil:
		return "function_call"
	case p.Thought:
		return "thought"
	case p.Text != "":
		return "text"
	}
	return "part"
}

// extractUsage converts a genai response's usage metadata into TurnUsage,
// returning nil if no usage was reported. Shared between the success path
// and the mid-stream-error path (where the partial response still carries
// the tokens billed before the failure).
func (m *googleModel) extractUsage(resp *genai.GenerateContentResponse) *TurnUsage {
	if resp == nil || resp.UsageMetadata == nil {
		return nil
	}

	um := resp.UsageMetadata
	if um.PromptTokenCount == 0 && um.CandidatesTokenCount == 0 &&
		um.CachedContentTokenCount == 0 && um.ThoughtsTokenCount == 0 {
		return nil
	}

	// Gemini's PromptTokenCount is the total prompt size and *includes*
	// CachedContentTokenCount, so subtract to get the disjoint, uncached
	// input the rest of the stack expects (see uncachedInputTokens).
	cachedTokens := int64(um.CachedContentTokenCount)
	return &TurnUsage{
		InputTokens:      uncachedInputTokens(int64(um.PromptTokenCount), cachedTokens),
		OutputTokens:     int64(um.CandidatesTokenCount),
		CachedReadTokens: cachedTokens,
		ThinkingTokens:   int64(um.ThoughtsTokenCount),
	}
}

func (m *googleModel) extractText(resp *genai.GenerateContentResponse) string {
	if resp == nil || len(resp.Candidates) == 0 || resp.Candidates[0].Content == nil {
		return ""
	}
	var text string
	for _, p := range resp.Candidates[0].Content.Parts {
		if p.Text != "" && !p.Thought {
			text += p.Text
		}
	}
	return text
}

func (m *googleModel) isPartEmpty(p *genai.Part) bool {
	if p == nil {
		return true
	}
	return p.Text == "" &&
		p.InlineData == nil &&
		p.FileData == nil &&
		p.FunctionCall == nil &&
		p.FunctionResponse == nil &&
		p.ExecutableCode == nil &&
		p.CodeExecutionResult == nil &&
		!p.Thought
}

// googleTrailingPart converts a neutral part of the trailing tool-result
// attachment message (a label *TextPart or an *ImagePart / *BinaryPart) into a
// genai.Part. Shared by the tool-result attachment fallback in convertMessages
// and ObserveToolResults.
func googleTrailingPart(part MessagePart) (*genai.Part, error) {
	switch p := part.(type) {
	case *TextPart:
		return &genai.Part{Text: p.Text}, nil
	case *BinaryPart:
		return &genai.Part{InlineData: &genai.Blob{Data: p.Data, MIMEType: p.MediaType}}, nil
	case *ImagePart:
		return &genai.Part{FileData: &genai.FileData{FileURI: p.URL}}, nil
	default:
		return nil, fmt.Errorf("unsupported trailing part type for Google: %T", part)
	}
}

// googleTrailingContent builds the trailing user content delivering tool-result
// attachments, or nil when there is nothing to deliver.
func (m *googleModel) googleTrailingContent(trailing []MessagePart) (*genai.Content, error) {
	if len(trailing) == 0 {
		return nil, nil
	}
	trailing = expandFileParts(trailing, false)
	parts := make([]*genai.Part, 0, len(trailing))
	for _, t := range trailing {
		p, err := googleTrailingPart(t)
		if err != nil {
			return nil, err
		}
		if !m.isPartEmpty(p) {
			parts = append(parts, p)
		}
	}
	if len(parts) == 0 {
		return nil, nil
	}
	return &genai.Content{Role: genai.RoleUser, Parts: parts}, nil
}

func (m *googleModel) convertMessages(messages []*Message) ([]*genai.Content, error) {
	result := make([]*genai.Content, 0, len(messages)+1)
	for _, message := range messages {
		var trailing []MessagePart
		parts := make([]*genai.Part, 0, len(message.Parts))
		// Gemini has no name field for inline data and no text document,
		// so files get labels and text files become text parts.
		for _, part := range expandFileParts(message.Parts, false) {
			var p *genai.Part
			switch part := part.(type) {
			case *ThinkingPart:
				p = &genai.Part{
					Text:    part.Text,
					Thought: true,
				}
			case *TextPart:
				p = &genai.Part{
					Text: part.Text,
				}
			case *BinaryPart:
				p = &genai.Part{
					InlineData: &genai.Blob{
						Data:     part.Data,
						MIMEType: part.MediaType,
					},
				}
			case *ImagePart:
				// TODO: This probably doesn't work very well
				p = &genai.Part{
					FileData: &genai.FileData{
						FileURI: part.URL,
					},
				}
			case *ToolCallPart:
				var args map[string]any
				if part.Arguments != "" {
					if err := json.Unmarshal([]byte(part.Arguments), &args); err != nil {
						return nil, fmt.Errorf("invalid tool call arguments for %s: %w", part.Name, err)
					}
				}
				p = &genai.Part{
					FunctionCall: &genai.FunctionCall{
						ID:   part.ID,
						Name: part.Name,
						Args: args,
					},
				}
			case *ToolResultPart:
				responseMap := make(map[string]any)
				if part.Error != "" {
					responseMap["error"] = part.Error
				} else {
					responseMap["output"] = part.Text
					trailing = appendToolAttachment(trailing, part.Name, part.ID, part.Attachments)
				}
				p = &genai.Part{
					FunctionResponse: &genai.FunctionResponse{
						ID:       part.ID,
						Name:     part.Name,
						Response: responseMap,
					},
				}
			}

			if p != nil && !m.isPartEmpty(p) {
				parts = append(parts, p)
			}
		}

		if len(parts) > 0 {
			switch message.Role {
			case RoleUser:
				result = append(result, &genai.Content{
					Role:  genai.RoleUser,
					Parts: parts,
				})
			case RoleAssistant:
				result = append(result, &genai.Content{
					Role:  genai.RoleModel,
					Parts: parts,
				})
			default:
				return nil, fmt.Errorf("unsupported message role for Google: %s", message.Role)
			}
		}

		// A function_response part is text-only, so deliver any tool-result
		// attachments as a trailing, labeled user message.
		trailingMsg, err := m.googleTrailingContent(trailing)
		if err != nil {
			return nil, err
		}
		if trailingMsg != nil {
			result = append(result, trailingMsg)
		}
	}
	return result, nil
}

func (m *googleModel) convertTools(tools []ToolDef) ([]*genai.Tool, map[string]ToolDef) {
	if len(tools) == 0 {
		return nil, make(map[string]ToolDef)
	}

	result := make([]*genai.Tool, 0, len(tools))
	toolMap := make(map[string]ToolDef, len(tools))

	for _, tool := range tools {
		if _, exists := toolMap[tool.Name()]; exists {
			continue
		}

		toolMap[tool.Name()] = tool

		schema := jsonSchemaReflector.Reflect(tool.Schema())

		tool := &genai.Tool{
			FunctionDeclarations: []*genai.FunctionDeclaration{
				{
					Name:                 tool.Name(),
					Description:          tool.Description(),
					ParametersJsonSchema: schema,
				},
			},
		}
		result = append(result, tool)
	}
	return result, toolMap
}

// googleTurn is the Google-specific Turn. It owns the native []*genai.Content
// history; stream-merge and empty-part handling stay in
// googleModel.handleStreaming and are never exposed through neutral types.
type googleTurn struct {
	m    *googleModel
	info ModelInfo
	opts *generateContentOptions

	config   *genai.GenerateContentConfig
	messages []*genai.Content

	jsParser                 *jsonstream.Parser
	structuredContentBuilder strings.Builder

	pending []*Message

	started   bool
	callCount int
	finalText string

	// lastResponse is stashed by Next for Observe to derive the native
	// assistant message parts.
	lastResponse *genai.GenerateContentResponse
}

func (t *googleTurn) Inject(msgs ...*Message) {
	t.pending = append(t.pending, msgs...)
}

func (t *googleTurn) FinalText() string {
	return t.finalText
}

func (t *googleTurn) Observe(ctx context.Context, _ TurnOutput, outcomes []ToolOutcome) error {
	resp := t.lastResponse

	assistantMsg := &genai.Content{Role: genai.RoleModel}
	if resp != nil && len(resp.Candidates) > 0 && resp.Candidates[0].Content != nil {
		for _, p := range resp.Candidates[0].Content.Parts {
			if !t.m.isPartEmpty(p) {
				assistantMsg.Parts = append(assistantMsg.Parts, p)
			}
		}
	}
	if len(assistantMsg.Parts) > 0 {
		t.messages = append(t.messages, assistantMsg)
	}

	return t.ObserveToolResults(ctx, nil, outcomes)
}

// ObserveToolResults appends only the function-response message, used when
// the assistant message is already in native history (reconstructed turn).
func (t *googleTurn) ObserveToolResults(_ context.Context, _ []ToolCall, outcomes []ToolOutcome) error {
	toolResultsMsg := &genai.Content{Role: genai.RoleUser}
	var trailing []MessagePart
	for _, o := range outcomes {
		responseMap := make(map[string]any)
		if o.Error != nil {
			responseMap["error"] = o.ModelError()
		} else {
			responseMap["output"] = o.Text
			trailing = appendToolAttachment(trailing, o.Name, o.ID, o.Attachments)
		}
		toolResultsMsg.Parts = append(toolResultsMsg.Parts, &genai.Part{
			FunctionResponse: &genai.FunctionResponse{
				Name:     o.Name,
				ID:       o.ID,
				Response: responseMap,
			},
		})
	}
	t.messages = append(t.messages, toolResultsMsg)

	// A function_response part is text-only, so deliver any tool-result
	// attachments as a trailing, labeled user message.
	trailingMsg, err := t.m.googleTrailingContent(trailing)
	if err != nil {
		return err
	}
	if trailingMsg != nil {
		t.messages = append(t.messages, trailingMsg)
	}
	return nil
}

// runStream reads a streaming generation to the end, retrying the whole
// attempt while nothing has reached the caller. A stream that dies before its
// first event is as safe to replay as a request that never opened, so both
// live under one retry budget.
//
// The moment an event reaches a streaming callback the attempt becomes final:
// retrying would replay tokens the user has already seen. It returns how many
// attempts were made and the last attempt's partial response, so usage
// reported before the failure is not lost.
func (m *googleModel) runStream(
	ctx context.Context,
	t *googleTurn,
	start time.Time,
	hasRecordedFirstToken *bool,
	streamingEmitted *bool,
) (*genai.GenerateContentResponse, int, error) {
	classify := func(err error) (bool, int, time.Duration, bool) {
		if err == nil {
			return false, 0, 0, false
		}
		_, retryable, status := googleErrorDetails(err)

		if *streamingEmitted {
			// Events already reached the caller, so this attempt stands.
			return false, status, 0, false
		}

		// A stall or a stream that ended early is a transient failure like
		// any other, except the provider never got as far as telling us so.
		if isStallError(err) || isStreamEnded(err) {
			return true, 0, 0, false
		}

		if !retryable {
			return false, status, 0, false
		}
		ra, hasRA := extractRetryAfter("google", err, m.lastCapturedHeaders())
		return true, status, ra, hasRA
	}

	attempts := 0
	var partial *genai.GenerateContentResponse
	response, err := retryLoop(ctx, t.opts, string(GenAISystemGoogle), m.model, classify,
		func(ctx context.Context) (*genai.GenerateContentResponse, error) {
			attempts++
			// Each attempt receives the whole response from the start, so
			// structured output state from an earlier attempt must not
			// linger. This includes an attempt from an earlier call to Next
			// that failed after output: the Session lets the caller try a
			// turn again after a content policy block.
			if t.jsParser != nil {
				t.jsParser.Reset()
			}
			t.structuredContentBuilder.Reset()
			partial = nil

			resp, err := m.handleStreaming(ctx, t.config, t.messages, t.opts.StreamingFunc, t.opts.StructuredStreamingFunc, t.jsParser, &t.structuredContentBuilder, start, hasRecordedFirstToken, streamingEmitted)
			if err != nil {
				partial = resp
				return nil, err
			}
			return resp, nil
		})
	if err != nil {
		return partial, attempts, err
	}
	return response, attempts, nil
}

func (t *googleTurn) Next(ctx context.Context) (TurnOutput, error) {
	m := t.m

	if !t.started {
		m.metrics.RecordGenerateRequest(ctx, GenAISystemGoogle, GenAIOperationChat, GenAIModel(m.model))
		t.started = true
	}

	if len(t.pending) > 0 {
		conv, err := m.convertMessages(t.pending)
		if err != nil {
			return TurnOutput{}, err
		}
		t.messages = append(t.messages, conv...)
		t.pending = nil
	}

	t.callCount++
	start := time.Now()
	hasRecordedFirstToken := false

	collector := NewCollector()
	collector.Counter("calls").Add(1)
	if t.callCount == 1 {
		collector.Counter("requests").Add(1)
	}

	var response *genai.GenerateContentResponse
	var err error
	attempts := 1
	streamingEmitted := false
	streamingPath := t.opts.StreamingFunc != nil || t.opts.StructuredStreamingFunc != nil

	// The stall budgets ride on the context so the transport can fail a
	// silent request instead of hanging on it.
	ctx = withLiveness(ctx, m.model, t.opts)

	if streamingPath {
		response, attempts, err = m.runStream(ctx, t, start, &hasRecordedFirstToken, &streamingEmitted)
	} else {
		classify := func(err error) (bool, int, time.Duration, bool) {
			if err == nil {
				return false, 0, 0, false
			}
			// A stall is a transient failure like any other, except the
			// provider never got as far as telling us so.
			if isStallError(err) {
				return true, 0, 0, false
			}
			_, retryable, status := googleErrorDetails(err)
			if !retryable {
				return false, status, 0, false
			}
			ra, hasRA := extractRetryAfter("google", err, m.lastCapturedHeaders())
			return true, status, ra, hasRA
		}
		response, err = retryLoop(ctx, t.opts, string(GenAISystemGoogle), m.model, classify, func(ctx context.Context) (*genai.GenerateContentResponse, error) {
			return m.client.Models.GenerateContent(ctx, m.model, t.messages, t.config)
		})
	}

	if err == nil {
		// A safety filter blocked the prompt or stopped the response. The
		// turn is not usable, so it is reported as a failure, with the usage
		// of the response. Without this check a blocked prompt gives an
		// empty answer, because the response has no candidates.
		if code, message, blocked := googleContentPolicy(response); blocked {
			err = &googleBlockError{code: code, message: message}
		}
	}

	if err != nil {
		recordFailure(ctx, m.recorder, m.statsModel, collector)

		// On a mid-stream failure the streaming loop may have accumulated
		// usage before erroring; record it so cost accounting is not lost.
		partialUsage := m.extractUsage(response)
		if partialUsage != nil {
			collector.Counter("input_tokens").Add(int(partialUsage.InputTokens))
			collector.Counter("output_tokens").Add(int(partialUsage.OutputTokens))
			collector.Counter("cached_read_tokens").Add(int(partialUsage.CachedReadTokens))

			if partialUsage.ThinkingTokens > 0 {
				collector.Counter("thinking_tokens").Add(int(partialUsage.ThinkingTokens))
			}
			recordTierUsage(collector, t.info, *partialUsage)

			m.metrics.RecordCall(
				ctx,
				GenAISystemGoogle, GenAIOperationChat, GenAIModel(m.model),
				partialUsage.InputTokens,
				partialUsage.OutputTokens,
				partialUsage.CachedReadTokens,
				0,
			)
		}

		var ue *UnavailableError
		if errors.As(err, &ue) {
			ue.PartialOutput = streamingEmitted
			ue.PartialUsage = partialUsage
			m.metrics.RecordCallDuration(ctx, GenAISystemGoogle, GenAIOperationChat, GenAIModel(m.model), time.Since(start), transientErrorType(err))
			if streamingEmitted {
				return TurnOutput{}, errors.Join(ue, ErrStreamingPartialOutput)
			}
			return TurnOutput{}, ue
		}

		var be *googleBlockError
		if errors.As(err, &be) {
			m.metrics.RecordCallDuration(ctx, GenAISystemGoogle, GenAIOperationChat, GenAIModel(m.model), time.Since(start), GenAIErrorTypeContentPolicy)
			return TurnOutput{}, contentPolicyFailure(&ContentPolicyError{
				Provider:      string(GenAISystemGoogle),
				Model:         m.model,
				Code:          be.code,
				Message:       be.message,
				PartialOutput: streamingEmitted,
				PartialUsage:  partialUsage,
			})
		}

		// A transient failure the retry loop declined to retry, because
		// output had already reached the caller. Report it in the same shape
		// so callers see one error type for "try again later".
		_, retryable, status := googleErrorDetails(err)
		if isStallError(err) || isStreamEnded(err) || retryable {
			var ra time.Duration
			var hasRA bool
			if retryable {
				ra, hasRA = extractRetryAfter("google", err, m.lastCapturedHeaders())
				if hasRA && t.opts.RetryAfterCap > 0 && ra > t.opts.RetryAfterCap {
					ra = t.opts.RetryAfterCap
				}
			} else {
				status = 0
			}
			se := &UnavailableError{
				Provider:      string(GenAISystemGoogle),
				Model:         m.model,
				StatusCode:    status,
				RetryAfter:    ra,
				HasRetryAfter: hasRA,
				Attempts:      attempts,
				PartialOutput: streamingEmitted,
				PartialUsage:  partialUsage,
				Cause:         err,
			}
			m.metrics.RecordCallDuration(ctx, GenAISystemGoogle, GenAIOperationChat, GenAIModel(m.model), time.Since(start), transientErrorType(err))
			if streamingEmitted {
				return TurnOutput{}, errors.Join(se, ErrStreamingPartialOutput)
			}
			return TurnOutput{}, se
		}

		if ie := googleInvalidRequest(m.model, err); ie != nil {
			m.metrics.RecordCallDuration(ctx, GenAISystemGoogle, GenAIOperationChat, GenAIModel(m.model), time.Since(start), GenAIErrorTypeInvalidRequest)
			return TurnOutput{}, ie
		}

		var apiErr genai.APIError
		if errors.As(err, &apiErr) {
			m.logger.Error("Google API error", slog.Any("error", err))
		}

		m.metrics.RecordCallDuration(ctx, GenAISystemGoogle, GenAIOperationChat, GenAIModel(m.model), time.Since(start), GenAIErrorTypeInternal)
		return TurnOutput{}, fmt.Errorf("error from Google (model %s): %w", m.model, err)
	}

	var usage TurnUsage
	if u := m.extractUsage(response); u != nil {
		collector.Counter("input_tokens").Add(int(u.InputTokens))
		collector.Counter("output_tokens").Add(int(u.OutputTokens))
		collector.Counter("cached_read_tokens").Add(int(u.CachedReadTokens))
		if u.ThinkingTokens > 0 {
			collector.Counter("thinking_tokens").Add(int(u.ThinkingTokens))
		}
		recordTierUsage(collector, t.info, *u)

		usage = *u

		m.metrics.RecordCall(
			ctx,
			GenAISystemGoogle, GenAIOperationChat, GenAIModel(m.model),
			u.InputTokens,
			u.OutputTokens,
			u.CachedReadTokens,
			0,
		)
	}

	t.lastResponse = response
	functionCalls := response.FunctionCalls()

	toolCalls := make([]ToolCall, 0, len(functionCalls))
	for _, fc := range functionCalls {
		argsBytes, _ := json.Marshal(fc.Args)
		toolCalls = append(toolCalls, ToolCall{
			ID:        fc.ID,
			Name:      fc.Name,
			Arguments: string(argsBytes),
		})
	}

	var thinking []ThinkingBlock
	if len(response.Candidates) > 0 && response.Candidates[0].Content != nil {
		for _, p := range response.Candidates[0].Content.Parts {
			if p.Thought && p.Text != "" {
				// The vendored genai SDK exposes no thought-signature field,
				// so Google thinking round-trips text only.
				thinking = append(thinking, ThinkingBlock{Text: p.Text})
			}
		}
	}

	rawText := m.extractText(response)
	t.finalText = rawText
	if t.jsParser != nil {
		t.finalText = t.structuredContentBuilder.String()
	}

	var finishReason genai.FinishReason
	if len(response.Candidates) > 0 {
		finishReason = response.Candidates[0].FinishReason
	}
	if len(functionCalls) == 0 && finishReason != genai.FinishReasonStop {
		m.logger.Warn("Google API returned a non-stop finish reason", slog.String("finish_reason", string(finishReason)))
	}

	recordSuccess(ctx, m.recorder, m.statsModel, collector)
	m.metrics.RecordCallDuration(ctx, GenAISystemGoogle, GenAIOperationChat, GenAIModel(m.model), time.Since(start), GenAIErrorTypeNoError)

	return TurnOutput{
		Text:       rawText,
		Thinking:   thinking,
		ToolCalls:  toolCalls,
		StopReason: googleStopReason(finishReason, len(functionCalls) > 0),
		Usage:      usage,
	}, nil
}

// googleGeminiVersionPattern matches the version in a Gemini model name, such
// as "gemini-2.5-pro", "gemini-4-flash" or "models/gemini-3.6-flash".
var googleGeminiVersionPattern = regexp.MustCompile(`(?:^|/)gemini-(\d+)(?:\.(\d+))?(?:-|$)`)

// googleGeminiVersion returns the major and minor version in a Gemini model
// name. ok is false when the name has no version, for example an alias such as
// "gemini-flash-latest" or a model that is not Gemini.
func googleGeminiVersion(model string) (major, minor int, ok bool) {
	match := googleGeminiVersionPattern.FindStringSubmatch(model)
	if match == nil {
		return 0, 0, false
	}
	major, _ = strconv.Atoi(match[1])
	if match[2] != "" {
		minor, _ = strconv.Atoi(match[2])
	}
	return major, minor, true
}

// googleTakesThinkingLevel reports whether the model takes a thinking level
// instead of a thinking budget. Listed effort tiers or a listed budget range
// decide. Otherwise the model name decides: Gemini 3 and later take a level.
// Unknown models without a version in the name take a level, because newer
// Gemini models reject a thinking budget.
func googleTakesThinkingLevel(model string, info ModelInfo) bool {
	if len(info.Caps.ReasoningEfforts) > 0 {
		return true
	}
	if info.Caps.ReasoningBudget != nil {
		return false
	}
	if major, _, ok := googleGeminiVersion(model); ok {
		return major >= 3
	}
	return info.isUnknown()
}

// googleFixedSampling reports whether the model uses fixed sampling values and
// must not get temperature, top_p or top_k. Gemini 3.6 and later ignore custom
// sampling values, and newer models reject them. Aliases such as
// "gemini-flash-latest" follow the newest models. Unknown models are treated
// as new models.
func googleFixedSampling(model string, info ModelInfo) bool {
	if major, minor, ok := googleGeminiVersion(model); ok {
		return major > 3 || (major == 3 && minor >= 6)
	}
	if strings.Contains(model, "gemini-") {
		return true
	}
	return info.isUnknown()
}

// googleThinkingLevel maps a portable Effort to the Gemini thinking-level enum.
// EffortNone never reaches here (it resolves to the off path); unrecognized
// values fall back to medium.
func googleThinkingLevel(e Effort) genai.ThinkingLevel {
	switch e {
	case EffortMinimal:
		return genai.ThinkingLevelMinimal
	case EffortLow:
		return genai.ThinkingLevelLow
	case EffortMedium:
		return genai.ThinkingLevelMedium
	case EffortHigh, EffortXHigh, EffortMax:
		return genai.ThinkingLevelHigh
	default:
		return genai.ThinkingLevelMedium
	}
}

// googleBlockError is a prompt or a response that a Google safety filter
// blocked. Next reports it as a ContentPolicyError.
type googleBlockError struct {
	code    string
	message string
}

func (e *googleBlockError) Error() string {
	return "blocked by Google safety filter: " + e.code
}

// googleContentPolicy reports whether a safety filter blocked the prompt or
// stopped the response. code is the block reason or the finish reason, and
// message is the explanation from Google, if any.
func googleContentPolicy(r *genai.GenerateContentResponse) (code, message string, blocked bool) {
	if r == nil {
		return "", "", false
	}
	if pf := r.PromptFeedback; pf != nil && pf.BlockReason != "" && pf.BlockReason != genai.BlockedReasonUnspecified {
		return string(pf.BlockReason), pf.BlockReasonMessage, true
	}
	if len(r.Candidates) == 0 || r.Candidates[0] == nil {
		return "", "", false
	}
	c := r.Candidates[0]
	switch c.FinishReason {
	case genai.FinishReasonSafety,
		genai.FinishReasonProhibitedContent,
		genai.FinishReasonBlocklist,
		genai.FinishReasonSPII,
		genai.FinishReasonImageSafety,
		genai.FinishReasonImageProhibitedContent:
		return string(c.FinishReason), c.FinishMessage, true
	}
	return "", "", false
}

// googleStopReason maps a Google finish reason to a StopReason. The finish
// reasons of a safety filter do not come here: Next reports them as a
// ContentPolicyError.
func googleStopReason(reason genai.FinishReason, hasToolCalls bool) StopReason {
	if hasToolCalls {
		return StopReasonToolUse
	}
	switch reason {
	case genai.FinishReasonMaxTokens:
		return StopReasonMaxTokens
	default:
		return StopReasonEndTurn
	}
}

func (m *googleModel) setRecorder(recorder MetricsRecorder) {
	m.recorder = recorder
}
