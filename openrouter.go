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
	openrouter "github.com/revrost/go-openrouter"
)

// GenAISystemOpenRouter identifies OpenRouter as the GenAI system for metrics.
const GenAISystemOpenRouter GenAISystem = "openrouter"

// openRouterOption configures an OpenRouter model at construction time.
type openRouterOption func(*openrouterModel) error

// withOpenRouterProvider attaches an OpenRouter provider routing configuration
// (provider ordering, fallbacks, data collection, quantization filters, etc.)
// to every request issued by this model.
func withOpenRouterProvider(provider *openrouter.ChatProvider) openRouterOption {
	return func(m *openrouterModel) error {
		m.provider = provider
		return nil
	}
}

// withOpenRouterReferer sets the HTTP-Referer header forwarded to OpenRouter,
// used for app attribution on openrouter.ai/rankings.
func withOpenRouterReferer(referer string) openRouterOption {
	return func(m *openrouterModel) error {
		m.clientOpts = append(m.clientOpts, openrouter.WithHTTPReferer(referer))
		return nil
	}
}

// withOpenRouterXTitle sets the X-Title header forwarded to OpenRouter, used
// alongside the referer for app attribution.
func withOpenRouterXTitle(title string) openRouterOption {
	return func(m *openrouterModel) error {
		m.clientOpts = append(m.clientOpts, openrouter.WithXTitle(title))
		return nil
	}
}

type openrouterModel struct {
	logger            *slog.Logger
	metrics           *Metrics
	recorder          MetricsRecorder
	client            *openrouter.Client
	clientOpts        []openrouter.Option
	statsModel        string
	model             string
	info              modelInfoRef
	subParserRegistry map[string]SubParserConfig
	provider          *openrouter.ChatProvider
	headerCapture     *headerCapturingTransport
}

// lastCapturedHeaders returns the most recent response headers seen by the
// transport, or nil if no response has been observed yet.
func (m *openrouterModel) lastCapturedHeaders() http.Header {
	if m.headerCapture == nil {
		return nil
	}
	return m.headerCapture.LastHeaders()
}

// newOpenRouterModel creates a new model that routes requests through
// OpenRouter using the github.com/revrost/go-openrouter SDK. creds is consulted
// on every request so rotating credentials take effect without rebuilding the
// model. info supplies model metadata used to gate request parameters; an
// unknown model is treated permissively.
func newOpenRouterModel(logger *slog.Logger, metrics *Metrics, creds CredentialSource, model string, registry map[string]SubParserConfig, info modelInfoRef, opts ...openRouterOption) (Model, error) {
	m := &openrouterModel{
		logger:            logger.With(slog.String("provider", "openrouter")),
		metrics:           metrics,
		statsModel:        "openrouter/" + model,
		model:             model,
		info:              info,
		subParserRegistry: registry,
	}
	for _, opt := range opts {
		if err := opt(m); err != nil {
			return nil, err
		}
	}
	transport := newHeaderCapturingTransport(sharedTransport())
	m.headerCapture = transport
	// Auth wraps the header capture so the Authorization header is set per
	// request; the placeholder key handed to the SDK is never sent.
	httpClient := newAuthHTTPClient(transport, creds, "openrouter", applyBearerCredential)
	clientOpts := append([]openrouter.Option{withOpenRouterHTTPClient(httpClient)}, m.clientOpts...)
	m.client = openrouter.NewClient(credentialPlaceholder, clientOpts...)
	return m, nil
}

// withOpenRouterHTTPClient installs a custom http.Client on the OpenRouter
// ClientConfig so we can capture Retry-After headers on errors.
func withOpenRouterHTTPClient(c *http.Client) openrouter.Option {
	return func(cfg *openrouter.ClientConfig) {
		cfg.HTTPClient = c
	}
}

func (m *openrouterModel) GenerateContent(ctx context.Context, options ...GenerateOption) (Result, error) {
	s, err := m.newSession(ctx, options...)
	if err != nil {
		return nil, err
	}
	return runSession(ctx, s)
}

// gateInfo returns the qualified model name and the ModelInfo that gates
// requests. It makes no network call.
func (m *openrouterModel) gateInfo() (string, ModelInfo) {
	return m.statsModel, m.info.get()
}

func (m *openrouterModel) newSession(ctx context.Context, options ...GenerateOption) (*Session, error) {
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

	messages, err := m.convertMessages(opts.SystemPrompt, opts.Messages)
	if err != nil {
		return nil, err
	}

	tools, toolMap, err := m.convertTools(opts.Tools)
	if err != nil {
		return nil, err
	}

	params := openrouter.ChatCompletionRequest{
		Model:    m.model,
		Messages: messages,
		Provider: m.provider,
	}

	if opts.Temperature != 0 && info.allowsTemperature() {
		params.Temperature = float32(opts.Temperature)
	}

	maxOutput := info.resolveMaxOutputTokens(opts.MaxOutputTokens, 0)

	// Resolve reasoning. OpenRouter accepts either an effort or a max-tokens
	// budget (never both), and disables reasoning via enabled:false. A
	// WithMaxThinkingTokens budget takes precedence over effort.
	switch route := resolveReasoningRoute(opts, info, true, m.logger); route.Kind {
	case reasoningKindBudget:
		budget := route.Budget
		params.Reasoning = &openrouter.ChatCompletionReasoning{MaxTokens: &budget}

		// Reasoning tokens count against max_tokens (which must stay strictly
		// higher than the reasoning budget), so add the budget before clamping
		// to leave room for the visible response.
		if maxOutput > 0 {
			maxOutput += budget
		}
	case reasoningKindEffort:
		if route.Effort == "" {
			// Reasoning on at OpenRouter's default effort (medium).
			enabled := true
			params.Reasoning = &openrouter.ChatCompletionReasoning{Enabled: &enabled}
		} else {
			effort := string(route.Effort)
			params.Reasoning = &openrouter.ChatCompletionReasoning{Effort: &effort}
		}
	case reasoningKindDisable:
		disabled := false
		params.Reasoning = &openrouter.ChatCompletionReasoning{Enabled: &disabled}
	case reasoningKindDefault, reasoningKindMandatory, reasoningKindSkip:
		// No reasoning param: the model's default applies, the model always
		// reasons (rejects enabled:false), or it cannot reason.
	}

	if maxOutput > 0 {
		if clamped, didClamp := info.clampMaxOutputTokens(maxOutput); didClamp {
			m.logger.Warn("Clamping max tokens to model output limit",
				slog.Int("requested", maxOutput), slog.Int("limit", clamped))
			maxOutput = clamped
		}
		params.MaxTokens = maxOutput
	}

	if len(tools) > 0 {
		params.Tools = tools
	}

	if opts.ResponseSchema != nil {
		rawJSON, err := responseSchemaJSON(opts.ResponseSchema)
		if err != nil {
			return nil, err
		}
		schemaBytes, err := json.Marshal(rawJSON)
		if err != nil {
			return nil, fmt.Errorf("failed to marshal response schema: %w", err)
		}
		params.ResponseFormat = &openrouter.ChatCompletionResponseFormat{
			Type: openrouter.ChatCompletionResponseFormatTypeJSONSchema,
			JSONSchema: &openrouter.ChatCompletionResponseFormatJSONSchema{
				Name:   opts.ResponseSchema.Name,
				Schema: rawJSONSchema(schemaBytes),
				Strict: true,
			},
		}
	}

	var jsParser *jsonstream.Parser
	if opts.StructuredStreamingFunc != nil && opts.StructuredStreamingSchema != nil {
		jsParser = jsonstream.New(opts.StructuredStreamingSchema)
	}

	turn := &openrouterTurn{
		m:        m,
		info:     info,
		opts:     opts,
		params:   params,
		jsParser: jsParser,
	}

	return newSession(turn, newTracker(opts), toolMap, opts, m.logger), nil
}

// rawJSONSchema is a json.Marshaler wrapper around an already-encoded JSON
// schema body. OpenRouter's ResponseFormatJSONSchema.Schema is typed as
// json.Marshaler, so passing a map (as the OpenAI SDK accepts) does not
// compile here.
type rawJSONSchema []byte

func (r rawJSONSchema) MarshalJSON() ([]byte, error) {
	return []byte(r), nil
}

// openrouterUserParts converts neutral message parts into OpenRouter
// multi-part content. It is shared by user-message conversion and tool-result
// attachment fallback. Images become image_url parts, PDFs become file parts
// with Name as the file name, and text files become text parts (see
// expandFileParts). Other binary is rejected: OpenRouter has no portable
// carrier for it.
func openrouterUserParts(parts []MessagePart) ([]openrouter.ChatMessagePart, error) {
	parts = expandFileParts(parts, true)
	out := make([]openrouter.ChatMessagePart, 0, len(parts))
	for _, part := range parts {
		switch p := part.(type) {
		case *TextPart:
			out = append(out, openrouter.ChatMessagePart{
				Type: openrouter.ChatMessagePartTypeText,
				Text: p.Text,
			})
		case *ImagePart:
			out = append(out, openrouter.ChatMessagePart{
				Type: openrouter.ChatMessagePartTypeImageURL,
				ImageURL: &openrouter.ChatMessageImageURL{
					URL: p.URL,
				},
			})
		case *BinaryPart:
			dataURL := fmt.Sprintf("data:%s;base64,%s", p.MediaType, base64.StdEncoding.EncodeToString(p.Data))
			switch partModality(p) {
			case "image":
				out = append(out, openrouter.ChatMessagePart{
					Type:     openrouter.ChatMessagePartTypeImageURL,
					ImageURL: &openrouter.ChatMessageImageURL{URL: dataURL},
				})
			case "pdf":
				out = append(out, openrouter.ChatMessagePart{
					Type: openrouter.ChatMessagePartTypeFile,
					File: &openrouter.FileContent{Filename: partFilename(p), FileData: dataURL},
				})
			default:
				return nil, fmt.Errorf("%w for OpenRouter: %s", ErrUnsupportedMediaType, p.MediaType)
			}
		default:
			return nil, fmt.Errorf("unsupported part type for OpenRouter: %T", part)
		}
	}
	return out, nil
}

func (m *openrouterModel) convertMessages(systemPrompt string, messages []*Message) ([]openrouter.ChatCompletionMessage, error) {
	result := make([]openrouter.ChatCompletionMessage, 0, len(messages)+1)

	if systemPrompt != "" {
		result = append(result, openrouter.SystemMessage(systemPrompt))
	}

	for _, msg := range messages {
		switch msg.Role {
		case RoleUser:
			if len(msg.Parts) == 0 {
				return nil, errors.New("user message has no parts")
			}

			// Tool-result messages map to OpenRouter's separate tool role,
			// one message per result.
			if _, isToolResult := msg.Parts[0].(*ToolResultPart); isToolResult {
				var trailing []MessagePart
				for _, part := range msg.Parts {
					trp, ok := part.(*ToolResultPart)
					if !ok {
						return nil, fmt.Errorf("cannot mix tool-result and %T parts for OpenRouter", part)
					}
					text := trp.Text
					if trp.Error != "" {
						text = trp.Error
					}
					result = append(result, openrouter.ToolMessage(trp.ID, text))
					if trp.Error == "" {
						trailing = appendToolAttachment(trailing, trp.Name, trp.ID, trp.Attachments)
					}
				}
				// The tool message is text-only, so deliver any rich
				// attachments as a trailing, labeled user message.
				if len(trailing) > 0 {
					parts, err := openrouterUserParts(trailing)
					if err != nil {
						return nil, err
					}
					result = append(result, openrouter.ChatCompletionMessage{
						Role:    openrouter.ChatMessageRoleUser,
						Content: openrouter.Content{Multi: parts},
					})
				}
				continue
			}

			// Simple text-only message.
			if len(msg.Parts) == 1 {
				if textPart, ok := msg.Parts[0].(*TextPart); ok {
					result = append(result, openrouter.UserMessage(textPart.Text))
					continue
				}
			}

			parts, err := openrouterUserParts(msg.Parts)
			if err != nil {
				return nil, err
			}
			result = append(result, openrouter.ChatCompletionMessage{
				Role:    openrouter.ChatMessageRoleUser,
				Content: openrouter.Content{Multi: parts},
			})

		case RoleAssistant:
			var content string
			var toolCalls []openrouter.ToolCall
			for _, part := range msg.Parts {
				switch p := part.(type) {
				case *ThinkingPart:
					// OpenRouter currently has no replay format for plain
					// thinking text; the model-side reasoning_details are
					// re-attached via the native stash in Observe.
					continue
				case *TextPart:
					content += p.Text
				case *ToolCallPart:
					toolCalls = append(toolCalls, openrouter.ToolCall{
						ID:   p.ID,
						Type: openrouter.ToolTypeFunction,
						Function: openrouter.FunctionCall{
							Name:      p.Name,
							Arguments: p.Arguments,
						},
					})
				default:
					return nil, fmt.Errorf("unsupported assistant part type for OpenRouter: %T", part)
				}
			}
			assistantMsg := openrouter.ChatCompletionMessage{
				Role: openrouter.ChatMessageRoleAssistant,
			}
			if content != "" {
				assistantMsg.Content = openrouter.Content{Text: content}
			}
			if len(toolCalls) > 0 {
				assistantMsg.ToolCalls = toolCalls
			}
			result = append(result, assistantMsg)

		default:
			return nil, fmt.Errorf("unsupported message role for OpenRouter: %s", msg.Role)
		}
	}

	return result, nil
}

func (m *openrouterModel) convertTools(tools []ToolDef) ([]openrouter.Tool, map[string]ToolDef, error) {
	if len(tools) == 0 {
		return nil, make(map[string]ToolDef), nil
	}

	result := make([]openrouter.Tool, 0, len(tools))
	toolMap := make(map[string]ToolDef, len(tools))

	for _, tool := range tools {
		if _, exists := toolMap[tool.Name()]; exists {
			continue
		}

		schema := jsonSchemaReflector.Reflect(tool.Schema())
		schemaBytes, err := json.Marshal(schema)
		if err != nil {
			return nil, nil, fmt.Errorf("failed to marshal tool schema: %w", err)
		}

		result = append(result, openrouter.Tool{
			Type: openrouter.ToolTypeFunction,
			Function: &openrouter.FunctionDefinition{
				Name:        tool.Name(),
				Description: tool.Description(),
				Parameters:  json.RawMessage(schemaBytes),
			},
		})
		toolMap[tool.Name()] = tool
	}

	return result, toolMap, nil
}

// openrouterTurn is the OpenRouter-specific Turn. It owns the native
// []ChatCompletionMessage history so the agentic loop never round-trips
// through neutral types.
type openrouterTurn struct {
	m    *openrouterModel
	info ModelInfo
	opts *generateContentOptions

	params openrouter.ChatCompletionRequest

	jsParser                 *jsonstream.Parser
	structuredContentBuilder strings.Builder

	pending []*Message

	started   bool
	callCount int
	finalText string

	// assistantMsg is the most recent assistant message stashed by Next for
	// Observe to append natively, preserving tool_calls and reasoning_details.
	assistantMsg openrouter.ChatCompletionMessage
}

func (t *openrouterTurn) Inject(msgs ...*Message) {
	t.pending = append(t.pending, msgs...)
}

func (t *openrouterTurn) FinalText() string {
	return t.finalText
}

func (t *openrouterTurn) Observe(ctx context.Context, _ TurnOutput, outcomes []ToolOutcome) error {
	t.params.Messages = append(t.params.Messages, t.assistantMsg)
	return t.ObserveToolResults(ctx, nil, outcomes)
}

func (t *openrouterTurn) ObserveToolResults(_ context.Context, _ []ToolCall, outcomes []ToolOutcome) error {
	var trailing []MessagePart
	for _, o := range outcomes {
		result := o.Text
		if o.Error != nil {
			result = o.ModelError()
		}
		t.params.Messages = append(t.params.Messages, openrouter.ToolMessage(o.ID, result))
		if o.Error == nil {
			trailing = appendToolAttachment(trailing, o.Name, o.ID, o.Attachments)
		}
	}
	// The tool message is text-only, so deliver any rich attachments as a
	// trailing, labeled user message.
	if len(trailing) > 0 {
		parts, err := openrouterUserParts(trailing)
		if err != nil {
			return err
		}
		t.params.Messages = append(t.params.Messages, openrouter.ChatCompletionMessage{
			Role:    openrouter.ChatMessageRoleUser,
			Content: openrouter.Content{Multi: parts},
		})
	}
	return nil
}

func (t *openrouterTurn) Next(ctx context.Context) (TurnOutput, error) {
	m := t.m

	if !t.started {
		m.metrics.RecordGenerateRequest(ctx, GenAISystemOpenRouter, GenAIOperationChat, GenAIModel(m.model))
		t.started = true
	}

	if len(t.pending) > 0 {
		conv, err := m.convertMessages("", t.pending)
		if err != nil {
			return TurnOutput{}, err
		}
		t.params.Messages = append(t.params.Messages, conv...)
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

func (t *openrouterTurn) nextNonStreaming(ctx context.Context, start time.Time, collector Collector) (TurnOutput, error) {
	m := t.m

	// Make sure streaming-only fields stay off for the non-streaming path.
	t.params.Stream = false
	t.params.StreamOptions = nil

	classify := func(err error) (bool, int, time.Duration, bool) {
		if err == nil {
			return false, 0, 0, false
		}
		// A stall is a transient failure like any other, except the provider
		// never got as far as telling us so.
		if isStallError(err) {
			return true, 0, 0, false
		}
		status, ok := openrouter.HTTPStatusCode(err)
		if !ok || !isUnavailableStatusCode(status) {
			return false, status, 0, false
		}
		ra, hasRA := extractRetryAfter("openrouter", err, m.lastCapturedHeaders())
		return true, status, ra, hasRA
	}

	// The stall budgets ride on the context so the transport can fail a
	// silent request instead of hanging on it.
	response, err := retryLoop(withLiveness(ctx, m.model, t.opts), t.opts, string(GenAISystemOpenRouter), m.model, classify, func(ctx context.Context) (openrouter.ChatCompletionResponse, error) {
		return m.client.CreateChatCompletion(ctx, t.params)
	})
	if err != nil {
		return t.reportError(ctx, err, start, collector, false, false, nil, 1)
	}

	if len(response.Choices) == 0 {
		recordFailure(ctx, m.recorder, m.statsModel, collector)
		m.metrics.RecordCallDuration(ctx, GenAISystemOpenRouter, GenAIOperationChat, GenAIModel(m.model), time.Since(start), GenAIErrorTypeEmptyResponse)
		return TurnOutput{}, fmt.Errorf("no completion choices returned from OpenRouter (model %s)", m.model)
	}

	choice := response.Choices[0]
	if pe := openrouterFinishPolicy(choice.FinishReason, choice.NativeFinishReason); pe != nil {
		return t.reportError(ctx, pe, start, collector, false, false, m.extractUsage(response.Usage), 1)
	}
	if choice.FinishReason == openrouterFinishReasonError {
		return t.reportError(ctx, openrouterFinishError(choice.NativeFinishReason), start, collector, false, false, m.extractUsage(response.Usage), 1)
	}
	message := choice.Message

	// Stash the full assistant message so Observe can replay tool_calls and
	// reasoning_details on the next turn.
	t.assistantMsg = message

	textContent := message.Content.Text

	// Emit reasoning to the streaming/thinking sink even in the non-streaming
	// path, so callers see thinking either way.
	if t.opts.StreamingFunc != nil {
		if message.Reasoning != nil && *message.Reasoning != "" {
			if err := t.opts.StreamingFunc(ctx, StreamingEventThinking{Text: *message.Reasoning}); err != nil {
				return TurnOutput{}, err
			}
		} else if message.ReasoningContent != nil && *message.ReasoningContent != "" {
			if err := t.opts.StreamingFunc(ctx, StreamingEventThinking{Text: *message.ReasoningContent}); err != nil {
				return TurnOutput{}, err
			}
		}
	}

	toolCalls := make([]ToolCall, 0, len(message.ToolCalls))
	for _, tc := range message.ToolCalls {
		toolCalls = append(toolCalls, ToolCall{
			ID:        tc.ID,
			Name:      tc.Function.Name,
			Arguments: tc.Function.Arguments,
		})
	}

	thinking := extractOpenRouterThinking(&message)

	var usage TurnUsage
	if u := m.extractUsage(response.Usage); u != nil {
		usage = *u
		collector.Counter("input_tokens").Add(int(u.InputTokens))
		collector.Counter("output_tokens").Add(int(u.OutputTokens))
		collector.Counter("cached_read_tokens").Add(int(u.CachedReadTokens))
		collector.Counter("cached_write_tokens").Add(int(u.CachedWriteTokens))
		recordTierUsage(collector, t.info, *u)
		m.metrics.RecordCall(ctx,
			GenAISystemOpenRouter, GenAIOperationChat, GenAIModel(m.model),
			u.InputTokens, u.OutputTokens, u.CachedReadTokens, u.CachedWriteTokens,
		)
	}

	content := textContent
	if t.jsParser != nil {
		content = t.structuredContentBuilder.String()
	}
	t.finalText = content

	recordSuccess(ctx, m.recorder, m.statsModel, collector)
	m.metrics.RecordCallDuration(ctx, GenAISystemOpenRouter, GenAIOperationChat, GenAIModel(m.model), time.Since(start), GenAIErrorTypeNoError)

	return TurnOutput{
		Text:       textContent,
		Thinking:   thinking,
		ToolCalls:  toolCalls,
		StopReason: openrouterStopReason(choice.FinishReason, len(toolCalls) > 0),
		Usage:      usage,
	}, nil
}

// openrouterToolCallAcc accumulates one streamed tool call across deltas.
type openrouterToolCallAcc struct {
	ID        string
	Name      string
	Arguments strings.Builder
}

// openrouterStreamResult is what one drained stream attempt produced. The two
// error flags are terminal for the turn — unlike a transport failure they say
// nothing about whether another attempt would fare better — so they travel
// beside the transport error rather than as one.
type openrouterStreamResult struct {
	text             string
	toolCalls        map[int]*openrouterToolCallAcc
	toolCallOrder    []int
	reasoning        string
	reasoningDetails []openrouter.ChatCompletionReasoningDetails
	finishReason     openrouter.FinishReason
	// nativeFinishReason is the finish reason of the upstream provider, if
	// any.
	nativeFinishReason string
	usage              *openrouter.Usage
	// handling is true when a streaming callback failed, so the rest of the
	// stream was ignored.
	handling bool
	// parseErr is a structured-output parse or dispatch failure.
	parseErr error
}

// runStream sends the request and reads the response to the end, retrying the
// whole attempt while nothing has reached the caller. Opening and draining sit
// inside one retry loop because the failure this guards against — a rate
// limit, an overload, or a stalled connection — is just as likely after the
// server accepted the request as before it, and a stream that dies before its
// first event is as safe to replay as one that never opened.
//
// The moment an event reaches a streaming callback the attempt becomes final:
// retrying would replay tokens the user has already seen. On failure it
// returns the last attempt's partial result so usage reported before the
// failure is not lost.
func (t *openrouterTurn) runStream(
	ctx context.Context,
	params openrouter.ChatCompletionRequest,
	start time.Time,
	hasRecordedFirstToken *bool,
	streamingEmitted *bool,
) (openrouterStreamResult, int, error) {
	m := t.m

	classify := func(err error) (bool, int, time.Duration, bool) {
		if err == nil {
			return false, 0, 0, false
		}
		status, hasStatus := openrouter.HTTPStatusCode(err)

		if *streamingEmitted {
			// Events already reached the caller, so this attempt stands.
			return false, status, 0, false
		}

		// A stall or a stream that ended early is a transient failure like
		// any other, except the provider never got as far as telling us so.
		if isStallError(err) || isStreamEnded(err) {
			return true, 0, 0, false
		}

		if !hasStatus || !isUnavailableStatusCode(status) {
			return false, status, 0, false
		}
		ra, hasRA := extractRetryAfter("openrouter", err, m.lastCapturedHeaders())
		return true, status, ra, hasRA
	}

	attempts := 0
	var partial openrouterStreamResult
	result, err := retryLoop(ctx, t.opts, string(GenAISystemOpenRouter), m.model, classify,
		func(ctx context.Context) (openrouterStreamResult, error) {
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
			partial = openrouterStreamResult{}

			res, streamErr := t.streamAttempt(ctx, params, start, hasRecordedFirstToken, streamingEmitted)
			partial = res
			// A parse or handling failure is the turn's answer, whatever the
			// transport went on to do, and retrying it would fail the same
			// way. Report it instead of the transport error.
			if streamErr != nil && res.parseErr == nil && !res.handling {
				return openrouterStreamResult{}, streamErr
			}
			return res, nil
		})
	if err != nil {
		return partial, attempts, err
	}
	return result, attempts, nil
}

// streamAttempt opens one stream and reads it to the end, dispatching events
// to the caller's callbacks. The returned error is the transport error, if
// any; the result carries the failures that belong to this turn rather than to
// the connection.
func (t *openrouterTurn) streamAttempt(
	ctx context.Context,
	params openrouter.ChatCompletionRequest,
	start time.Time,
	hasRecordedFirstToken *bool,
	streamingEmitted *bool,
) (openrouterStreamResult, error) {
	m := t.m

	out := openrouterStreamResult{toolCalls: make(map[int]*openrouterToolCallAcc)}

	stream, err := m.client.CreateChatCompletionStream(ctx, params)
	if err != nil {
		return out, err
	}
	defer stream.Close()

	var structuredStreamErr error
	var textContent strings.Builder
	var reasoningText strings.Builder
	// ended describes the stream for the error when it ends before a chunk
	// with a finish reason.
	var ended streamEndedError

	for {
		chunk, recvErr := stream.Recv()
		if errors.Is(recvErr, io.EOF) {
			break
		}
		if recvErr != nil {
			err = recvErr
			break
		}

		ended.events++
		ended.lastEvent = openrouterChunkKind(chunk)
		if chunk.ID != "" {
			ended.responseID = chunk.ID
		}

		if chunk.Usage != nil {
			out.usage = chunk.Usage
		}

		if len(chunk.Choices) == 0 {
			continue
		}

		choice := chunk.Choices[0]
		delta := choice.Delta

		if choice.FinishReason != "" {
			out.finishReason = choice.FinishReason
			out.nativeFinishReason = choice.NativeFinishReason
		}

		if delta.Content != "" && !out.handling {
			if !*hasRecordedFirstToken {
				m.metrics.RecordTimeToFirstToken(ctx, GenAISystemOpenRouter, GenAIOperationChat, GenAIModel(m.model), time.Since(start))
				*hasRecordedFirstToken = true
			}

			textContent.WriteString(delta.Content)

			if structuredStreamErr == nil && t.jsParser != nil && t.opts.StructuredStreamingFunc != nil {
				t.structuredContentBuilder.WriteString(delta.Content)
				events, perr := t.jsParser.Feed(delta.Content)
				if perr != nil {
					structuredStreamErr = fmt.Errorf("%w: %w", ErrStructuredStreamParse, perr)
				} else {
					for _, event := range events {
						*streamingEmitted = true
						if perr := t.opts.StructuredStreamingFunc(ctx, event); perr != nil {
							structuredStreamErr = perr
							break
						}
					}
				}
			}

			if t.opts.StreamingFunc != nil {
				*streamingEmitted = true
				if perr := t.opts.StreamingFunc(ctx, StreamingEventTextChunk{Text: delta.Content}); perr != nil {
					m.logger.Error("Error handling OpenRouter response", slog.Any("error", perr))
					out.handling = true
				}
			}
		}

		if delta.Reasoning != nil && *delta.Reasoning != "" {
			reasoningText.WriteString(*delta.Reasoning)
			if t.opts.StreamingFunc != nil && !out.handling {
				*streamingEmitted = true
				if perr := t.opts.StreamingFunc(ctx, StreamingEventThinking{Text: *delta.Reasoning}); perr != nil {
					m.logger.Error("Error handling OpenRouter reasoning", slog.Any("error", perr))
					out.handling = true
				}
			}
		} else if delta.ReasoningContent != "" {
			reasoningText.WriteString(delta.ReasoningContent)
			if t.opts.StreamingFunc != nil && !out.handling {
				*streamingEmitted = true
				if perr := t.opts.StreamingFunc(ctx, StreamingEventThinking{Text: delta.ReasoningContent}); perr != nil {
					m.logger.Error("Error handling OpenRouter reasoning", slog.Any("error", perr))
					out.handling = true
				}
			}
		}

		// reasoning_details arrive only on whole blocks (not deltas) — accumulate
		// the latest copy so we can preserve them on the next turn.
		if len(delta.ReasoningDetails) > 0 {
			out.reasoningDetails = append(out.reasoningDetails, delta.ReasoningDetails...)
		}

		for _, tc := range delta.ToolCalls {
			idx := 0
			if tc.Index != nil {
				idx = *tc.Index
			}
			acc, ok := out.toolCalls[idx]
			if !ok {
				acc = &openrouterToolCallAcc{}
				out.toolCalls[idx] = acc
				out.toolCallOrder = append(out.toolCallOrder, idx)
			}
			if tc.ID != "" {
				acc.ID = tc.ID
			}
			if tc.Function.Name != "" {
				acc.Name = tc.Function.Name
			}
			acc.Arguments.WriteString(tc.Function.Arguments)
		}
	}

	// The stream ended before a chunk with a finish reason, so it was cut.
	// go-openrouter reports every read or decode error as the end of the
	// stream, so a missing finish reason is the only sign of a cut. A failed
	// streaming callback is the turn's answer, so it is reported instead.
	// The structured output is not complete, so it is not flushed: the
	// parser error would hide the transient failure.
	if err == nil && out.finishReason == "" && !out.handling {
		if cerr := ctx.Err(); cerr != nil {
			err = cerr
		} else {
			err = &ended
		}
		out.text = textContent.String()
		out.reasoning = reasoningText.String()
		out.parseErr = structuredStreamErr
		return out, err
	}

	if structuredStreamErr == nil && t.jsParser != nil && t.opts.StructuredStreamingFunc != nil {
		events, ferr := t.jsParser.Flush()
		if ferr != nil {
			structuredStreamErr = fmt.Errorf("%w: %w", ErrStructuredStreamParse, ferr)
		} else {
			for _, event := range events {
				*streamingEmitted = true
				if ferr := t.opts.StructuredStreamingFunc(ctx, event); ferr != nil {
					structuredStreamErr = ferr
					break
				}
			}
		}
	}

	out.text = textContent.String()
	out.reasoning = reasoningText.String()
	out.parseErr = structuredStreamErr
	return out, err
}

func (t *openrouterTurn) nextStreaming(ctx context.Context, start time.Time, collector Collector) (TurnOutput, error) {
	m := t.m

	params := t.params
	params.Stream = true
	params.StreamOptions = &openrouter.StreamOptions{IncludeUsage: true}

	hasRecordedFirstToken := false
	streamingEmitted := false

	// The stall budgets ride on the context so the transport can fail a
	// silent request instead of hanging on it.
	result, attempts, err := t.runStream(withLiveness(ctx, m.model, t.opts), params, start, &hasRecordedFirstToken, &streamingEmitted)

	if result.parseErr != nil {
		recordFailure(ctx, m.recorder, m.statsModel, collector)
		m.metrics.RecordCallDuration(ctx, GenAISystemOpenRouter, GenAIOperationChat, GenAIModel(m.model), time.Since(start), GenAIErrorTypeStreamProcessing)
		if streamingEmitted {
			return TurnOutput{}, errors.Join(ErrStreamingPartialOutput, result.parseErr)
		}
		return TurnOutput{}, result.parseErr
	}

	if result.handling {
		recordFailure(ctx, m.recorder, m.statsModel, collector)
		m.metrics.RecordCallDuration(ctx, GenAISystemOpenRouter, GenAIOperationChat, GenAIModel(m.model), time.Since(start), GenAIErrorTypeStreamProcessing)
		return TurnOutput{}, fmt.Errorf("stream handling failed for OpenRouter (model %s)", m.model)
	}
	if err != nil {
		return t.reportError(ctx, err, start, collector, true, streamingEmitted, m.extractUsage(result.usage), attempts)
	}
	if pe := openrouterFinishPolicy(result.finishReason, result.nativeFinishReason); pe != nil {
		return t.reportError(ctx, pe, start, collector, true, streamingEmitted, m.extractUsage(result.usage), attempts)
	}
	if result.finishReason == openrouterFinishReasonError {
		err := openrouterFinishError(result.nativeFinishReason)
		if streamingEmitted {
			err = errors.Join(err, ErrStreamingPartialOutput)
		}
		return t.reportError(ctx, err, start, collector, true, streamingEmitted, m.extractUsage(result.usage), attempts)
	}

	usage := result.usage

	// Rebuild assistant message + neutral tool calls in deterministic order.
	finalText := result.text
	toolCalls := make([]ToolCall, 0, len(result.toolCallOrder))
	nativeToolCalls := make([]openrouter.ToolCall, 0, len(result.toolCallOrder))
	for _, idx := range result.toolCallOrder {
		acc := result.toolCalls[idx]
		args := acc.Arguments.String()
		toolCalls = append(toolCalls, ToolCall{
			ID:        acc.ID,
			Name:      acc.Name,
			Arguments: args,
		})
		nativeToolCalls = append(nativeToolCalls, openrouter.ToolCall{
			ID:   acc.ID,
			Type: openrouter.ToolTypeFunction,
			Function: openrouter.FunctionCall{
				Name:      acc.Name,
				Arguments: args,
			},
		})
	}

	assistant := openrouter.ChatCompletionMessage{
		Role: openrouter.ChatMessageRoleAssistant,
	}
	if finalText != "" {
		assistant.Content = openrouter.Content{Text: finalText}
	}
	if len(nativeToolCalls) > 0 {
		assistant.ToolCalls = nativeToolCalls
	}
	if result.reasoning != "" {
		r := result.reasoning
		assistant.Reasoning = &r
	}
	if len(result.reasoningDetails) > 0 {
		assistant.ReasoningDetails = result.reasoningDetails
	}
	t.assistantMsg = assistant

	var thinking []ThinkingBlock
	if result.reasoning != "" {
		thinking = append(thinking, ThinkingBlock{Text: result.reasoning})
	}

	var u TurnUsage
	if usage != nil {
		// See the non-streaming path: PromptTokens includes both cache-read and
		// cache-write tokens, so subtract both for the disjoint, uncached input
		// (see uncachedInputTokens).
		cachedTokens := int64(usage.PromptTokenDetails.CachedTokens)
		cachedWriteTokens := int64(usage.PromptTokenDetails.CacheWriteTokens)
		inputTokens := uncachedInputTokens(int64(usage.PromptTokens), cachedTokens+cachedWriteTokens)
		outputTokens := int64(usage.CompletionTokens)

		u = TurnUsage{
			InputTokens:       inputTokens,
			OutputTokens:      outputTokens,
			CachedReadTokens:  cachedTokens,
			CachedWriteTokens: cachedWriteTokens,
		}
		collector.Counter("input_tokens").Add(int(inputTokens))
		collector.Counter("output_tokens").Add(int(outputTokens))
		collector.Counter("cached_read_tokens").Add(int(cachedTokens))
		collector.Counter("cached_write_tokens").Add(int(cachedWriteTokens))
		recordTierUsage(collector, t.info, u)
		m.metrics.RecordCall(ctx,
			GenAISystemOpenRouter, GenAIOperationChat, GenAIModel(m.model),
			inputTokens, outputTokens, cachedTokens, cachedWriteTokens,
		)
	}

	content := finalText
	if t.jsParser != nil {
		content = t.structuredContentBuilder.String()
	}
	t.finalText = content

	recordSuccess(ctx, m.recorder, m.statsModel, collector)
	m.metrics.RecordCallDuration(ctx, GenAISystemOpenRouter, GenAIOperationChat, GenAIModel(m.model), time.Since(start), GenAIErrorTypeNoError)

	return TurnOutput{
		Text:       finalText,
		Thinking:   thinking,
		ToolCalls:  toolCalls,
		StopReason: openrouterStopReason(result.finishReason, len(toolCalls) > 0),
		Usage:      u,
	}, nil
}

func (t *openrouterTurn) reportError(ctx context.Context, err error, start time.Time, collector Collector, streaming bool, partialEmitted bool, partialUsage *TurnUsage, attempts int) (TurnOutput, error) {
	m := t.m
	recordFailure(ctx, m.recorder, m.statsModel, collector)

	// On a mid-stream failure the chunked stream may already have surfaced
	// a usage block (IncludeUsage is set on every streaming request);
	// preserve it so cost accounting is not lost.
	if partialUsage != nil {
		collector.Counter("input_tokens").Add(int(partialUsage.InputTokens))
		collector.Counter("output_tokens").Add(int(partialUsage.OutputTokens))
		collector.Counter("cached_read_tokens").Add(int(partialUsage.CachedReadTokens))
		collector.Counter("cached_write_tokens").Add(int(partialUsage.CachedWriteTokens))
		recordTierUsage(collector, t.info, *partialUsage)
		m.metrics.RecordCall(ctx,
			GenAISystemOpenRouter, GenAIOperationChat, GenAIModel(m.model),
			partialUsage.InputTokens,
			partialUsage.OutputTokens,
			partialUsage.CachedReadTokens,
			partialUsage.CachedWriteTokens,
		)
	}

	// A content policy block: from a finish reason, from OpenRouter
	// moderation, or from the upstream provider.
	pe := openrouterContentPolicy(err)
	if pe != nil {
		pe.Provider = string(GenAISystemOpenRouter)
		pe.Model = m.model
		pe.PartialOutput = partialEmitted
		pe.PartialUsage = partialUsage
		m.metrics.RecordCallDuration(ctx, GenAISystemOpenRouter, GenAIOperationChat, GenAIModel(m.model), time.Since(start), GenAIErrorTypeContentPolicy)
		return TurnOutput{}, contentPolicyFailure(pe)
	}

	// retryLoop already wrapped the errors it kept retrying in
	// UnavailableError, with the exact attempt count on them; just stamp
	// PartialOutput and re-attach the streaming sentinel where applicable.
	var ue *UnavailableError
	if errors.As(err, &ue) {
		ue.PartialOutput = partialEmitted
		ue.PartialUsage = partialUsage
		m.metrics.RecordCallDuration(ctx, GenAISystemOpenRouter, GenAIOperationChat, GenAIModel(m.model), time.Since(start), transientErrorType(err))
		if partialEmitted {
			return TurnOutput{}, errors.Join(ue, ErrStreamingPartialOutput)
		}
		return TurnOutput{}, ue
	}

	// A transient failure the retry loop declined to retry, because output had
	// already reached the caller. Report it in the same shape so callers see
	// one error type for "try again later".
	status, hasStatus := openrouter.HTTPStatusCode(err)
	if isStallError(err) || isStreamEnded(err) || (hasStatus && isUnavailableStatusCode(status)) {
		m.metrics.RecordCallDuration(ctx, GenAISystemOpenRouter, GenAIOperationChat, GenAIModel(m.model), time.Since(start), transientErrorType(err))
		var ra time.Duration
		var hasRA bool
		if hasStatus && isUnavailableStatusCode(status) {
			ra, hasRA = extractRetryAfter("openrouter", err, m.lastCapturedHeaders())
			if hasRA && t.opts.RetryAfterCap > 0 && ra > t.opts.RetryAfterCap {
				ra = t.opts.RetryAfterCap
			}
		} else {
			status = 0
		}
		newUE := &UnavailableError{
			Provider:      string(GenAISystemOpenRouter),
			Model:         m.model,
			StatusCode:    status,
			RetryAfter:    ra,
			HasRetryAfter: hasRA,
			Attempts:      attempts,
			PartialOutput: partialEmitted,
			PartialUsage:  partialUsage,
			Cause:         err,
		}
		if partialEmitted {
			return TurnOutput{}, errors.Join(newUE, ErrStreamingPartialOutput)
		}
		return TurnOutput{}, newUE
	}
	if ie := openrouterInvalidRequest(m.model, err); ie != nil {
		m.metrics.RecordCallDuration(ctx, GenAISystemOpenRouter, GenAIOperationChat, GenAIModel(m.model), time.Since(start), GenAIErrorTypeInvalidRequest)
		return TurnOutput{}, ie
	}
	m.metrics.RecordCallDuration(ctx, GenAISystemOpenRouter, GenAIOperationChat, GenAIModel(m.model), time.Since(start), GenAIErrorTypeInternal)
	return TurnOutput{}, fmt.Errorf("error from OpenRouter (model %s): %w", m.model, err)
}

// openrouterChunkKind names the content of a stream chunk for diagnostics.
// OpenRouter chunks have no event type, so the name comes from the delta.
func openrouterChunkKind(chunk openrouter.ChatCompletionStreamResponse) string {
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
	case delta.Content != "":
		return "content"
	case (delta.Reasoning != nil && *delta.Reasoning != "") || delta.ReasoningContent != "" || len(delta.ReasoningDetails) > 0:
		return "reasoning"
	}
	return "delta"
}

// extractUsage converts an openrouter.Usage to TurnUsage, or returns nil
// when no tokens have been reported.
func (m *openrouterModel) extractUsage(u *openrouter.Usage) *TurnUsage {
	if u == nil {
		return nil
	}
	// PromptTokens includes both cache-read and cache-write tokens; subtract
	// both for the disjoint, uncached input (see uncachedInputTokens).
	cachedTokens := int64(u.PromptTokenDetails.CachedTokens)
	cachedWriteTokens := int64(u.PromptTokenDetails.CacheWriteTokens)
	if u.PromptTokens == 0 && u.CompletionTokens == 0 &&
		cachedTokens == 0 && cachedWriteTokens == 0 {
		return nil
	}
	return &TurnUsage{
		InputTokens:       uncachedInputTokens(int64(u.PromptTokens), cachedTokens+cachedWriteTokens),
		OutputTokens:      int64(u.CompletionTokens),
		CachedReadTokens:  cachedTokens,
		CachedWriteTokens: cachedWriteTokens,
	}
}

func extractOpenRouterThinking(msg *openrouter.ChatCompletionMessage) []ThinkingBlock {
	if msg == nil {
		return nil
	}
	var out []ThinkingBlock
	if msg.Reasoning != nil && *msg.Reasoning != "" {
		out = append(out, ThinkingBlock{Text: *msg.Reasoning})
	} else if msg.ReasoningContent != nil && *msg.ReasoningContent != "" {
		out = append(out, ThinkingBlock{Text: *msg.ReasoningContent})
	}
	return out
}

// openrouterFinishReasonError is the finish_reason that OpenRouter sends
// when generation failed after the response started.
const openrouterFinishReasonError openrouter.FinishReason = "error"

// openrouterFinishError is the error for a response that OpenRouter ended
// with finish_reason "error". go-openrouter does not keep the error body
// that comes with it, so the cause is not known. The call is not retried,
// because the error can be an overload or a permanent failure.
// nativeReason is the finish reason of the upstream provider, if any.
func openrouterFinishError(nativeReason string) error {
	if nativeReason != "" {
		return fmt.Errorf("response ended with finish_reason \"error\" (native finish reason %q)", nativeReason)
	}
	return errors.New(`response ended with finish_reason "error"`)
}

// openrouterPolicyNativeReason reports whether a finish reason of an
// upstream provider means that a safety system blocked the response.
func openrouterPolicyNativeReason(reason string) bool {
	switch reason {
	case "content_filter", "refusal", "cyber_policy",
		"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT":
		return true
	}
	return false
}

// openrouterFinishPolicy returns a ContentPolicyError when the finish reason
// shows that a safety system blocked the response, or nil. Provider, model,
// partial output and usage are set by reportError.
func openrouterFinishPolicy(reason openrouter.FinishReason, nativeReason string) *ContentPolicyError {
	if reason != openrouter.FinishReasonContentFilter &&
		(reason != openrouterFinishReasonError || !openrouterPolicyNativeReason(nativeReason)) {
		return nil
	}
	code := nativeReason
	if code == "" {
		code = string(reason)
	}
	return &ContentPolicyError{Code: code, Message: "the response was stopped by a content filter"}
}

// openrouterContentPolicy returns the ContentPolicyError in err, or makes one
// from an OpenRouter API error that is a content policy block, or returns
// nil. Two API errors are blocks:
//   - OpenRouter moderation: status 403 with the metadata "reasons" or
//     "flagged_input".
//   - An upstream provider error whose raw body has a policy code, for
//     example the OpenAI "cyber_policy" code.
func openrouterContentPolicy(err error) *ContentPolicyError {
	var pe *ContentPolicyError
	if errors.As(err, &pe) {
		return pe
	}
	var apiErr *openrouter.APIError
	if !errors.As(err, &apiErr) || apiErr.Metadata == nil {
		return nil
	}
	md := *apiErr.Metadata
	if apiErr.HTTPStatusCode == http.StatusForbidden {
		if _, ok := md["reasons"]; ok {
			return &ContentPolicyError{StatusCode: apiErr.HTTPStatusCode, Code: "moderation", Message: apiErr.Message, Cause: err}
		}
		if _, ok := md["flagged_input"]; ok {
			return &ContentPolicyError{StatusCode: apiErr.HTTPStatusCode, Code: "moderation", Message: apiErr.Message, Cause: err}
		}
	}
	if raw, ok := md["raw"].(string); ok {
		if code, message, ok := upstreamPolicyCode(raw); ok {
			return &ContentPolicyError{StatusCode: apiErr.HTTPStatusCode, Code: code, Message: message, Cause: err}
		}
	}
	return nil
}

// upstreamPolicyCode reads the raw error body of an upstream provider and
// reports whether its error code is a content policy code.
func upstreamPolicyCode(raw string) (code, message string, ok bool) {
	ue, ok := parseUpstreamError(raw)
	if !ok || !openaiPolicyCode(ue.code) {
		return "", "", false
	}
	return ue.code, ue.message, true
}

// upstreamError is the error that an upstream provider sent to OpenRouter.
type upstreamError struct {
	code    string
	param   string
	message string
}

// parseUpstreamError reads the raw error body of an upstream provider, which
// OpenRouter gives in the metadata "raw". It accepts the body with and
// without an "error" wrapper object. A code or a param that is not a string,
// for example a numeric status code, is ignored.
func parseUpstreamError(raw string) (upstreamError, bool) {
	type body struct {
		Code    any    `json:"code"`
		Param   any    `json:"param"`
		Message string `json:"message"`
	}
	var wrapped struct {
		Error *body `json:"error"`
		body
	}
	if json.Unmarshal([]byte(raw), &wrapped) != nil {
		return upstreamError{}, false
	}
	b := wrapped.body
	if wrapped.Error != nil {
		b = *wrapped.Error
	}
	code, _ := b.Code.(string)
	param, _ := b.Param.(string)
	return upstreamError{code: code, param: param, message: b.Message}, true
}

// openrouterInvalidRequest returns an *InvalidRequestError when err is an
// HTTP error from OpenRouter with status 400, 413 or 422, or nil otherwise.
// When the upstream provider refused the request, OpenRouter gives only a
// general message, such as "Provider returned error". The code, the param
// and the message of the upstream provider are then used instead.
func openrouterInvalidRequest(model string, err error) *InvalidRequestError {
	status, ok := openrouter.HTTPStatusCode(err)
	if !ok || !isInvalidRequestStatusCode(status) {
		return nil
	}
	ie := &InvalidRequestError{
		Provider:   string(GenAISystemOpenRouter),
		Model:      model,
		StatusCode: status,
		Cause:      err,
	}
	var apiErr *openrouter.APIError
	if !errors.As(err, &apiErr) {
		return ie
	}
	if code, isString := apiErr.Code.(string); isString {
		ie.Code = code
	}
	ie.Message = apiErr.Message
	if apiErr.Metadata == nil {
		return ie
	}
	md := *apiErr.Metadata
	raw, _ := md["raw"].(string)
	upstream, ok := parseUpstreamError(raw)
	if !ok || (upstream.code == "" && upstream.message == "") {
		return ie
	}
	ie.Code = upstream.code
	ie.Param = upstream.param
	ie.Message = upstream.message
	if name, _ := md["provider_name"].(string); name != "" && ie.Message != "" {
		ie.Message = name + ": " + ie.Message
	}
	return ie
}

// openrouterStopReason maps an OpenRouter finish reason to a StopReason. The
// finish reason "content_filter" does not come here: Next reports it as a
// ContentPolicyError.
func openrouterStopReason(reason openrouter.FinishReason, hasToolCalls bool) StopReason {
	if hasToolCalls {
		return StopReasonToolUse
	}
	switch reason {
	case openrouter.FinishReasonToolCalls, openrouter.FinishReasonFunctionCall:
		return StopReasonToolUse
	case openrouter.FinishReasonLength:
		return StopReasonMaxTokens
	default:
		return StopReasonEndTurn
	}
}

func (m *openrouterModel) setRecorder(recorder MetricsRecorder) {
	m.recorder = recorder
}
