package llms

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/aholstenson/llms-go/jsonstream"
	"github.com/anthropics/anthropic-sdk-go/v2"
	"github.com/anthropics/anthropic-sdk-go/v2/option"
	"github.com/anthropics/anthropic-sdk-go/v2/packages/ssestream"
	"github.com/anthropics/anthropic-sdk-go/v2/shared/constant"
	"github.com/invopop/jsonschema"
)

// anthropicResponseFromError pulls the *http.Response out of an Anthropic
// SDK error so callers can read Retry-After-style headers.
func anthropicResponseFromError(err error) *http.Response {
	if err == nil {
		return nil
	}
	var ae *anthropic.Error
	if errors.As(err, &ae) && ae != nil {
		return ae.Response
	}
	return nil
}

// anthropicStreamError is an error that Anthropic sent as an "error" event
// inside a stream that had already opened with status 200.
type anthropicStreamError struct {
	// Type is the error type, e.g. "overloaded_error".
	Type    string
	Message string
	// err is the SDK error that carried the event.
	err error
}

func (e *anthropicStreamError) Error() string {
	return e.err.Error()
}

func (e *anthropicStreamError) Unwrap() error {
	return e.err
}

// unavailable reports whether the error is a rate limit or an overload.
func (e *anthropicStreamError) unavailable() bool {
	return e.Type == "overloaded_error" || e.Type == "rate_limit_error"
}

// anthropicStreamErrorPrefix starts the text of the error that the SDK
// makes from an "error" event in the stream when it cannot make an
// *anthropic.Error from it.
const anthropicStreamErrorPrefix = "received error while streaming: "

// asAnthropicStreamError changes an SDK stream error into an
// *anthropicStreamError when the SDK made it from an "error" event. Call it
// only for an error from a stream that opened. The SDK gives the event as an
// *anthropic.Error with the status of the open stream (usually 200). When it
// cannot do that, it keeps only the JSON text of the event, which is parsed
// here. Other errors are returned unchanged.
func asAnthropicStreamError(err error) error {
	if err == nil {
		return nil
	}
	var ae *anthropic.Error
	if errors.As(err, &ae) && ae != nil && ae.Type() != "" {
		return &anthropicStreamError{Type: string(ae.Type()), Message: ae.Message, err: err}
	}
	body, ok := strings.CutPrefix(err.Error(), anthropicStreamErrorPrefix)
	if !ok {
		return err
	}
	var event struct {
		Error struct {
			Type    string `json:"type"`
			Message string `json:"message"`
		} `json:"error"`
	}
	if json.Unmarshal([]byte(body), &event) != nil || event.Error.Type == "" {
		return err
	}
	return &anthropicStreamError{Type: event.Error.Type, Message: event.Error.Message, err: err}
}

// anthropicUnavailable reports whether err means that Anthropic is rate
// limited or overloaded. status is the HTTP status, or 0 when the error
// came inside an open stream.
func anthropicUnavailable(err error) (status int, ok bool) {
	// Check the stream error first: it can wrap an *anthropic.Error that has
	// the status of the open stream, not of the failure.
	var se *anthropicStreamError
	if errors.As(err, &se) {
		return 0, se.unavailable()
	}
	var ae *anthropic.Error
	if errors.As(err, &ae) {
		return ae.StatusCode, isUnavailableStatusCode(ae.StatusCode)
	}
	return 0, false
}

// anthropicInvalidRequest returns an *InvalidRequestError when err is an
// HTTP error from Anthropic with status 400, 413 or 422, or nil otherwise. An
// error event inside an open stream is not an HTTP error, so it gives nil.
func anthropicInvalidRequest(model string, err error) *InvalidRequestError {
	var se *anthropicStreamError
	if errors.As(err, &se) {
		return nil
	}
	var ae *anthropic.Error
	if !errors.As(err, &ae) || !isInvalidRequestStatusCode(ae.StatusCode) {
		return nil
	}
	code := string(ae.ErrorCode())
	if code == "" {
		code = string(ae.Type())
	}
	return &InvalidRequestError{
		Provider:   string(GenAISystemAnthropic),
		Model:      model,
		StatusCode: ae.StatusCode,
		Code:       code,
		Message:    ae.Message,
		Cause:      err,
	}
}

type anthropicModel struct {
	logger            *slog.Logger
	metrics           *Metrics
	recorder          MetricsRecorder
	client            anthropic.Client
	model             string
	statsModel        string
	info              modelInfoRef
	subParserRegistry map[string]SubParserConfig

	// capabilities caches the Anthropic Models API answer for this model.
	// A nil value turns the lookup off.
	capabilities *anthropicCapabilities
}

// newAnthropicModel creates a new Anthropic model using the official Anthropic Go SDK.
// creds is consulted on every request so rotating credentials take effect
// without rebuilding the model. info supplies model metadata used to gate
// request parameters; an unknown model is treated permissively. On first use
// the model also asks the Anthropic Models API for its capabilities. Optional
// SDK request options can be passed for customization (e.g.,
// option.WithBaseURL for testing).
func newAnthropicModel(logger *slog.Logger, metrics *Metrics, creds CredentialSource, model string, registry map[string]SubParserConfig, info modelInfoRef, opts ...option.RequestOption) Model {
	// Prepend the auth options so they can be overridden by caller options.
	// The placeholder key satisfies the SDK; the transport replaces the
	// Authorization header per request.
	httpClient := newAuthHTTPClient(nil, creds, "anthropic", applyAnthropicCredential)
	allOpts := append([]option.RequestOption{
		option.WithAPIKey(credentialPlaceholder),
		option.WithHTTPClient(httpClient),
	}, opts...)
	client := anthropic.NewClient(allOpts...)
	return &anthropicModel{
		logger:            logger.With(slog.String("provider", "anthropic")),
		metrics:           metrics,
		client:            client,
		model:             model,
		statsModel:        "anthropic/" + model,
		info:              info,
		subParserRegistry: registry,
		capabilities:      &anthropicCapabilities{},
	}
}

func newBetaUserMessage(content ...anthropic.BetaContentBlockParamUnion) anthropic.BetaMessageParam {
	return anthropic.BetaMessageParam{OfUser: &anthropic.BetaUserMessageParam{
		Content: content,
	}}
}

func newBetaAssistantMessage(content ...anthropic.BetaContentBlockParamUnion) anthropic.BetaMessageParam {
	return anthropic.BetaMessageParam{OfAssistant: &anthropic.BetaAssistantMessageParam{
		Content: content,
	}}
}

// betaMessageContent returns the content blocks of a user or assistant
// message. It returns nil for a system message, which holds no content
// blocks of this type.
func betaMessageContent(msg anthropic.BetaMessageParam) []anthropic.BetaContentBlockParamUnion {
	switch {
	case msg.OfUser != nil:
		return msg.OfUser.Content
	case msg.OfAssistant != nil:
		return msg.OfAssistant.Content
	default:
		return nil
	}
}

func betaMessageToParam(msg *anthropic.BetaMessage) anthropic.BetaMessageParam {
	content := make([]anthropic.BetaContentBlockParamUnion, len(msg.Content))
	for i, block := range msg.Content {
		switch b := block.AsAny().(type) {
		case anthropic.BetaTextBlock:
			content[i] = anthropic.BetaContentBlockParamUnion{
				OfText: &anthropic.BetaTextBlockParam{
					Text: b.Text,
				},
			}
		case anthropic.BetaToolUseBlock:
			content[i] = anthropic.BetaContentBlockParamUnion{
				OfToolUse: &anthropic.BetaToolUseBlockParam{
					ID:    b.ID,
					Name:  b.Name,
					Input: b.Input,
				},
			}
		case anthropic.BetaThinkingBlock:
			content[i] = anthropic.BetaContentBlockParamUnion{
				OfThinking: &anthropic.BetaThinkingBlockParam{
					Signature: b.Signature,
					Thinking:  b.Thinking,
				},
			}
		}
	}
	// A response always has the role "assistant".
	return newBetaAssistantMessage(content...)
}

func (m *anthropicModel) GenerateContent(ctx context.Context, options ...GenerateOption) (Result, error) {
	s, err := m.newSession(ctx, options...)
	if err != nil {
		return nil, err
	}
	return runSession(ctx, s)
}

func (m *anthropicModel) newSession(ctx context.Context, options ...GenerateOption) (*Session, error) {
	opts, err := resolveGenerateContentOptions(m.subParserRegistry, options...)
	if err != nil {
		return nil, err
	}

	opts.Tools, err = filterAvailableTools(ctx, opts.Tools)
	if err != nil {
		return nil, err
	}

	info := m.modelInfo(ctx)

	if err := checkRequestCapabilities(m.statsModel, info, opts); err != nil {
		return nil, err
	}

	// Convert messages to Anthropic format
	messages, systemPrompt, err := m.convertMessages(opts.SystemPrompt, opts.Messages)
	if err != nil {
		return nil, err
	}

	// Convert tools to Anthropic format if any
	tools, toolMap := m.convertTools(opts.Tools)

	// Build request parameters using beta types
	params := anthropic.BetaMessageNewParams{
		Model:    anthropic.Model(m.model),
		Messages: messages,
	}

	// Add system prompt if provided
	if systemPrompt != "" {
		params.System = []anthropic.BetaTextBlockParam{
			{
				Text: systemPrompt,
				// TODO: Ability to configure cache control of system prompt? Some prompts may include timestamps
				CacheControl: anthropic.NewBetaCacheControlEphemeralParam(),
			},
		}
	}

	// The Anthropic API version that the SDK sends (2026-10-21) has no
	// sampling parameters. Every request samples with temperature 1.0.
	if opts.Temperature != 0 {
		m.logger.Warn("Anthropic does not accept a custom temperature; using the model default")
	}

	// Anthropic requires max_tokens. Default to the model's declared output
	// limit; for unknown models fall back to a conservative ceiling that fits
	// every current Claude model. Thinking tokens count against this cap, so
	// they're added before clamping against the model's output limit.
	maxOutput := info.resolveMaxOutputTokens(opts.MaxOutputTokens, 4096)

	// Resolve reasoning. Adaptive thinking (Opus 4.6 and later) lets the model
	// decide how much to think, steered by the output_config effort. Older
	// models take a budget_tokens thinking config, and Opus 4.5 takes both a
	// budget and an effort. Unknown models are treated as adaptive, like every
	// new model. Known models without any listed reasoning control get budget
	// thinking, the form every Claude model before adaptive thinking accepts.
	// Only budget models accept an explicit WithMaxThinkingTokens budget.
	adaptive := info.Caps.AdaptiveThinking || info.isUnknown()
	budgetSupported := info.Caps.ReasoningBudget != nil ||
		(!adaptive && len(info.Caps.ReasoningEfforts) == 0)
	switch route := resolveReasoningRoute(opts, info, budgetSupported, m.logger); route.Kind {
	case reasoningKindBudget:
		params.Thinking = anthropic.BetaThinkingConfigParamOfEnabled(int64(route.Budget))
		maxOutput += route.Budget
	case reasoningKindEffort:
		switch {
		case adaptive:
			params.Thinking = anthropic.BetaThinkingConfigParamUnion{
				OfAdaptive: &anthropic.BetaThinkingConfigAdaptiveParam{},
			}
		case budgetSupported:
			budget := effortToBudget(route.Effort, info)
			params.Thinking = anthropic.BetaThinkingConfigParamOfEnabled(int64(budget))
			maxOutput += budget
		}
		// A model with an effort but neither thinking form gets the effort
		// alone, which still controls how many tokens it spends.
		if route.Effort != "" && (info.isUnknown() || len(info.Caps.ReasoningEfforts) > 0) {
			params.OutputConfig.Effort = anthropicOutputEffort(route.Effort)
		}
	case reasoningKindDisable:
		// Models without adaptive thinking think only when asked, so omitting
		// the thinking config is enough. Adaptive models may think by default
		// (Opus 5 does), so they need the explicit disable form.
		if adaptive {
			params.Thinking = anthropic.BetaThinkingConfigParamUnion{
				OfDisabled: &anthropic.BetaThinkingConfigDisabledParam{},
			}
		}
	case reasoningKindDefault, reasoningKindMandatory, reasoningKindSkip:
		// Send nothing: the model's default applies, the model always reasons
		// and has no lower effort to fall back to, or it cannot reason.
	}

	if clamped, didClamp := info.clampMaxOutputTokens(maxOutput); didClamp {
		m.logger.Warn("Clamping max tokens to model output limit",
			slog.Int("requested", maxOutput), slog.Int("limit", clamped))
		maxOutput = clamped
	}
	params.MaxTokens = int64(maxOutput)

	if opts.WebSearch {
		// Enable the built-in web search tool
		tools = append(tools, anthropic.BetaToolUnionParam{OfWebSearchTool20250305: &anthropic.BetaWebSearchTool20250305Param{
			MaxUses: anthropic.Int(5),
		}})
	}

	if len(tools) > 0 {
		params.Tools = tools
	}

	// Add structured output format if ResponseSchema is set
	if opts.ResponseSchema != nil {
		schemaBytes, err := json.Marshal(opts.ResponseSchema.Schema.(*jsonschema.Schema))
		if err != nil {
			return nil, fmt.Errorf("failed to marshal response schema: %w", err)
		}

		var rawJSON map[string]any
		if err := json.Unmarshal(schemaBytes, &rawJSON); err != nil {
			return nil, fmt.Errorf("failed to unmarshal response schema: %w", err)
		}

		params.OutputFormat = anthropic.BetaJSONOutputFormatParam{Schema: rawJSON}
	}

	var jsParser *jsonstream.Parser
	if opts.StructuredStreamingFunc != nil && opts.StructuredStreamingSchema != nil {
		jsParser = jsonstream.New(opts.StructuredStreamingSchema)
	}

	turn := &anthropicTurn{
		m:        m,
		info:     info,
		opts:     opts,
		params:   params,
		jsParser: jsParser,
	}

	return newSession(turn, newTracker(opts), toolMap, opts, m.logger), nil
}

// runStream sends the request and reads the response to the end, retrying the
// whole attempt while nothing has reached the caller. Opening and draining sit
// inside one retry loop because the failure this guards against — a rate
// limit, an overload, or a stalled connection — is just as likely after the
// server accepted the request as before it, and a stream that dies before its
// first event is as safe to replay as one that never opened. This includes a
// rate limit or an overload that Anthropic sends as an "error" event inside a
// stream that opened with status 200.
//
// The moment an event reaches a streaming callback the attempt becomes final:
// retrying would replay tokens the user has already seen. That failure is
// handed back raw for the caller to report as partial output.
//
// It also returns how many attempts were made, which the caller stamps onto an
// UnavailableError it builds itself, and the partially accumulated message of
// the last attempt so usage reported before the failure is not lost.
func (m *anthropicModel) runStream(
	ctx context.Context,
	t *anthropicTurn,
	streamingEmitted *bool,
) (*anthropic.BetaMessage, int, error) {
	reqOpts := []option.RequestOption{
		option.WithHeader("anthropic-beta", "structured-outputs-2025-11-13"),
		// llms-go owns the retry loop so WithRetryBackoff and
		// WithRetryNotify apply to Anthropic like to every other provider.
		option.WithMaxRetries(0),
	}

	classify := func(err error) (bool, int, time.Duration, bool) {
		status, unavailable := anthropicUnavailable(err)

		if *streamingEmitted {
			// Events already reached the caller, so this attempt stands.
			return false, status, 0, false
		}

		// A stall or a stream that ended early is a transient failure like
		// any other, except the provider never got as far as telling us so.
		if isStallError(err) || isStreamEnded(err) {
			return true, 0, 0, false
		}

		if !unavailable {
			return false, status, 0, false
		}
		ra, hasRA := extractRetryAfter("anthropic", err, nil)
		return true, status, ra, hasRA
	}

	attempts := 0
	var partial *anthropic.BetaMessage
	message, err := retryLoop(ctx, t.opts, string(GenAISystemAnthropic), m.model, classify,
		func(ctx context.Context) (*anthropic.BetaMessage, error) {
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

			stream := m.client.Beta.Messages.NewStreaming(ctx, t.params, reqOpts...)
			// The SDK completes the request before it returns the stream, so
			// an error here means the response never started.
			if err := stream.Err(); err != nil {
				if cerr := stream.Close(); cerr != nil {
					m.logger.Warn("Failed to close stream", slog.Any("error", cerr))
				}
				return nil, err
			}

			msg, err := m.handleStreaming(ctx, stream, t.opts.StreamingFunc, t.opts.StructuredStreamingFunc, t.jsParser, &t.structuredContentBuilder, streamingEmitted)
			if err != nil {
				partial = msg
				return nil, err
			}
			return msg, nil
		})
	if err != nil {
		return partial, attempts, err
	}
	return message, attempts, nil
}

// handleStreaming reads an open stream to the end. The stream is never
// reopened here: once events flow, a failure is reported to the caller with
// whatever content and usage arrived first.
func (m *anthropicModel) handleStreaming(
	ctx context.Context,
	stream *ssestream.Stream[anthropic.BetaRawMessageStreamEventUnion],
	streamingFunc StreamingFunc,
	structuredStreamingFunc StructuredStreamingFunc,
	jsParser *jsonstream.Parser,
	structuredContentBuilder *strings.Builder,
	streamingEmitted *bool,
) (*anthropic.BetaMessage, error) {
	defer func() {
		err := stream.Close()
		if err != nil {
			m.logger.Warn("Failed to close stream", slog.Any("error", err))
		}
	}()

	message := anthropic.BetaMessage{}
	currentTool := ""
	partialJSON := ""
	citations := []StreamingEventCitation{}
	var structuredStreamErr error
	// ended describes the stream for the error when it ends before
	// message_stop. sawStop is true when message_stop arrived.
	var ended streamEndedError
	sawStop := false

	for stream.Next() {
		event := stream.Current()
		ended.events++
		ended.lastEvent = string(event.Type)
		err := message.Accumulate(event)
		if err != nil {
			return nil, err
		}
		ended.responseID = message.ID

		// Handle different event types for streaming
		switch eventVariant := event.AsAny().(type) {
		case anthropic.BetaRawMessageStopEvent:
			sawStop = true
		case anthropic.BetaRawContentBlockStartEvent:
			currentTool = ""
			partialJSON = ""
			citations = []StreamingEventCitation{}

			switch blockType := eventVariant.ContentBlock.AsAny().(type) {
			case anthropic.BetaTextBlock:
				if blockType.Text != "" {
					// Handle structured streaming
					if structuredStreamErr == nil && structuredStreamingFunc != nil && jsParser != nil {
						structuredContentBuilder.WriteString(blockType.Text)
						events, err := jsParser.Feed(blockType.Text)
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
						err := streamingFunc(ctx, StreamingEventTextChunk{Text: blockType.Text})
						if err != nil {
							return nil, err
						}
					}
				}
			case anthropic.BetaThinkingBlock:
				if streamingFunc != nil && blockType.Thinking != "" {
					if streamingEmitted != nil {
						*streamingEmitted = true
					}
					if err := streamingFunc(ctx, StreamingEventThinking{Text: blockType.Thinking}); err != nil {
						return nil, err
					}
				}
			case anthropic.BetaServerToolUseBlock:
				currentTool = "web_search"
			case anthropic.BetaWebSearchToolResultBlock:
				if streamingFunc != nil {
					if streamingEmitted != nil {
						*streamingEmitted = true
					}
					err := streamingFunc(ctx, StreamingEventToolResult{ToolID: currentTool, Result: &searchToolResult{
						count: -1,
						items: nil,
					}})
					if err != nil {
						return nil, err
					}
				}
			}
		case anthropic.BetaRawContentBlockDeltaEvent:
			switch deltaVariant := eventVariant.Delta.AsAny().(type) {
			case anthropic.BetaTextDelta:
				// Handle structured streaming
				if structuredStreamErr == nil && structuredStreamingFunc != nil && jsParser != nil {
					structuredContentBuilder.WriteString(deltaVariant.Text)
					events, err := jsParser.Feed(deltaVariant.Text)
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
					err := streamingFunc(ctx, StreamingEventTextChunk{Text: deltaVariant.Text})
					if err != nil {
						return nil, err
					}
				}
			case anthropic.BetaThinkingDelta:
				if streamingFunc != nil {
					if streamingEmitted != nil {
						*streamingEmitted = true
					}
					if err := streamingFunc(ctx, StreamingEventThinking{Text: deltaVariant.Thinking}); err != nil {
						return nil, err
					}
				}
			case anthropic.BetaCitationsDelta:
				searchLocation := deltaVariant.Citation.AsAny()
				switch searchLocation := searchLocation.(type) {
				case anthropic.BetaCitationsWebSearchResultLocation:
					found := false
					for _, citation := range citations {
						if citation.URL == searchLocation.URL {
							found = true
							break
						}
					}

					if !found {
						citations = append(citations, StreamingEventCitation{
							Title: searchLocation.Title,
							URL:   searchLocation.URL,
						})
					}
				}
			case anthropic.BetaInputJSONDelta:
				if currentTool == "web_search" {
					partialJSON += deltaVariant.PartialJSON
					var searchToolArgs searchToolArgs
					err := json.Unmarshal([]byte(partialJSON), &searchToolArgs)
					var syntaxError *json.SyntaxError
					if errors.As(err, &syntaxError) {
						break
					} else if err != nil {
						return nil, err
					}

					if streamingFunc != nil {
						if streamingEmitted != nil {
							*streamingEmitted = true
						}
						err = streamingFunc(ctx, StreamingEventToolUse{ToolID: currentTool, Arguments: &searchToolArgs})
						if err != nil {
							return nil, err
						}
					}
				}
			}
		case anthropic.BetaRawContentBlockStopEvent:
			for _, citation := range citations {
				if streamingFunc != nil {
					if streamingEmitted != nil {
						*streamingEmitted = true
					}
					err := streamingFunc(ctx, citation)
					if err != nil {
						return nil, err
					}
				}
			}
		}
	}

	// The stream ended without an error but before message_stop, so it was
	// cut. The accumulated message is returned so the caller can recover the
	// usage reported before the cut. The structured output is not complete,
	// so it is not flushed: the parser error would hide the transient
	// failure.
	if stream.Err() == nil && !sawStop {
		if err := ctx.Err(); err != nil {
			return &message, err
		}
		return &message, fmt.Errorf("streaming error from Anthropic: %w", &ended)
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

	if stream.Err() != nil {
		// Return the accumulated message so the caller can recover any
		// usage emitted before the stream errored (Anthropic reports input
		// usage on message_start, very early in the stream).
		return &message, fmt.Errorf("streaming error from Anthropic: %w", asAnthropicStreamError(stream.Err()))
	}
	if structuredStreamErr != nil {
		if streamingEmitted != nil && *streamingEmitted {
			return nil, errors.Join(ErrStreamingPartialOutput, structuredStreamErr)
		}
		return nil, structuredStreamErr
	}
	if message.Content == nil {
		return nil, errors.New("no content in message")
	}

	return &message, nil
}

// extractUsage converts the accumulated BetaMessage usage into TurnUsage.
// Returns nil when no tokens have been reported yet — handleStreaming can
// surface an empty zero-value message if it errors before message_start.
func (m *anthropicModel) extractUsage(msg *anthropic.BetaMessage) *TurnUsage {
	if msg == nil {
		return nil
	}

	if msg.Usage.InputTokens == 0 && msg.Usage.OutputTokens == 0 &&
		msg.Usage.CacheReadInputTokens == 0 && msg.Usage.CacheCreationInputTokens == 0 {
		return nil
	}

	return &TurnUsage{
		InputTokens:       msg.Usage.InputTokens,
		OutputTokens:      msg.Usage.OutputTokens,
		CachedReadTokens:  msg.Usage.CacheReadInputTokens,
		CachedWriteTokens: msg.Usage.CacheCreationInputTokens,
	}
}

// anthropicAttachment is one converted image or file part. Label is set
// for a named image, which has no name field; exactly one of Image and
// Document is set.
type anthropicAttachment struct {
	Label    *anthropic.BetaTextBlockParam
	Image    *anthropic.BetaImageBlockParam
	Document *anthropic.BetaRequestDocumentBlockParam
}

// convertAnthropicAttachment converts a neutral *ImagePart or *BinaryPart.
// Images become image blocks. PDFs become base64 document blocks and text
// files become plain-text document blocks, both with Name as the title. It
// is shared by user-message conversion and tool-result attachments.
func convertAnthropicAttachment(part MessagePart) (anthropicAttachment, error) {
	switch content := part.(type) {
	case *ImagePart:
		return anthropicAttachment{Image: &anthropic.BetaImageBlockParam{
			Source: anthropic.BetaImageBlockParamSourceUnion{
				OfURL: &anthropic.BetaURLImageSourceParam{URL: content.URL},
			},
		}}, nil
	case *BinaryPart:
		var doc anthropic.BetaRequestDocumentBlockParam
		if content.Name != "" {
			doc.Title = anthropic.String(anthropicDocumentTitle(content.Name))
		}
		switch modality := partModality(content); modality {
		case "image":
			out := anthropicAttachment{Image: &anthropic.BetaImageBlockParam{
				Source: anthropic.BetaImageBlockParamSourceUnion{
					OfBase64: &anthropic.BetaBase64ImageSourceParam{
						MediaType: anthropic.BetaBase64ImageSourceMediaType(baseMediaType(content.MediaType)),
						Data:      base64.StdEncoding.EncodeToString(content.Data),
					},
				},
			}}
			if content.Name != "" {
				out.Label = &anthropic.BetaTextBlockParam{Text: fileLabel(content.Name).Text}
			}
			return out, nil
		case "pdf":
			doc.Source = anthropic.BetaRequestDocumentBlockSourceUnionParam{
				OfBase64: &anthropic.BetaBase64PDFSourceParam{
					Data: base64.StdEncoding.EncodeToString(content.Data),
				},
			}
			return anthropicAttachment{Document: &doc}, nil
		case "text":
			doc.Source = anthropic.BetaRequestDocumentBlockSourceUnionParam{
				OfText: &anthropic.BetaPlainTextSourceParam{Data: string(content.Data)},
			}
			return anthropicAttachment{Document: &doc}, nil
		default:
			return anthropicAttachment{}, fmt.Errorf("%w for Anthropic: %s", ErrUnsupportedMediaType, content.MediaType)
		}
	default:
		return anthropicAttachment{}, fmt.Errorf("unsupported attachment type for Anthropic: %T", part)
	}
}

// anthropicMaxTitle is the largest document title, in characters, that the
// Anthropic API accepts.
const anthropicMaxTitle = 500

// anthropicDocumentTitle returns name cut to anthropicMaxTitle characters.
func anthropicDocumentTitle(name string) string {
	if utf8.RuneCountInString(name) <= anthropicMaxTitle {
		return name
	}
	return string([]rune(name)[:anthropicMaxTitle])
}

// contentBlocks returns the attachment as user-message content blocks.
func (a anthropicAttachment) contentBlocks() []anthropic.BetaContentBlockParamUnion {
	var out []anthropic.BetaContentBlockParamUnion
	if a.Label != nil {
		out = append(out, anthropic.BetaContentBlockParamUnion{OfText: a.Label})
	}
	if a.Image != nil {
		out = append(out, anthropic.BetaContentBlockParamUnion{OfImage: a.Image})
	}
	if a.Document != nil {
		out = append(out, anthropic.BetaContentBlockParamUnion{OfDocument: a.Document})
	}
	return out
}

// toolResultBlocks returns the attachment as tool-result content blocks.
func (a anthropicAttachment) toolResultBlocks() []anthropic.BetaToolResultBlockParamContentUnion {
	var out []anthropic.BetaToolResultBlockParamContentUnion
	if a.Label != nil {
		out = append(out, anthropic.BetaToolResultBlockParamContentUnion{OfText: a.Label})
	}
	if a.Image != nil {
		out = append(out, anthropic.BetaToolResultBlockParamContentUnion{OfImage: a.Image})
	}
	if a.Document != nil {
		out = append(out, anthropic.BetaToolResultBlockParamContentUnion{OfDocument: a.Document})
	}
	return out
}

func (m *anthropicModel) convertMessages(systemPrompt string, messages []*Message) ([]anthropic.BetaMessageParam, string, error) {
	result := make([]anthropic.BetaMessageParam, 0, len(messages))

	lastIndex := len(messages) - 1

	for i, msg := range messages {
		var msgParam anthropic.BetaMessageParam
		switch msg.Role {
		case RoleUser:
			// Handle user message
			if len(msg.Parts) == 0 {
				return nil, "", errors.New("user message has no parts")
			}

			var contentParts []anthropic.BetaContentBlockParamUnion

			// Track TextParts to only cache the last one if this is the last message
			lastTextPartIndex := -1
			for j, part := range msg.Parts {
				if _, ok := part.(*TextPart); ok {
					lastTextPartIndex = j
				}
			}

			for j, part := range msg.Parts {
				switch content := part.(type) {
				case *TextPart:
					var cacheControl anthropic.BetaCacheControlEphemeralParam
					if i == lastIndex && j == lastTextPartIndex {
						cacheControl = anthropic.NewBetaCacheControlEphemeralParam()
					}

					contentParts = append(contentParts, anthropic.BetaContentBlockParamUnion{
						OfText: &anthropic.BetaTextBlockParam{
							Text:         content.Text,
							CacheControl: cacheControl,
						},
					})
				case *ImagePart, *BinaryPart:
					att, err := convertAnthropicAttachment(part)
					if err != nil {
						return nil, "", err
					}
					contentParts = append(contentParts, att.contentBlocks()...)
				case *ToolResultPart:
					// Replayed tool result. The live cache breakpoint on the
					// latest tool_result is owned by anthropicTurn.Observe; do
					// not stamp cache_control here.
					result := content.Text
					if content.Error != "" {
						result = content.Error
					}
					resultContent := []anthropic.BetaToolResultBlockParamContentUnion{
						{OfText: &anthropic.BetaTextBlockParam{Text: result}},
					}
					// Attachments only accompany a successful result.
					if content.Error == "" {
						for _, part := range content.Attachments {
							att, err := convertAnthropicAttachment(part)
							if err != nil {
								return nil, "", err
							}
							resultContent = append(resultContent, att.toolResultBlocks()...)
						}
					}
					contentParts = append(contentParts, anthropic.BetaContentBlockParamUnion{
						OfToolResult: &anthropic.BetaToolResultBlockParam{
							ToolUseID: content.ID,
							Content:   resultContent,
							IsError:   anthropic.Bool(content.Error != ""),
						},
					})
				default:
					return nil, "", fmt.Errorf("unsupported part type for Anthropic: %T", part)
				}
			}

			msgParam = newBetaUserMessage(contentParts...)

		case RoleAssistant:
			var contentParts []anthropic.BetaContentBlockParamUnion
			// Anthropic requires thinking blocks first in the assistant turn;
			// assistantMessage already prepends them, but iterate them first
			// here too so any caller-built transcript stays valid.
			for _, part := range msg.Parts {
				tp, ok := part.(*ThinkingPart)
				if !ok {
					continue
				}
				if tp.Redacted {
					contentParts = append(contentParts, anthropic.BetaContentBlockParamUnion{
						OfRedactedThinking: &anthropic.BetaRedactedThinkingBlockParam{Data: tp.Data},
					})
				} else {
					contentParts = append(contentParts, anthropic.BetaContentBlockParamUnion{
						OfThinking: &anthropic.BetaThinkingBlockParam{
							Signature: tp.Signature,
							Thinking:  tp.Text,
						},
					})
				}
			}

			for _, part := range msg.Parts {
				switch content := part.(type) {
				case *ThinkingPart:
					// Handled above so it precedes text/tool_use.
					continue
				case *TextPart:
					contentParts = append(contentParts, anthropic.BetaContentBlockParamUnion{
						OfText: &anthropic.BetaTextBlockParam{Text: content.Text},
					})
				case *ToolCallPart:
					var input any
					if content.Arguments != "" {
						if err := json.Unmarshal([]byte(content.Arguments), &input); err != nil {
							return nil, "", fmt.Errorf("invalid tool call arguments for %s: %w", content.Name, err)
						}
					}
					contentParts = append(contentParts, anthropic.BetaContentBlockParamUnion{
						OfToolUse: &anthropic.BetaToolUseBlockParam{
							ID:    content.ID,
							Name:  content.Name,
							Input: input,
						},
					})
				default:
					return nil, "", fmt.Errorf("unsupported assistant part type for Anthropic: %T", part)
				}
			}

			msgParam = newBetaAssistantMessage(contentParts...)

		default:
			return nil, "", fmt.Errorf("unsupported message role for Anthropic: %s", msg.Role)
		}

		result = append(result, msgParam)
	}

	return result, systemPrompt, nil
}

func (m *anthropicModel) convertTools(tools []ToolDef) ([]anthropic.BetaToolUnionParam, map[string]ToolDef) {
	if len(tools) == 0 {
		return nil, make(map[string]ToolDef)
	}

	result := make([]anthropic.BetaToolUnionParam, 0, len(tools))
	toolMap := make(map[string]ToolDef, len(tools))

	for _, tool := range tools {
		if _, exists := toolMap[tool.Name()]; exists {
			continue
		}

		// Create JSON schema for tool parameters
		schema := jsonSchemaReflector.Reflect(tool.Schema())

		// Create Anthropic tool definition
		toolParam := anthropic.BetaToolParam{
			Name:        tool.Name(),
			Description: anthropic.String(tool.Description()),
			InputSchema: anthropic.BetaToolInputSchemaParam{
				Properties: schema.Properties,
				Type:       constant.Object(schema.Type),
			},
		}

		result = append(result, anthropic.BetaToolUnionParam{OfTool: &toolParam})
		toolMap[tool.Name()] = tool
	}

	if len(result) > 0 {
		result[len(result)-1].OfTool.CacheControl = anthropic.NewBetaCacheControlEphemeralParam()
	}

	return result, toolMap
}

// anthropicTurn is the Anthropic-specific Turn. The cache-control bookkeeping
// lives provider-local in Observe and operates on the native history, which is
// the request's only source of truth; the neutral transcript never feeds it.
type anthropicTurn struct {
	m    *anthropicModel
	info ModelInfo
	opts *generateContentOptions

	params anthropic.BetaMessageNewParams

	jsParser                 *jsonstream.Parser
	structuredContentBuilder strings.Builder

	pending []*Message

	started   bool
	callCount int
	finalText string

	// response is stashed by Next for Observe to append natively.
	response *anthropic.BetaMessage
}

func (t *anthropicTurn) Inject(msgs ...*Message) {
	t.pending = append(t.pending, msgs...)
}

func (t *anthropicTurn) FinalText() string {
	return t.finalText
}

// Observe appends the assistant message and the tool results, then applies
// Anthropic's cache-control rule: only the last tool_result block carries
// CacheControl, so any earlier tool_result blocks are cleared first.
func (t *anthropicTurn) Observe(ctx context.Context, _ TurnOutput, outcomes []ToolOutcome) error {
	if t.response != nil {
		t.params.Messages = append(t.params.Messages, betaMessageToParam(t.response))
	}
	return t.ObserveToolResults(ctx, nil, outcomes)
}

// ObserveToolResults folds tool outcomes into native history without
// appending an assistant message. Used on a reconstructed turn where the
// assistant message is already present (rebuilt by convertMessages).
func (t *anthropicTurn) ObserveToolResults(_ context.Context, _ []ToolCall, outcomes []ToolOutcome) error {
	// Clear cache control values on old tool call messages
	for _, msg := range t.params.Messages {
		for _, contentBlock := range betaMessageContent(msg) {
			if contentBlock.OfToolResult != nil {
				// Clear cache control by setting to zero value
				contentBlock.OfToolResult.CacheControl = anthropic.BetaCacheControlEphemeralParam{}
			}
		}
	}

	// Collect tool results and add them to the conversation
	var toolResultsContent []anthropic.BetaContentBlockParamUnion
	for i, o := range outcomes {
		result := o.Text
		if o.Error != nil {
			result = o.ModelError()
		}

		cacheControl := anthropic.BetaCacheControlEphemeralParam{}
		if i == len(outcomes)-1 {
			cacheControl = anthropic.NewBetaCacheControlEphemeralParam()
		}

		resultContent := []anthropic.BetaToolResultBlockParamContentUnion{
			{OfText: &anthropic.BetaTextBlockParam{Text: result}},
		}
		// Attachments only accompany a successful result.
		if o.Error == nil {
			for _, part := range o.Attachments {
				att, err := convertAnthropicAttachment(part)
				if err != nil {
					return err
				}
				resultContent = append(resultContent, att.toolResultBlocks()...)
			}
		}

		toolResultsContent = append(toolResultsContent, anthropic.BetaContentBlockParamUnion{
			OfToolResult: &anthropic.BetaToolResultBlockParam{
				ToolUseID:    o.ID,
				Content:      resultContent,
				IsError:      anthropic.Bool(o.Error != nil),
				CacheControl: cacheControl,
			},
		})
	}

	t.params.Messages = append(t.params.Messages, newBetaUserMessage(toolResultsContent...))
	return nil
}

func (t *anthropicTurn) Next(ctx context.Context) (TurnOutput, error) {
	m := t.m

	if !t.started {
		m.metrics.RecordGenerateRequest(ctx, GenAISystemAnthropic, GenAIOperationChat, GenAIModel(m.model))
		t.started = true
	}

	if len(t.pending) > 0 {
		conv, _, err := m.convertMessages("", t.pending)
		if err != nil {
			return TurnOutput{}, err
		}
		// convertMessages stamps cache_control on the last text part of its
		// last message. Injected messages are not a cache prefix boundary:
		// leaving it would add a breakpoint per Inject and blow past
		// Anthropic's 4-block cache_control limit. The cache breakpoints
		// (system, tools, original user text, latest tool_result) are owned
		// by convertMessages/convertTools and Observe.
		clearAnthropicCacheControl(conv)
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

	var streamingEmitted bool

	// Anthropic's API rejects non-streaming requests for any generation that
	// may exceed 10 minutes so we run in streaming mode for all requests.
	response, attempts, err := m.runStream(withLiveness(ctx, m.model, t.opts), t, &streamingEmitted)
	if err == nil && response.StopReason == anthropic.BetaStopReasonRefusal {
		// The streaming classifier stopped the response. The turn is not
		// usable, so it is reported as a failure, with the usage of the
		// response.
		err = errAnthropicRefusal
	}
	if err != nil {
		recordFailure(ctx, m.recorder, m.statsModel, collector)

		// A stream that failed part-way may already have surfaced
		// message_start usage; preserve it so cost accounting is not lost.
		partialUsage := m.extractUsage(response)
		if partialUsage != nil {
			collector.Counter("input_tokens").Add(int(partialUsage.InputTokens))
			collector.Counter("output_tokens").Add(int(partialUsage.OutputTokens))
			collector.Counter("cached_read_tokens").Add(int(partialUsage.CachedReadTokens))
			collector.Counter("cached_write_tokens").Add(int(partialUsage.CachedWriteTokens))
			recordTierUsage(collector, t.info, *partialUsage)
			m.metrics.RecordCall(ctx,
				GenAISystemAnthropic, GenAIOperationChat, GenAIModel(m.model),
				partialUsage.InputTokens,
				partialUsage.OutputTokens,
				partialUsage.CachedReadTokens,
				partialUsage.CachedWriteTokens,
			)
		}

		// A failure the retry loop kept retrying is already an
		// UnavailableError with the exact attempt count on it.
		var ue *UnavailableError
		if errors.As(err, &ue) {
			ue.PartialOutput = streamingEmitted
			ue.PartialUsage = partialUsage
			m.metrics.RecordCallDuration(ctx, GenAISystemAnthropic, GenAIOperationChat, GenAIModel(m.model), time.Since(start), transientErrorType(err))
			if streamingEmitted {
				return TurnOutput{}, errors.Join(ue, ErrStreamingPartialOutput)
			}
			return TurnOutput{}, ue
		}

		// A transient failure the retry loop declined to retry, because
		// output had already reached the caller. Report it in the same shape
		// so callers see one error type for "try again later".
		status, unavailable := anthropicUnavailable(err)
		if isStallError(err) || isStreamEnded(err) || unavailable {
			m.metrics.RecordCallDuration(ctx, GenAISystemAnthropic, GenAIOperationChat, GenAIModel(m.model), time.Since(start), transientErrorType(err))
			var ra time.Duration
			var hasRA bool
			if unavailable {
				ra, hasRA = extractRetryAfter("anthropic", err, nil)
				if hasRA && t.opts.RetryAfterCap > 0 && ra > t.opts.RetryAfterCap {
					ra = t.opts.RetryAfterCap
				}
			} else {
				status = 0
			}
			ue := &UnavailableError{
				Provider:      string(GenAISystemAnthropic),
				Model:         m.model,
				StatusCode:    status,
				RetryAfter:    ra,
				HasRetryAfter: hasRA,
				Attempts:      attempts,
				PartialOutput: streamingEmitted,
				PartialUsage:  partialUsage,
				Cause:         err,
			}
			if streamingEmitted {
				return TurnOutput{}, errors.Join(ue, ErrStreamingPartialOutput)
			}
			return TurnOutput{}, ue
		}

		if errors.Is(err, errAnthropicRefusal) {
			m.metrics.RecordCallDuration(ctx, GenAISystemAnthropic, GenAIOperationChat, GenAIModel(m.model), time.Since(start), GenAIErrorTypeContentPolicy)
			return TurnOutput{}, contentPolicyFailure(&ContentPolicyError{
				Provider:      string(GenAISystemAnthropic),
				Model:         m.model,
				Code:          string(anthropic.BetaStopReasonRefusal),
				Message:       "the response was stopped by a safety classifier",
				PartialOutput: streamingEmitted,
				PartialUsage:  partialUsage,
			})
		}

		if ie := anthropicInvalidRequest(m.model, err); ie != nil {
			m.metrics.RecordCallDuration(ctx, GenAISystemAnthropic, GenAIOperationChat, GenAIModel(m.model), time.Since(start), GenAIErrorTypeInvalidRequest)
			return TurnOutput{}, ie
		}

		m.metrics.RecordCallDuration(ctx, GenAISystemAnthropic, GenAIOperationChat, GenAIModel(m.model), time.Since(start), GenAIErrorTypeInternal)
		return TurnOutput{}, fmt.Errorf("error from Anthropic (model %s): %w", m.model, err)
	}

	var toolUseBlocks []anthropic.BetaToolUseBlock
	var thinking []ThinkingBlock
	textContent := ""
	// response is the accumulated BetaMessage for both the streaming and
	// non-streaming paths (message.Accumulate folds signature deltas into the
	// thinking block), so a single walk recovers signed thinking either way.
	for _, block := range response.Content {
		switch blockType := block.AsAny().(type) {
		case anthropic.BetaTextBlock:
			textContent += blockType.Text
		case anthropic.BetaToolUseBlock:
			toolUseBlocks = append(toolUseBlocks, blockType)
		case anthropic.BetaThinkingBlock:
			thinking = append(thinking, ThinkingBlock{
				Text:      blockType.Thinking,
				Signature: blockType.Signature,
			})
		case anthropic.BetaRedactedThinkingBlock:
			thinking = append(thinking, ThinkingBlock{
				Redacted: true,
				Data:     blockType.Data,
			})
		}
	}

	collector.Counter("input_tokens").Add(int(response.Usage.InputTokens))
	collector.Counter("output_tokens").Add(int(response.Usage.OutputTokens))
	collector.Counter("cached_read_tokens").Add(int(response.Usage.CacheReadInputTokens))
	collector.Counter("cached_write_tokens").Add(int(response.Usage.CacheCreationInputTokens))
	recordTierUsage(collector, t.info, TurnUsage{
		InputTokens:       response.Usage.InputTokens,
		OutputTokens:      response.Usage.OutputTokens,
		CachedReadTokens:  response.Usage.CacheReadInputTokens,
		CachedWriteTokens: response.Usage.CacheCreationInputTokens,
	})

	m.metrics.RecordCall(ctx,
		GenAISystemAnthropic, GenAIOperationChat, GenAIModel(m.model),
		response.Usage.InputTokens,
		response.Usage.OutputTokens,
		response.Usage.CacheReadInputTokens,
		response.Usage.CacheCreationInputTokens,
	)

	t.response = response

	toolCalls := make([]ToolCall, 0, len(toolUseBlocks))
	for _, b := range toolUseBlocks {
		arguments := b.JSON.Input.Raw()
		if arguments == "" {
			inputBytes, err := json.Marshal(b.Input)
			if err != nil {
				return TurnOutput{}, fmt.Errorf("marshal tool use input for %s: %w", b.Name, err)
			}
			arguments = string(inputBytes)
		}
		toolCalls = append(toolCalls, ToolCall{
			ID:        b.ID,
			Name:      b.Name,
			Arguments: arguments,
		})
	}

	content := textContent
	if t.jsParser != nil {
		content = t.structuredContentBuilder.String()
	}
	t.finalText = content

	recordSuccess(ctx, m.recorder, m.statsModel, collector)
	m.metrics.RecordCallDuration(ctx, GenAISystemAnthropic, GenAIOperationChat, GenAIModel(m.model), time.Since(start), GenAIErrorTypeNoError)

	return TurnOutput{
		Text:       textContent,
		Thinking:   thinking,
		ToolCalls:  toolCalls,
		StopReason: anthropicStopReason(string(response.StopReason), len(toolCalls) > 0),
		Usage: TurnUsage{
			InputTokens:       response.Usage.InputTokens,
			OutputTokens:      response.Usage.OutputTokens,
			CachedReadTokens:  response.Usage.CacheReadInputTokens,
			CachedWriteTokens: response.Usage.CacheCreationInputTokens,
		},
	}, nil
}

// clearAnthropicCacheControl zeroes any cache_control set by convertMessages
// on the given messages. Used for injected messages so they do not consume a
// cache_control breakpoint (Anthropic permits at most 4).
func clearAnthropicCacheControl(msgs []anthropic.BetaMessageParam) {
	for _, msg := range msgs {
		for _, block := range betaMessageContent(msg) {
			if block.OfText != nil {
				block.OfText.CacheControl = anthropic.BetaCacheControlEphemeralParam{}
			}
			if block.OfToolResult != nil {
				block.OfToolResult.CacheControl = anthropic.BetaCacheControlEphemeralParam{}
			}
		}
	}
}

// anthropicOutputEffort maps a portable Effort to the Anthropic output-config
// effort enum. EffortNone never reaches here (it resolves to the off path);
// unrecognized values fall back to medium.
func anthropicOutputEffort(e Effort) anthropic.BetaOutputConfigEffort {
	switch e {
	case EffortMinimal, EffortLow:
		return anthropic.BetaOutputConfigEffortLow
	case EffortMedium:
		return anthropic.BetaOutputConfigEffortMedium
	case EffortHigh:
		return anthropic.BetaOutputConfigEffortHigh
	case EffortXHigh:
		return anthropic.BetaOutputConfigEffort(EffortXHigh)
	case EffortMax:
		return anthropic.BetaOutputConfigEffortMax
	default:
		return anthropic.BetaOutputConfigEffortMedium
	}
}

// errAnthropicRefusal marks a response that stopped with the stop reason
// "refusal". Next reports it as a ContentPolicyError.
var errAnthropicRefusal = errors.New("anthropic response stopped with refusal")

// anthropicStopReason maps an Anthropic stop reason to a StopReason. The
// stop reason "refusal" does not come here: Next reports it as a
// ContentPolicyError.
func anthropicStopReason(reason string, hasToolCalls bool) StopReason {
	if hasToolCalls {
		return StopReasonToolUse
	}
	switch reason {
	case "tool_use":
		return StopReasonToolUse
	case "max_tokens":
		return StopReasonMaxTokens
	default:
		return StopReasonEndTurn
	}
}

func (m *anthropicModel) setRecorder(recorder MetricsRecorder) {
	m.recorder = recorder
}
