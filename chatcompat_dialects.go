package llms

import (
	"log/slog"
	"strconv"
	"strings"
)

// ccStructuredMode selects how a response schema is sent.
type ccStructuredMode int

const (
	// ccStructuredJSONSchema sends response_format json_schema with the
	// schema in strict mode.
	ccStructuredJSONSchema ccStructuredMode = iota
	// ccStructuredJSONObject sends response_format json_object and puts the
	// schema in the system prompt, for providers without json_schema.
	ccStructuredJSONObject
)

// ccErrorClass is what an error response means for the caller.
type ccErrorClass int

const (
	ccErrorOther ccErrorClass = iota
	// ccErrorUnavailable: another attempt later can succeed (rate limit,
	// overload, server error).
	ccErrorUnavailable
	// ccErrorPolicy: a safety system blocked the request or the response.
	ccErrorPolicy
	// ccErrorInvalid: the request is not correct.
	ccErrorInvalid
)

// ccFinishKind is what a finish_reason means.
type ccFinishKind int

const (
	ccFinishStop ccFinishKind = iota
	ccFinishLength
	ccFinishToolUse
	// ccFinishPolicy: a content filter stopped the response.
	ccFinishPolicy
	// ccFinishTransient: the provider failed; another attempt can succeed.
	ccFinishTransient
	// ccFinishFailed: the provider failed and another attempt does not help.
	ccFinishFailed
)

// chatDialect holds the behavior of one provider on the Chat Completions
// engine. The zero value is the generic dialect: the OpenAI form of every
// field. Each hook is optional.
type chatDialect struct {
	// structured selects how a response schema is sent.
	structured ccStructuredMode
	// replayReasoning sends earlier reasoning back as reasoning_content on
	// assistant messages.
	replayReasoning bool
	// streamUsage sends stream_options.include_usage on streaming requests.
	// Providers that report usage in the last chunk without it, or that
	// refuse unknown fields, leave it off.
	streamUsage bool
	// toolMessageName sends the tool name on tool messages.
	toolMessageName bool
	// toolCallID changes each tool call ID when a request is written, for
	// a provider that accepts only IDs of its own form. It must be
	// deterministic, so that a tool call and its tool message keep the same
	// ID. Nil sends the IDs unchanged.
	toolCallID func(id string) string

	// reasoning writes the reasoning decision into the request. Nil uses
	// effortReasoning.
	reasoning func(req *ccRequest, route reasoningRoute, info ModelInfo, logger *slog.Logger)
	// prepare changes the request after the engine has built it.
	prepare func(req *ccRequest, opts *generateContentOptions, info ModelInfo)
	// prepareStream changes a streaming request before it is sent.
	prepareStream func(req *ccRequest)
	// userPart converts a user message part. ok is false to use the
	// generic conversion.
	userPart func(part MessagePart) (converted ccContentPart, ok bool, err error)
	// assistantMessage builds the assistant message that is sent back in
	// later requests, with the content in its original order. Nil uses the
	// generic form: text content, reasoning_content when replayReasoning
	// is set, and tool_calls.
	assistantMessage func(content []ccSegment, calls []ccToolCall) ccMessage
	// errorClass classifies an error response. ok is false to use the
	// generic classification.
	errorClass func(e *ccAPIError) (class ccErrorClass, ok bool)
	// finish classifies a finish reason. ok is false to use the generic
	// classification.
	finish func(reason string) (kind ccFinishKind, ok bool)
}

func (d *chatDialect) applyReasoning(req *ccRequest, route reasoningRoute, info ModelInfo, logger *slog.Logger) {
	if d.reasoning != nil {
		d.reasoning(req, route, info, logger)
		return
	}
	effortReasoning(req, route, info, logger)
}

func (d *chatDialect) classifyError(e *ccAPIError) ccErrorClass {
	if d.errorClass != nil {
		if class, ok := d.errorClass(e); ok {
			return class
		}
	}
	return genericErrorClass(e)
}

func (d *chatDialect) finishKind(reason string) ccFinishKind {
	if d.finish != nil {
		if kind, ok := d.finish(reason); ok {
			return kind
		}
	}
	return genericFinishKind(reason)
}

// genericDialect is used for providers without a tuned dialect.
var genericDialect = &chatDialect{streamUsage: true}

// effortReasoning sends reasoning as the reasoning_effort field, the OpenAI
// form that most compatible providers accept. Turning reasoning off sends
// effort "none" when the model lists it.
func effortReasoning(req *ccRequest, route reasoningRoute, info ModelInfo, logger *slog.Logger) {
	switch route.Kind {
	case reasoningKindEffort:
		effort := route.Effort
		if effort == "" {
			if len(info.Caps.ReasoningEfforts) == 0 {
				// Reasoning on at the default depth: no field to send.
				return
			}
			// Some models default to no reasoning, so "on" needs a tier.
			effort = clampEffort(EffortMedium, info, logger)
		}
		req.ReasoningEffort = string(effort)
	case reasoningKindDisable:
		if info.acceptsEffort(EffortNone) {
			req.ReasoningEffort = string(EffortNone)
		} else if logger != nil {
			logger.Warn("Model has no known way to turn reasoning off; using its default")
		}
	case reasoningKindSkip, reasoningKindDefault, reasoningKindMandatory, reasoningKindBudget:
	}
}

// thinkingToggleReasoning sends reasoning as a thinking object with type
// "enabled" or "disabled", and the effort as reasoning_effort. DeepSeek and
// Z.ai use this form.
func thinkingToggleReasoning(req *ccRequest, route reasoningRoute, _ ModelInfo, _ *slog.Logger) {
	switch route.Kind {
	case reasoningKindEffort:
		req.setExtra("thinking", map[string]string{"type": "enabled"})
		if route.Effort != "" {
			req.ReasoningEffort = string(route.Effort)
		}
	case reasoningKindDisable:
		req.setExtra("thinking", map[string]string{"type": "disabled"})
	case reasoningKindSkip, reasoningKindDefault, reasoningKindMandatory, reasoningKindBudget:
	}
}

// genericErrorClass classifies an error response by its HTTP status, and by
// its error code or type when it came with status 200 or inside a stream.
func genericErrorClass(e *ccAPIError) ccErrorClass {
	code := strings.ToLower(e.Code)
	if openaiPolicyCode(code) {
		return ccErrorPolicy
	}
	if e.StatusCode == 0 {
		// Gateways often send the HTTP status as the code of an error in a
		// stream.
		if status, err := strconv.Atoi(code); err == nil {
			if isUnavailableStatusCode(status) {
				return ccErrorUnavailable
			}
			if isInvalidRequestStatusCode(status) {
				return ccErrorInvalid
			}
		}
		switch code {
		case "rate_limit_exceeded", "server_is_overloaded", "overloaded", "server_error", "internal_error", "service_unavailable":
			return ccErrorUnavailable
		}
		switch strings.ToLower(e.Type) {
		case "rate_limit_error", "overloaded_error", "server_error", "api_error", "service_unavailable_error":
			return ccErrorUnavailable
		}
		return ccErrorOther
	}
	if isUnavailableStatusCode(e.StatusCode) {
		if code == "insufficient_quota" {
			return ccErrorOther
		}
		return ccErrorUnavailable
	}
	if isInvalidRequestStatusCode(e.StatusCode) {
		return ccErrorInvalid
	}
	return ccErrorOther
}

// genericFinishKind classifies the finish reasons that OpenAI and the
// compatible providers send.
func genericFinishKind(reason string) ccFinishKind {
	switch reason {
	case "length", "max_tokens", "model_length", "model_context_window_exceeded":
		return ccFinishLength
	case "tool_calls", "function_call":
		return ccFinishToolUse
	case "content_filter", "sensitive":
		return ccFinishPolicy
	case "error", "network_error", "insufficient_system_resource":
		return ccFinishTransient
	case "aborted":
		return ccFinishFailed
	}
	return ccFinishStop
}

// deepseekDialect is the dialect of the DeepSeek API
// (api-docs.deepseek.com, checked 2026-12):
//   - Reasoning: thinking {type: enabled|disabled} and reasoning_effort.
//   - Earlier reasoning_content must be sent back when the request has
//     tools, or the API returns status 400. It is ignored otherwise, so it
//     is always sent.
//   - Structured output: only the json_object format.
//   - Status 400 with "Content Exists Risk" is a content policy block.
var deepseekDialect = &chatDialect{
	structured:      ccStructuredJSONObject,
	replayReasoning: true,
	streamUsage:     true,
	reasoning:       thinkingToggleReasoning,
	errorClass: func(e *ccAPIError) (ccErrorClass, bool) {
		if e.StatusCode == 400 && strings.Contains(strings.ToLower(e.Message+" "+e.Body), "content exists risk") {
			return ccErrorPolicy, true
		}
		return 0, false
	},
}
