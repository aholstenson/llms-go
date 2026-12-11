package llms

import "strconv"

// zaiDialect is the dialect of the Z.ai API (docs.z.ai) and of the same API
// on open.bigmodel.cn (checked 2026-12):
//   - Reasoning: thinking {type: enabled|disabled} and reasoning_effort
//     (GLM-5.2 and later). GLM-5.3 and GLM-5.4 accept only low, high and
//     max, and refuse thinking "disabled". When the model metadata marks a
//     model as reasoning-mandatory, "off" sends the lowest effort instead.
//     Older models do not use reasoning_effort. The request schema is not
//     strict, so the field is sent to them too.
//   - Earlier reasoning_content must be sent back on assistant messages for
//     interleaved and preserved thinking.
//   - Structured output: only the json_object format. The schema goes in
//     the system prompt.
//   - tool_stream: true streams tool call arguments. It has an effect only
//     with stream: true, so it is sent only on streaming requests with tools.
//   - Usage comes in the last stream chunk without an option. The
//     international API does not document stream_options, so it is not sent.
//   - Temperature must be in the range 0 to 1.
//   - Errors have a numeric business code (as a string or a number) in
//     error.code. See zaiErrorClass.
//   - The finish reasons "sensitive", "network_error" and
//     "model_context_window_exceeded" mean content policy, a transient
//     failure and the length limit. genericFinishKind knows them.
//   - File parts take file.file_data as a data URL. The file object also
//     accepts filename, so the generic part conversion is correct.
var zaiDialect = &chatDialect{
	structured:      ccStructuredJSONObject,
	replayReasoning: true,
	reasoning:       thinkingToggleReasoning,
	prepare: func(req *ccRequest, _ *generateContentOptions, _ ModelInfo) {
		if req.Temperature != nil && *req.Temperature > zaiMaxTemperature {
			t := zaiMaxTemperature
			req.Temperature = &t
		}
	},
	prepareStream: func(req *ccRequest) {
		if len(req.Tools) > 0 {
			req.setExtra("tool_stream", true)
		}
	},
	errorClass: zaiErrorClass,
}

// zaiMaxTemperature is the highest temperature that Z.ai accepts.
const zaiMaxTemperature = 1.0

// zaiErrorClass classifies an error response by its Z.ai business code. The
// quota and balance codes come with status 429, but another attempt does
// not help, so they are not retried. Other codes use the generic
// classification.
func zaiErrorClass(e *ccAPIError) (ccErrorClass, bool) {
	code, err := strconv.Atoi(e.Code)
	if err != nil {
		return 0, false
	}
	switch {
	case code == 1301:
		// Unsafe or sensitive content in the input or the output.
		return ccErrorPolicy, true
	case code == 1302, code == 1305:
		// Rate limit and overload.
		return ccErrorUnavailable, true
	case code == 1200, code == 1230, code == 1234:
		// Server and network errors.
		return ccErrorUnavailable, true
	case code == 1113, code >= 1308 && code <= 1321:
		// No balance, or a usage limit of the plan.
		return ccErrorOther, true
	}
	return 0, false
}
