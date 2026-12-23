package llms

import (
	"crypto/sha256"
)

// mistralDialect is the dialect of the Mistral API (docs.mistral.ai and its
// OpenAPI spec, checked 2026-12):
//   - Request objects have additionalProperties false: an unknown field
//     gives status 422. Thus stream_options and reasoning_content are never
//     sent. The usage arrives in the last stream chunk without
//     stream_options. Some models (Mistral 5 Nano) also give the reasoning
//     token count, which the OpenAPI spec does not list.
//   - Reasoning: reasoning_effort, with the values that each model accepts
//     (Small 4 and Medium 3.5: none or high; Large 4: low, medium or high,
//     and it always reasons). effortReasoning fits this.
//   - Reasoning output: "thinking" chunks in an array content, each with an
//     optional signature. In a stream, delta.content is first an array with
//     thinking chunks and then plain strings. Assistant messages must be
//     sent back with their thinking chunks and signatures unchanged.
//   - Tool messages take the tool name.
//   - Tool call IDs that Mistral makes have 9 letters and digits. IDs of
//     another form (from a transcript of another provider) are changed to
//     a deterministic ID of that form.
//   - Structured output: json_schema with strict.
//   - PDFs are document_url chunks with a data URL and a document_name.
//     Images are image_url chunks.
//   - Temperature is from 0 to 1.5.
//   - Errors: {"object":"error","message","type","param","code"} or
//     {"detail":...}. Status 429 and 500 to 504 can be retried. Finish
//     reasons are stop, length, model_length, error and tool_calls. The
//     generic classifiers handle these.
var mistralDialect = &chatDialect{
	structured:       ccStructuredJSONSchema,
	toolMessageName:  true,
	toolCallID:       mistralToolCallID,
	reasoning:        effortReasoning,
	prepare:          mistralPrepare,
	userPart:         mistralUserPart,
	assistantMessage: mistralAssistantMessage,
}

// mistralMaxTemperature is the highest temperature that Mistral accepts.
const mistralMaxTemperature = 1.5

func mistralPrepare(req *ccRequest, _ *generateContentOptions, _ ModelInfo) {
	if req.Temperature != nil && *req.Temperature > mistralMaxTemperature {
		t := mistralMaxTemperature
		req.Temperature = &t
	}
}

// mistralUserPart sends a PDF as a document_url chunk. Other parts use the
// generic conversion.
func mistralUserPart(part MessagePart) (ccContentPart, bool, error) {
	p, ok := part.(*BinaryPart)
	if !ok || partModality(p) != "pdf" {
		return ccContentPart{}, false, nil
	}
	return ccContentPart{
		Type:         "document_url",
		DocumentURL:  dataURL(p),
		DocumentName: partFilename(p),
	}, true, nil
}

// mistralThinkChunk is a thinking chunk of an assistant message.
type mistralThinkChunk struct {
	Type      string          `json:"type"`
	Thinking  []ccContentPart `json:"thinking"`
	Signature string          `json:"signature,omitempty"`
}

// mistralAssistantMessage sends the reasoning back as thinking chunks. The
// chunks keep their order, their limits and their signatures. A message
// without reasoning has the generic form.
func mistralAssistantMessage(content []ccSegment, calls []ccToolCall) ccMessage {
	msg := ccMessage{Role: "assistant", ToolCalls: calls}
	if len(thinkingBlocks(content)) == 0 {
		if text := segmentText(content); text != "" || len(calls) == 0 {
			msg.Content = text
		}
		return msg
	}
	chunks := make([]any, 0, len(content))
	for _, segment := range content {
		if segment.Kind == ccSegmentText {
			if segment.Text != "" {
				chunks = append(chunks, ccContentPart{Type: "text", Text: segment.Text})
			}
			continue
		}
		// The thinking field is required, also when it has no text.
		chunk := mistralThinkChunk{Type: "thinking", Thinking: []ccContentPart{}, Signature: segment.Signature}
		if segment.Text != "" {
			chunk.Thinking = append(chunk.Thinking, ccContentPart{Type: "text", Text: segment.Text})
		}
		chunks = append(chunks, chunk)
	}
	msg.Content = chunks
	return msg
}

// mistralIDLength is the length of the tool call IDs that Mistral makes.
const mistralIDLength = 9

const mistralIDAlphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

// mistralToolCallID returns id when it has the Mistral form: 9 letters and
// digits. Other IDs give a 9-character ID made from a hash of id, so the
// same ID always gives the same result.
func mistralToolCallID(id string) string {
	if isMistralToolCallID(id) {
		return id
	}
	sum := sha256.Sum256([]byte(id))
	out := make([]byte, mistralIDLength)
	for i := range out {
		out[i] = mistralIDAlphabet[int(sum[i])%len(mistralIDAlphabet)]
	}
	return string(out)
}

func isMistralToolCallID(id string) bool {
	if len(id) != mistralIDLength {
		return false
	}
	for i := range len(id) {
		c := id[i]
		if (c < 'a' || c > 'z') && (c < 'A' || c > 'Z') && (c < '0' || c > '9') {
			return false
		}
	}
	return true
}
