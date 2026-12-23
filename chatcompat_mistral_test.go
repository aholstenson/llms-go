package llms

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"regexp"
	"time"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
)

// collectKeys returns each map key in a decoded JSON value, at all depths.
func collectKeys(v any, keys map[string]bool) {
	switch t := v.(type) {
	case map[string]any:
		for k, inner := range t {
			keys[k] = true
			collectKeys(inner, keys)
		}
	case []any:
		for _, inner := range t {
			collectKeys(inner, keys)
		}
	}
}

// expectNoForbiddenFields checks that no request has a field that Mistral
// refuses.
func expectNoForbiddenFields(rec *ccRecorder) {
	for i := range rec.count() {
		keys := map[string]bool{}
		collectKeys(rec.body(i), keys)
		ExpectWithOffset(1, keys).NotTo(HaveKey("stream_options"), "request %d", i)
		ExpectWithOffset(1, keys).NotTo(HaveKey("reasoning_content"), "request %d", i)
	}
}

var _ = Describe("Mistral dialect", func() {
	mistralID := regexp.MustCompile(`^[a-zA-Z0-9]{9}$`)

	newModel := func(info ModelInfo, responses ...http.HandlerFunc) (*chatCompatModel, *ccRecorder) {
		rec := &ccRecorder{responses: responses}
		srv := httptest.NewServer(http.HandlerFunc(rec.handler))
		DeferCleanup(srv.Close)
		m := newChatCompatModel(discardLogger(), NewNoopMetrics(), chatCompatConfig{
			provider: "mistral",
			baseURL:  srv.URL + "/v1",
			dialect:  mistralDialect,
			creds:    StaticCredentials("secret"),
		}, "mistral-small-2603", nil, fixedModelInfo(info))
		return m, rec
	}

	user := func(text string) GenerateOption {
		return WithMessages(NewMessage(RoleUser, NewTextPart(text)))
	}

	ok := jsonResponse(200, `{"choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`)

	It("reads thinking chunks and their signature from a response", func() {
		m, rec := newModel(ModelInfo{}, jsonResponse(200, `{"choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","tool_calls":null,
			"content":[{"type":"thinking","thinking":[{"type":"text","text":"think"}],"signature":"sig-1"},{"type":"text","text":"answer"}]}}],
			"usage":{"prompt_tokens":10,"completion_tokens":4,"prompt_tokens_details":{"cached_tokens":2}}}`))
		s, err := m.newSession(context.Background(), user("hi"))
		Expect(err).NotTo(HaveOccurred())
		info, _, err := s.Step(context.Background())
		Expect(err).NotTo(HaveOccurred())
		Expect(info.Output.Text).To(Equal("answer"))
		Expect(info.Output.Thinking).To(Equal([]ThinkingBlock{{Text: "think", Signature: "sig-1"}}))
		Expect(info.Output.Usage).To(Equal(TurnUsage{InputTokens: 8, OutputTokens: 4, CachedReadTokens: 2}))
		expectNoForbiddenFields(rec)
	})

	It("streams thinking chunks and then plain text", func() {
		m, rec := newModel(ModelInfo{}, sseResponse(
			`data: {"id":"r1","choices":[{"index":0,"delta":{"role":"assistant","content":[{"type":"thinking","thinking":[{"type":"text","text":"think "}]}]}}]}`,
			`data: {"id":"r1","choices":[{"index":0,"delta":{"content":[{"type":"thinking","thinking":[{"type":"text","text":"more"}]}]}}]}`,
			`data: {"id":"r1","choices":[{"index":0,"delta":{"content":[{"type":"thinking","thinking":[],"signature":"sig-2"},{"type":"text","text":"Hel"}]}}]}`,
			`data: {"id":"r1","choices":[{"index":0,"delta":{"content":"lo"},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":3}}`,
			`data: [DONE]`,
		))
		var text, thinking string
		s, err := m.newSession(context.Background(), user("hi"),
			WithStreamingFunc(func(_ context.Context, evt StreamingEvent) error {
				switch e := evt.(type) {
				case StreamingEventTextChunk:
					text += e.Text
				case StreamingEventThinking:
					thinking += e.Text
				}
				return nil
			}))
		Expect(err).NotTo(HaveOccurred())
		info, _, err := s.Step(context.Background())
		Expect(err).NotTo(HaveOccurred())
		Expect(text).To(Equal("Hello"))
		Expect(thinking).To(Equal("think more"))
		Expect(info.Output.Text).To(Equal("Hello"))
		Expect(info.Output.Thinking).To(Equal([]ThinkingBlock{{Text: "think more", Signature: "sig-2"}}))
		Expect(info.Output.Usage).To(Equal(TurnUsage{InputTokens: 5, OutputTokens: 3}))
		Expect(rec.body(0)["stream"]).To(BeTrue())
		expectNoForbiddenFields(rec)
	})

	It("sends thinking chunks and the tool name back in a tool loop", func() {
		m, rec := newModel(ModelInfo{},
			jsonResponse(200, `{"choices":[{"index":0,"finish_reason":"tool_calls","message":{"role":"assistant",
				"content":[{"type":"thinking","thinking":[{"type":"text","text":"need tool"}],"signature":"sig-3"}],
				"tool_calls":[{"id":"D681PevKs","type":"function","function":{"name":"lookup","arguments":"{\"x\":1}"}}]}}]}`),
			ok,
		)
		result, err := m.GenerateContent(context.Background(), user("go"),
			WithTools(NewToolDef[*condArgs, string](plainTool{name: "lookup"})))
		Expect(err).NotTo(HaveOccurred())
		Expect(result).To(Equal(TextResult{Text: "ok"}))
		Expect(rec.count()).To(Equal(2))

		messages := rec.body(1)["messages"].([]any)
		Expect(messages).To(HaveLen(3))
		Expect(messages[1]).To(Equal(map[string]any{
			"role": "assistant",
			"content": []any{map[string]any{
				"type":      "thinking",
				"thinking":  []any{map[string]any{"type": "text", "text": "need tool"}},
				"signature": "sig-3",
			}},
			"tool_calls": []any{map[string]any{
				"id": "D681PevKs", "type": "function",
				"function": map[string]any{"name": "lookup", "arguments": `{"x":1}`},
			}},
		}))
		Expect(messages[2]).To(Equal(map[string]any{
			"role": "tool", "tool_call_id": "D681PevKs", "name": "lookup", "content": "lookup",
		}))
		expectNoForbiddenFields(rec)
	})

	It("sends more than one signed thinking chunk back unchanged", func() {
		think := func(text, signature string) map[string]any {
			return map[string]any{
				"type":      "thinking",
				"thinking":  []any{map[string]any{"type": "text", "text": text}},
				"signature": signature,
			}
		}
		content := []any{
			think("first", "sig-1"),
			think("second", "sig-2"),
			map[string]any{"type": "text", "text": "middle"},
			think("third", "sig-3"),
			map[string]any{"type": "thinking", "thinking": []any{}, "signature": "sig-4"},
			map[string]any{"type": "text", "text": "end"},
		}
		blocks := []ThinkingBlock{
			{Text: "first", Signature: "sig-1"},
			{Text: "second", Signature: "sig-2"},
			{Text: "third", Signature: "sig-3"},
			{Signature: "sig-4"},
		}
		call := `"tool_calls":[{"index":0,"id":"D681PevKs","type":"function","function":{"name":"lookup","arguments":"{}"}}]`
		encoded, err := json.Marshal(content)
		Expect(err).NotTo(HaveOccurred())

		By("reading a whole response")
		m, rec := newModel(ModelInfo{}, jsonResponse(200,
			`{"choices":[{"index":0,"finish_reason":"tool_calls","message":{"role":"assistant","content":`+string(encoded)+`,`+call+`}}]}`), ok)
		s, err := m.newSession(context.Background(), user("go"),
			WithTools(NewToolDef[*condArgs, string](plainTool{name: "lookup"})))
		Expect(err).NotTo(HaveOccurred())
		info, _, err := s.Step(context.Background())
		Expect(err).NotTo(HaveOccurred())
		Expect(info.Output.Text).To(Equal("middleend"))
		Expect(info.Output.Thinking).To(Equal(blocks))
		_, _, err = s.Step(context.Background())
		Expect(err).NotTo(HaveOccurred())
		Expect(rec.body(1)["messages"].([]any)[1]).To(HaveKeyWithValue("content", content))
		expectNoForbiddenFields(rec)

		By("reading a stream")
		delta := func(content string) string {
			return `data: {"id":"r1","choices":[{"index":0,"delta":{"content":` + content + `}}]}`
		}
		m, rec = newModel(ModelInfo{}, sseResponse(
			delta(`[{"type":"thinking","thinking":[{"type":"text","text":"fi"}]}]`),
			delta(`[{"type":"thinking","thinking":[{"type":"text","text":"rst"}],"signature":"sig-1"}]`),
			delta(`[{"type":"thinking","thinking":[{"type":"text","text":"second"}]}]`),
			delta(`[{"type":"thinking","thinking":[],"signature":"sig-2"}]`),
			delta(`"mid"`),
			delta(`"dle"`),
			delta(`[{"type":"thinking","thinking":[{"type":"text","text":"third"}],"signature":"sig-3"}]`),
			delta(`[{"type":"thinking","thinking":[],"signature":"sig-4"}]`),
			delta(`"end"`),
			`data: {"id":"r1","choices":[{"index":0,"delta":{`+call+`},"finish_reason":"tool_calls"}]}`,
			`data: [DONE]`,
		), sseResponse(
			`data: {"id":"r2","choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}`,
			`data: [DONE]`,
		))
		_, err = m.GenerateContent(context.Background(), user("go"),
			WithTools(NewToolDef[*condArgs, string](plainTool{name: "lookup"})),
			WithStreamingFunc(func(context.Context, StreamingEvent) error { return nil }))
		Expect(err).NotTo(HaveOccurred())
		Expect(rec.body(1)["messages"].([]any)[1]).To(HaveKeyWithValue("content", content))
		expectNoForbiddenFields(rec)
	})

	It("sends a transcript with thinking and text as content chunks", func() {
		m, rec := newModel(ModelInfo{}, ok)
		_, err := m.GenerateContent(context.Background(), WithMessages(
			NewMessage(RoleUser, NewTextPart("q")),
			NewMessage(RoleAssistant, NewThinkingPart("why", ""), NewTextPart("a")),
			NewMessage(RoleAssistant, NewTextPart("plain")),
			NewMessage(RoleUser, NewTextPart("q2")),
		))
		Expect(err).NotTo(HaveOccurred())
		messages := rec.body(0)["messages"].([]any)
		Expect(messages[1]).To(Equal(map[string]any{
			"role": "assistant",
			"content": []any{
				map[string]any{"type": "thinking", "thinking": []any{map[string]any{"type": "text", "text": "why"}}},
				map[string]any{"type": "text", "text": "a"},
			},
		}))
		Expect(messages[2]).To(Equal(map[string]any{"role": "assistant", "content": "plain"}))
		expectNoForbiddenFields(rec)
	})

	It("maps foreign tool call IDs to the Mistral form and keeps Mistral IDs", func() {
		m, rec := newModel(ModelInfo{}, ok)
		transcript := []*Message{
			NewMessage(RoleUser, NewTextPart("go")),
			NewMessage(RoleAssistant,
				NewToolCallPart("call_abc123def456", "lookup", `{}`),
				NewToolCallPart("toolu_01XYZ", "lookup", `{}`),
				NewToolCallPart("AbC123xyz", "lookup", `{}`)),
			NewMessage(RoleUser,
				NewToolResultPart("call_abc123def456", "lookup", "r1", ""),
				NewToolResultPart("toolu_01XYZ", "lookup", "r2", ""),
				NewToolResultPart("AbC123xyz", "lookup", "r3", "")),
		}
		_, err := m.GenerateContent(context.Background(), WithMessages(transcript...))
		Expect(err).NotTo(HaveOccurred())

		messages := rec.body(0)["messages"].([]any)
		Expect(messages).To(HaveLen(5))
		calls := messages[1].(map[string]any)["tool_calls"].([]any)
		Expect(calls).To(HaveLen(3))
		ids := make([]string, 3)
		for i, call := range calls {
			ids[i] = call.(map[string]any)["id"].(string)
			Expect(ids[i]).To(MatchRegexp(mistralID.String()))
			Expect(messages[2+i].(map[string]any)["tool_call_id"]).To(Equal(ids[i]))
			Expect(messages[2+i].(map[string]any)["name"]).To(Equal("lookup"))
		}
		Expect(ids[0]).NotTo(Equal(ids[1]))
		Expect(ids[0]).To(Equal(mistralToolCallID("call_abc123def456")))
		Expect(ids[2]).To(Equal("AbC123xyz"))

		// The transcript keeps its own IDs.
		Expect(transcript[1].Parts[0].(*ToolCallPart).ID).To(Equal("call_abc123def456"))
	})

	It("makes the same Mistral ID for the same foreign ID", func() {
		Expect(mistralToolCallID("call_1")).To(Equal(mistralToolCallID("call_1")))
		Expect(mistralToolCallID("call_1")).To(MatchRegexp(mistralID.String()))
		Expect(mistralToolCallID("call_1")).NotTo(Equal(mistralToolCallID("call_2")))
		Expect(mistralToolCallID("D681PevKs")).To(Equal("D681PevKs"))
		Expect(mistralToolCallID("D681PevK_")).NotTo(Equal("D681PevK_"))
	})

	It("sends a strict json_schema", func() {
		type answer struct {
			Value int `json:"value"`
		}
		m, rec := newModel(ModelInfo{}, jsonResponse(200, `{"choices":[{"message":{"content":"{\"value\":4}"},"finish_reason":"stop"}]}`))
		result, err := m.GenerateContent(context.Background(), user("2+2"), WithResponseSchema[answer]())
		Expect(err).NotTo(HaveOccurred())
		Expect(result.(StructuredResult[answer]).Data.Value).To(Equal(4))
		format := rec.body(0)["response_format"].(map[string]any)
		Expect(format["type"]).To(Equal("json_schema"))
		schema := format["json_schema"].(map[string]any)
		Expect(schema["strict"]).To(BeTrue())
		Expect(schema).To(HaveKey("schema"))
		Expect(schema).To(HaveKey("name"))
	})

	It("sends a PDF as a document_url chunk", func() {
		m, rec := newModel(ModelInfo{}, ok)
		pdf := NewBinaryPart("application/pdf", []byte("%PDF-1.4"))
		pdf.Name = "report.pdf"
		_, err := m.GenerateContent(context.Background(), WithMessages(
			NewMessage(RoleUser, NewTextPart("summarize"), pdf)))
		Expect(err).NotTo(HaveOccurred())
		content := rec.body(0)["messages"].([]any)[0].(map[string]any)["content"].([]any)
		Expect(content).To(Equal([]any{
			map[string]any{"type": "text", "text": "summarize"},
			map[string]any{
				"type":          "document_url",
				"document_url":  "data:application/pdf;base64,JVBERi0xLjQ=",
				"document_name": "report.pdf",
			},
		}))
	})

	It("turns reasoning off with effort none for a model that lists it", func() {
		m, rec := newModel(ModelInfo{Caps: Capabilities{Reasoning: true, ReasoningEfforts: []Effort{EffortNone, EffortHigh}}}, ok)
		_, err := m.GenerateContent(context.Background(), user("hi"), WithReasoning(ReasoningOff))
		Expect(err).NotTo(HaveOccurred())
		Expect(rec.body(0)["reasoning_effort"]).To(Equal("none"))
		Expect(rec.body(0)).NotTo(HaveKey("thinking"))
	})

	It("limits the temperature to 1.5", func() {
		m, rec := newModel(ModelInfo{}, ok)
		_, err := m.GenerateContent(context.Background(), user("hi"), WithTemperature(1.9))
		Expect(err).NotTo(HaveOccurred())
		Expect(rec.body(0)["temperature"]).To(BeNumerically("==", 1.5))
	})

	It("retries a rate limit error", func() {
		m, rec := newModel(ModelInfo{},
			jsonResponse(429, `{"object":"error","message":"Rate limit exceeded","type":"rate_limited","param":null,"code":"1300","raw_status_code":429}`),
			ok)
		result, err := m.GenerateContent(context.Background(), user("hi"),
			WithRetryBackoff(BackoffFunc(func(int, time.Duration, bool) time.Duration { return time.Millisecond })))
		Expect(err).NotTo(HaveOccurred())
		Expect(result).To(Equal(TextResult{Text: "ok"}))
		Expect(rec.count()).To(Equal(2))
	})

	It("gives an InvalidRequestError for a validation error", func() {
		m, _ := newModel(ModelInfo{}, jsonResponse(422, `{"detail":[{"type":"extra_forbidden","loc":["body","stream_options"],"msg":"Extra inputs are not permitted"}]}`))
		_, err := m.GenerateContent(context.Background(), user("hi"))
		var ie *InvalidRequestError
		Expect(errors.As(err, &ie)).To(BeTrue())
		Expect(ie.StatusCode).To(Equal(422))
		Expect(ie.Provider).To(Equal("mistral"))
		Expect(ie.Message).To(ContainSubstring("Extra inputs are not permitted"))
	})
})
