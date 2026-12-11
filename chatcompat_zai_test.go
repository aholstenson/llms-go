package llms

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"time"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
)

var _ = Describe("Z.ai dialect", func() {
	fastBackoff := WithRetryBackoff(BackoffFunc(func(int, time.Duration, bool) time.Duration {
		return time.Millisecond
	}))
	ok := jsonResponse(200, `{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}`)
	okStream := sseResponse(
		`data: {"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":1}}`,
		`data: [DONE]`,
	)
	noop := WithStreamingFunc(func(context.Context, StreamingEvent) error { return nil })
	lookup := WithTools(NewToolDef[*condArgs, string](plainTool{name: "lookup"}))

	newModel := func(info ModelInfo, responses ...http.HandlerFunc) (*chatCompatModel, *ccRecorder) {
		rec := &ccRecorder{responses: responses}
		srv := httptest.NewServer(http.HandlerFunc(rec.handler))
		DeferCleanup(srv.Close)
		m := newChatCompatModel(discardLogger(), NewNoopMetrics(), chatCompatConfig{
			provider: "zai",
			baseURL:  srv.URL + "/api/paas/v4",
			dialect:  zaiDialect,
			creds:    StaticCredentials("secret"),
		}, "glm-5.4", nil, fixedModelInfo(info))
		return m, rec
	}

	user := func(text string) GenerateOption {
		return WithMessages(NewMessage(RoleUser, NewTextPart(text)))
	}

	Describe("reasoning", func() {
		toggleInfo := ModelInfo{Caps: Capabilities{Reasoning: true, Temperature: true}}
		mandatoryInfo := ModelInfo{Caps: Capabilities{
			Reasoning:          true,
			ReasoningMandatory: true,
			ReasoningEfforts:   []Effort{EffortLow, EffortHigh, EffortMax},
		}}

		It("turns thinking off", func() {
			m, rec := newModel(toggleInfo, ok)
			_, err := m.GenerateContent(context.Background(), user("hi"), WithReasoning(ReasoningOff))
			Expect(err).NotTo(HaveOccurred())
			Expect(rec.body(0)["thinking"]).To(Equal(map[string]any{"type": "disabled"}))
			Expect(rec.body(0)).NotTo(HaveKey("reasoning_effort"))
		})

		It("sends the lowest effort when the model cannot turn thinking off", func() {
			m, rec := newModel(mandatoryInfo, ok)
			_, err := m.GenerateContent(context.Background(), user("hi"), WithReasoning(ReasoningOff))
			Expect(err).NotTo(HaveOccurred())
			Expect(rec.body(0)["thinking"]).To(Equal(map[string]any{"type": "enabled"}))
			Expect(rec.body(0)["reasoning_effort"]).To(Equal("low"))
		})

		It("sends thinking with an effort the model accepts", func() {
			m, rec := newModel(mandatoryInfo, ok)
			_, err := m.GenerateContent(context.Background(), user("hi"), WithReasoningEffort(EffortMedium))
			Expect(err).NotTo(HaveOccurred())
			Expect(rec.body(0)["thinking"]).To(Equal(map[string]any{"type": "enabled"}))
			Expect(rec.body(0)["reasoning_effort"]).To(BeElementOf("low", "high"))
		})

		It("clamps the temperature to 1", func() {
			m, rec := newModel(toggleInfo, ok)
			_, err := m.GenerateContent(context.Background(), user("hi"), WithTemperature(1.5))
			Expect(err).NotTo(HaveOccurred())
			Expect(rec.body(0)["temperature"]).To(BeNumerically("==", 1))
		})
	})

	It("runs a streamed tool loop and sends reasoning_content back", func() {
		m, rec := newModel(ModelInfo{},
			sseResponse(
				`data: {"choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"need tool"}}]}`,
				`data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{\"x\":"}}]}}]}`,
				`data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"1}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":5,"completion_tokens":4}}`,
				`data: [DONE]`,
			),
			okStream,
		)
		result, err := m.GenerateContent(context.Background(), user("go"), lookup, noop)
		Expect(err).NotTo(HaveOccurred())
		Expect(result).To(Equal(TextResult{Text: "ok"}))
		Expect(rec.count()).To(Equal(2))

		for i := range 2 {
			Expect(rec.body(i)["stream"]).To(BeTrue())
			Expect(rec.body(i)["tool_stream"]).To(BeTrue())
			Expect(rec.body(i)).NotTo(HaveKey("stream_options"))
			Expect(rec.body(i)).NotTo(HaveKey("tool_choice"))
		}

		messages := rec.body(1)["messages"].([]any)
		Expect(messages).To(HaveLen(3))
		Expect(messages[1]).To(Equal(map[string]any{
			"role":              "assistant",
			"reasoning_content": "need tool",
			"tool_calls": []any{map[string]any{
				"id": "call_1", "type": "function",
				"function": map[string]any{"name": "lookup", "arguments": `{"x":1}`},
			}},
		}))
		Expect(messages[2]).To(Equal(map[string]any{"role": "tool", "tool_call_id": "call_1", "content": "lookup"}))
	})

	Describe("tool_stream", func() {
		It("is not sent on a streaming request without tools", func() {
			m, rec := newModel(ModelInfo{}, okStream)
			_, err := m.GenerateContent(context.Background(), user("hi"), noop)
			Expect(err).NotTo(HaveOccurred())
			Expect(rec.body(0)["stream"]).To(BeTrue())
			Expect(rec.body(0)).NotTo(HaveKey("tool_stream"))
			Expect(rec.body(0)).NotTo(HaveKey("stream_options"))
		})

		It("is not sent on a request without streaming", func() {
			m, rec := newModel(ModelInfo{}, ok)
			_, err := m.GenerateContent(context.Background(), user("hi"), lookup)
			Expect(err).NotTo(HaveOccurred())
			Expect(rec.body(0)).To(HaveKey("tools"))
			Expect(rec.body(0)).NotTo(HaveKey("tool_stream"))
			Expect(rec.body(0)).NotTo(HaveKey("stream"))
		})
	})

	It("sends json_object and the schema in the system prompt", func() {
		type answer struct {
			Value int `json:"value"`
		}
		m, rec := newModel(ModelInfo{}, jsonResponse(200, `{"choices":[{"message":{"content":"{\"value\":4}"},"finish_reason":"stop"}]}`))
		result, err := m.GenerateContent(context.Background(), user("2+2"), WithSystemPrompt("math"), WithResponseSchema[answer]())
		Expect(err).NotTo(HaveOccurred())
		Expect(result.(StructuredResult[answer]).Data.Value).To(Equal(4))
		Expect(rec.body(0)["response_format"]).To(Equal(map[string]any{"type": "json_object"}))
		system := rec.body(0)["messages"].([]any)[0].(map[string]any)
		Expect(system["content"]).To(HavePrefix("math\n\n" + jsonObjectInstruction))
		Expect(system["content"]).To(ContainSubstring(`"value"`))
	})

	Describe("errors", func() {
		It("reports code 1301 as a content policy error", func() {
			m, rec := newModel(ModelInfo{}, jsonResponse(400, `{"error":{"code":"1301","message":"unsafe content"}}`))
			_, err := m.GenerateContent(context.Background(), user("hi"), fastBackoff)
			Expect(IsContentPolicy(err)).To(BeTrue())
			var pe *ContentPolicyError
			Expect(errors.As(err, &pe)).To(BeTrue())
			Expect(pe.Code).To(Equal("1301"))
			Expect(pe.Provider).To(Equal("zai"))
			Expect(rec.count()).To(Equal(1))
		})

		It("reports a numeric code 1301 inside a stream as a content policy error", func() {
			m, _ := newModel(ModelInfo{}, sseResponse(`data: {"choices":[],"error":{"code":1301,"message":"unsafe content"}}`))
			_, err := m.GenerateContent(context.Background(), user("hi"), fastBackoff, noop)
			Expect(IsContentPolicy(err)).To(BeTrue())
		})

		It("retries a rate limit (1302)", func() {
			m, rec := newModel(ModelInfo{},
				jsonResponse(429, `{"error":{"code":"1302","message":"Rate limit reached for requests"}}`),
				ok)
			result, err := m.GenerateContent(context.Background(), user("hi"), fastBackoff)
			Expect(err).NotTo(HaveOccurred())
			Expect(result).To(Equal(TextResult{Text: "ok"}))
			Expect(rec.count()).To(Equal(2))
		})

		It("retries a server error code inside a stream (1234)", func() {
			m, rec := newModel(ModelInfo{},
				sseResponse(`data: {"choices":[],"error":{"code":"1234","message":"Network error"}}`),
				okStream)
			result, err := m.GenerateContent(context.Background(), user("hi"), fastBackoff, noop)
			Expect(err).NotTo(HaveOccurred())
			Expect(result).To(Equal(TextResult{Text: "ok"}))
			Expect(rec.count()).To(Equal(2))
		})

		It("does not retry an empty balance (1113 with status 429)", func() {
			m, rec := newModel(ModelInfo{}, jsonResponse(429, `{"error":{"code":1113,"message":"Insufficient balance"}}`))
			_, err := m.GenerateContent(context.Background(), user("hi"), fastBackoff)
			Expect(err).To(HaveOccurred())
			Expect(err.Error()).To(ContainSubstring("1113"))
			Expect(IsUnavailable(err)).To(BeFalse())
			Expect(IsRetryable(err)).To(BeFalse())
			Expect(rec.count()).To(Equal(1))
		})

		It("does not retry a plan usage limit (1310 with status 429)", func() {
			m, rec := newModel(ModelInfo{}, jsonResponse(429, `{"error":{"code":"1310","message":"Weekly/Monthly Limit Exhausted"}}`))
			_, err := m.GenerateContent(context.Background(), user("hi"), fastBackoff)
			Expect(IsUnavailable(err)).To(BeFalse())
			Expect(rec.count()).To(Equal(1))
		})

		It("reports a sensitive finish as a content policy error", func() {
			m, rec := newModel(ModelInfo{}, jsonResponse(200, `{"choices":[{"message":{"content":""},"finish_reason":"sensitive"}]}`))
			_, err := m.GenerateContent(context.Background(), user("hi"), fastBackoff)
			var pe *ContentPolicyError
			Expect(errors.As(err, &pe)).To(BeTrue())
			Expect(pe.Code).To(Equal("sensitive"))
			Expect(rec.count()).To(Equal(1))
		})

		It("retries a network_error finish", func() {
			m, rec := newModel(ModelInfo{},
				sseResponse(
					`data: {"choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":"network_error"}]}`,
					`data: [DONE]`,
				),
				okStream)
			result, err := m.GenerateContent(context.Background(), user("hi"), fastBackoff, noop)
			Expect(err).NotTo(HaveOccurred())
			Expect(result).To(Equal(TextResult{Text: "ok"}))
			Expect(rec.count()).To(Equal(2))
		})

		It("reports model_context_window_exceeded as the length limit", func() {
			m, _ := newModel(ModelInfo{}, jsonResponse(200, `{"choices":[{"message":{"content":"par"},"finish_reason":"model_context_window_exceeded"}]}`))
			s, err := m.newSession(context.Background(), user("hi"))
			Expect(err).NotTo(HaveOccurred())
			info, _, err := s.Step(context.Background())
			Expect(err).NotTo(HaveOccurred())
			Expect(info.Output.StopReason).To(Equal(StopReasonMaxTokens))
		})
	})
})
