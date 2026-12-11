package llms

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"time"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
)

// ccRecorder is a test Chat Completions server. Each request body is kept,
// and the handler for the nth request is responses[n] (the last one repeats).
type ccRecorder struct {
	mu        sync.Mutex
	bodies    []map[string]any
	headers   []http.Header
	responses []http.HandlerFunc
}

func (r *ccRecorder) handler(w http.ResponseWriter, req *http.Request) {
	data, _ := io.ReadAll(req.Body)
	var body map[string]any
	_ = json.Unmarshal(data, &body)
	r.mu.Lock()
	n := len(r.bodies)
	r.bodies = append(r.bodies, body)
	r.headers = append(r.headers, req.Header.Clone())
	h := r.responses[min(n, len(r.responses)-1)]
	r.mu.Unlock()
	h(w, req)
}

func (r *ccRecorder) body(n int) map[string]any {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.bodies[n]
}

func (r *ccRecorder) count() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return len(r.bodies)
}

func jsonResponse(status int, body string) http.HandlerFunc {
	return func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_, _ = io.WriteString(w, body)
	}
}

func sseResponse(events ...string) http.HandlerFunc {
	return func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		var b strings.Builder
		for _, e := range events {
			b.WriteString(e)
			b.WriteString("\n\n")
		}
		writeSSE(w, b.String())
	}
}

var _ = Describe("Chat Completions engine", func() {
	fastBackoff := WithRetryBackoff(BackoffFunc(func(int, time.Duration, bool) time.Duration {
		return time.Millisecond
	}))

	newModel := func(dialect *chatDialect, info ModelInfo, responses ...http.HandlerFunc) (*chatCompatModel, *ccRecorder) {
		rec := &ccRecorder{responses: responses}
		srv := httptest.NewServer(http.HandlerFunc(rec.handler))
		DeferCleanup(srv.Close)
		m := newChatCompatModel(discardLogger(), NewNoopMetrics(), chatCompatConfig{
			provider: "test-compat",
			baseURL:  srv.URL + "/v1/",
			dialect:  dialect,
			creds:    StaticCredentials("secret"),
		}, "m1", nil, fixedModelInfo(info))
		return m, rec
	}

	user := func(text string) GenerateOption {
		return WithMessages(NewMessage(RoleUser, NewTextPart(text)))
	}

	It("sends a request and reads a response with cached usage", func() {
		var got *TurnUsage
		m, rec := newModel(nil, ModelInfo{}, jsonResponse(200, `{"id":"r1","choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}],
			"usage":{"prompt_tokens":100,"completion_tokens":7,"prompt_cache_hit_tokens":60,"completion_tokens_details":{"reasoning_tokens":3}}}`))
		s, err := m.newSession(context.Background(), user("hi"), WithSystemPrompt("be brief"), WithMaxOutputTokens(50))
		Expect(err).NotTo(HaveOccurred())
		info, _, err := s.Step(context.Background())
		Expect(err).NotTo(HaveOccurred())
		got = &info.Output.Usage
		Expect(info.Output.Text).To(Equal("hello"))
		Expect(*got).To(Equal(TurnUsage{InputTokens: 40, OutputTokens: 7, CachedReadTokens: 60, ThinkingTokens: 3}))

		body := rec.body(0)
		Expect(body["model"]).To(Equal("m1"))
		Expect(body["max_tokens"]).To(BeNumerically("==", 50))
		Expect(body).NotTo(HaveKey("stream"))
		Expect(body["messages"]).To(Equal([]any{
			map[string]any{"role": "system", "content": "be brief"},
			map[string]any{"role": "user", "content": "hi"},
		}))
		Expect(rec.headers[0].Get("Authorization")).To(Equal("Bearer secret"))
	})

	It("streams text and reasoning, and asks for usage", func() {
		m, rec := newModel(deepseekDialect, ModelInfo{}, sseResponse(
			`: keep-alive`,
			`data: {"id":"r1","choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"think "}}]}`,
			`data: {"id":"r1","choices":[{"index":0,"delta":{"reasoning_content":"more"}}]}`,
			`data: {"id":"r1","choices":[{"index":0,"delta":{"content":"Hel"}}]}`,
			`data: {"id":"r1","choices":[{"index":0,"delta":{"content":"lo"},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":2}}`,
			`data: [DONE]`,
		))
		var text, thinking string
		result, err := m.GenerateContent(context.Background(), user("hi"),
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
		Expect(result).To(Equal(TextResult{Text: "Hello"}))
		Expect(text).To(Equal("Hello"))
		Expect(thinking).To(Equal("think more"))
		Expect(rec.body(0)["stream"]).To(BeTrue())
		Expect(rec.body(0)["stream_options"]).To(Equal(map[string]any{"include_usage": true}))
	})

	It("runs a tool loop and sends reasoning and tool results back", func() {
		m, rec := newModel(deepseekDialect, ModelInfo{},
			sseResponse(
				`data: {"choices":[{"index":0,"delta":{"reasoning_content":"need tool"}}]}`,
				`data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"lookup","arguments":""}}]}}]}`,
				`data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"x\":"}}]}}]}`,
				`data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"1}"}}]},"finish_reason":"tool_calls"}]}`,
				`data: [DONE]`,
			),
			sseResponse(
				`data: {"choices":[{"index":0,"delta":{"content":"done"},"finish_reason":"stop"}]}`,
				`data: [DONE]`,
			),
		)
		result, err := m.GenerateContent(context.Background(), user("go"),
			WithTools(NewToolDef[*condArgs, string](plainTool{name: "lookup"})),
			WithStreamingFunc(func(context.Context, StreamingEvent) error { return nil }))
		Expect(err).NotTo(HaveOccurred())
		Expect(result).To(Equal(TextResult{Text: "done"}))
		Expect(rec.count()).To(Equal(2))

		tools := rec.body(0)["tools"].([]any)
		Expect(tools).To(HaveLen(1))
		Expect(tools[0].(map[string]any)["function"].(map[string]any)["name"]).To(Equal("lookup"))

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

	It("replays thinking parts of a given transcript as reasoning_content", func() {
		m, rec := newModel(deepseekDialect, ModelInfo{}, jsonResponse(200, `{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}`))
		_, err := m.GenerateContent(context.Background(), WithMessages(
			NewMessage(RoleUser, NewTextPart("q")),
			NewMessage(RoleAssistant, NewThinkingPart("why", ""), NewTextPart("a")),
			NewMessage(RoleUser, NewTextPart("q2")),
		))
		Expect(err).NotTo(HaveOccurred())
		Expect(rec.body(0)["messages"].([]any)[1]).To(Equal(map[string]any{
			"role": "assistant", "content": "a", "reasoning_content": "why",
		}))
	})

	Describe("structured output", func() {
		type answer struct {
			Value int `json:"value"`
		}

		It("sends a strict json_schema in the generic dialect", func() {
			m, rec := newModel(nil, ModelInfo{}, jsonResponse(200, `{"choices":[{"message":{"content":"{\"value\":4}"},"finish_reason":"stop"}]}`))
			result, err := m.GenerateContent(context.Background(), user("2+2"), WithResponseSchema[answer]())
			Expect(err).NotTo(HaveOccurred())
			Expect(result.(StructuredResult[answer]).Data.Value).To(Equal(4))
			format := rec.body(0)["response_format"].(map[string]any)
			Expect(format["type"]).To(Equal("json_schema"))
			Expect(format["json_schema"].(map[string]any)["strict"]).To(BeTrue())
		})

		It("sends json_object and the schema in the system prompt for DeepSeek", func() {
			m, rec := newModel(deepseekDialect, ModelInfo{}, jsonResponse(200, `{"choices":[{"message":{"content":"{\"value\":4}"},"finish_reason":"stop"}]}`))
			result, err := m.GenerateContent(context.Background(), user("2+2"), WithSystemPrompt("math"), WithResponseSchema[answer]())
			Expect(err).NotTo(HaveOccurred())
			Expect(result.(StructuredResult[answer]).Data.Value).To(Equal(4))
			Expect(rec.body(0)["response_format"]).To(Equal(map[string]any{"type": "json_object"}))
			system := rec.body(0)["messages"].([]any)[0].(map[string]any)
			Expect(system["role"]).To(Equal("system"))
			Expect(system["content"]).To(HavePrefix("math\n\n" + jsonObjectInstruction))
			Expect(system["content"]).To(ContainSubstring(`"value"`))
		})
	})

	Describe("reasoning", func() {
		reasoningInfo := ModelInfo{Caps: Capabilities{Reasoning: true, ReasoningEfforts: []Effort{EffortLow, EffortHigh, EffortMax}}}
		ok := jsonResponse(200, `{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}`)

		It("turns DeepSeek thinking off", func() {
			m, rec := newModel(deepseekDialect, reasoningInfo, ok)
			_, err := m.GenerateContent(context.Background(), user("hi"), WithReasoning(ReasoningOff))
			Expect(err).NotTo(HaveOccurred())
			Expect(rec.body(0)["thinking"]).To(Equal(map[string]any{"type": "disabled"}))
			Expect(rec.body(0)).NotTo(HaveKey("reasoning_effort"))
		})

		It("sends DeepSeek thinking with an effort the model accepts", func() {
			m, rec := newModel(deepseekDialect, reasoningInfo, ok)
			_, err := m.GenerateContent(context.Background(), user("hi"), WithReasoningEffort(EffortMedium))
			Expect(err).NotTo(HaveOccurred())
			Expect(rec.body(0)["thinking"]).To(Equal(map[string]any{"type": "enabled"}))
			Expect(rec.body(0)["reasoning_effort"]).To(BeElementOf("low", "high"))
		})

		It("sends reasoning_effort in the generic dialect", func() {
			m, rec := newModel(nil, ModelInfo{Caps: Capabilities{Reasoning: true, ReasoningEfforts: []Effort{EffortNone, EffortLow, EffortHigh}}}, ok)
			_, err := m.GenerateContent(context.Background(), user("hi"), WithReasoning(ReasoningOff))
			Expect(err).NotTo(HaveOccurred())
			Expect(rec.body(0)["reasoning_effort"]).To(Equal("none"))
			Expect(rec.body(0)).NotTo(HaveKey("thinking"))
		})
	})

	Describe("errors", func() {
		It("retries a rate limit and then succeeds", func() {
			m, rec := newModel(nil, ModelInfo{},
				jsonResponse(429, `{"error":{"message":"slow down","code":"rate_limit_exceeded"}}`),
				jsonResponse(200, `{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}`))
			result, err := m.GenerateContent(context.Background(), user("hi"), fastBackoff)
			Expect(err).NotTo(HaveOccurred())
			Expect(result).To(Equal(TextResult{Text: "ok"}))
			Expect(rec.count()).To(Equal(2))
		})

		It("gives an UnavailableError when the retries run out", func() {
			m, _ := newModel(nil, ModelInfo{}, func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Retry-After", "2")
				w.WriteHeader(503)
			})
			_, err := m.GenerateContent(context.Background(), user("hi"), fastBackoff, WithMaxRetries(1))
			var ue *UnavailableError
			Expect(errors.As(err, &ue)).To(BeTrue())
			Expect(ue.StatusCode).To(Equal(503))
			Expect(ue.Attempts).To(Equal(2))
			Expect(ue.HasRetryAfter).To(BeTrue())
			Expect(ue.Provider).To(Equal("test-compat"))
		})

		It("gives an InvalidRequestError with the provider's code and message", func() {
			m, _ := newModel(nil, ModelInfo{}, jsonResponse(400, `{"error":{"message":"bad field","code":1214,"param":"tools"}}`))
			_, err := m.GenerateContent(context.Background(), user("hi"))
			var ie *InvalidRequestError
			Expect(errors.As(err, &ie)).To(BeTrue())
			Expect(ie.Code).To(Equal("1214"))
			Expect(ie.Param).To(Equal("tools"))
			Expect(ie.Message).To(Equal("bad field"))
		})

		It("reads a validation error with a detail field", func() {
			m, _ := newModel(nil, ModelInfo{}, jsonResponse(422, `{"detail":[{"loc":["body","x"],"msg":"Extra inputs are not permitted"}]}`))
			_, err := m.GenerateContent(context.Background(), user("hi"))
			var ie *InvalidRequestError
			Expect(errors.As(err, &ie)).To(BeTrue())
			Expect(ie.StatusCode).To(Equal(422))
			Expect(ie.Message).To(ContainSubstring("Extra inputs are not permitted"))
		})

		It("reports a DeepSeek input block as a content policy error", func() {
			m, _ := newModel(deepseekDialect, ModelInfo{}, jsonResponse(400, `{"error":{"message":"Content Exists Risk","type":"invalid_request_error"}}`))
			_, err := m.GenerateContent(context.Background(), user("hi"))
			Expect(IsContentPolicy(err)).To(BeTrue())
		})

		It("reports a content_filter finish as a content policy error", func() {
			m, _ := newModel(nil, ModelInfo{}, jsonResponse(200, `{"choices":[{"message":{"content":""},"finish_reason":"content_filter"}]}`))
			_, err := m.GenerateContent(context.Background(), user("hi"))
			var pe *ContentPolicyError
			Expect(errors.As(err, &pe)).To(BeTrue())
			Expect(pe.Code).To(Equal("content_filter"))
		})

		It("retries a stream that ends without a finish reason", func() {
			m, rec := newModel(nil, ModelInfo{},
				sseResponse(`data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}`),
				sseResponse(`data: {"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}`, `data: [DONE]`))
			result, err := m.GenerateContent(context.Background(), user("hi"), fastBackoff,
				WithStreamingFunc(func(context.Context, StreamingEvent) error { return nil }))
			Expect(err).NotTo(HaveOccurred())
			Expect(result).To(Equal(TextResult{Text: "ok"}))
			Expect(rec.count()).To(Equal(2))
		})

		It("retries an overload error sent inside the stream before output", func() {
			m, rec := newModel(nil, ModelInfo{},
				sseResponse(`data: {"choices":[],"error":{"message":"busy, please retry","type":"api_error"}}`),
				sseResponse(`data: {"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}`, `data: [DONE]`))
			result, err := m.GenerateContent(context.Background(), user("hi"), fastBackoff,
				WithStreamingFunc(func(context.Context, StreamingEvent) error { return nil }))
			Expect(err).NotTo(HaveOccurred())
			Expect(result).To(Equal(TextResult{Text: "ok"}))
			Expect(rec.count()).To(Equal(2))
		})

		It("does not retry after output reached the caller", func() {
			m, rec := newModel(nil, ModelInfo{},
				sseResponse(`data: {"choices":[{"index":0,"delta":{"content":"par"}}]}`, `data: {"choices":[],"error":{"message":"busy","type":"api_error"}}`))
			_, err := m.GenerateContent(context.Background(), user("hi"), fastBackoff,
				WithStreamingFunc(func(context.Context, StreamingEvent) error { return nil }))
			Expect(errors.Is(err, ErrStreamingPartialOutput)).To(BeTrue())
			var ue *UnavailableError
			Expect(errors.As(err, &ue)).To(BeTrue())
			Expect(ue.PartialOutput).To(BeTrue())
			Expect(rec.count()).To(Equal(1))
		})
	})
})

var _ = Describe("Chat Completions engine edge cases", func() {
	fastBackoff := WithRetryBackoff(BackoffFunc(func(int, time.Duration, bool) time.Duration {
		return time.Millisecond
	}))
	noop := WithStreamingFunc(func(context.Context, StreamingEvent) error { return nil })

	newModel := func(responses ...http.HandlerFunc) (*chatCompatModel, *ccRecorder) {
		rec := &ccRecorder{responses: responses}
		srv := httptest.NewServer(http.HandlerFunc(rec.handler))
		DeferCleanup(srv.Close)
		m := newChatCompatModel(discardLogger(), NewNoopMetrics(), chatCompatConfig{
			provider: "test-compat",
			baseURL:  srv.URL,
			creds:    StaticCredentials("secret"),
		}, "m1", nil, fixedModelInfo(ModelInfo{}))
		return m, rec
	}
	user := WithMessages(NewMessage(RoleUser, NewTextPart("hi")))

	It("keeps a last chunk that has no blank line before [DONE]", func() {
		m, _ := newModel(func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			writeSSE(w, "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"length\"}],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":1}}\ndata: [DONE]\n\n")
		})
		s, err := m.newSession(context.Background(), user, noop)
		Expect(err).NotTo(HaveOccurred())
		info, _, err := s.Step(context.Background())
		Expect(err).NotTo(HaveOccurred())
		Expect(info.Output.StopReason).To(Equal(StopReasonMaxTokens))
		Expect(info.Output.Usage.OutputTokens).To(Equal(int64(1)))
	})

	It("retries a connection that closes in the middle of a chunk", func() {
		m, rec := newModel(
			func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				w.Header().Set("Content-Length", "1000")
				_, _ = io.WriteString(w, "data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"}}]}\n\n")
			},
			sseResponse(`data: {"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}`, `data: [DONE]`))
		result, err := m.GenerateContent(context.Background(), user, noop, fastBackoff)
		Expect(err).NotTo(HaveOccurred())
		Expect(result).To(Equal(TextResult{Text: "ok"}))
		Expect(rec.count()).To(Equal(2))
	})

	It("retries an error in the stream that has an HTTP status as its code", func() {
		m, rec := newModel(
			sseResponse(`data: {"error":{"message":"busy","code":503}}`),
			sseResponse(`data: {"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}`, `data: [DONE]`))
		result, err := m.GenerateContent(context.Background(), user, noop, fastBackoff)
		Expect(err).NotTo(HaveOccurred())
		Expect(result).To(Equal(TextResult{Text: "ok"}))
		Expect(rec.count()).To(Equal(2))
	})

	Describe("streamed tool calls", func() {
		calls := func(events ...string) []ToolCall {
			m, _ := newModel(sseResponse(append(events, `data: [DONE]`)...))
			s, err := m.newSession(context.Background(), user, noop,
				WithTools(NewToolDef[*condArgs, string](plainTool{name: "a"}), NewToolDef[*condArgs, string](plainTool{name: "b"})))
			Expect(err).NotTo(HaveOccurred())
			plan, _, err := s.StepPlan(context.Background())
			Expect(err).NotTo(HaveOccurred())
			return plan.ToolCalls
		}

		It("separates calls that share index 0 but have other IDs", func() {
			got := calls(
				`data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"a","arguments":"{}"}}]}}]}`,
				`data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c2","function":{"name":"b","arguments":"{\"x\":1}"}}]},"finish_reason":"tool_calls"}]}`,
			)
			Expect(got).To(Equal([]ToolCall{
				{ID: "c1", Name: "a", Arguments: "{}"},
				{ID: "c2", Name: "b", Arguments: `{"x":1}`},
			}))
		})

		It("continues a call that repeats its ID without an index", func() {
			got := calls(
				`data: {"choices":[{"index":0,"delta":{"tool_calls":[{"id":"c1","function":{"name":"a","arguments":"{\"x\":"}}]}}]}`,
				`data: {"choices":[{"index":0,"delta":{"tool_calls":[{"id":"c1","function":{"arguments":"1}"}}]},"finish_reason":"tool_calls"}]}`,
			)
			Expect(got).To(Equal([]ToolCall{{ID: "c1", Name: "a", Arguments: `{"x":1}`}}))
		})

		It("gives an ID and empty JSON arguments to a call without them", func() {
			got := calls(
				`data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"a"}}]},"finish_reason":"tool_calls"}]}`,
			)
			Expect(got).To(HaveLen(1))
			Expect(got[0].ID).NotTo(BeEmpty())
			Expect(got[0].Arguments).To(Equal("{}"))
		})
	})
})

var _ = Describe("Chat Completions wire format", func() {
	It("splits content chunks into text and thinking", func() {
		var msg ccRespMessage
		Expect(json.Unmarshal([]byte(`{"content":[{"type":"thinking","thinking":[{"type":"text","text":"hmm"}]},{"type":"text","text":"answer"}]}`), &msg)).To(Succeed())
		Expect(msg.Text).To(Equal("answer"))
		Expect(msg.Thinking).To(Equal("hmm"))
	})

	It("accepts tool call arguments as an object", func() {
		var call ccToolCall
		Expect(json.Unmarshal([]byte(`{"id":"c","function":{"name":"f","arguments":{"a":1}}}`), &call)).To(Succeed())
		Expect(call.Function.Arguments).To(Equal(`{"a":1}`))
	})

	It("writes extra fields at the top level of a request", func() {
		req := ccRequest{Model: "m"}
		req.setExtra("thinking", map[string]string{"type": "enabled"})
		req.setExtra("model", "ignored")
		data, err := json.Marshal(req)
		Expect(err).NotTo(HaveOccurred())
		Expect(string(data)).To(MatchJSON(`{"model":"m","messages":null,"thinking":{"type":"enabled"}}`))
	})
})
