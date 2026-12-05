package llms

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"sync/atomic"

	"github.com/anthropics/anthropic-sdk-go/v2"
	anthropicoption "github.com/anthropics/anthropic-sdk-go/v2/option"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/revrost/go-openrouter"
	"google.golang.org/genai"
)

var _ = Describe("InvalidRequestError", func() {
	It("names the provider, the model, the param, the code and the message", func() {
		err := &InvalidRequestError{
			Provider:   "openai",
			Model:      "m",
			StatusCode: 400,
			Code:       "invalid_json_schema",
			Param:      "text.format.schema",
			Message:    "$ref cannot have keywords {'description'}",
		}
		Expect(err.Error()).To(Equal("invalid request (openai/m) (status 400) (param text.format.schema): invalid_json_schema: $ref cannot have keywords {'description'}"))
	})

	It("uses the cause when there is no code and no message", func() {
		err := &InvalidRequestError{Provider: "openrouter", StatusCode: 413, Cause: errors.New("too large")}
		Expect(err.Error()).To(Equal("invalid request (openrouter) (status 413): too large"))
	})

	It("is found in a wrapped error chain", func() {
		ie := &InvalidRequestError{Code: "invalid_json_schema"}
		Expect(IsInvalidRequest(errors.Join(errors.New("context"), ie))).To(BeTrue())
		Expect(IsInvalidRequest(errors.New("boom"))).To(BeFalse())
		Expect(IsInvalidRequest(nil)).To(BeFalse())
	})

	It("is not retryable", func() {
		Expect(IsRetryable(&InvalidRequestError{StatusCode: 400})).To(BeFalse())
	})

	DescribeTable("accepts only the status codes of a refused request",
		func(code int, expected bool) {
			Expect(isInvalidRequestStatusCode(code)).To(Equal(expected))
		},
		Entry("400", 400, true),
		Entry("413", 413, true),
		Entry("422", 422, true),
		Entry("401", 401, false),
		Entry("403", 403, false),
		Entry("404", 404, false),
		Entry("429", 429, false),
		Entry("500", 500, false),
	)
})

// sendStatus answers every request with status and a JSON body, and counts
// the requests.
func sendStatus(requests *int32, status int, body string) http.HandlerFunc {
	return func(w http.ResponseWriter, _ *http.Request) {
		atomic.AddInt32(requests, 1)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_, _ = w.Write([]byte(body))
	}
}

var _ = Describe("Provider invalid request errors", func() {
	userMessage := WithMessages(NewMessage(RoleUser, NewTextPart("hi")))
	stream := WithStreamingFunc(func(context.Context, StreamingEvent) error { return nil })
	testInfo := fixedModelInfo(ModelInfo{Caps: Capabilities{Temperature: true, ToolCall: true}})

	It("reports an OpenAI 400 with its code, param and message", func() {
		var requests int32
		srv := httptest.NewServer(sendStatus(&requests, http.StatusBadRequest,
			`{"error":{"message":"Invalid schema for response_format 'answer': $ref cannot have keywords {'description'}.","type":"invalid_request_error","param":"text.format.schema","code":"invalid_json_schema"}}`))
		DeferCleanup(srv.Close)
		m := &openaiModel{
			logger:     discardLogger(),
			metrics:    NewNoopMetrics(),
			client:     openai.NewClient(option.WithBaseURL(srv.URL+"/"), option.WithAPIKey("test")),
			model:      "m",
			statsModel: "openai/m",
			info:       testInfo,
		}

		_, err := m.GenerateContent(context.Background(), userMessage, stream)
		Expect(requests).To(Equal(int32(1)))

		var ie *InvalidRequestError
		Expect(errors.As(err, &ie)).To(BeTrue())
		Expect(ie.Provider).To(Equal("openai"))
		Expect(ie.Model).To(Equal("m"))
		Expect(ie.StatusCode).To(Equal(400))
		Expect(ie.Code).To(Equal("invalid_json_schema"))
		Expect(ie.Param).To(Equal("text.format.schema"))
		Expect(ie.Message).To(ContainSubstring("$ref cannot have keywords"))
		Expect(err.Error()).To(ContainSubstring("invalid_json_schema: Invalid schema"))
		Expect(IsContentPolicy(err)).To(BeFalse())
		Expect(IsUnavailable(err)).To(BeFalse())
	})

	It("keeps an OpenAI 400 with a policy code as a content policy block", func() {
		var requests int32
		srv := httptest.NewServer(sendStatus(&requests, http.StatusBadRequest,
			`{"error":{"message":"flagged","type":"invalid_request_error","param":null,"code":"cyber_policy"}}`))
		DeferCleanup(srv.Close)
		m := &openaiModel{
			logger:     discardLogger(),
			metrics:    NewNoopMetrics(),
			client:     openai.NewClient(option.WithBaseURL(srv.URL+"/"), option.WithAPIKey("test")),
			model:      "m",
			statsModel: "openai/m",
			info:       testInfo,
		}

		_, err := m.GenerateContent(context.Background(), userMessage)
		Expect(IsContentPolicy(err)).To(BeTrue())
		Expect(IsInvalidRequest(err)).To(BeFalse())
	})

	It("reports an Anthropic 400 with its type and message", func() {
		var requests int32
		srv := httptest.NewServer(sendStatus(&requests, http.StatusBadRequest,
			`{"type":"error","error":{"type":"invalid_request_error","message":"output_format.schema: unsupported keyword"}}`))
		DeferCleanup(srv.Close)
		m := &anthropicModel{
			logger:     discardLogger(),
			metrics:    NewNoopMetrics(),
			client:     anthropic.NewClient(anthropicoption.WithBaseURL(srv.URL+"/"), anthropicoption.WithAPIKey("test")),
			model:      "m",
			statsModel: "anthropic/m",
			info:       testInfo,
		}

		_, err := m.GenerateContent(context.Background(), userMessage, stream)
		Expect(requests).To(Equal(int32(1)))

		var ie *InvalidRequestError
		Expect(errors.As(err, &ie)).To(BeTrue())
		Expect(ie.Provider).To(Equal("anthropic"))
		Expect(ie.StatusCode).To(Equal(400))
		Expect(ie.Code).To(Equal("invalid_request_error"))
		Expect(ie.Message).To(Equal("output_format.schema: unsupported keyword"))
	})

	It("reports an Anthropic 413", func() {
		var requests int32
		srv := httptest.NewServer(sendStatus(&requests, http.StatusRequestEntityTooLarge,
			`{"type":"error","error":{"type":"request_too_large","message":"Request exceeds the maximum size"}}`))
		DeferCleanup(srv.Close)
		m := &anthropicModel{
			logger:     discardLogger(),
			metrics:    NewNoopMetrics(),
			client:     anthropic.NewClient(anthropicoption.WithBaseURL(srv.URL+"/"), anthropicoption.WithAPIKey("test")),
			model:      "m",
			statsModel: "anthropic/m",
			info:       testInfo,
		}

		_, err := m.GenerateContent(context.Background(), userMessage)

		var ie *InvalidRequestError
		Expect(errors.As(err, &ie)).To(BeTrue())
		Expect(ie.StatusCode).To(Equal(413))
		Expect(ie.Code).To(Equal("request_too_large"))
	})

	It("reports a Google 400 with its status, field and message", func() {
		var requests int32
		srv := httptest.NewServer(sendStatus(&requests, http.StatusBadRequest,
			`{"error":{"code":400,"message":"Invalid JSON payload received.","status":"INVALID_ARGUMENT","details":[{"@type":"type.googleapis.com/google.rpc.BadRequest","fieldViolations":[{"field":"generation_config.response_schema","description":"bad"}]}]}}`))
		DeferCleanup(srv.Close)
		client, err := genai.NewClient(context.Background(), &genai.ClientConfig{
			APIKey:      "test",
			Backend:     genai.BackendGeminiAPI,
			HTTPClient:  srv.Client(),
			HTTPOptions: genai.HTTPOptions{BaseURL: srv.URL},
		})
		Expect(err).NotTo(HaveOccurred())
		m := &googleModel{
			logger:     discardLogger(),
			metrics:    NewNoopMetrics(),
			client:     client,
			statsModel: "google/m",
			model:      "m",
			info:       testInfo,
		}

		_, err = m.GenerateContent(context.Background(), userMessage)
		Expect(requests).To(Equal(int32(1)))

		var ie *InvalidRequestError
		Expect(errors.As(err, &ie)).To(BeTrue())
		Expect(ie.Provider).To(Equal("google"))
		Expect(ie.StatusCode).To(Equal(400))
		Expect(ie.Code).To(Equal("INVALID_ARGUMENT"))
		Expect(ie.Param).To(Equal("generation_config.response_schema"))
		Expect(ie.Message).To(Equal("Invalid JSON payload received."))
	})

	newOpenRouter := func(handler http.HandlerFunc) *openrouterModel {
		srv := httptest.NewServer(handler)
		DeferCleanup(srv.Close)
		return &openrouterModel{
			logger:  discardLogger(),
			metrics: NewNoopMetrics(),
			client: openrouter.NewClient("test", func(c *openrouter.ClientConfig) {
				c.BaseURL = srv.URL
			}),
			model:      "m",
			statsModel: "openrouter/m",
			info:       testInfo,
		}
	}

	It("reports an OpenRouter 400 with the error of the upstream provider", func() {
		var requests int32
		m := newOpenRouter(sendStatus(&requests, http.StatusBadRequest,
			`{"error":{"code":400,"message":"Provider returned error","metadata":{"provider_name":"OpenAI","raw":"{\"error\":{\"type\":\"invalid_request_error\",\"code\":\"invalid_json_schema\",\"param\":\"response_format\",\"message\":\"$ref cannot have keywords {'description'}\"}}"}}}`))

		_, err := m.GenerateContent(context.Background(), userMessage, stream)
		Expect(requests).To(Equal(int32(1)))

		var ie *InvalidRequestError
		Expect(errors.As(err, &ie)).To(BeTrue())
		Expect(ie.Provider).To(Equal("openrouter"))
		Expect(ie.StatusCode).To(Equal(400))
		Expect(ie.Code).To(Equal("invalid_json_schema"))
		Expect(ie.Param).To(Equal("response_format"))
		Expect(ie.Message).To(Equal("OpenAI: $ref cannot have keywords {'description'}"))
	})

	It("reports an OpenRouter 400 without an upstream error", func() {
		var requests int32
		m := newOpenRouter(sendStatus(&requests, http.StatusBadRequest,
			`{"error":{"code":400,"message":"model is required"}}`))

		_, err := m.GenerateContent(context.Background(), userMessage)

		var ie *InvalidRequestError
		Expect(errors.As(err, &ie)).To(BeTrue())
		Expect(ie.Code).To(BeEmpty())
		Expect(ie.Message).To(Equal("model is required"))
	})

	It("reports an OpenRouter 422 with a body that is not JSON", func() {
		var requests int32
		m := newOpenRouter(sendStatus(&requests, http.StatusUnprocessableEntity, `not json`))

		_, err := m.GenerateContent(context.Background(), userMessage)

		var ie *InvalidRequestError
		Expect(errors.As(err, &ie)).To(BeTrue())
		Expect(ie.StatusCode).To(Equal(422))
	})
})
