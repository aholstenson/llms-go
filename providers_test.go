package llms

import (
	"context"
	"net/http"
	"net/http/httptest"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"

	"github.com/aholstenson/llms-go/internal/modelsdev"
)

var _ = Describe("Chat Completions providers", func() {
	noCredentials := CredentialFunc(func(context.Context, string) (Credential, error) {
		return Credential{}, ErrNoCredentials
	})

	newManager := func(source CredentialSource) *Manager {
		m, err := NewManager(WithManagerLogger(discardLogger()), WithManagerCredentials(source))
		Expect(err).NotTo(HaveOccurred())
		return m
	}

	Describe("catalog", func() {
		It("serves a provider from the embedded models.dev data", func() {
			GinkgoT().Setenv("BERGET_API_KEY", "k")
			model, err := newManager(&EnvCredentials{}).GetModel(context.Background(), "berget/zai-org/GLM-5.3-Flash")
			Expect(err).NotTo(HaveOccurred())
			cm, ok := model.(*chatCompatModel)
			Expect(ok).To(BeTrue())
			Expect(cm.client.baseURL).To(Equal("https://api.berget.ai/v1"))
			Expect(cm.dialect).To(BeIdenticalTo(genericDialect))
			info, known := ModelInfoOf(model)
			Expect(known).To(BeTrue())
			Expect(info.Caps.ToolCall).To(BeTrue())
		})

		It("names the environment variable when the key is missing", func() {
			GinkgoT().Setenv("BERGET_API_KEY", "")
			_, err := newManager(&EnvCredentials{}).GetModel(context.Background(), "berget/zai-org/GLM-5.3-Flash")
			Expect(err).To(MatchError(ErrNoCredentials))
			Expect(err.Error()).To(ContainSubstring("BERGET_API_KEY"))
		})

		It("does not list the native and built-in providers", func() {
			for _, name := range []string{"openai", "anthropic", "google", "openrouter", "deepseek"} {
				Expect(catalogProviders()).NotTo(HaveKey(name))
			}
		})

		DescribeTable("accepts only safe endpoints",
			func(entry modelsdev.RawProvider, want bool, noKey bool) {
				spec, ok := catalogSpec("acme", entry)
				Expect(ok).To(Equal(want))
				if ok {
					Expect(spec.noAPIKey).To(Equal(noKey))
				}
			},
			Entry("https", modelsdev.RawProvider{NPM: modelsdev.ChatCompatibleNPM, API: "https://api.acme.dev/v1"}, true, false),
			Entry("http on loopback", modelsdev.RawProvider{NPM: modelsdev.ChatCompatibleNPM, API: "http://127.0.0.1:1234/v1"}, true, true),
			Entry("http on localhost", modelsdev.RawProvider{NPM: modelsdev.ChatCompatibleNPM, API: "http://localhost:8080/v1"}, true, true),
			Entry("http on a remote host", modelsdev.RawProvider{NPM: modelsdev.ChatCompatibleNPM, API: "http://api.acme.dev/v1"}, false, false),
			Entry("a placeholder", modelsdev.RawProvider{NPM: modelsdev.ChatCompatibleNPM, API: "https://${HOST}/v1"}, false, false),
			Entry("another protocol", modelsdev.RawProvider{NPM: "@ai-sdk/anthropic", API: "https://api.acme.dev/v1"}, false, false),
			Entry("no URL", modelsdev.RawProvider{NPM: modelsdev.ChatCompatibleNPM}, false, false),
		)

		It("refuses key variables that belong to other providers", func() {
			Expect(catalogEnvVars("acme", []string{"OPENAI_API_KEY", "ACME_API_KEY"})).To(Equal([]string{"ACME_API_KEY"}))
			Expect(catalogEnvVars("acme", []string{"DEEPSEEK_API_KEY"})).To(Equal([]string{"ACME_API_KEY"}))
			Expect(catalogEnvVars("acme", []string{"AWS_SECRET_ACCESS_KEY_ID", "HOME", "acme_api_key"})).To(Equal([]string{"ACME_API_KEY"}))
			Expect(catalogEnvVars("acme", []string{"ACME_TOKEN", "ACME_KEY"})).To(Equal([]string{"ACME_TOKEN", "ACME_KEY"}))
		})

		It("makes the conventional variable name from the provider name", func() {
			Expect(conventionEnvVar("fireworks-ai")).To(Equal("FIREWORKS_AI_API_KEY"))
			Expect(conventionEnvVar("302ai")).To(Equal("302AI_API_KEY"))
		})
	})

	Describe("RegisterProvider", func() {
		var srv *httptest.Server
		var authHeaders []string
		var extraHeaders []string

		BeforeEach(func() {
			authHeaders, extraHeaders = nil, nil
			srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				authHeaders = append(authHeaders, r.Header.Get("Authorization"))
				extraHeaders = append(extraHeaders, r.Header.Get("X-Team"))
				Expect(r.URL.Path).To(Equal("/v1/chat/completions"))
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}`))
			}))
			DeferCleanup(srv.Close)
		})

		generate := func(model Model) {
			result, err := model.GenerateContent(context.Background(), WithMessages(NewMessage(RoleUser, NewTextPart("hi"))))
			Expect(err).NotTo(HaveOccurred())
			Expect(result).To(Equal(TextResult{Text: "ok"}))
		}

		It("sends requests to a local endpoint without a key", func() {
			m := newManager(noCredentials)
			Expect(m.RegisterProvider("local", ProviderConfig{
				BaseURL:  srv.URL + "/v1",
				NoAPIKey: true,
				Headers:  map[string]string{"X-Team": "core"},
			})).To(Succeed())
			model, err := m.GetModel(context.Background(), "local/llama-3")
			Expect(err).NotTo(HaveOccurred())
			generate(model)
			Expect(authHeaders).To(Equal([]string{""}))
			Expect(extraHeaders).To(Equal([]string{"core"}))
		})

		It("reads the key from the conventional environment variable", func() {
			GinkgoT().Setenv("MY_GATEWAY_API_KEY", "gw-key")
			m := newManager(noCredentials)
			Expect(m.RegisterProvider("my-gateway", ProviderConfig{BaseURL: srv.URL + "/v1"})).To(Succeed())
			model, err := m.GetModel(context.Background(), "my-gateway/m")
			Expect(err).NotTo(HaveOccurred())
			generate(model)
			Expect(authHeaders).To(Equal([]string{"Bearer gw-key"}))
		})

		It("prefers the key of the credential source", func() {
			GinkgoT().Setenv("MY_GATEWAY_API_KEY", "gw-key")
			m := newManager(StaticCredentials("source-key"))
			Expect(m.RegisterProvider("my-gateway", ProviderConfig{BaseURL: srv.URL + "/v1"})).To(Succeed())
			model, err := m.GetModel(context.Background(), "my-gateway/m")
			Expect(err).NotTo(HaveOccurred())
			generate(model)
			Expect(authHeaders).To(Equal([]string{"Bearer source-key"}))
		})

		It("fails at GetModel when the key is missing", func() {
			GinkgoT().Setenv("OTHER_KEY", "")
			m := newManager(noCredentials)
			Expect(m.RegisterProvider("gw", ProviderConfig{BaseURL: srv.URL + "/v1", APIKeyEnv: []string{"OTHER_KEY"}})).To(Succeed())
			_, err := m.GetModel(context.Background(), "gw/m")
			Expect(err).To(MatchError(ErrNoCredentials))
			Expect(err.Error()).To(ContainSubstring("OTHER_KEY"))
		})

		It("uses the model info of another provider", func() {
			RegisterModelInfo("acme-source/shared-model", ModelInfo{Caps: Capabilities{ToolCall: true}, Limits: Limits{Output: 1234}})
			DeferCleanup(func() {
				modelInfos.mu.Lock()
				delete(modelInfos.registered, "acme-source/shared-model")
				modelInfos.mu.Unlock()
			})
			m := newManager(noCredentials)
			Expect(m.RegisterProvider("local", ProviderConfig{BaseURL: srv.URL + "/v1", NoAPIKey: true, ModelInfoFrom: "acme-source"})).To(Succeed())

			model, err := m.GetModel(context.Background(), "local/shared-model")
			Expect(err).NotTo(HaveOccurred())
			info, known := ModelInfoOf(model)
			Expect(known).To(BeTrue())
			Expect(info.Limits.Output).To(Equal(1234))

			other, err := m.GetModel(context.Background(), "local/other-model")
			Expect(err).NotTo(HaveOccurred())
			_, known = ModelInfoOf(other)
			Expect(known).To(BeFalse())
		})

		It("reads APIKeyEnv before the credential source", func() {
			GinkgoT().Setenv("PROXY_KEY", "proxy-key")
			m := newManager(StaticCredentials("deepseek-key"))
			Expect(m.RegisterProvider("deepseek", ProviderConfig{BaseURL: srv.URL + "/v1", APIKeyEnv: []string{"PROXY_KEY"}})).To(Succeed())
			model, err := m.GetModel(context.Background(), "deepseek/deepseek-v4-pro")
			Expect(err).NotTo(HaveOccurred())
			generate(model)
			Expect(authHeaders).To(Equal([]string{"Bearer proxy-key"}))
		})

		It("keeps the dialect of a built-in provider", func() {
			m := newManager(StaticCredentials("k"))
			Expect(m.RegisterProvider("deepseek", ProviderConfig{BaseURL: srv.URL + "/v1"})).To(Succeed())
			model, err := m.GetModel(context.Background(), "deepseek/deepseek-v4-pro")
			Expect(err).NotTo(HaveOccurred())
			cm := model.(*chatCompatModel)
			Expect(cm.dialect).To(BeIdenticalTo(deepseekDialect))
			Expect(cm.client.baseURL).To(Equal(srv.URL + "/v1"))
		})

		It("drops cached models of the provider", func() {
			m := newManager(StaticCredentials("k"))
			Expect(m.RegisterProvider("gw", ProviderConfig{BaseURL: "https://one.example/v1"})).To(Succeed())
			first, err := m.GetModel(context.Background(), "gw/m")
			Expect(err).NotTo(HaveOccurred())
			Expect(m.RegisterProvider("gw", ProviderConfig{BaseURL: "https://two.example/v1"})).To(Succeed())
			second, err := m.GetModel(context.Background(), "gw/m")
			Expect(err).NotTo(HaveOccurred())
			Expect(second).NotTo(BeIdenticalTo(first))
			Expect(second.(*chatCompatModel).client.baseURL).To(Equal("https://two.example/v1"))
		})

		DescribeTable("refuses a bad registration",
			func(name string, cfg ProviderConfig) {
				Expect(newManager(noCredentials).RegisterProvider(name, cfg)).NotTo(Succeed())
			},
			Entry("native provider", "openai", ProviderConfig{BaseURL: "https://x.example/v1"}),
			Entry("empty name", "", ProviderConfig{BaseURL: "https://x.example/v1"}),
			Entry("name with slash", "a/b", ProviderConfig{BaseURL: "https://x.example/v1"}),
			Entry("missing URL", "gw", ProviderConfig{}),
			Entry("relative URL", "gw", ProviderConfig{BaseURL: "/v1"}),
			Entry("other scheme", "gw", ProviderConfig{BaseURL: "ftp://x.example/v1"}),
		)
	})
})
