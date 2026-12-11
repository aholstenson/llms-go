package llms

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"net/url"
	"regexp"
	"slices"
	"strings"
	"sync"

	"github.com/aholstenson/llms-go/internal/modelsdev"
)

// Providers on the Chat Completions engine
//
// A provider that is not one of the native providers (Anthropic, OpenAI,
// Google, OpenRouter) is served by the Chat Completions engine. The Manager
// finds its endpoint in this order:
//
//  1. A provider registered with Manager.RegisterProvider.
//  2. A built-in provider with a tuned dialect (builtinChatProviders).
//  3. A catalog provider: an OpenAI-compatible provider listed in the
//     models.dev data that is embedded in the build.
//
// Catalog endpoints come only from the embedded data, never from data loaded
// at runtime (RefreshModelInfo, LoadModelInfo or LLM_MODELS_FILE). A file
// from outside the build must not decide where API keys are sent. Each change
// to the embedded endpoints shows in the cmd/genmodelinfo summary.

// nativeProviders are the providers with their own client code. They cannot
// be registered with RegisterProvider.
var nativeProviders = []string{"anthropic", "openai", "google", "openrouter", "test"}

// chatProviderSpec describes a provider served by the Chat Completions
// engine.
type chatProviderSpec struct {
	baseURL string
	// dialect is the tuned behavior of the provider; nil is generic.
	dialect *chatDialect
	// headers are sent with every request.
	headers http.Header
	// envVars are read for the API key when the credential source has no
	// key for the provider.
	envVars []string
	// noAPIKey is true for endpoints that need no API key, such as a local
	// server. The credential source is still asked, and a key it gives is
	// sent.
	noAPIKey bool
	// envFirst reads envVars before the credential source asks for a key.
	// It is set when RegisterProvider is given APIKeyEnv, so a provider that
	// has the name of a known provider (for example "deepseek" behind a
	// proxy) does not get the known provider's key.
	envFirst bool
	// modelInfoFrom is the provider whose model info is used when the
	// provider's own entry for a model is missing.
	modelInfoFrom string
}

// builtinChatProviders are the providers with a tuned dialect. Their base
// URLs are set here, not read from model data.
var builtinChatProviders = map[string]chatProviderSpec{
	"deepseek": {baseURL: "https://api.deepseek.com", dialect: deepseekDialect},
	"zai":      {baseURL: "https://api.z.ai/api/paas/v4", dialect: zaiDialect},
	"zhipuai":  {baseURL: "https://open.bigmodel.cn/api/paas/v4", dialect: zaiDialect},
	"mistral":  {baseURL: "https://api.mistral.ai/v1", dialect: mistralDialect},
}

// ProviderConfig describes a provider that serves the OpenAI Chat Completions
// API, such as a self-hosted server (vLLM, Ollama, LM Studio), a gateway, or
// a hosted provider that the library does not know. Register it with
// Manager.RegisterProvider.
type ProviderConfig struct {
	// BaseURL is the URL that the API paths are relative to, with the API
	// version, for example "https://api.example.com/v1". Requests go to
	// BaseURL + "/chat/completions". It is required.
	BaseURL string
	// APIKeyEnv lists the environment variables that hold the API key, in
	// priority order. When it is set, these variables are read first, and
	// the Manager's credential source is asked only when none is set. When
	// it is empty, the credential source is asked first, then
	// <NAME>_API_KEY is read, with the provider name in upper case and other
	// characters than letters and digits changed to "_".
	//
	// Set APIKeyEnv when you register a known name, such as "deepseek",
	// for another endpoint. Otherwise the default credential source sends
	// the known provider's key (DEEPSEEK_API_KEY) to that endpoint.
	APIKeyEnv []string
	// NoAPIKey marks an endpoint that needs no API key, such as a local
	// server. A key from the credential source or from APIKeyEnv is still
	// sent when there is one.
	NoAPIKey bool
	// Headers are sent with every request.
	Headers map[string]string
	// ModelInfoFrom names a provider whose model info is used for a model
	// that has no model info of its own, with the same model ID. For example
	// "deepseek" for a server that runs DeepSeek models under their DeepSeek
	// IDs. Without model info, the model is treated permissively and has no
	// price.
	ModelInfoFrom string
}

// RegisterProvider registers a provider that serves the OpenAI Chat
// Completions API under name. Its models are then available as
// "<name>/<model ID>", for example "local/llama-3.3-70b".
//
// A registered provider wins over a catalog provider and a built-in provider
// of the same name. A provider with the name of a built-in provider, such as
// "deepseek", keeps its tuned behavior and uses the new endpoint, for example
// a proxy. The native providers (anthropic, openai, google, openrouter)
// cannot be registered.
//
// Models of the provider that the Manager has already created are dropped,
// so the next GetModel uses the new configuration.
func (m *Manager) RegisterProvider(name string, cfg ProviderConfig) error {
	if name == "" || strings.Contains(name, "/") {
		return fmt.Errorf("invalid provider name %q", name)
	}
	if slices.Contains(nativeProviders, name) {
		return fmt.Errorf("provider %q is a native provider and cannot be registered", name)
	}
	u, err := url.Parse(cfg.BaseURL)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return fmt.Errorf("provider %q: base URL %q must be an absolute http or https URL", name, cfg.BaseURL)
	}

	spec := chatProviderSpec{
		baseURL:       cfg.BaseURL,
		envVars:       slices.Clone(cfg.APIKeyEnv),
		envFirst:      len(cfg.APIKeyEnv) > 0,
		noAPIKey:      cfg.NoAPIKey,
		modelInfoFrom: cfg.ModelInfoFrom,
	}
	if len(spec.envVars) == 0 {
		spec.envVars = []string{conventionEnvVar(name)}
	}
	if builtin, ok := builtinChatProviders[name]; ok {
		spec.dialect = builtin.dialect
	}
	if len(cfg.Headers) > 0 {
		spec.headers = make(http.Header, len(cfg.Headers))
		for k, v := range cfg.Headers {
			spec.headers.Set(k, v)
		}
	}

	m.mu.Lock()
	defer m.mu.Unlock()
	m.providers[name] = spec
	m.providersGen++
	prefix := name + "/"
	for key := range m.models {
		if strings.HasPrefix(key, prefix) {
			delete(m.models, key)
		}
	}
	return nil
}

// chatProviderLocked returns the Chat Completions spec of a provider: a
// registered one, a built-in one, or a catalog one. Must be called with m.mu
// held.
func (m *Manager) chatProviderLocked(name string) (chatProviderSpec, bool) {
	if spec, ok := m.providers[name]; ok {
		return spec, true
	}
	if spec, ok := builtinChatProviders[name]; ok {
		return spec, true
	}
	spec, ok := catalogProviders()[name]
	return spec, ok
}

var catalog struct {
	once  sync.Once
	specs map[string]chatProviderSpec
}

// catalogProviders returns the catalog providers of the embedded models.dev
// data. See the comment at the top of this file for why only embedded data
// is used.
func catalogProviders() map[string]chatProviderSpec {
	catalog.once.Do(func() {
		catalog.specs = make(map[string]chatProviderSpec)
		for id, entry := range embeddedModelData() {
			if slices.Contains(nativeProviders, id) {
				continue
			}
			if _, ok := builtinChatProviders[id]; ok {
				continue
			}
			if spec, ok := catalogSpec(id, entry); ok {
				catalog.specs[id] = spec
			}
		}
	})
	return catalog.specs
}

// catalogSpec returns the spec of a catalog provider, or false when the
// entry cannot be used. The base URL must be https, or http to a loopback
// address. An endpoint on a loopback address needs no API key.
func catalogSpec(id string, entry modelsdev.RawProvider) (chatProviderSpec, bool) {
	if !modelsdev.IsCatalogProvider(entry.NPM, entry.API) {
		return chatProviderSpec{}, false
	}
	u, err := url.Parse(entry.API)
	if err != nil || u.Host == "" {
		return chatProviderSpec{}, false
	}
	loopback := isLoopbackHost(u.Hostname())
	if u.Scheme != "https" && (u.Scheme != "http" || !loopback) {
		return chatProviderSpec{}, false
	}
	return chatProviderSpec{
		baseURL:  entry.API,
		envVars:  catalogEnvVars(id, entry.Env),
		noAPIKey: loopback,
	}, true
}

func isLoopbackHost(host string) bool {
	if host == "localhost" {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

// envVarPattern is the form of an environment variable name that a catalog
// provider can name for its key.
var envVarPattern = regexp.MustCompile(`^[A-Z][A-Z0-9_]*_(API_KEY|KEY|TOKEN)$`)

// catalogEnvVars returns the environment variables that hold the key of a
// catalog provider. A name from the data is used only when it looks like an
// API key variable and does not belong to another provider of the library,
// so data cannot send, for example, OPENAI_API_KEY to another host. When no
// name is left, <ID>_API_KEY is used.
func catalogEnvVars(id string, names []string) []string {
	var out []string
	for _, name := range names {
		if envVarPattern.MatchString(name) && !reservedEnvVar(name) {
			out = append(out, name)
		}
	}
	if len(out) == 0 {
		out = []string{conventionEnvVar(id)}
	}
	return out
}

// reservedEnvVar reports whether name is the key variable of a provider that
// EnvCredentials knows.
func reservedEnvVar(name string) bool {
	for _, names := range credentialEnvVars {
		if slices.Contains(names, name) {
			return true
		}
	}
	return false
}

// conventionEnvVar returns <PROVIDER>_API_KEY for a provider name.
func conventionEnvVar(provider string) string {
	var b strings.Builder
	for _, r := range strings.ToUpper(provider) {
		if (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') {
			b.WriteRune(r)
		} else {
			b.WriteByte('_')
		}
	}
	b.WriteString("_API_KEY")
	return b.String()
}

// newChatProviderModel creates a model of a Chat Completions provider.
func newChatProviderModel(logger *slog.Logger, metrics *Metrics, creds CredentialSource, provider string, spec chatProviderSpec, model string, registry map[string]SubParserConfig, info modelInfoRef) Model {
	return newChatCompatModel(logger, metrics, chatCompatConfig{
		provider: provider,
		baseURL:  spec.baseURL,
		headers:  spec.headers,
		dialect:  spec.dialect,
		creds:    spec.credentials(creds),
	}, model, registry, info)
}

// credentials returns the source that resolves the provider's API key: source,
// then the spec's environment variables. For an endpoint that needs no key, a
// missing credential gives an empty one, so the request has no
// Authorization header.
func (s chatProviderSpec) credentials(source CredentialSource) CredentialSource {
	if len(s.envVars) == 0 && !s.noAPIKey {
		return source
	}
	env := &EnvCredentials{}
	return CredentialFunc(func(ctx context.Context, provider string) (Credential, error) {
		if s.envFirst {
			if key, ok := env.lookup(provider, s.envVars); ok {
				return Credential{APIKey: key}, nil
			}
		}
		cred, err := source.Credential(ctx, provider)
		if err == nil || !errors.Is(err, ErrNoCredentials) {
			return cred, err
		}
		if len(s.envVars) > 0 {
			if key, ok := env.lookup(provider, s.envVars); ok {
				return Credential{APIKey: key}, nil
			}
		}
		if s.noAPIKey {
			return Credential{}, nil
		}
		if len(s.envVars) > 0 {
			return Credential{}, fmt.Errorf("%w: %s is not set", ErrNoCredentials, strings.Join(s.envVars, " or "))
		}
		return cred, err
	})
}
