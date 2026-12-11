package llms

import (
	"context"
	"errors"
	"log/slog"
	"net/http"
)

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
	// modelInfoFrom is the provider whose model info is used when the
	// provider's own entry for a model is missing.
	modelInfoFrom string
}

// builtinChatProviders are the providers with a tuned dialect. Their base
// URLs are set here, not read from model data.
var builtinChatProviders = map[string]chatProviderSpec{
	"deepseek": {baseURL: "https://api.deepseek.com", dialect: deepseekDialect},
}

// lookupChatProvider returns the Chat Completions spec of a provider that is
// built in.
func lookupChatProvider(provider string) (chatProviderSpec, bool) {
	spec, ok := builtinChatProviders[provider]
	return spec, ok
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
		return cred, err
	})
}
