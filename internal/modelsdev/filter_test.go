package modelsdev_test

import (
	"bytes"
	"os"
	"strings"
	"testing"

	"github.com/aholstenson/llms-go/internal/modelsdev"
)

func readSample(t *testing.T) []byte {
	t.Helper()
	data, err := os.ReadFile("testdata/modelsdev_sample.json")
	if err != nil {
		t.Fatalf("reading fixture: %v", err)
	}
	return data
}

func TestFilterKeepsSupportedProviders(t *testing.T) {
	filtered, err := modelsdev.Filter(readSample(t))
	if err != nil {
		t.Fatalf("Filter: %v", err)
	}
	raw, err := modelsdev.Parse(filtered)
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}

	for _, want := range []string{"anthropic", "openai", "openrouter"} {
		if _, ok := raw[want]; !ok {
			t.Errorf("expected provider %q in filtered data", want)
		}
	}
	if _, ok := raw["acme"]; ok {
		t.Error("unsupported provider acme leaked into filtered data")
	}
	if _, ok := raw["openrouter"].Models["google/gemini-2.5-flash-lite"]; !ok {
		t.Error("expected nested OpenRouter model id to survive filtering")
	}
}

func TestFilterDropsDescriptionsAndKeepsOtherFields(t *testing.T) {
	in := []byte(`{"openai":{"id":"openai","models":{"gpt-x":{
		"id":"gpt-x","description":"a long text","reasoning":true,
		"reasoning_options":[{"type":"effort","values":["none","low","high"]}],
		"future_field":{"kept":true}}}}}`)

	filtered, err := modelsdev.Filter(in)
	if err != nil {
		t.Fatalf("Filter: %v", err)
	}
	if bytes.Contains(filtered, []byte("description")) {
		t.Error("expected description to be removed")
	}
	for _, kept := range []string{"reasoning_options", "future_field"} {
		if !bytes.Contains(filtered, []byte(kept)) {
			t.Errorf("expected %s to be kept", kept)
		}
	}
}

func TestFilterIsDeterministic(t *testing.T) {
	a, err := modelsdev.Filter(readSample(t))
	if err != nil {
		t.Fatalf("Filter: %v", err)
	}
	b, err := modelsdev.Filter(readSample(t))
	if err != nil {
		t.Fatalf("Filter: %v", err)
	}
	ca, _ := modelsdev.Compress(a)
	cb, _ := modelsdev.Compress(b)
	if !bytes.Equal(ca, cb) {
		t.Error("expected equal input to give equal compressed output")
	}
}

func TestFilterRejectsDataWithoutSupportedProviders(t *testing.T) {
	_, err := modelsdev.Filter([]byte(`{"acme":{"id":"acme","models":{}}}`))
	if err == nil || !strings.Contains(err.Error(), "supported providers") {
		t.Fatalf("expected an error about supported providers, got %v", err)
	}
}

func TestParseReadsGzip(t *testing.T) {
	filtered, err := modelsdev.Filter(readSample(t))
	if err != nil {
		t.Fatalf("Filter: %v", err)
	}
	compressed, err := modelsdev.Compress(filtered)
	if err != nil {
		t.Fatalf("Compress: %v", err)
	}
	raw, err := modelsdev.Parse(compressed)
	if err != nil {
		t.Fatalf("Parse gzip: %v", err)
	}
	if _, ok := raw["anthropic"].Models["claude-haiku-4-5"]; !ok {
		t.Error("expected claude-haiku-4-5 after gzip round trip")
	}
}

func TestVersionIsNewestLastUpdated(t *testing.T) {
	raw := modelsdev.RawData{
		"openai": {Models: map[string]modelsdev.RawModel{
			"a": {LastUpdated: "2026-01-01"},
			"b": {LastUpdated: "2026-03-05"},
		}},
		"acme": {Models: map[string]modelsdev.RawModel{
			"c": {LastUpdated: "2027-01-01"},
		}},
	}
	if got := modelsdev.Version(raw); got != "2026-03-05" {
		t.Errorf("Version = %q, want 2026-03-05 (unsupported providers ignored)", got)
	}
}

func TestFilterKeepsCatalogProviders(t *testing.T) {
	in := []byte(`{
		"compat":{"id":"compat","npm":"@ai-sdk/openai-compatible","api":"https://api.compat.dev/v1","env":["COMPAT_API_KEY"],"models":{"m":{"id":"m","last_updated":"2030-01-01"}}},
		"templated":{"id":"templated","npm":"@ai-sdk/openai-compatible","api":"https://${HOST}/v1","models":{"m":{"id":"m"}}},
		"other":{"id":"other","npm":"@ai-sdk/other","api":"https://api.other.dev/v1","models":{"m":{"id":"m"}}}
	}`)
	filtered, err := modelsdev.Filter(in)
	if err != nil {
		t.Fatalf("Filter: %v", err)
	}
	raw, err := modelsdev.Parse(filtered)
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	compat, ok := raw["compat"]
	if !ok {
		t.Fatal("expected the catalog provider to be kept")
	}
	if compat.API != "https://api.compat.dev/v1" || len(compat.Env) != 1 || compat.NPM != modelsdev.ChatCompatibleNPM {
		t.Errorf("expected endpoint fields to be kept, got %+v", compat)
	}
	for _, dropped := range []string{"templated", "other"} {
		if _, ok := raw[dropped]; ok {
			t.Errorf("expected provider %q to be dropped", dropped)
		}
	}
	if v := modelsdev.Version(raw); v != "2030-01-01" {
		t.Errorf("Version = %q, want the catalog provider's date", v)
	}
}
