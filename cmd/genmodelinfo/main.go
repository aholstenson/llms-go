// Command genmodelinfo regenerates modelinfo_data.json.gz from models.dev.
//
// Usage:
//
//	go run ./cmd/genmodelinfo            # fetch https://models.dev/api.json
//	go run ./cmd/genmodelinfo -in api.json -o modelinfo_data.json.gz
//
// The output is models.dev's api.json reduced to the providers the llms
// package supports and the catalog providers (OpenAI-compatible providers
// with a fixed base URL), without model descriptions, minified and gzipped. It
// stays in the models.dev format, so the same data can also be given to
// llms.LoadModelInfo or LLM_MODELS_FILE. The output is deterministic, so
// equal input gives an equal file. A summary of added and removed models, and
// of new, changed and removed provider endpoints, is written to stderr for use
// in pull request descriptions. Review the endpoint changes: the llms package
// sends API keys to these base URLs.
package main

import (
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"slices"
	"time"

	"github.com/aholstenson/llms-go/internal/modelsdev"
)

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, "genmodelinfo:", err)
		os.Exit(1)
	}
}

func run() error {
	in := flag.String("in", "", "path to a local models.dev api.json (plain or gzip); if empty, fetched over HTTP")
	out := flag.String("o", "modelinfo_data.json.gz", "output path for the generated file")
	flag.Parse()

	data, err := loadRaw(*in)
	if err != nil {
		return err
	}

	filtered, err := modelsdev.Filter(data)
	if err != nil {
		return err
	}
	raw, err := modelsdev.Parse(filtered)
	if err != nil {
		return err
	}
	compressed, err := modelsdev.Compress(filtered)
	if err != nil {
		return err
	}

	previous := readPrevious(*out)

	if err := os.WriteFile(*out, compressed, 0o644); err != nil { //nolint:gosec
		return fmt.Errorf("writing %s: %w", *out, err)
	}

	current := modelKeys(raw)
	fmt.Fprintf(os.Stderr, "genmodelinfo: wrote %d models of %d providers (data version %s, %d bytes) to %s\n",
		len(current), len(raw), modelsdev.Version(raw), len(compressed), *out)
	if previous != nil {
		printDiff(modelKeys(previous), current)
		printEndpointDiff(previous, raw)
	}
	return nil
}

func loadRaw(path string) ([]byte, error) {
	if path != "" {
		data, err := os.ReadFile(path) //nolint:gosec
		if err != nil {
			return nil, fmt.Errorf("reading %s: %w", path, err)
		}
		return data, nil
	}

	client := &http.Client{Timeout: 60 * time.Second}
	resp, err := client.Get(modelsdev.APIURL)
	if err != nil {
		return nil, fmt.Errorf("fetching %s: %w", modelsdev.APIURL, err)
	}
	defer resp.Body.Close() //nolint:errcheck

	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("fetching %s: unexpected status %s", modelsdev.APIURL, resp.Status)
	}

	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, fmt.Errorf("reading response body: %w", err)
	}
	return data, nil
}

// readPrevious returns the data of an earlier generated file, or nil when
// there is none.
func readPrevious(path string) modelsdev.RawData {
	data, err := os.ReadFile(path) //nolint:gosec
	if err != nil {
		return nil
	}
	raw, err := modelsdev.Parse(data)
	if err != nil {
		return nil
	}
	return raw
}

func modelKeys(raw modelsdev.RawData) []string {
	var keys []string
	for provider, entry := range raw {
		if !modelsdev.Supported(provider, entry) {
			continue
		}
		for id := range entry.Models {
			keys = append(keys, provider+"/"+id)
		}
	}
	slices.Sort(keys)
	return keys
}

// endpoints returns the base URL and the environment variables of each
// catalog provider.
func endpoints(raw modelsdev.RawData) map[string]string {
	out := make(map[string]string)
	for provider, entry := range raw {
		if modelsdev.IsCatalogProvider(entry.NPM, entry.API) {
			out[provider] = fmt.Sprintf("%s %v", entry.API, entry.Env)
		}
	}
	return out
}

// printEndpointDiff writes the catalog providers whose endpoint is new,
// changed or removed.
func printEndpointDiff(previous, current modelsdev.RawData) {
	before, after := endpoints(previous), endpoints(current)
	names := make([]string, 0, len(before)+len(after))
	for name := range after {
		names = append(names, name)
	}
	for name := range before {
		if _, ok := after[name]; !ok {
			names = append(names, name)
		}
	}
	slices.Sort(names)
	for _, name := range names {
		old, hadOld := before[name]
		cur, hasCur := after[name]
		switch {
		case !hadOld:
			fmt.Fprintf(os.Stderr, "  new endpoint:     %s %s\n", name, cur)
		case !hasCur:
			fmt.Fprintf(os.Stderr, "  removed endpoint: %s %s\n", name, old)
		case old != cur:
			fmt.Fprintf(os.Stderr, "  changed endpoint: %s %s -> %s\n", name, old, cur)
		}
	}
}

func printDiff(previous, current []string) {
	for _, k := range current {
		if _, found := slices.BinarySearch(previous, k); !found {
			fmt.Fprintln(os.Stderr, "  added:  ", k)
		}
	}
	for _, k := range previous {
		if _, found := slices.BinarySearch(current, k); !found {
			fmt.Fprintln(os.Stderr, "  removed:", k)
		}
	}
}
