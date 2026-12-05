package llms

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"
)

// Response schemas and provider strict modes
//
// OpenAI and OpenRouter send a response schema in strict mode, and Anthropic
// has its own rules for structured output. A schema that the reflector makes
// from a Go type can break these rules. The most common case is a struct-typed
// field with a jsonschema_description tag: the reflector makes it a $ref with
// a sibling "description", and a $ref with sibling keywords is refused.
//
// responseSchemaJSON repairs that case before the schema is sent. The other
// rules cannot be repaired without a change of meaning, so
// ValidateResponseSchema reports them, and callers can test a schema without
// a network call.

// responseSchemaJSON returns the JSON object of a response schema, as it is
// sent to OpenAI, Anthropic and OpenRouter. It replaces each $ref that has
// sibling keywords; see inlineRefSiblings.
func responseSchemaJSON(rs *ResponseSchema) (map[string]any, error) {
	schemaBytes, err := json.Marshal(rs.Schema)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal response schema: %w", err)
	}
	var root map[string]any
	if err := json.Unmarshal(schemaBytes, &root); err != nil {
		return nil, fmt.Errorf("failed to unmarshal response schema: %w", err)
	}
	inlineRefSiblings(root)
	return root, nil
}

// schemaMapKeys are the keywords whose value is an object of schemas.
var schemaMapKeys = []string{"properties", "patternProperties", "dependentSchemas", "$defs", "definitions"}

// schemaListKeys are the keywords whose value is an array of schemas.
var schemaListKeys = []string{"anyOf", "oneOf", "allOf", "prefixItems"}

// schemaValueKeys are the keywords whose value is one schema.
var schemaValueKeys = []string{
	"items", "additionalProperties", "not", "if", "then", "else", "contains",
	"propertyNames", "unevaluatedItems", "unevaluatedProperties",
}

// inlineRefSiblings changes, in place, each $ref in root that has sibling
// keywords, such as {"$ref": "#/$defs/Address", "description": "..."}. The
// $ref is replaced with a copy of the definition, and the sibling keywords
// are set on the copy. Thus each field keeps its own description. The OpenAI
// SDKs repair a schema in the same way.
//
// A copy of a recursive definition would contain itself. Such a $ref is
// wrapped instead: {"anyOf": [{"$ref": ...}], "description": "..."}.
func inlineRefSiblings(root map[string]any) {
	defs := schemaDefinitions(root)
	var walk func(node map[string]any, stack []string) map[string]any
	walk = func(node map[string]any, stack []string) map[string]any {
		if ref, ok := node["$ref"].(string); ok && len(node) > 1 {
			key, def := resolveSchemaRef(ref, defs)
			switch {
			case def == nil:
				// An unknown $ref is left for the provider to report.
			case slices.Contains(stack, key):
				wrapped := make(map[string]any, len(node))
				for k, v := range node {
					if k != "$ref" {
						wrapped[k] = v
					}
				}
				wrapped["anyOf"] = []any{map[string]any{"$ref": ref}}
				node = wrapped
			default:
				inlined, _ := deepCopyJSON(def).(map[string]any)
				for k, v := range node {
					if k != "$ref" {
						inlined[k] = v
					}
				}
				node = inlined
				stack = append(slices.Clip(stack), key)
			}
		}
		forEachSubschema(node, func(name string, child map[string]any) map[string]any {
			if name == "$defs" || name == "definitions" {
				// Definitions are repaired once, below.
				return child
			}
			return walk(child, stack)
		})
		return node
	}

	for _, container := range []string{"$defs", "definitions"} {
		m, _ := root[container].(map[string]any)
		for name, v := range m {
			if def, ok := v.(map[string]any); ok {
				key := container + "/" + name
				m[name] = walk(def, []string{key})
			}
		}
	}
	walk(root, nil)
}

// forEachSubschema calls fn for each direct subschema of node that is an
// object, and puts the schema that fn returns in its place. keyword is the
// keyword that holds the subschema, e.g. "properties" or "items".
func forEachSubschema(node map[string]any, fn func(keyword string, child map[string]any) map[string]any) {
	for _, key := range schemaMapKeys {
		if m, ok := node[key].(map[string]any); ok {
			for k, v := range m {
				if child, ok := v.(map[string]any); ok {
					m[k] = fn(key, child)
				}
			}
		}
	}
	for _, key := range schemaListKeys {
		if list, ok := node[key].([]any); ok {
			for i, v := range list {
				if child, ok := v.(map[string]any); ok {
					list[i] = fn(key, child)
				}
			}
		}
	}
	for _, key := range schemaValueKeys {
		if child, ok := node[key].(map[string]any); ok {
			node[key] = fn(key, child)
		}
	}
}

// schemaDefinitions returns the definitions of root from "$defs" and
// "definitions", by their $ref path without "#/", e.g. "$defs/Address".
func schemaDefinitions(root map[string]any) map[string]map[string]any {
	defs := map[string]map[string]any{}
	for _, container := range []string{"$defs", "definitions"} {
		m, _ := root[container].(map[string]any)
		for name, v := range m {
			if def, ok := v.(map[string]any); ok {
				defs[container+"/"+name] = def
			}
		}
	}
	return defs
}

// resolveSchemaRef returns the key in defs and the definition for a local
// $ref such as "#/$defs/Address", or nil when the $ref is not in defs.
func resolveSchemaRef(ref string, defs map[string]map[string]any) (string, map[string]any) {
	name, ok := strings.CutPrefix(ref, "#/")
	if !ok {
		return "", nil
	}
	return name, defs[name]
}

// deepCopyJSON returns a copy of a decoded JSON value that shares no maps
// or slices with v.
func deepCopyJSON(v any) any {
	switch t := v.(type) {
	case map[string]any:
		out := make(map[string]any, len(t))
		for k, e := range t {
			out[k] = deepCopyJSON(e)
		}
		return out
	case []any:
		out := make([]any, len(t))
		for i, e := range t {
			out[i] = deepCopyJSON(e)
		}
		return out
	default:
		return v
	}
}

// SchemaProblem is one part of a response schema that a provider refuses.
type SchemaProblem struct {
	// Path is the JSON pointer of the subschema, e.g. "#/properties/tags".
	Path string
	// Message tells what is wrong.
	Message string
}

func (p SchemaProblem) String() string {
	return p.Path + ": " + p.Message
}

// SchemaError is returned by ValidateResponseSchema when a provider refuses
// a response schema.
type SchemaError struct {
	// Provider is the GenAI system whose rules were used, e.g. "openai".
	Provider string
	// Name is the name of the response schema, e.g. "topic_summary".
	Name string
	// Problems are the problems, sorted by path.
	Problems []SchemaProblem
}

func (e *SchemaError) Error() string {
	parts := make([]string, len(e.Problems))
	for i, p := range e.Problems {
		parts[i] = p.String()
	}
	return fmt.Sprintf("response schema %q is not valid for %s: %s", e.Name, e.Provider, strings.Join(parts, "; "))
}

// ValidateResponseSchema checks the response schema of type T against the
// structured output rules of a provider, without a network call. It checks
// the schema as WithResponseSchema sends it, thus after the repair of $ref
// keywords that have siblings. It returns a *SchemaError with all problems,
// or nil when it finds none. Use it in a test:
//
//	if err := llms.ValidateResponseSchema[Answer](llms.GenAISystemOpenAI); err != nil {
//		t.Fatal(err)
//	}
//
// The rules for each provider:
//   - GenAISystemOpenAI and GenAISystemOpenRouter: OpenAI strict mode, which
//     OpenRouter also requests. The root is an object. Each object sets
//     additionalProperties to false, thus a Go map is refused, and lists all
//     its properties in required, thus an omitempty field is refused. Each
//     subschema has a type, thus a field of type any is refused. A $ref has
//     no sibling keywords. Keywords that strict mode does not support, such
//     as allOf, oneOf, minLength and patternProperties, are refused.
//   - GenAISystemAnthropic: Anthropic structured outputs. Only the keywords
//     that Anthropic supports are accepted, e.g. not minimum, maxLength or
//     default. An object with properties sets additionalProperties to false.
//     A $ref has no sibling keywords. A string format is one that Anthropic
//     supports, and minItems is 0 or 1.
//   - GenAISystemGoogle: always nil. The schema is changed into the Google
//     schema format before it is sent, and that change removes keywords that
//     Google does not support.
//
// The rules follow the documentation of the providers. A provider can change
// its rules, so a schema without problems can still be refused.
func ValidateResponseSchema[T any](provider GenAISystem) error {
	return validateResponseSchema(provider, newResponseSchema[T]())
}

// validateResponseSchema checks rs against the rules of provider. See
// ValidateResponseSchema.
func validateResponseSchema(provider GenAISystem, rs *ResponseSchema) error {
	var v schemaValidator
	switch provider {
	case GenAISystemOpenAI, GenAISystemOpenRouter:
		v.strict = true
	case GenAISystemAnthropic:
		v.anthropic = true
	case GenAISystemGoogle:
		return nil
	default:
		return fmt.Errorf("no response schema rules for provider %q", provider)
	}
	root, err := responseSchemaJSON(rs)
	if err != nil {
		return err
	}
	v.validateRoot(root)
	if len(v.problems) == 0 {
		return nil
	}
	slices.SortStableFunc(v.problems, func(a, b SchemaProblem) int {
		return strings.Compare(a.Path, b.Path)
	})
	return &SchemaError{Provider: string(provider), Name: rs.Name, Problems: v.problems}
}

// openaiUnsupportedKeywords are the keywords that OpenAI strict mode does
// not support.
var openaiUnsupportedKeywords = []string{
	"allOf", "oneOf", "not", "if", "then", "else",
	"dependentRequired", "dependentSchemas",
	"patternProperties", "unevaluatedProperties", "propertyNames", "minProperties", "maxProperties",
	"unevaluatedItems", "contains", "minContains", "maxContains", "uniqueItems",
	"minLength", "maxLength",
}

// anthropicSupportedKeywords are the keywords that Anthropic structured
// outputs support. "$schema" is accepted at the root.
var anthropicSupportedKeywords = []string{
	"$ref", "$defs", "type", "anyOf", "oneOf", "allOf", "description", "title",
	"enum", "const",
	"properties", "additionalProperties", "required",
	"items", "minItems",
	"format", "pattern",
}

// anthropicStringFormats are the string formats that Anthropic structured
// outputs support.
var anthropicStringFormats = []string{
	"date-time", "time", "date", "duration", "email", "hostname", "uri", "ipv4", "ipv6", "uuid",
}

// schemaValidator collects the problems of a schema for one set of rules.
type schemaValidator struct {
	// strict selects the rules of OpenAI strict mode.
	strict bool
	// anthropic selects the rules of Anthropic structured outputs.
	anthropic bool
	problems  []SchemaProblem
}

func (v *schemaValidator) report(path, format string, args ...any) {
	v.problems = append(v.problems, SchemaProblem{Path: path, Message: fmt.Sprintf(format, args...)})
}

func (v *schemaValidator) validateRoot(root map[string]any) {
	if v.strict {
		if _, ok := root["anyOf"]; ok {
			v.report("#", "the root schema cannot be anyOf")
		}
		if !schemaHasType(root, jsonTypeObject) {
			v.report("#", "the root schema must have type object")
		}
	}
	v.validate("#", root, true)
}

// validate checks the subschema s at path, and then its subschemas.
func (v *schemaValidator) validate(path string, s any, root bool) {
	node, ok := s.(map[string]any)
	if !ok {
		if b, isBool := s.(bool); isBool && b && v.strict {
			v.report(path, "a schema that accepts any value is not supported; use a type")
		}
		return
	}

	if _, ok := node["$ref"]; ok && len(node) > 1 {
		v.report(path, "$ref cannot have sibling keywords: %s", strings.Join(siblingKeys(node), ", "))
	}

	for _, key := range sortedKeys(node) {
		if v.strict && slices.Contains(openaiUnsupportedKeywords, key) {
			v.report(path, "keyword %s is not supported", key)
		}
		if v.anthropic && !slices.Contains(anthropicSupportedKeywords, key) && !(root && key == "$schema") {
			v.report(path, "keyword %s is not supported", key)
		}
	}

	if v.strict {
		_, hasRef := node["$ref"]
		_, hasAnyOf := node["anyOf"]
		_, hasEnum := node["enum"]
		_, hasConst := node["const"]
		_, hasType := node["type"]
		if !hasType && !hasRef && !hasAnyOf && !hasEnum && !hasConst {
			v.report(path, "a schema without a type is not supported")
		}
	}

	if schemaHasType(node, jsonTypeObject) {
		v.validateObject(path, node)
	}

	if v.anthropic {
		if format, ok := node["format"].(string); ok && !slices.Contains(anthropicStringFormats, format) {
			v.report(path, "string format %s is not supported", format)
		}
		if n, ok := node["minItems"].(float64); ok && n != 0 && n != 1 {
			v.report(path, "minItems must be 0 or 1")
		}
	}

	for _, key := range schemaMapKeys {
		m, _ := node[key].(map[string]any)
		for _, name := range sortedKeys(m) {
			v.validate(path+"/"+key+"/"+escapeJSONPointer(name), m[name], false)
		}
	}
	for _, key := range schemaListKeys {
		list, _ := node[key].([]any)
		for i, child := range list {
			v.validate(fmt.Sprintf("%s/%s/%d", path, key, i), child, false)
		}
	}
	for _, key := range schemaValueKeys {
		child, ok := node[key]
		if !ok {
			continue
		}
		// additionalProperties false is not a subschema to check.
		if _, isBool := child.(bool); isBool && key == "additionalProperties" {
			continue
		}
		v.validate(path+"/"+key, child, false)
	}
}

// validateObject checks the rules for a schema of type object.
func (v *schemaValidator) validateObject(path string, node map[string]any) {
	props, _ := node["properties"].(map[string]any)
	additional, hasAdditional := node["additionalProperties"]
	closed := hasAdditional && additional == false

	if v.strict {
		if !closed {
			if _, isSchema := additional.(map[string]any); isSchema {
				v.report(path, "additionalProperties must be false; a map type is not supported")
			} else {
				v.report(path, "additionalProperties must be false")
			}
		}
		required := map[string]bool{}
		list, _ := node["required"].([]any)
		for _, r := range list {
			if name, ok := r.(string); ok {
				required[name] = true
			}
		}
		var missing []string
		for _, name := range sortedKeys(props) {
			if !required[name] {
				missing = append(missing, name)
			}
		}
		if len(missing) > 0 {
			v.report(path, "required must list every property; missing: %s", strings.Join(missing, ", "))
		}
	}

	if v.anthropic && len(props) > 0 && !closed {
		v.report(path, "additionalProperties must be false")
	}
}

// schemaHasType reports whether the "type" of node is typ, or is a list that
// contains typ.
func schemaHasType(node map[string]any, typ string) bool {
	switch t := node["type"].(type) {
	case string:
		return t == typ
	case []any:
		return slices.Contains(t, any(typ))
	}
	return false
}

// siblingKeys returns the keys of node other than "$ref", sorted.
func siblingKeys(node map[string]any) []string {
	keys := sortedKeys(node)
	return slices.DeleteFunc(keys, func(k string) bool { return k == "$ref" })
}

// sortedKeys returns the keys of m, sorted.
func sortedKeys[V any](m map[string]V) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	return keys
}

// escapeJSONPointer escapes a key for use in a JSON pointer.
func escapeJSONPointer(key string) string {
	return strings.NewReplacer("~", "~0", "/", "~1").Replace(key)
}
