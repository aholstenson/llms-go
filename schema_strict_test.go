package llms

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
)

type strictAddress struct {
	Street string `json:"street"`
}

type strictOrder struct {
	Billing  strictAddress   `json:"billing" jsonschema_description:"The billing address"`
	Shipping strictAddress   `json:"shipping" jsonschema_description:"The shipping address"`
	Plain    strictAddress   `json:"plain"`
	History  []strictAddress `json:"history" jsonschema_description:"Earlier addresses"`
}

type strictTreeNode struct {
	Name     string           `json:"name"`
	Children []strictTreeNode `json:"children"`
	Parent   *strictTreeNode  `json:"parent" jsonschema_description:"The parent node"`
}

type strictTree struct {
	Root strictTreeNode `json:"root" jsonschema_description:"The root node"`
}

type strictLoose struct {
	Name     string         `json:"name"`
	Nickname string         `json:"nickname,omitempty"`
	Tags     map[string]int `json:"tags"`
	Extra    any            `json:"extra"`
	Code     string         `json:"code" jsonschema:"minLength=2"`
}

type strictNumbers struct {
	Count int `json:"count" jsonschema:"minimum=1"`
}

// schemaJSONOf returns the schema of T as responseSchemaJSON sends it.
func schemaJSONOf[T any]() map[string]any {
	root, err := responseSchemaJSON(newResponseSchema[T]())
	Expect(err).NotTo(HaveOccurred())
	return root
}

// at returns the value at a path of keys in a decoded JSON object.
func at(v any, keys ...string) any {
	for _, k := range keys {
		m, ok := v.(map[string]any)
		if !ok {
			return nil
		}
		v = m[k]
	}
	return v
}

var _ = Describe("responseSchemaJSON", func() {
	It("replaces a $ref with a description by a copy of the definition", func() {
		root := schemaJSONOf[strictOrder]()

		billing := at(root, "properties", "billing")
		Expect(billing).NotTo(HaveKey("$ref"))
		Expect(billing).To(HaveKeyWithValue("description", "The billing address"))
		Expect(billing).To(HaveKeyWithValue("type", "object"))
		Expect(billing).To(HaveKeyWithValue("additionalProperties", false))
		Expect(at(billing, "properties", "street", "type")).To(Equal("string"))
	})

	It("keeps the description of each field that uses the same type", func() {
		root := schemaJSONOf[strictOrder]()

		Expect(at(root, "properties", "billing", "description")).To(Equal("The billing address"))
		Expect(at(root, "properties", "shipping", "description")).To(Equal("The shipping address"))
		// The definition itself does not change.
		Expect(at(root, "$defs", "strictAddress")).NotTo(HaveKey("description"))
	})

	It("keeps a $ref without sibling keywords", func() {
		root := schemaJSONOf[strictOrder]()

		Expect(at(root, "properties", "plain")).To(Equal(map[string]any{"$ref": "#/$defs/strictAddress"}))
		Expect(at(root, "properties", "history", "items")).To(Equal(map[string]any{"$ref": "#/$defs/strictAddress"}))
	})

	It("wraps a recursive $ref with a description in anyOf", func() {
		root := schemaJSONOf[strictTree]()

		parent := at(root, "$defs", "strictTreeNode", "properties", "parent")
		Expect(parent).To(Equal(map[string]any{
			"anyOf":       []any{map[string]any{"$ref": "#/$defs/strictTreeNode"}},
			"description": "The parent node",
		}))

		rootNode := at(root, "properties", "root")
		Expect(rootNode).To(HaveKeyWithValue("description", "The root node"))
		Expect(at(rootNode, "properties", "parent", "anyOf")).NotTo(BeNil())

		_, err := json.Marshal(root)
		Expect(err).NotTo(HaveOccurred())
	})
})

var _ = Describe("ValidateResponseSchema", func() {
	It("accepts a struct-typed field with a description", func() {
		Expect(ValidateResponseSchema[strictOrder](GenAISystemOpenAI)).To(Succeed())
		Expect(ValidateResponseSchema[strictOrder](GenAISystemOpenRouter)).To(Succeed())
		Expect(ValidateResponseSchema[strictOrder](GenAISystemAnthropic)).To(Succeed())
		Expect(ValidateResponseSchema[strictTree](GenAISystemOpenAI)).To(Succeed())
	})

	It("reports the problems of OpenAI strict mode", func() {
		err := ValidateResponseSchema[strictLoose](GenAISystemOpenAI)

		var se *SchemaError
		Expect(errors.As(err, &se)).To(BeTrue())
		Expect(se.Provider).To(Equal("openai"))
		Expect(se.Name).To(Equal("strict_loose"))
		Expect(se.Problems).To(ConsistOf(
			SchemaProblem{Path: "#", Message: "required must list every property; missing: nickname"},
			SchemaProblem{Path: "#/properties/code", Message: "keyword minLength is not supported"},
			SchemaProblem{Path: "#/properties/extra", Message: "a schema that accepts any value is not supported; use a type"},
			SchemaProblem{Path: "#/properties/tags", Message: "additionalProperties must be false; a map type is not supported"},
		))
		Expect(err.Error()).To(ContainSubstring(`response schema "strict_loose" is not valid for openai: #: required must list`))
	})

	It("accepts keywords that OpenAI strict mode supports", func() {
		Expect(ValidateResponseSchema[strictNumbers](GenAISystemOpenAI)).To(Succeed())
	})

	It("reports the problems of Anthropic structured outputs", func() {
		err := ValidateResponseSchema[strictNumbers](GenAISystemAnthropic)

		var se *SchemaError
		Expect(errors.As(err, &se)).To(BeTrue())
		Expect(se.Problems).To(ConsistOf(
			SchemaProblem{Path: "#/properties/count", Message: "keyword minimum is not supported"},
		))
	})

	It("accepts optional fields and maps for Anthropic", func() {
		type optional struct {
			Name string         `json:"name,omitempty"`
			Tags map[string]int `json:"tags"`
		}
		Expect(ValidateResponseSchema[optional](GenAISystemAnthropic)).To(Succeed())
	})

	It("reports a $ref with siblings in a schema that was not repaired", func() {
		v := schemaValidator{strict: true}
		v.validateRoot(map[string]any{
			"type":                 "object",
			"additionalProperties": false,
			"required":             []any{"a"},
			"properties": map[string]any{
				"a": map[string]any{"$ref": "#/$defs/x", "description": "d"},
			},
		})
		Expect(v.problems).To(ConsistOf(
			SchemaProblem{Path: "#/properties/a", Message: "$ref cannot have sibling keywords: description"},
		))
	})

	It("reports a root that is not an object", func() {
		Expect(ValidateResponseSchema[[]string](GenAISystemOpenAI)).To(MatchError(ContainSubstring("#: the root schema must have type object")))
	})

	It("has no rules to check for Google", func() {
		Expect(ValidateResponseSchema[strictLoose](GenAISystemGoogle)).To(Succeed())
	})

	It("refuses an unknown provider", func() {
		Expect(ValidateResponseSchema[strictOrder]("nope")).To(MatchError(ContainSubstring(`no response schema rules for provider "nope"`)))
	})
})

var _ = Describe("OpenAI response schema", func() {
	It("sends the repaired schema", func() {
		var body []byte
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			body, _ = io.ReadAll(r.Body)
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":{"message":"stop","type":"invalid_request_error","param":null,"code":"stop"}}`))
		}))
		DeferCleanup(srv.Close)
		m := &openaiModel{
			logger:     discardLogger(),
			metrics:    NewNoopMetrics(),
			client:     openai.NewClient(option.WithBaseURL(srv.URL+"/"), option.WithAPIKey("test")),
			model:      "m",
			statsModel: "openai/m",
			info:       fixedModelInfo(ModelInfo{Caps: Capabilities{Temperature: true, ToolCall: true, StructuredOutput: true}}),
		}

		_, err := m.GenerateContent(context.Background(),
			WithMessages(NewMessage(RoleUser, NewTextPart("hi"))),
			WithResponseSchema[strictOrder](),
		)
		Expect(IsInvalidRequest(err)).To(BeTrue())

		var req map[string]any
		Expect(json.Unmarshal(body, &req)).To(Succeed())
		billing := at(req, "text", "format", "schema", "properties", "billing")
		Expect(billing).NotTo(HaveKey("$ref"))
		Expect(billing).To(HaveKeyWithValue("description", "The billing address"))
	})
})
