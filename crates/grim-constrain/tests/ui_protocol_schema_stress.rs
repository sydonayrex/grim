//! Integration stress tests for `grim-constrain` using a self-contained
//! declarative UI-protocol envelope schema.
//!
//! Exercises nested `$defs`/`$ref` resolution, discriminated `oneOf` envelopes
//! (`const`), `allOf` component composition, `minItems`/`maxItems`, `default`
//! annotations, `additionalProperties: false`, and token-masking throughput.

use grim_constrain::compile_json_schema;
use serde_json::json;
use std::time::Instant;

fn ui_protocol_envelope_schema() -> serde_json::Value {
    json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://example.invalid/ui_protocol/v1/envelope.json",
        "title": "UI Protocol Message Schema",
        "type": "object",
        "oneOf": [
            { "$ref": "#/$defs/CreateSurfaceMessage" },
            { "$ref": "#/$defs/UpdateComponentsMessage" },
            { "$ref": "#/$defs/UpdateDataModelMessage" },
            { "$ref": "#/$defs/DeleteSurfaceMessage" }
        ],
        "$defs": {
            "ComponentId": {
                "type": "string"
            },
            "DataBinding": {
                "type": "object",
                "properties": {
                    "@path": { "type": "string" }
                },
                "required": ["@path"],
                "additionalProperties": false
            },
            "DynamicString": {
                "oneOf": [
                    { "type": "string" },
                    { "$ref": "#/$defs/DataBinding" }
                ]
            },
            "AccessibilityAttributes": {
                "type": "object",
                "properties": {
                    "label": { "$ref": "#/$defs/DynamicString" },
                    "live": {
                        "type": "string",
                        "enum": ["off", "polite", "assertive"],
                        "default": "off"
                    }
                },
                "additionalProperties": false
            },
            "ComponentCommon": {
                "type": "object",
                "properties": {
                    "id": { "$ref": "#/$defs/ComponentId" },
                    "@accessibility": { "$ref": "#/$defs/AccessibilityAttributes" }
                },
                "required": ["id"]
            },
            "TextComponent": {
                "type": "object",
                "properties": {
                    "id": { "$ref": "#/$defs/ComponentId" },
                    "@accessibility": { "$ref": "#/$defs/AccessibilityAttributes" },
                    "component": { "const": "Text" },
                    "text": { "$ref": "#/$defs/DynamicString" },
                    "variant": {
                        "type": "string",
                        "enum": ["h1", "h2", "h3", "body", "caption"],
                        "default": "body"
                    }
                },
                "required": ["id", "component", "text"],
                "additionalProperties": false
            },
            "ButtonComponent": {
                "type": "object",
                "properties": {
                    "id": { "$ref": "#/$defs/ComponentId" },
                    "@accessibility": { "$ref": "#/$defs/AccessibilityAttributes" },
                    "component": { "const": "Button" },
                    "child": { "$ref": "#/$defs/ComponentId" },
                    "action": { "type": "string" }
                },
                "required": ["id", "component", "child", "action"],
                "additionalProperties": false
            },
            "ColumnComponent": {
                "type": "object",
                "properties": {
                    "id": { "$ref": "#/$defs/ComponentId" },
                    "@accessibility": { "$ref": "#/$defs/AccessibilityAttributes" },
                    "component": { "const": "Column" },
                    "children": {
                        "type": "array",
                        "minItems": 1,
                        "items": { "$ref": "#/$defs/ComponentId" }
                    }
                },
                "required": ["id", "component", "children"],
                "additionalProperties": false
            },
            "Component": {
                "allOf": [
                    { "$ref": "#/$defs/ComponentCommon" },
                    {
                        "oneOf": [
                            { "$ref": "#/$defs/TextComponent" },
                            { "$ref": "#/$defs/ButtonComponent" },
                            { "$ref": "#/$defs/ColumnComponent" }
                        ]
                    }
                ]
            },
            "ComponentsList": {
                "type": "array",
                "minItems": 1,
                "items": { "$ref": "#/$defs/Component" }
            },
            "CreateSurfaceMessage": {
                "type": "object",
                "properties": {
                    "version": { "const": "1.0" },
                    "createSurface": {
                        "type": "object",
                        "properties": {
                            "surfaceId": { "type": "string" },
                            "catalogId": { "type": "string" },
                            "sendDataModel": { "type": "boolean", "default": false },
                            "components": { "$ref": "#/$defs/ComponentsList" }
                        },
                        "required": ["surfaceId"],
                        "additionalProperties": false
                    }
                },
                "required": ["version", "createSurface"],
                "additionalProperties": false
            },
            "UpdateComponentsMessage": {
                "type": "object",
                "properties": {
                    "version": { "const": "1.0" },
                    "updateComponents": {
                        "type": "object",
                        "properties": {
                            "surfaceId": { "type": "string" },
                            "components": { "$ref": "#/$defs/ComponentsList" }
                        },
                        "required": ["surfaceId", "components"],
                        "additionalProperties": false
                    }
                },
                "required": ["version", "updateComponents"],
                "additionalProperties": false
            },
            "UpdateDataModelMessage": {
                "type": "object",
                "properties": {
                    "version": { "const": "1.0" },
                    "updateDataModel": {
                        "type": "object",
                        "properties": {
                            "surfaceId": { "type": "string" },
                            "path": { "type": "string" },
                            "value": { "type": "object", "additionalProperties": true }
                        },
                        "required": ["surfaceId"],
                        "additionalProperties": false
                    }
                },
                "required": ["version", "updateDataModel"],
                "additionalProperties": false
            },
            "DeleteSurfaceMessage": {
                "type": "object",
                "properties": {
                    "version": { "const": "1.0" },
                    "deleteSurface": {
                        "type": "object",
                        "properties": {
                            "surfaceId": { "type": "string" }
                        },
                        "required": ["surfaceId"],
                        "additionalProperties": false
                    }
                },
                "required": ["version", "deleteSurface"],
                "additionalProperties": false
            }
        }
    })
}

#[test]
fn ui_protocol_schema_compiles_and_validates_messages() {
    let start = Instant::now();
    let constraint = compile_json_schema(ui_protocol_envelope_schema())
        .expect("UI protocol envelope schema should compile cleanly");
    let compile_elapsed = start.elapsed();
    assert!(
        compile_elapsed.as_secs_f64() < 1.0,
        "schema compilation took unexpectedly long: {compile_elapsed:?}"
    );

    let valid_payloads = [
        r#"{"version":"1.0","createSurface":{"surfaceId":"surf-1","sendDataModel":true}}"#,
        r#"{"version":"1.0","updateComponents":{"surfaceId":"surf-1","components":[{"id":"root","component":"Column","children":["t1","b1"]},{"id":"t1","component":"Text","text":{"@path":"/title"},"variant":"h1","@accessibility":{"label":"Heading","live":"polite"}},{"id":"b1","component":"Button","child":"t1","action":"submit"}]}}"#,
        r#"{"version":"1.0","updateDataModel":{"surfaceId":"surf-1","path":"/title","value":{"text":"Hello"}}}"#,
        r#"{"version":"1.0","deleteSurface":{"surfaceId":"surf-1"}}"#,
    ];

    for payload in valid_payloads {
        assert!(
            constraint.is_consistent(payload),
            "valid payload rejected: {payload}"
        );
    }

    let invalid_payloads = [
        // Wrong version const
        r#"{"version":"0.9","deleteSurface":{"surfaceId":"surf-1"}}"#,
        // Missing required surfaceId
        r#"{"version":"1.0","deleteSurface":{}}"#,
        // Empty components list (violates minItems: 1)
        r#"{"version":"1.0","updateComponents":{"surfaceId":"surf-1","components":[]}}"#,
        // Unknown component discriminant
        r#"{"version":"1.0","updateComponents":{"surfaceId":"surf-1","components":[{"id":"x","component":"UnknownWidget"}]}}"#,
        // Extra unknown top-level field (additionalProperties: false)
        r#"{"version":"1.0","deleteSurface":{"surfaceId":"surf-1"},"extra":true}"#,
    ];

    for payload in invalid_payloads {
        assert!(
            !constraint.is_consistent(payload),
            "invalid payload unexpectedly accepted: {payload}"
        );
    }
}

#[test]
fn ui_protocol_token_masking_and_cache_stress() {
    let constraint = compile_json_schema(ui_protocol_envelope_schema()).unwrap();

    // Synthetic vocabulary mixing valid tokens and invalid completions
    let vocab: Vec<String> = vec![
        "\"1.0\"".into(),
        "\"0.9\"".into(),
        "\"surf-1\"".into(),
        "{}".into(),
        "[]".into(),
        "\"extra\":1}".into(),
        "}".into(),
        ",".into(),
    ];

    // Right before closing a DeleteSurfaceMessage: "}" completes a valid message,
    // while "\"extra\":1}" violates additionalProperties: false.
    let prefix = r#"{"version":"1.0","deleteSurface":{"surfaceId":"surf-1"}"#;
    let mask = constraint.valid_tokens(&vocab, prefix);
    let close_idx = vocab.iter().position(|t| t == "}").unwrap();
    assert!(mask[close_idx], "closing brace should be valid");

    // Wrong version const is masked out once completed
    let ver_prefix = r#"{"version":"0.9","deleteSurface":{"surfaceId":"surf-1"}"#;
    let ver_mask = constraint.valid_tokens(&vocab, ver_prefix);
    assert!(
        !ver_mask[close_idx],
        "closing a message with wrong version const must be masked out"
    );

    // Second call hits the memoization cache
    let t0 = Instant::now();
    let cached_mask = constraint.mask_for(&vocab, prefix);
    assert_eq!(cached_mask.as_ref(), mask.as_slice());
    assert!(t0.elapsed().as_millis() < 50);
}
