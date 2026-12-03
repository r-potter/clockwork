//! Reading a program's push data from the reflection `slangc` writes
//! (design 0003, "Techniques", R14): the name, offset and size of each
//! field, which loading a technique checks against the layout its pass's
//! bindings give.
//!
//! Only what the check needs is read, so the rest of the reflection, which
//! changes between SDK versions, can change freely. A program's push data
//! is the parameter its shaders declare with `[[vk::push_constant]]`.

use serde::Deserialize;

use crate::push_data::PushField;

/// What's read of a program's reflection.
#[derive(Deserialize)]
struct Reflection {
    /// The program's global parameters.
    parameters: Vec<Parameter>,
}

/// A global parameter, as far as it's read: whether it's the push data,
/// and its type, which is read only if it is.
#[derive(Deserialize)]
struct Parameter {
    /// How it's bound, which a parameter bound in several ways doesn't
    /// have.
    binding: Option<ParameterBinding>,
    /// Its type.
    #[serde(rename = "type")]
    parameter_type: serde_json::Value,
}

/// How a parameter is bound.
#[derive(Deserialize)]
struct ParameterBinding {
    /// The kind of binding, `pushConstantBuffer` for the push data.
    kind: String,
}

/// The push data's type: a buffer of a struct.
#[derive(Deserialize)]
struct PushDataType {
    /// The struct.
    #[serde(rename = "elementType")]
    element_type: Struct,
}

/// A struct, as far as it's read.
#[derive(Deserialize)]
struct Struct {
    /// Its fields, in order.
    fields: Vec<Field>,
}

/// A field of a struct.
#[derive(Deserialize)]
struct Field {
    /// Its name.
    name: String,
    /// Where it is.
    binding: FieldBinding,
}

/// Where a field is in its struct.
#[derive(Deserialize)]
struct FieldBinding {
    /// Where it starts, in bytes.
    offset: u32,
    /// How many bytes it takes.
    size: u32,
}

/// The fields of the push data in `reflection`, the JSON `slangc` writes,
/// in order, or none if the program has no push data.
///
/// # Errors
///
/// Returns why if `reflection` isn't JSON, or its push data isn't as this
/// reads it.
pub(super) fn push_data(reflection: &str) -> Result<Vec<PushField>, String> {
    let reflection: Reflection = serde_json::from_str(reflection)
        .map_err(|err| format!("slangc's reflection couldn't be read ({err})"))?;
    let push_data = reflection.parameters.into_iter().find(|parameter| {
        parameter
            .binding
            .as_ref()
            .is_some_and(|binding| binding.kind == "pushConstantBuffer")
    });
    let Some(push_data) = push_data else {
        return Ok(Vec::new());
    };
    let push_data = PushDataType::deserialize(&push_data.parameter_type)
        .map_err(|err| format!("slangc's reflection of the push data couldn't be read ({err})"))?;
    Ok(push_data
        .element_type
        .fields
        .into_iter()
        .map(|field| PushField {
            name: field.name,
            offset: field.binding.offset,
            size: field.binding.size,
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The push data's fields are read, in order, beside a parameter that
    /// isn't push data, and with what isn't read left out.
    #[test]
    fn push_data_fields_are_read() {
        let reflection = r#"{
            "version": "1.1",
            "parameters": [
                {
                    "name": "other",
                    "binding": {"kind": "descriptorTableSlot", "index": 0},
                    "type": {"kind": "resource"}
                },
                {
                    "name": "push",
                    "binding": {"kind": "pushConstantBuffer", "index": 0},
                    "type": {
                        "kind": "constantBuffer",
                        "elementType": {
                            "kind": "struct",
                            "name": "PushData",
                            "fields": [
                                {
                                    "name": "scale",
                                    "type": {"kind": "scalar", "scalarType": "float32"},
                                    "binding": {"kind": "uniform", "offset": 0, "size": 4}
                                },
                                {
                                    "name": "colour",
                                    "type": {"kind": "pointer"},
                                    "binding": {"kind": "uniform", "offset": 8, "size": 8}
                                }
                            ]
                        }
                    }
                }
            ]
        }"#;
        let field = |name: &str, offset, size| PushField {
            name: name.to_owned(),
            offset,
            size,
        };
        assert_eq!(
            push_data(reflection),
            Ok(vec![field("scale", 0, 4), field("colour", 8, 8)])
        );
    }

    /// A program with no push data has no fields.
    #[test]
    fn no_push_data_has_no_fields() {
        assert_eq!(push_data(r#"{"parameters": []}"#), Ok(Vec::new()));
    }

    /// Reflection that isn't JSON, or whose push data isn't a struct, is
    /// an error.
    #[test]
    fn unreadable_reflection_is_an_error() {
        let error = push_data("not JSON").expect_err("it isn't JSON");
        assert!(
            error.starts_with("slangc's reflection couldn't be read"),
            "{error}"
        );
        let reflection = r#"{"parameters": [
            {"binding": {"kind": "pushConstantBuffer"}, "type": {"kind": "constantBuffer"}}
        ]}"#;
        let error = push_data(reflection).expect_err("its push data has no struct");
        assert!(
            error.starts_with("slangc's reflection of the push data couldn't be read"),
            "{error}"
        );
    }
}
