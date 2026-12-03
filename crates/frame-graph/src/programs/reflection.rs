//! Reading the reflection `slangc` writes of a program: its entry points,
//! which compiling checks are the ones the technique names, and the name,
//! offset and size of each field of its push data, which loading a
//! technique checks against the layout its pass's bindings give (design
//! 0003, "Techniques", R14).
//!
//! Only what the checks need is read, so the rest of the reflection, which
//! changes between SDK versions, can change freely.
//!
//! A shader declares its push data in one of two ways, which Slang lays
//! out alike: a global `ConstantBuffer` of a struct, with
//! `[[vk::push_constant]]`, whose fields are the push data's, or an entry
//! point's `uniform` parameters, each a field, or one struct whose fields
//! are. A program's stages share its push data, so
//! [`ProgramReflection::push_data`] finds what the stages it's created
//! with declare.

use serde::Deserialize;

use crate::push_data::PushField;

/// What's read of a program's reflection.
#[derive(Deserialize)]
struct Reflection {
    /// The program's global parameters.
    parameters: Vec<Parameter>,
    /// The program's entry points.
    #[serde(rename = "entryPoints", default)]
    entry_points: Vec<EntryPointReflection>,
}

/// What's read of an entry point's reflection.
#[derive(Deserialize)]
struct EntryPointReflection {
    /// Its name.
    name: String,
    /// Its stage.
    stage: String,
    /// Its parameters.
    #[serde(default)]
    parameters: Vec<Parameter>,
}

/// A program's reflection, as far as it's read.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct ProgramReflection {
    /// The fields of the push data it declares with
    /// `[[vk::push_constant]]`, in order, or none.
    global_push_data: Vec<PushField>,
    /// Its entry points.
    pub(super) entry_points: Vec<EntryPoint>,
}

/// An entry point of a program.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct EntryPoint {
    /// Its name.
    pub(super) name: String,
    /// Its stage, as Slang names it: `vertex`, `fragment` or `compute`.
    pub(super) stage: String,
    /// The fields of the push data its `uniform` parameters declare, in
    /// order, or none.
    push_data: Vec<PushField>,
}

/// A parameter, global or of an entry point, as far as it's read: its
/// name, how it's bound, and its type, which is read only if it's push
/// data.
#[derive(Deserialize)]
struct Parameter {
    /// Its name.
    #[serde(default)]
    name: String,
    /// How it's bound, which a parameter bound in several ways, or an
    /// entry point's varying input, doesn't have.
    binding: Option<ParameterBinding>,
    /// Its type.
    #[serde(rename = "type")]
    parameter_type: serde_json::Value,
}

/// How a parameter is bound.
#[derive(Deserialize)]
struct ParameterBinding {
    /// The kind of binding: `pushConstantBuffer` for global push data, and
    /// `uniform` for an entry point's push data.
    kind: String,
    /// Where a `uniform` parameter starts in the push data, in bytes.
    #[serde(default)]
    offset: u32,
    /// How many bytes a `uniform` parameter takes.
    #[serde(default)]
    size: u32,
}

/// Global push data's type: a buffer of a struct.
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

impl ProgramReflection {
    /// The push data the entry points `used`, those the program is created
    /// with, share: what they declare as `uniform` parameters, or else what
    /// the program declares with `[[vk::push_constant]]`, or none. Stages
    /// share bytes, not names, so ones that lay out the same fields under
    /// other names agree, and the fields take the first one's names.
    ///
    /// # Errors
    ///
    /// Returns what's wrong, to follow the shader's name, if the program
    /// declares push data both ways, or two of `used` lay out their push
    /// data differently.
    pub(super) fn push_data(&self, used: &[&EntryPoint]) -> Result<Vec<PushField>, String> {
        let mut declaring = used
            .iter()
            .filter(|entry_point| !entry_point.push_data.is_empty());
        let Some(first) = declaring.next() else {
            return Ok(self.global_push_data.clone());
        };
        if !self.global_push_data.is_empty() {
            return Err(format!(
                "declares push data with `[[vk::push_constant]]` and as entry point {:?}'s \
                 `uniform` parameters: declare it once",
                first.name
            ));
        }
        let layout = |fields: &[PushField]| -> Vec<(u32, u32)> {
            fields
                .iter()
                .map(|field| (field.offset, field.size))
                .collect()
        };
        if let Some(other) =
            declaring.find(|other| layout(&other.push_data) != layout(&first.push_data))
        {
            return Err(format!(
                "has entry points {:?} and {:?}, which declare different push data, but a \
                 program's stages share it",
                first.name, other.name
            ));
        }
        Ok(first.push_data.clone())
    }
}

/// The program `reflection`, the JSON `slangc` writes, describes.
///
/// # Errors
///
/// Returns why if `reflection` isn't JSON, or isn't as this reads it.
pub(super) fn read(reflection: &str) -> Result<ProgramReflection, String> {
    let reflection: Reflection = serde_json::from_str(reflection)
        .map_err(|err| format!("slangc's reflection couldn't be read ({err})"))?;
    let entry_points = reflection
        .entry_points
        .into_iter()
        .map(|entry_point| {
            Ok(EntryPoint {
                push_data: entry_point_push_data(&entry_point.parameters)?,
                name: entry_point.name,
                stage: entry_point.stage,
            })
        })
        .collect::<Result<_, String>>()?;
    Ok(ProgramReflection {
        global_push_data: global_push_data(&reflection.parameters)?,
        entry_points,
    })
}

/// Whether `parameter` is bound as `kind`.
fn is_bound_as(parameter: &Parameter, kind: &str) -> bool {
    parameter
        .binding
        .as_ref()
        .is_some_and(|binding| binding.kind == kind)
}

/// The fields of the push data among `parameters`, a program's global
/// parameters, in order, or none if it declares none there.
///
/// # Errors
///
/// Returns why if the push data isn't as this reads it.
fn global_push_data(parameters: &[Parameter]) -> Result<Vec<PushField>, String> {
    let Some(push_data) = parameters
        .iter()
        .find(|parameter| is_bound_as(parameter, "pushConstantBuffer"))
    else {
        return Ok(Vec::new());
    };
    let push_data = PushDataType::deserialize(&push_data.parameter_type)
        .map_err(|err| format!("slangc's reflection of the push data couldn't be read ({err})"))?;
    Ok(fields(push_data.element_type, 0))
}

/// The fields of the push data an entry point's `uniform` parameters,
/// among `parameters`, declare, in order: each parameter, or the fields of
/// the only one, if it's a struct.
///
/// # Errors
///
/// Returns why if a struct parameter isn't as this reads it.
fn entry_point_push_data(parameters: &[Parameter]) -> Result<Vec<PushField>, String> {
    let uniforms: Vec<_> = parameters
        .iter()
        .filter(|parameter| is_bound_as(parameter, "uniform"))
        .collect();
    if let [parameter] = uniforms.as_slice()
        && parameter
            .parameter_type
            .get("kind")
            .and_then(serde_json::Value::as_str)
            == Some("struct")
    {
        let fields_of = Struct::deserialize(&parameter.parameter_type).map_err(|err| {
            format!("slangc's reflection of the push data couldn't be read ({err})")
        })?;
        let offset = parameter
            .binding
            .as_ref()
            .map_or(0, |binding| binding.offset);
        return Ok(fields(fields_of, offset));
    }
    Ok(uniforms
        .into_iter()
        .map(|parameter| {
            let binding = parameter.binding.as_ref();
            PushField {
                name: parameter.name.clone(),
                offset: binding.map_or(0, |binding| binding.offset),
                size: binding.map_or(0, |binding| binding.size),
            }
        })
        .collect())
}

/// The fields of `fields_of`, a struct that starts `offset` bytes into the
/// push data, as push data's.
fn fields(fields_of: Struct, offset: u32) -> Vec<PushField> {
    fields_of
        .fields
        .into_iter()
        .map(|field| PushField {
            name: field.name,
            offset: offset.saturating_add(field.binding.offset),
            size: field.binding.size,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A push data field named `name`, `size` bytes at `offset`.
    fn field(name: &str, offset: u32, size: u32) -> PushField {
        PushField {
            name: name.to_owned(),
            offset,
            size,
        }
    }

    /// The push data's fields are read, in order, beside a parameter that
    /// isn't push data, and the entry points, with what isn't read left
    /// out.
    #[test]
    fn push_data_and_entry_points_are_read() {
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
            ],
            "entryPoints": [
                {"name": "vertexMain", "stage": "vertex", "parameters": []},
                {"name": "fragmentMain", "stage": "fragment"}
            ]
        }"#;
        let entry_point = |name: &str, stage: &str| EntryPoint {
            name: name.to_owned(),
            stage: stage.to_owned(),
            push_data: Vec::new(),
        };
        let reflection = read(reflection).expect("the reflection is read");
        assert_eq!(
            reflection,
            ProgramReflection {
                global_push_data: vec![field("scale", 0, 4), field("colour", 8, 8)],
                entry_points: vec![
                    entry_point("vertexMain", "vertex"),
                    entry_point("fragmentMain", "fragment"),
                ],
            }
        );
        let used: Vec<_> = reflection.entry_points.iter().collect();
        assert_eq!(
            reflection.push_data(&used),
            Ok(vec![field("scale", 0, 4), field("colour", 8, 8)])
        );
    }

    /// An entry point's `uniform` parameters are its push data, each a
    /// field, or the fields of the only one, a struct, past its varying
    /// inputs.
    #[test]
    fn entry_point_push_data_is_read() {
        let reflection = r#"{
            "parameters": [],
            "entryPoints": [
                {
                    "name": "fields",
                    "stage": "vertex",
                    "parameters": [
                        {"name": "id", "semanticName": "SV_VERTEXID", "type": {"kind": "scalar"}},
                        {
                            "name": "scale",
                            "binding": {"kind": "uniform", "offset": 0, "size": 4},
                            "type": {"kind": "scalar"}
                        },
                        {
                            "name": "colour",
                            "binding": {"kind": "uniform", "offset": 8, "size": 8},
                            "type": {"kind": "pointer"}
                        }
                    ]
                },
                {
                    "name": "a struct",
                    "stage": "fragment",
                    "parameters": [
                        {
                            "name": "push",
                            "binding": {"kind": "uniform", "offset": 0, "size": 16},
                            "type": {
                                "kind": "struct",
                                "fields": [
                                    {"name": "scale", "binding": {"offset": 0, "size": 4}},
                                    {"name": "colour", "binding": {"offset": 8, "size": 8}}
                                ]
                            }
                        }
                    ]
                }
            ]
        }"#;
        let reflection = read(reflection).expect("the reflection is read");
        let expected = vec![field("scale", 0, 4), field("colour", 8, 8)];
        for entry_point in &reflection.entry_points {
            assert_eq!(entry_point.push_data, expected, "{}", entry_point.name);
        }
        let used: Vec<_> = reflection.entry_points.iter().collect();
        assert_eq!(reflection.push_data(&used), Ok(expected.clone()));
        assert_eq!(reflection.push_data(&used[1..]), Ok(expected));
    }

    /// A program's stages share their push data, so a program that declares
    /// it both ways, or with stages that lay it out differently, is a
    /// mistake, but a stage that declares none, or names its fields
    /// differently, is fine.
    #[test]
    fn push_data_is_declared_once() {
        let entry_point = |name: &str, push_data| EntryPoint {
            name: name.to_owned(),
            stage: "vertex".to_owned(),
            push_data,
        };
        let declared = entry_point("declared", vec![field("scale", 0, 4)]);
        let different = entry_point("different", vec![field("scale", 0, 8)]);
        let renamed = entry_point("renamed", vec![field("s", 0, 4)]);
        let none = entry_point("none", Vec::new());
        let reflection = |global_push_data| ProgramReflection {
            global_push_data,
            entry_points: Vec::new(),
        };

        assert_eq!(
            reflection(Vec::new()).push_data(&[&none, &declared]),
            Ok(vec![field("scale", 0, 4)])
        );
        assert_eq!(
            reflection(Vec::new()).push_data(&[&declared, &renamed]),
            Ok(vec![field("scale", 0, 4)])
        );
        assert_eq!(
            reflection(vec![field("scale", 0, 4)]).push_data(&[&none]),
            Ok(vec![field("scale", 0, 4)])
        );
        assert_eq!(
            reflection(vec![field("scale", 0, 4)]).push_data(&[&declared]),
            Err(
                "declares push data with `[[vk::push_constant]]` and as entry point \
                 \"declared\"'s `uniform` parameters: declare it once"
                    .to_owned()
            )
        );
        assert_eq!(
            reflection(Vec::new()).push_data(&[&declared, &none, &different]),
            Err(
                "has entry points \"declared\" and \"different\", which declare different \
                 push data, but a program's stages share it"
                    .to_owned()
            )
        );
    }

    /// A program with no push data has no fields.
    #[test]
    fn no_push_data_has_no_fields() {
        let reflection = read(r#"{"parameters": []}"#).expect("the reflection is read");
        assert_eq!(reflection.push_data(&[]), Ok(Vec::new()));
    }

    /// Reflection that isn't JSON, or whose push data isn't a struct, is
    /// an error.
    #[test]
    fn unreadable_reflection_is_an_error() {
        let error = read("not JSON").expect_err("it isn't JSON");
        assert!(
            error.starts_with("slangc's reflection couldn't be read"),
            "{error}"
        );
        let reflection = r#"{"parameters": [
            {"binding": {"kind": "pushConstantBuffer"}, "type": {"kind": "constantBuffer"}}
        ]}"#;
        let error = read(reflection).expect_err("its push data has no struct");
        assert!(
            error.starts_with("slangc's reflection of the push data couldn't be read"),
            "{error}"
        );
    }
}
