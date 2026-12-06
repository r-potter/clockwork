//! Lights (design 0004, "Lights", R10): `KHR_lights_punctual`'s lights,
//! in its photometric units, converted with no I/O.

use std::f32::consts::FRAC_PI_2;

use clockwork_scene::{Light, LightId, LightKind};
use glam::Vec3;
use gltf::Document;
use gltf::khr_lights_punctual::Kind;

use crate::error::require_in_range;
use crate::{ImportIssue, ImportReport, IssueKind, SkippedFeature};

/// The lights the imported nodes place, each converted once, in the order
/// they're first placed. A light no imported node places adds nothing to
/// the scene.
pub(crate) struct SceneLights {
    /// Each glTF light's conversion, by index, once it's been converted:
    /// its ID, or `None` if it was skipped.
    ids: Vec<Option<Option<LightId>>>,
    /// The converted lights, by [`LightId`].
    lights: Vec<Light>,
}

impl SceneLights {
    /// No lights yet, for `document`'s.
    pub(crate) fn new(document: &Document) -> Self {
        Self {
            ids: vec![None; document.lights().map_or(0, Iterator::count)],
            lights: Vec::new(),
        }
    }

    /// The ID of `light`, converting it the first time it's placed. A
    /// light with a value out of range is skipped and reported, once, and
    /// has no ID (R12).
    pub(crate) fn id(
        &mut self,
        light: &gltf::khr_lights_punctual::Light<'_>,
        report: &mut ImportReport,
    ) -> Option<LightId> {
        *self.ids[light.index()].get_or_insert_with(|| match convert_light(light) {
            Ok(converted) => {
                self.lights.push(converted);
                Some(LightId(
                    u32::try_from(self.lights.len() - 1).expect("a light's index is a u32"),
                ))
            }
            Err(reason) => {
                report.issues.push(ImportIssue {
                    location: format!("/extensions/KHR_lights_punctual/lights/{}", light.index()),
                    name: light.name().map(str::to_owned),
                    kind: IssueKind::Skipped {
                        feature: SkippedFeature::Light,
                        reason,
                    },
                });
                None
            }
        })
    }

    /// The converted lights, by [`LightId`].
    pub(crate) fn into_lights(self) -> Vec<Light> {
        self.lights
    }
}

/// `light` in `KHR_lights_punctual`'s photometric units (design 0004,
/// "Lights"), or, if a value is out of the range the extension gives it,
/// why it's skipped, written to follow a comma. A directional light's
/// range, which the extension says has no effect, is dropped unchecked, so
/// a sun an exporter gives a range of 0 is still imported.
fn convert_light(light: &gltf::khr_lights_punctual::Light<'_>) -> Result<Light, String> {
    let color = light.color();
    for (component, value) in ["r", "g", "b"].iter().zip(color) {
        require_in_range(
            &format!("color/{component}"),
            value,
            (0.0..=1.0).contains(&value),
            "in [0, 1]",
        )?;
    }
    let intensity = light.intensity();
    require_in_range(
        "intensity",
        intensity,
        intensity >= 0.0,
        "finite and at least 0",
    )?;
    // A point or spot light's range, checked.
    let range = || {
        if let Some(range) = light.range() {
            require_in_range("range", range, range > 0.0, "finite and above 0")?;
        }
        Ok::<_, String>(light.range())
    };
    let kind = match light.kind() {
        Kind::Directional => LightKind::Directional {
            illuminance: intensity,
        },
        Kind::Point => LightKind::Point {
            intensity,
            range: range()?,
        },
        Kind::Spot {
            inner_cone_angle,
            outer_cone_angle,
        } => {
            require_in_range(
                "spot/outerConeAngle",
                outer_cone_angle,
                outer_cone_angle > 0.0 && outer_cone_angle <= FRAC_PI_2,
                "above 0 and at most π/2",
            )?;
            require_in_range(
                "spot/innerConeAngle",
                inner_cone_angle,
                inner_cone_angle >= 0.0 && inner_cone_angle < outer_cone_angle,
                "at least 0 and below outerConeAngle",
            )?;
            LightKind::Spot {
                intensity,
                range: range()?,
                inner_cone_angle,
                outer_cone_angle,
            }
        }
    };
    Ok(Light {
        name: light.name().map(str::to_owned),
        color: Vec3::from(color),
        kind,
    })
}

#[cfg(test)]
mod tests {
    use clockwork_assets::{AssetPath, MemorySource};
    use serde_json::{Value, json};

    use super::*;
    use crate::gltf_builder::GltfBuilder;
    use crate::{ImportError, ImportedScene, import};

    /// Imports a document that requires `KHR_lights_punctual`, with
    /// `lights`, and a root node placing each index in `placed`, in order.
    fn import_lights(lights: Value, placed: &[usize]) -> Result<ImportedScene, ImportError> {
        let mut gltf = GltfBuilder::new();
        gltf.set("extensionsUsed", json!(["KHR_lights_punctual"]));
        gltf.set("extensionsRequired", json!(["KHR_lights_punctual"]));
        gltf.set(
            "extensions",
            json!({ "KHR_lights_punctual": { "lights": lights } }),
        );
        let nodes: Vec<Value> = placed
            .iter()
            .map(|&light| json!({ "extensions": { "KHR_lights_punctual": { "light": light } } }))
            .collect();
        let roots: Vec<usize> = (0..nodes.len()).collect();
        gltf.set("nodes", Value::Array(nodes));
        gltf.set("scenes", json!([{ "nodes": roots }]));
        let path = AssetPath::new("scene.gltf").expect("it's a valid path");
        let mut source = MemorySource::default();
        source.insert(path.clone(), gltf.gltf());
        import(&source, &path)
    }

    /// Each issue's text.
    fn issues(imported: &ImportedScene) -> Vec<String> {
        imported
            .report
            .issues
            .iter()
            .map(ToString::to_string)
            .collect()
    }

    /// Each kind of light keeps its photometric intensity, colour, range
    /// and cone angles, with the extension's defaults for those the file
    /// leaves out: white, an intensity of 1, no range, and cone angles of
    /// 0 and π/4. A directional light has no range, so its range is
    /// dropped unchecked (R10).
    #[test]
    fn lights_of_each_kind_are_imported() {
        let lights = json!([
            { "name": "Sun", "type": "directional", "intensity": 100000.0, "color": [1.0, 0.9, 0.8] },
            { "type": "point", "intensity": 800.0, "range": 20.0 },
            {
                "type": "spot",
                "intensity": 50.0,
                "spot": { "innerConeAngle": 0.2, "outerConeAngle": 0.6 },
            },
            { "type": "directional", "range": 0.0 },
            { "type": "spot", "spot": {} },
        ]);
        let imported =
            import_lights(lights, &[0, 1, 2, 3, 4]).unwrap_or_else(|error| panic!("{error}"));
        assert!(imported.report.issues.is_empty(), "{:?}", imported.report);
        let placed: Vec<Option<LightId>> =
            imported.scene.nodes.iter().map(|node| node.light).collect();
        assert_eq!(
            placed,
            (0..5).map(|id| Some(LightId(id))).collect::<Vec<_>>()
        );
        assert_eq!(
            imported.scene.lights,
            [
                Light {
                    name: Some("Sun".to_owned()),
                    color: Vec3::new(1.0, 0.9, 0.8),
                    kind: LightKind::Directional {
                        illuminance: 100_000.0
                    },
                },
                Light {
                    name: None,
                    color: Vec3::ONE,
                    kind: LightKind::Point {
                        intensity: 800.0,
                        range: Some(20.0)
                    },
                },
                Light {
                    name: None,
                    color: Vec3::ONE,
                    kind: LightKind::Spot {
                        intensity: 50.0,
                        range: None,
                        inner_cone_angle: 0.2,
                        outer_cone_angle: 0.6,
                    },
                },
                Light {
                    name: None,
                    color: Vec3::ONE,
                    kind: LightKind::Directional { illuminance: 1.0 },
                },
                Light {
                    name: None,
                    color: Vec3::ONE,
                    kind: LightKind::Spot {
                        intensity: 1.0,
                        range: None,
                        inner_cone_angle: 0.0,
                        outer_cone_angle: std::f32::consts::FRAC_PI_4,
                    },
                },
            ]
        );
    }

    /// A light is converted once however many nodes place it, in the
    /// order nodes first place lights, and one no node places isn't
    /// imported.
    #[test]
    fn lights_are_converted_once_as_placed() {
        let lights = json!([
            { "type": "point", "intensity": 1.0 },
            { "type": "point", "intensity": 2.0 },
            { "type": "point", "intensity": 3.0 },
        ]);
        let imported = import_lights(lights, &[2, 0, 2]).unwrap_or_else(|error| panic!("{error}"));
        let scene = &imported.scene;
        let placed: Vec<Option<LightId>> = scene.nodes.iter().map(|node| node.light).collect();
        assert_eq!(
            placed,
            [Some(LightId(0)), Some(LightId(1)), Some(LightId(0))]
        );
        let kinds: Vec<LightKind> = scene.lights.iter().map(|light| light.kind).collect();
        assert_eq!(
            kinds,
            [3.0, 1.0].map(|intensity| LightKind::Point {
                intensity,
                range: None
            })
        );
    }

    /// A light with a value out of the range `KHR_lights_punctual` gives
    /// it is skipped and reported once, and the nodes that place it have
    /// no light (R12).
    #[test]
    fn lights_out_of_range_are_skipped() {
        let lights = json!([
            { "name": "Dark", "type": "point", "intensity": -1.0 },
            { "type": "point", "intensity": 1e39 },
            { "type": "point", "range": 0.0 },
            { "type": "spot", "range": -1.0, "spot": {} },
            { "type": "point", "color": [1.0, 1.5, 0.0] },
            { "type": "spot", "spot": { "outerConeAngle": 2.0 } },
            { "type": "spot", "spot": { "outerConeAngle": 0.0 } },
            { "type": "spot", "spot": { "innerConeAngle": 0.5, "outerConeAngle": 0.5 } },
            { "type": "spot", "spot": { "innerConeAngle": -0.1 } },
        ]);
        let placed: Vec<usize> = (0..9).chain([0]).collect();
        let imported = import_lights(lights, &placed).unwrap_or_else(|error| panic!("{error}"));
        assert!(imported.scene.lights.is_empty());
        assert!(imported.scene.nodes.iter().all(|node| node.light.is_none()));
        let at = |index: usize| format!("/extensions/KHR_lights_punctual/lights/{index}");
        assert_eq!(
            issues(&imported),
            [
                format!(
                    "{} \"Dark\": skipped light, since its intensity is -1, but must be finite \
                     and at least 0",
                    at(0)
                ),
                format!(
                    "{}: skipped light, since its intensity is inf, but must be finite and at \
                     least 0",
                    at(1)
                ),
                format!(
                    "{}: skipped light, since its range is 0, but must be finite and above 0",
                    at(2)
                ),
                format!(
                    "{}: skipped light, since its range is -1, but must be finite and above 0",
                    at(3)
                ),
                format!(
                    "{}: skipped light, since its color/g is 1.5, but must be in [0, 1]",
                    at(4)
                ),
                format!(
                    "{}: skipped light, since its spot/outerConeAngle is 2, but must be above 0 \
                     and at most π/2",
                    at(5)
                ),
                format!(
                    "{}: skipped light, since its spot/outerConeAngle is 0, but must be above 0 \
                     and at most π/2",
                    at(6)
                ),
                format!(
                    "{}: skipped light, since its spot/innerConeAngle is 0.5, but must be at \
                     least 0 and below outerConeAngle",
                    at(7)
                ),
                format!(
                    "{}: skipped light, since its spot/innerConeAngle is -0.1, but must be at \
                     least 0 and below outerConeAngle",
                    at(8)
                ),
            ]
        );
    }

    /// A malformed light, such as a spot light without its cone or a node
    /// placing a light the file doesn't have, is invalid glTF, which fails
    /// the import.
    #[test]
    fn malformed_lights_are_errors() {
        let error = import_lights(json!([{ "type": "spot" }]), &[0]).expect_err("it's malformed");
        assert_eq!(
            error.to_string(),
            "can't import scene.gltf: invalid glTF: /extensions/KHR_lights_punctual/lights/0/spot \
             is missing"
        );
        let error = import_lights(json!([{ "type": "point" }]), &[1]).expect_err("it's malformed");
        assert_eq!(
            error.to_string(),
            "can't import scene.gltf: invalid glTF: /nodes/0/extensions/KHR_lights_punctual/light \
             is an index out of range"
        );
    }
}
