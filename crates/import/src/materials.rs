//! Materials (design 0004, "Mapping glTF materials", R7): each glTF
//! material a converted submesh uses, as a `UsdPreviewSurface` [`Material`],
//! converted once, in the order submeshes first use them.

use std::ops::RangeInclusive;

use clockwork_scene::{Image, Input, Material, MaterialId};
use glam::Vec3;
use gltf::material::AlphaMode;

use crate::images::SceneImages;
use crate::{ImportIssue, ImportReport, IssueKind, SkippedFeature};

/// glTF's default material, for a primitive with none: base colour 1,
/// metallic 1, roughness 1, opaque and one-sided ("Mapping glTF
/// materials").
pub(crate) fn gltf_default_material() -> Material {
    Material {
        diffuse_color: Input::constant(Vec3::ONE),
        emissive_color: Input::constant(Vec3::ZERO),
        metallic: Input::constant(1.0),
        roughness: Input::constant(1.0),
        opacity: Input::constant(1.0),
        opacity_threshold: 0.0,
        ior: 1.5,
        normal: None,
        occlusion: Input::constant(1.0),
        ..Material::default()
    }
}

/// The materials a scene's submeshes use: each glTF material, and glTF's
/// default material, converted when a submesh first uses it, so a material
/// nothing uses adds nothing to the scene, with the images they read.
pub(crate) struct SceneMaterials<'a> {
    /// The converted materials, by [`MaterialId`].
    materials: Vec<Material>,
    /// Each glTF material's ID, by its index, once a submesh uses it.
    ids: Vec<Option<MaterialId>>,
    /// The default material's ID, once a submesh with no material uses it.
    default_id: Option<MaterialId>,
    /// The images the converted materials' textures read.
    images: SceneImages<'a>,
}

impl<'a> SceneMaterials<'a> {
    /// No materials yet, for `document`'s, whose textures read `images`.
    pub(crate) fn new(document: &gltf::Document, images: SceneImages<'a>) -> Self {
        Self {
            materials: Vec::new(),
            ids: vec![None; document.materials().len()],
            default_id: None,
            images,
        }
    }

    /// The ID of `material`, which a submesh uses, converting it if no
    /// submesh has yet. What converting it reports goes in `report`.
    pub(crate) fn id(
        &mut self,
        material: &gltf::Material<'_>,
        report: &mut ImportReport,
    ) -> MaterialId {
        let id = match material.index() {
            Some(index) => &mut self.ids[index],
            None => &mut self.default_id,
        };
        *id.get_or_insert_with(|| {
            self.materials.push(match material.index() {
                Some(index) => convert_material(material, index, &mut self.images, report),
                None => gltf_default_material(),
            });
            MaterialId(
                u32::try_from(self.materials.len() - 1).expect("a material's index is a u32"),
            )
        })
    }

    /// The converted materials, by [`MaterialId`], and the images they
    /// read, by [`ImageId`](clockwork_scene::ImageId), with each image of
    /// `document` they don't read reported as skipped in `report`.
    pub(crate) fn into_materials_and_images(
        self,
        document: &gltf::Document,
        report: &mut ImportReport,
    ) -> (Vec<Material>, Vec<Image>) {
        (self.materials, self.images.into_images(document, report))
    }
}

/// Converts `material`, the glTF material at `index`, whose textures read
/// `images`, as "Mapping glTF materials" sets out. A value outside the
/// range glTF gives it is skipped and reported at its JSON pointer, and
/// glTF's default used in its place, for each component that's out of
/// range. Textures are reported as skipped, since they aren't imported
/// yet, but the images they read are decoded, so the scene has them.
fn convert_material(
    material: &gltf::Material<'_>,
    index: usize,
    images: &mut SceneImages<'_>,
    report: &mut ImportReport,
) -> Material {
    let pbr = material.pbr_metallic_roughness();
    let textures = [
        (
            "pbrMetallicRoughness/baseColorTexture",
            pbr.base_color_texture().map(|info| info.texture()),
        ),
        (
            "pbrMetallicRoughness/metallicRoughnessTexture",
            pbr.metallic_roughness_texture().map(|info| info.texture()),
        ),
        (
            "normalTexture",
            material.normal_texture().map(|info| info.texture()),
        ),
        (
            "occlusionTexture",
            material.occlusion_texture().map(|info| info.texture()),
        ),
        (
            "emissiveTexture",
            material.emissive_texture().map(|info| info.texture()),
        ),
    ];
    // Until a later PR of this slice imports texture inputs, the images
    // the material's textures read are decoded, so the scene has them.
    for (_, texture) in &textures {
        if let Some(texture) = texture {
            images.id(&texture.source(), report);
        }
    }
    let mut values = MaterialValues {
        location: format!("/materials/{index}"),
        report,
    };
    for (path, texture) in &textures {
        if texture.is_some() {
            values.skipped(
                path,
                "since textures aren't imported yet, so the material uses its factors alone"
                    .to_owned(),
            );
        }
    }
    let [red, green, blue, alpha] = values.checked(
        "pbrMetallicRoughness/baseColorFactor",
        pbr.base_color_factor(),
        UNIT,
        [1.0; 4],
    );
    let [metallic] = values.checked(
        "pbrMetallicRoughness/metallicFactor",
        [pbr.metallic_factor()],
        UNIT,
        [1.0],
    );
    let [roughness] = values.checked(
        "pbrMetallicRoughness/roughnessFactor",
        [pbr.roughness_factor()],
        UNIT,
        [1.0],
    );
    let emissive = values.checked("emissiveFactor", material.emissive_factor(), UNIT, [0.0; 3]);
    // `KHR_materials_emissive_strength` scales the emissive factor past 1.
    let strength = material.emissive_strength().unwrap_or(1.0);
    let [strength] = values.checked(
        "extensions/KHR_materials_emissive_strength/emissiveStrength",
        [strength],
        AT_LEAST_0,
        [1.0],
    );
    // `KHR_materials_ior` allows 0, an infinite index that makes the
    // material specular-glossiness, which the engine doesn't support.
    let ior_path = "extensions/KHR_materials_ior/ior";
    let ior = material.ior().unwrap_or(1.5);
    let ior = if ior == 0.0 {
        values.skipped(
            ior_path,
            "since an ior of 0, which makes the material specular-glossiness, isn't supported, so glTF's default is used"
                .to_owned(),
        );
        1.5
    } else if AT_LEAST_1.contains(&ior) {
        ior
    } else {
        values.skipped(
            ior_path,
            "since it isn't 0 or finite and at least 1, as the extension requires, so glTF's default is used"
                .to_owned(),
        );
        1.5
    };
    // Opacity masks or blends only in those modes. A cutoff of 0 keeps
    // every texel, but `UsdPreviewSurface` reads a threshold of 0 as no
    // mask, which would blend, so it's opaque.
    let (opacity, opacity_threshold) = match material.alpha_mode() {
        AlphaMode::Opaque => (1.0, 0.0),
        AlphaMode::Mask => {
            let cutoff = material.alpha_cutoff().unwrap_or(0.5);
            let [cutoff] = values.checked("alphaCutoff", [cutoff], AT_LEAST_0, [0.5]);
            if cutoff == 0.0 {
                (1.0, 0.0)
            } else {
                (alpha, cutoff)
            }
        }
        AlphaMode::Blend => (alpha, 0.0),
    };
    Material {
        name: material.name().map(str::to_owned),
        diffuse_color: Input::constant(Vec3::new(red, green, blue)),
        emissive_color: Input::constant(Vec3::from(emissive) * strength),
        metallic: Input::constant(metallic),
        roughness: Input::constant(roughness),
        opacity: Input::constant(opacity),
        opacity_threshold,
        ior,
        ..gltf_default_material()
    }
}

/// The range glTF gives factors that scale a texture's values.
const UNIT: RangeInclusive<f32> = 0.0..=1.0;

/// The range of a value that's finite and at least 0.
const AT_LEAST_0: RangeInclusive<f32> = 0.0..=f32::MAX;

/// The range of a value that's finite and at least 1.
const AT_LEAST_1: RangeInclusive<f32> = 1.0..=f32::MAX;

/// Checks a material's values, reporting those it skips at their JSON
/// pointers.
struct MaterialValues<'a> {
    /// The material's JSON pointer.
    location: String,
    /// Where skipped values are reported.
    report: &'a mut ImportReport,
}

impl MaterialValues<'_> {
    /// `values`, the material's value at `path` within it, with each
    /// component outside `range` replaced by that of `default`, glTF's
    /// default, and the value reported as skipped if any is. A range that
    /// ends at `f32::MAX` is written as having no end.
    fn checked<const N: usize>(
        &mut self,
        path: &str,
        values: [f32; N],
        range: RangeInclusive<f32>,
        default: [f32; N],
    ) -> [f32; N] {
        let mut checked = values;
        let mut is_any_out_of_range = false;
        for (value, default) in checked.iter_mut().zip(default) {
            if !range.contains(value) {
                *value = default;
                is_any_out_of_range = true;
            }
        }
        if !is_any_out_of_range {
            return checked;
        }
        let requirement = if *range.end() == f32::MAX {
            format!("finite and at least {}", range.start())
        } else {
            format!("in [{}, {}]", range.start(), range.end())
        };
        let reason = if N == 1 {
            format!("since it isn't {requirement}, so glTF's default is used")
        } else {
            format!(
                "since a component isn't {requirement}, so glTF's default is used for each that isn't"
            )
        };
        self.skipped(path, reason);
        checked
    }

    /// Reports the material's value at `path` within it as skipped, for
    /// `reason`, written to follow a comma, at the value's JSON pointer.
    fn skipped(&mut self, path: &str, reason: String) {
        let name = path.rsplit('/').next().unwrap_or(path);
        self.report.issues.push(ImportIssue {
            location: format!("{}/{path}", self.location),
            name: None,
            kind: IssueKind::Skipped {
                feature: SkippedFeature::MaterialValue {
                    name: name.to_owned(),
                },
                reason,
            },
        });
    }
}

#[cfg(test)]
mod tests {
    use clockwork_assets::{AssetPath, MemorySource};
    use clockwork_scene::Material;
    use glam::Vec3;
    use serde_json::{Value, json};

    use super::*;
    use crate::gltf_builder::GltfBuilder;
    use crate::{ImportedScene, import};

    /// glTF's `componentType` for `FLOAT`.
    const FLOAT: u32 = 5126;

    /// Imports a document with `materials`, and a mesh with a triangle for
    /// each of `uses`, using the material it gives, or none.
    fn import_materials(materials: Value, uses: &[Option<usize>]) -> ImportedScene {
        import_materials_with(GltfBuilder::new(), materials, uses)
    }

    /// Imports `gltf`, as [`import_materials`] imports a new document.
    fn import_materials_with(
        mut gltf: GltfBuilder,
        materials: Value,
        uses: &[Option<usize>],
    ) -> ImportedScene {
        let position = gltf.positions(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        let normal = gltf.accessor(&[[0.0_f32, 0.0, 1.0]; 3], FLOAT, "VEC3");
        let primitives: Vec<Value> = uses
            .iter()
            .map(|material| {
                let mut primitive =
                    json!({ "attributes": { "POSITION": position, "NORMAL": normal } });
                if let Some(material) = material {
                    primitive["material"] = json!(material);
                }
                primitive
            })
            .collect();
        gltf.set("materials", materials);
        gltf.push("meshes", json!({ "primitives": primitives }));
        gltf.set("nodes", json!([{ "mesh": 0 }]));
        gltf.set("scenes", json!([{ "nodes": [0] }]));
        let path = AssetPath::new("materials.gltf").expect("it's a valid path");
        let mut source = MemorySource::default();
        source.insert(path.clone(), gltf.gltf());
        import(&source, &path).unwrap_or_else(|error| panic!("{error}"))
    }

    /// The one material `material` imports as.
    fn imported(material: Value) -> Material {
        let imported = import_materials(json!([material]), &[Some(0)]);
        assert!(imported.report.issues.is_empty(), "{:?}", imported.report);
        imported.scene.materials[0].clone()
    }

    /// A material's factors become its inputs' constants, and inputs
    /// glTF has no counterpart for keep `UsdPreviewSurface`'s defaults
    /// (R7).
    #[test]
    fn factors_become_constants() {
        let material = imported(json!({
            "name": "Brass",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.5, 0.25, 0.125, 0.75],
                "metallicFactor": 0.75,
                "roughnessFactor": 0.375,
            },
            "emissiveFactor": [0.25, 0.5, 1.0],
        }));
        assert_eq!(
            material,
            Material {
                name: Some("Brass".to_owned()),
                diffuse_color: Input::constant(Vec3::new(0.5, 0.25, 0.125)),
                emissive_color: Input::constant(Vec3::new(0.25, 0.5, 1.0)),
                metallic: Input::constant(0.75),
                roughness: Input::constant(0.375),
                ..gltf_default_material()
            }
        );
        assert_eq!(material.clearcoat, Material::default().clearcoat);
        assert!(!material.use_specular_workflow);
    }

    /// `KHR_materials_emissive_strength` scales the emissive colour, and
    /// `KHR_materials_ior` sets the index of refraction (R7).
    #[test]
    fn material_extensions_are_applied() {
        let material = imported(json!({
            "emissiveFactor": [1, 0.5, 0],
            "extensions": {
                "KHR_materials_emissive_strength": { "emissiveStrength": 4 },
                "KHR_materials_ior": { "ior": 1.25 },
            },
        }));
        assert_eq!(
            material.emissive_color,
            Input::constant(Vec3::new(4.0, 2.0, 0.0))
        );
        assert_eq!(material.ior, 1.25);
    }

    /// A material with nothing set has glTF's defaults, which are its
    /// default material's (R7).
    #[test]
    fn unset_factors_are_gltfs_defaults() {
        assert_eq!(imported(json!({})), gltf_default_material());
    }

    /// Each alpha mode sets the opacity and its threshold: opaque ignores
    /// the base colour's alpha, a mask's cutoff is its threshold, 0.5 by
    /// default, a cutoff of 0 is opaque, and blending has no threshold
    /// (R7).
    #[test]
    fn alpha_modes_set_opacity() {
        let alpha = |mode: Value| {
            let mut material =
                json!({ "pbrMetallicRoughness": { "baseColorFactor": [1, 1, 1, 0.25] } });
            for (key, value) in mode.as_object().expect("it's an object") {
                material[key] = value.clone();
            }
            let material = imported(material);
            (material.opacity, material.opacity_threshold)
        };
        assert_eq!(alpha(json!({})), (Input::constant(1.0), 0.0));
        assert_eq!(
            alpha(json!({ "alphaMode": "OPAQUE" })),
            (Input::constant(1.0), 0.0)
        );
        assert_eq!(
            alpha(json!({ "alphaMode": "MASK" })),
            (Input::constant(0.25), 0.5)
        );
        assert_eq!(
            alpha(json!({ "alphaMode": "MASK", "alphaCutoff": 0.75 })),
            (Input::constant(0.25), 0.75)
        );
        assert_eq!(
            alpha(json!({ "alphaMode": "MASK", "alphaCutoff": 0 })),
            (Input::constant(1.0), 0.0)
        );
        assert_eq!(
            alpha(json!({ "alphaMode": "BLEND", "alphaCutoff": 0.75 })),
            (Input::constant(0.25), 0.0)
        );
    }

    /// Each material is converted once, in the order submeshes first use
    /// it, with glTF's default material for a submesh with none, and a
    /// material nothing uses isn't converted (R7).
    #[test]
    fn materials_are_converted_once_as_used() {
        let materials = json!([{ "name": "Unused" }, { "name": "First" }, { "name": "Second" }]);
        let imported = import_materials(materials, &[Some(2), None, Some(1), Some(2), None]);
        let scene = &imported.scene;
        let names: Vec<Option<&str>> = scene
            .materials
            .iter()
            .map(|material| material.name.as_deref())
            .collect();
        assert_eq!(names, [Some("Second"), None, Some("First")]);
        assert_eq!(scene.materials[1], gltf_default_material());
        let used: Vec<u32> = scene.meshes[0]
            .submeshes
            .iter()
            .map(|submesh| submesh.material.0)
            .collect();
        assert_eq!(used, [0, 1, 2, 0, 1]);
    }

    /// A value outside the range glTF gives it, or an ior of 0, which the
    /// engine doesn't support, is reported at its JSON pointer, and glTF's
    /// default used in its place, for only the components that are out of
    /// range, so a valid alpha is kept (R7, R12).
    #[test]
    fn values_out_of_range_are_skipped() {
        let materials = json!([{
            "name": "Hot",
            "pbrMetallicRoughness": {
                "baseColorFactor": [2, 0.5, 0.25, 0.75],
                "metallicFactor": -1,
                "roughnessFactor": 1e39,
            },
            "emissiveFactor": [0.5, 0, 1.5],
            "alphaMode": "MASK",
            "alphaCutoff": -0.5,
            "extensions": {
                "KHR_materials_emissive_strength": { "emissiveStrength": -2 },
                "KHR_materials_ior": { "ior": 0.5 },
            },
        }, {
            "extensions": { "KHR_materials_ior": { "ior": 0 } },
        }]);
        let imported = import_materials(materials, &[Some(0), Some(1)]);
        assert_eq!(imported.scene.materials[1], gltf_default_material());
        assert_eq!(
            imported.scene.materials[0],
            Material {
                name: Some("Hot".to_owned()),
                diffuse_color: Input::constant(Vec3::new(1.0, 0.5, 0.25)),
                emissive_color: Input::constant(Vec3::new(0.5, 0.0, 0.0)),
                opacity: Input::constant(0.75),
                opacity_threshold: 0.5,
                ..gltf_default_material()
            }
        );
        let issues: Vec<String> = imported
            .report
            .issues
            .iter()
            .map(ToString::to_string)
            .collect();
        let skipped = |path: &str, reason: &str| {
            let name = path.rsplit('/').next().expect("it has a name");
            format!("/materials/0/{path}: skipped {name}, since {reason}")
        };
        let component =
            "a component isn't in [0, 1], so glTF's default is used for each that isn't";
        let value = "it isn't in [0, 1], so glTF's default is used";
        assert_eq!(
            issues,
            [
                skipped("pbrMetallicRoughness/baseColorFactor", component),
                skipped("pbrMetallicRoughness/metallicFactor", value),
                skipped("pbrMetallicRoughness/roughnessFactor", value),
                skipped("emissiveFactor", component),
                skipped(
                    "extensions/KHR_materials_emissive_strength/emissiveStrength",
                    "it isn't finite and at least 0, so glTF's default is used"
                ),
                skipped(
                    "extensions/KHR_materials_ior/ior",
                    "it isn't 0 or finite and at least 1, as the extension requires, so glTF's default is used"
                ),
                skipped(
                    "alphaCutoff",
                    "it isn't finite and at least 0, so glTF's default is used"
                ),
                "/materials/1/extensions/KHR_materials_ior/ior: skipped ior, since an ior of 0, which makes the material specular-glossiness, isn't supported, so glTF's default is used"
                    .to_owned(),
            ]
        );
    }

    /// Each texture a material reads is reported as skipped at its JSON
    /// pointer, since textures aren't imported yet, and the material uses
    /// its factors. The image the textures read is still read, once, so
    /// one that's missing is reported once (R8, R12).
    #[test]
    fn textures_are_reported_as_skipped() {
        let materials = json!([{
            "pbrMetallicRoughness": {
                "baseColorTexture": { "index": 0 },
                "metallicRoughnessTexture": { "index": 0 },
            },
            "normalTexture": { "index": 0 },
            "occlusionTexture": { "index": 0 },
            "emissiveTexture": { "index": 0 },
        }]);
        let mut gltf = GltfBuilder::new();
        gltf.push("samplers", json!({}));
        gltf.push("images", json!({ "uri": "white.png" }));
        gltf.push("textures", json!({ "sampler": 0, "source": 0 }));
        let imported = import_materials_with(gltf, materials, &[Some(0)]);
        assert_eq!(imported.scene.materials[0], gltf_default_material());
        let issues: Vec<String> = imported
            .report
            .issues
            .iter()
            .map(ToString::to_string)
            .collect();
        let skipped = |path: &str| {
            let name = path.rsplit('/').next().expect("it has a name");
            format!(
                "/materials/0/{path}: skipped {name}, since textures aren't imported yet, so the material uses its factors alone"
            )
        };
        assert_eq!(
            issues,
            [
                "/images/0: skipped image, since white.png in memory can't be read: entity not found"
                    .to_owned(),
                skipped("pbrMetallicRoughness/baseColorTexture"),
                skipped("pbrMetallicRoughness/metallicRoughnessTexture"),
                skipped("normalTexture"),
                skipped("occlusionTexture"),
                skipped("emissiveTexture"),
            ]
        );
    }
}
