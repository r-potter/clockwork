//! Materials (design 0004, "Mapping glTF materials", R7): each glTF
//! material a converted submesh uses, as a `UsdPreviewSurface` [`Material`],
//! converted once, in the order submeshes first use them.

use std::ops::RangeInclusive;

use clockwork_scene::{Channel, ColorSpace, Image, Input, Material, MaterialId};
use glam::{Vec3, Vec4};
use gltf::material::AlphaMode;

use crate::textures::{SceneTextures, TextureRead};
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
/// nothing uses adds nothing to the scene, with the textures they read.
pub(crate) struct SceneMaterials<'a> {
    /// The converted materials, by [`MaterialId`].
    materials: Vec<Material>,
    /// Each glTF material's ID, by its index, once a submesh uses it.
    ids: Vec<Option<MaterialId>>,
    /// The default material's ID, once a submesh with no material uses it.
    default_id: Option<MaterialId>,
    /// The textures the converted materials read.
    textures: SceneTextures<'a>,
}

impl<'a> SceneMaterials<'a> {
    /// No materials yet, for `document`'s, which read `textures`.
    pub(crate) fn new(document: &gltf::Document, textures: SceneTextures<'a>) -> Self {
        Self {
            materials: Vec::new(),
            ids: vec![None; document.materials().len()],
            default_id: None,
            textures,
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
                Some(index) => convert_material(material, index, &mut self.textures, report),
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
        (self.materials, self.textures.into_images(document, report))
    }
}

/// Converts `material`, the glTF material at `index`, which reads
/// `textures`, as "Mapping glTF materials" sets out. Each factor is its
/// input's constant, and its texture's scale. A value outside the range
/// glTF gives it is skipped and reported at its JSON pointer, and glTF's
/// default used in its place, for each component that's out of range.
fn convert_material(
    material: &gltf::Material<'_>,
    index: usize,
    textures: &mut SceneTextures<'_>,
    report: &mut ImportReport,
) -> Material {
    let mut values = MaterialValues {
        location: format!("/materials/{index}"),
        report,
    };
    let pbr = material.pbr_metallic_roughness();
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
    let emissive = Vec3::from(emissive) * strength;
    let normal = material.normal_texture();
    let scale = normal
        .as_ref()
        .map_or(1.0, gltf::material::NormalTexture::scale);
    let [normal_scale] = values.checked("normalTexture/scale", [scale], FINITE, [1.0]);
    // The texture's scale is twice this, so it's kept to half the largest
    // float to stay finite. Normals are normalised after they're read, so
    // a scale that large tilts them all the way either way.
    let normal_scale = normal_scale.clamp(-f32::MAX / 2.0, f32::MAX / 2.0);
    let occlusion = material.occlusion_texture();
    let strength = occlusion
        .as_ref()
        .map_or(1.0, gltf::material::OcclusionTexture::strength);
    let [occlusion_strength] = values.checked("occlusionTexture/strength", [strength], UNIT, [1.0]);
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
    let opacity_threshold = match material.alpha_mode() {
        AlphaMode::Opaque => None,
        AlphaMode::Mask => {
            let cutoff = material.alpha_cutoff().unwrap_or(0.5);
            let [cutoff] = values.checked("alphaCutoff", [cutoff], AT_LEAST_0, [0.5]);
            (cutoff != 0.0).then_some(cutoff)
        }
        AlphaMode::Blend => Some(0.0),
    };

    let mut input = |info: Option<(gltf::Texture<'_>, u32)>, read| {
        info.and_then(|(texture, uv_set)| textures.input(&texture, uv_set, read, report))
    };
    let base_color = pbr
        .base_color_texture()
        .map(|info| (info.texture(), info.tex_coord()));
    let metallic_roughness = pbr
        .metallic_roughness_texture()
        .map(|info| (info.texture(), info.tex_coord()));
    let diffuse_texture = input(base_color.clone(), color(Vec3::new(red, green, blue)));
    let opacity_texture = match opacity_threshold {
        Some(_) => input(base_color, single(Channel::A, ColorSpace::Srgb, alpha)),
        None => None,
    };
    let metallic_texture = input(
        metallic_roughness.clone(),
        single(Channel::B, ColorSpace::Linear, metallic),
    );
    let roughness_texture = input(
        metallic_roughness,
        single(Channel::G, ColorSpace::Linear, roughness),
    );
    // A normal texture's XY are read into [-s, s], with Z into [-1, 1],
    // and occlusion is 1 + k(o - 1), as glTF reads them.
    let normal = input(
        normal.map(|info| (info.texture(), info.tex_coord())),
        TextureRead {
            channel: Channel::Rgb,
            color_space: ColorSpace::Linear,
            scale: Vec4::new(2.0 * normal_scale, 2.0 * normal_scale, 2.0, 1.0),
            bias: Vec4::new(-normal_scale, -normal_scale, -1.0, 0.0),
        },
    );
    let occlusion_texture = input(
        occlusion.map(|info| (info.texture(), info.tex_coord())),
        TextureRead {
            bias: Vec4::splat(1.0 - occlusion_strength),
            ..single(Channel::R, ColorSpace::Linear, occlusion_strength)
        },
    );
    let emissive_texture = input(
        material
            .emissive_texture()
            .map(|info| (info.texture(), info.tex_coord())),
        color(emissive),
    );
    Material {
        name: material.name().map(str::to_owned),
        diffuse_color: Input {
            value: Vec3::new(red, green, blue),
            texture: diffuse_texture,
        },
        emissive_color: Input {
            value: emissive,
            texture: emissive_texture,
        },
        metallic: Input {
            value: metallic,
            texture: metallic_texture,
        },
        roughness: Input {
            value: roughness,
            texture: roughness_texture,
        },
        opacity: Input {
            value: opacity_threshold.map_or(1.0, |_| alpha),
            texture: opacity_texture,
        },
        opacity_threshold: opacity_threshold.unwrap_or(0.0),
        ior,
        normal,
        occlusion: Input {
            value: 1.0,
            texture: occlusion_texture,
        },
        ..gltf_default_material()
    }
}

/// How an input reads a colour, sRGB-encoded, scaled by `factor`.
fn color(factor: Vec3) -> TextureRead {
    TextureRead {
        channel: Channel::Rgb,
        color_space: ColorSpace::Srgb,
        scale: factor.extend(1.0),
        bias: Vec4::ZERO,
    }
}

/// How an input reads `channel`, encoded in `color_space`, scaled by
/// `factor`.
fn single(channel: Channel, color_space: ColorSpace, factor: f32) -> TextureRead {
    TextureRead {
        channel,
        color_space,
        scale: Vec4::splat(factor),
        bias: Vec4::ZERO,
    }
}

/// The range glTF gives factors that scale a texture's values.
const UNIT: RangeInclusive<f32> = 0.0..=1.0;

/// The range of a value that's finite and at least 0.
const AT_LEAST_0: RangeInclusive<f32> = 0.0..=f32::MAX;

/// The range of a value that's finite and at least 1.
const AT_LEAST_1: RangeInclusive<f32> = 1.0..=f32::MAX;

/// The range of a value that's finite.
const FINITE: RangeInclusive<f32> = f32::MIN..=f32::MAX;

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
    /// ends at `f32::MAX` is written as having no end, and [`FINITE`] as
    /// finite.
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
        let requirement = if range == FINITE {
            "finite".to_owned()
        } else if *range.end() == f32::MAX {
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
    use clockwork_scene::{ImageId, Material, Sampler, TextureInput};
    use glam::Vec3;
    use serde_json::{Value, json};

    use super::*;
    use crate::gltf_builder::GltfBuilder;
    use crate::{ImportedScene, import};

    /// glTF's `componentType` for `FLOAT`.
    const FLOAT: u32 = 5126;

    /// Imports a document with `materials`, and a mesh with a triangle for
    /// each of `uses`, with UV sets 0 and 1, using the material it gives,
    /// or none.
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
        let uv = gltf.accessor(&[[0.0_f32, 0.0]; 3], FLOAT, "VEC2");
        let primitives: Vec<Value> = uses
            .iter()
            .map(|material| {
                let mut primitive = json!({
                    "attributes": {
                        "POSITION": position, "NORMAL": normal, "TEXCOORD_0": uv, "TEXCOORD_1": uv,
                    },
                });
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

    /// Each texture is read by its inputs as "Mapping glTF materials"'
    /// table sets out: the factor is the texture's scale as well as the
    /// input's constant, the base colour's alpha is read as opacity only
    /// when it masks or blends, and each input reads its texture's UV set
    /// (R7, R8).
    #[test]
    fn textures_are_read_by_each_input() {
        let mut gltf = GltfBuilder::new();
        let image = gltf.white_image();
        let texture = gltf.texture(image);
        let blended = json!({
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.5, 0.25, 0.125, 0.75],
                "baseColorTexture": { "index": texture, "texCoord": 1 },
                "metallicFactor": 0.75,
                "roughnessFactor": 0.375,
                "metallicRoughnessTexture": { "index": texture },
            },
            "normalTexture": { "index": texture, "scale": 0.5 },
            "occlusionTexture": { "index": texture, "strength": 0.25 },
            "emissiveFactor": [1, 0.5, 0],
            "emissiveTexture": { "index": texture },
            "alphaMode": "BLEND",
        });
        let opaque =
            json!({ "pbrMetallicRoughness": { "baseColorTexture": { "index": texture } } });
        let imported = import_materials_with(gltf, json!([blended, opaque]), &[Some(0), Some(1)]);
        assert!(imported.report.issues.is_empty(), "{:?}", imported.report);
        assert_eq!(imported.scene.images.len(), 1);
        let read = |channel, color_space, scale, bias, uv_set| {
            Some(TextureInput {
                image: ImageId(0),
                channel,
                color_space,
                scale,
                bias,
                uv_set,
                transform: None,
                sampler: Sampler::default(),
            })
        };
        let [blended, opaque] = &imported.scene.materials[..] else {
            panic!("there are two materials");
        };
        let (srgb, linear) = (ColorSpace::Srgb, ColorSpace::Linear);
        assert_eq!(
            blended.diffuse_color,
            Input {
                value: Vec3::new(0.5, 0.25, 0.125),
                texture: read(
                    Channel::Rgb,
                    srgb,
                    Vec4::new(0.5, 0.25, 0.125, 1.0),
                    Vec4::ZERO,
                    1
                ),
            }
        );
        assert_eq!(
            blended.opacity,
            Input {
                value: 0.75,
                texture: read(Channel::A, srgb, Vec4::splat(0.75), Vec4::ZERO, 1),
            }
        );
        assert_eq!(
            blended.metallic,
            Input {
                value: 0.75,
                texture: read(Channel::B, linear, Vec4::splat(0.75), Vec4::ZERO, 0),
            }
        );
        assert_eq!(
            blended.roughness,
            Input {
                value: 0.375,
                texture: read(Channel::G, linear, Vec4::splat(0.375), Vec4::ZERO, 0),
            }
        );
        assert_eq!(
            blended.normal,
            read(
                Channel::Rgb,
                linear,
                Vec4::new(1.0, 1.0, 2.0, 1.0),
                Vec4::new(-0.5, -0.5, -1.0, 0.0),
                0
            )
        );
        assert_eq!(
            blended.occlusion,
            Input {
                value: 1.0,
                texture: read(Channel::R, linear, Vec4::splat(0.25), Vec4::splat(0.75), 0),
            }
        );
        assert_eq!(
            blended.emissive_color,
            Input {
                value: Vec3::new(1.0, 0.5, 0.0),
                texture: read(
                    Channel::Rgb,
                    srgb,
                    Vec4::new(1.0, 0.5, 0.0, 1.0),
                    Vec4::ZERO,
                    0
                ),
            }
        );
        assert_eq!(opaque.opacity, Input::constant(1.0));
        assert!(opaque.diffuse_color.texture.is_some());
    }

    /// An input whose texture's image can't be read uses its constant,
    /// and the image is reported once, however many inputs read it (R8,
    /// R12).
    #[test]
    fn textures_whose_images_cant_be_read_are_left_out() {
        let mut gltf = GltfBuilder::new();
        let image = gltf.push("images", json!({ "uri": "missing.png" }));
        let texture = gltf.texture(image);
        let material = json!({
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.5, 0.25, 0.125, 1],
                "baseColorTexture": { "index": texture },
            },
            "emissiveFactor": [1, 1, 1],
            "emissiveTexture": { "index": texture },
        });
        let imported = import_materials_with(gltf, json!([material]), &[Some(0)]);
        let material = &imported.scene.materials[0];
        assert_eq!(
            material.diffuse_color,
            Input::constant(Vec3::new(0.5, 0.25, 0.125))
        );
        assert_eq!(material.emissive_color, Input::constant(Vec3::ONE));
        let issues: Vec<String> = imported
            .report
            .issues
            .iter()
            .map(ToString::to_string)
            .collect();
        assert_eq!(
            issues,
            [
                "/images/0: skipped image, since missing.png in memory can't be read: entity not found"
            ]
        );
    }

    /// A normal texture's scale that isn't finite, or an occlusion
    /// texture's strength outside [0, 1], is reported, and glTF's default,
    /// 1, used in its place (R7, R12).
    #[test]
    fn texture_values_out_of_range_are_skipped() {
        let mut gltf = GltfBuilder::new();
        let image = gltf.white_image();
        let texture = gltf.texture(image);
        let material = json!({
            "normalTexture": { "index": texture, "scale": 1e39 },
            "occlusionTexture": { "index": texture, "strength": 2 },
        });
        let imported = import_materials_with(gltf, json!([material]), &[Some(0)]);
        let material = &imported.scene.materials[0];
        let normal = material.normal.as_ref().expect("it has a normal texture");
        assert_eq!(
            (normal.scale, normal.bias),
            (
                Vec4::new(2.0, 2.0, 2.0, 1.0),
                Vec4::new(-1.0, -1.0, -1.0, 0.0)
            )
        );
        let occlusion = material.occlusion.texture.as_ref().expect("it's occluded");
        assert_eq!((occlusion.scale, occlusion.bias), (Vec4::ONE, Vec4::ZERO));
        let issues: Vec<String> = imported
            .report
            .issues
            .iter()
            .map(ToString::to_string)
            .collect();
        assert_eq!(
            issues,
            [
                "/materials/0/normalTexture/scale: skipped scale, since it isn't finite, so \
                 glTF's default is used",
                "/materials/0/occlusionTexture/strength: skipped strength, since it isn't in [0, \
                 1], so glTF's default is used",
            ]
        );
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
}
