//! Textures (design 0004, "Mapping glTF materials", R8): the image each
//! glTF texture reads, and the [`TextureInput`] a material's input reads it
//! through, with its sampler.

use clockwork_scene::{
    Channel, ColorSpace, Filter, Image, ImageId, MipmapMode, Sampler, TextureInput, Wrap,
};
use glam::Vec4;
use gltf::texture::{MagFilter, MinFilter, WrappingMode};

use crate::images::SceneImages;
use crate::{ImportIssue, ImportReport, IssueKind, SkippedFeature};

/// The extensions that give a texture a source the importer can't decode.
/// A texture with one reads its core `source` instead, if it has one.
const UNSUPPORTED_SOURCES: [&str; 3] =
    ["KHR_texture_basisu", "EXT_texture_webp", "MSFT_texture_dds"];

/// The textures a scene's materials read: the image each reads, found and
/// reported once, when a material first reads it.
pub(crate) struct SceneTextures<'a> {
    /// The images the textures read.
    images: SceneImages<'a>,
    /// Each glTF texture's image's ID, by its index, once a material reads
    /// it: `None` within if it has no image that can be read.
    image_ids: Vec<Option<Option<ImageId>>>,
}

impl<'a> SceneTextures<'a> {
    /// No textures read yet, for `document`'s, which read `images`.
    pub(crate) fn new(document: &gltf::Document, images: SceneImages<'a>) -> Self {
        Self {
            images,
            image_ids: vec![None; document.textures().len()],
        }
    }

    /// How a material's input reads `texture`: its image, read through its
    /// sampler at the UV set `uv_set`, as `read` says, or `None` if it has
    /// no image that can be read, so the input uses its constant. What
    /// finding the image reports goes in `report`, once for each texture.
    pub(crate) fn input(
        &mut self,
        texture: &gltf::Texture<'_>,
        uv_set: u32,
        read: TextureRead,
        report: &mut ImportReport,
    ) -> Option<TextureInput> {
        let image = self.image(texture, report)?;
        Some(TextureInput {
            image,
            channel: read.channel,
            color_space: read.color_space,
            scale: read.scale,
            bias: read.bias,
            uv_set,
            transform: None,
            sampler: sampler(&texture.sampler()),
        })
    }

    /// The images the textures read, by [`ImageId`], with each image of
    /// `document` they don't read reported as skipped in `report`.
    pub(crate) fn into_images(
        self,
        document: &gltf::Document,
        report: &mut ImportReport,
    ) -> Vec<Image> {
        self.images.into_images(document, report)
    }

    /// The ID of the image `texture` reads, decoding it if no texture has
    /// yet, or `None` if it has none that can be read. A source in an
    /// extension the importer doesn't support is reported, and the core
    /// `source` read in its place.
    fn image(&mut self, texture: &gltf::Texture<'_>, report: &mut ImportReport) -> Option<ImageId> {
        if let Some(id) = self.image_ids[texture.index()] {
            return id;
        }
        let skipped = |feature, reason| ImportIssue {
            location: format!("/textures/{}", texture.index()),
            name: texture.name().map(str::to_owned),
            kind: IssueKind::Skipped { feature, reason },
        };
        let extension = UNSUPPORTED_SOURCES
            .into_iter()
            .find(|name| texture.extension_value(name).is_some());
        let id = match (texture.source(), extension) {
            (Some(image), extension) => {
                if let Some(extension) = extension {
                    report.issues.push(skipped(
                        SkippedFeature::TextureSource {
                            extension: extension.to_owned(),
                        },
                        format!(
                            "since it isn't supported, so the texture reads its core source, \
                             /images/{}",
                            image.index()
                        ),
                    ));
                }
                self.images.id(&image, report)
            }
            (None, Some(extension)) => {
                report.issues.push(skipped(
                    SkippedFeature::Texture,
                    format!("since its only source is in {extension}, which isn't supported"),
                ));
                None
            }
            (None, None) => {
                report.issues.push(skipped(
                    SkippedFeature::Texture,
                    "since it has no source".to_owned(),
                ));
                None
            }
        };
        self.image_ids[texture.index()] = Some(id);
        id
    }
}

/// How an input reads its texture's image, as "Mapping glTF materials"'
/// table gives it for each input.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct TextureRead {
    /// The channel, or channels, read.
    pub(crate) channel: Channel,
    /// How the image's values are encoded.
    pub(crate) color_space: ColorSpace,
    /// Multiplies what's read, by channel.
    pub(crate) scale: Vec4,
    /// Is added to what's read, by channel, after scaling it.
    pub(crate) bias: Vec4,
}

/// `sampler` as the model describes one. glTF's minification filter
/// gives both the filter within a level and the mipmap mode, and filters
/// the file doesn't give are left to the renderer.
fn sampler(sampler: &gltf::texture::Sampler<'_>) -> Sampler {
    let (min_filter, mipmap_mode) = match sampler.min_filter() {
        None => (None, None),
        Some(min_filter) => {
            let (filter, mode) = match min_filter {
                MinFilter::Nearest => (Filter::Nearest, MipmapMode::Disabled),
                MinFilter::Linear => (Filter::Linear, MipmapMode::Disabled),
                MinFilter::NearestMipmapNearest => (Filter::Nearest, MipmapMode::Nearest),
                MinFilter::LinearMipmapNearest => (Filter::Linear, MipmapMode::Nearest),
                MinFilter::NearestMipmapLinear => (Filter::Nearest, MipmapMode::Linear),
                MinFilter::LinearMipmapLinear => (Filter::Linear, MipmapMode::Linear),
            };
            (Some(filter), Some(mode))
        }
    };
    Sampler {
        mag_filter: sampler.mag_filter().map(|filter| match filter {
            MagFilter::Nearest => Filter::Nearest,
            MagFilter::Linear => Filter::Linear,
        }),
        min_filter,
        mipmap_mode,
        wrap_u: wrap(sampler.wrap_s()),
        wrap_v: wrap(sampler.wrap_t()),
    }
}

/// `mode` as the model's wrap mode, which has glTF's three.
fn wrap(mode: WrappingMode) -> Wrap {
    match mode {
        WrappingMode::Repeat => Wrap::Repeat,
        WrappingMode::MirroredRepeat => Wrap::MirroredRepeat,
        WrappingMode::ClampToEdge => Wrap::ClampToEdge,
    }
}

#[cfg(test)]
mod tests {
    use clockwork_assets::{AssetPath, MemorySource};
    use clockwork_scene::Material;
    use serde_json::{Value, json};

    use super::*;
    use crate::gltf_builder::GltfBuilder;
    use crate::{ImportedScene, import};

    /// glTF's `componentType` for `FLOAT`.
    const FLOAT: u32 = 5126;

    /// Imports `gltf`, with a triangle for each of `read`, with UV set 0,
    /// whose material's base colour texture is that texture.
    fn import_textures(mut gltf: GltfBuilder, read: &[usize]) -> ImportedScene {
        let position = gltf.positions(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        let normal = gltf.accessor(&[[0.0_f32, 0.0, 1.0]; 3], FLOAT, "VEC3");
        let uv = gltf.accessor(&[[0.0_f32, 0.0]; 3], FLOAT, "VEC2");
        let primitives: Vec<Value> = read
            .iter()
            .map(|&texture| {
                let material = gltf.push(
                    "materials",
                    json!({ "pbrMetallicRoughness": { "baseColorTexture": { "index": texture } } }),
                );
                json!({
                    "attributes": { "POSITION": position, "NORMAL": normal, "TEXCOORD_0": uv },
                    "material": material,
                })
            })
            .collect();
        gltf.push("meshes", json!({ "primitives": primitives }));
        gltf.set("nodes", json!([{ "mesh": 0 }]));
        gltf.set("scenes", json!([{ "nodes": [0] }]));
        let path = AssetPath::new("textures.gltf").expect("it's a valid path");
        let mut source = MemorySource::default();
        source.insert(path.clone(), gltf.gltf());
        import(&source, &path).unwrap_or_else(|error| panic!("{error}"))
    }

    /// The texture `material`'s diffuse colour reads.
    fn diffuse_texture(material: &Material) -> &TextureInput {
        let texture = material.diffuse_color.texture.as_ref();
        texture.expect("it reads a texture")
    }

    /// A sampler's filters and wrap modes are glTF's, with its minification
    /// filter split into a filter and a mipmap mode, and filters the file
    /// doesn't give left to the renderer. A texture with no sampler repeats
    /// (R8).
    #[test]
    fn samplers_are_converted() {
        let mut gltf = GltfBuilder::new();
        let image = gltf.white_image();
        // glTF's codes for each minification filter, and what each becomes.
        let filters = [
            (9728, Filter::Nearest, MipmapMode::Disabled),
            (9729, Filter::Linear, MipmapMode::Disabled),
            (9984, Filter::Nearest, MipmapMode::Nearest),
            (9985, Filter::Linear, MipmapMode::Nearest),
            (9986, Filter::Nearest, MipmapMode::Linear),
            (9987, Filter::Linear, MipmapMode::Linear),
        ];
        let mut textures = vec![gltf.texture(image)];
        for (min_filter, _, _) in filters {
            let sampler = gltf.push(
                "samplers",
                json!({ "magFilter": 9728, "minFilter": min_filter, "wrapS": 33071, "wrapT": 33648 }),
            );
            textures.push(gltf.push("textures", json!({ "source": image, "sampler": sampler })));
        }
        let sampler = gltf.push("samplers", json!({}));
        textures.push(gltf.push("textures", json!({ "source": image, "sampler": sampler })));
        let imported = import_textures(gltf, &textures);
        let samplers: Vec<Sampler> = imported
            .scene
            .materials
            .iter()
            .map(|material| diffuse_texture(material).sampler)
            .collect();

        assert_eq!(samplers[0], Sampler::default());
        for (index, (_, filter, mode)) in filters.into_iter().enumerate() {
            assert_eq!(
                samplers[index + 1],
                Sampler {
                    mag_filter: Some(Filter::Nearest),
                    min_filter: Some(filter),
                    mipmap_mode: Some(mode),
                    wrap_u: Wrap::ClampToEdge,
                    wrap_v: Wrap::MirroredRepeat,
                }
            );
        }
        assert_eq!(samplers[7], Sampler::default());
    }

    /// A texture whose source is in an extension the importer can't decode
    /// reads its core source, and one with no core source, or none at all,
    /// is skipped, so the input uses its constant. Each is reported once,
    /// however many inputs read it (R8, R12).
    #[test]
    fn unsupported_sources_fall_back() {
        let mut gltf = GltfBuilder::new();
        let image = gltf.white_image();
        let basisu = |source: Value| {
            json!({
                "name": "Bark",
                "source": source,
                "extensions": { "KHR_texture_basisu": { "source": 0 } },
            })
        };
        let fallback = gltf.push("textures", basisu(json!(image)));
        let mut only = basisu(Value::Null);
        only.as_object_mut()
            .expect("it's an object")
            .remove("source");
        let only = gltf.push("textures", only);
        let none = gltf.push("textures", json!({}));
        let imported = import_textures(gltf, &[fallback, only, none, fallback, only]);

        let materials = &imported.scene.materials;
        assert_eq!(diffuse_texture(&materials[0]).image, ImageId(0));
        assert_eq!(materials[1].diffuse_color.texture, None);
        assert_eq!(materials[2].diffuse_color.texture, None);
        let issues: Vec<String> = imported
            .report
            .issues
            .iter()
            .map(ToString::to_string)
            .collect();
        assert_eq!(
            issues,
            [
                "/textures/0 \"Bark\": skipped KHR_texture_basisu source, since it isn't \
                 supported, so the texture reads its core source, /images/0",
                "/textures/1 \"Bark\": skipped texture, since its only source is in \
                 KHR_texture_basisu, which isn't supported",
                "/textures/2: skipped texture, since it has no source",
            ]
        );
    }
}
