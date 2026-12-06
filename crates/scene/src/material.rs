//! Materials: `UsdPreviewSurface`, with textures read as `UsdUVTexture` and
//! `UsdTransform2d` read them (design 0004, "Mapping glTF materials").

use glam::{Vec2, Vec3, Vec4};

use crate::ImageId;

/// A `UsdPreviewSurface` material. `Default` gives `UsdPreviewSurface`'s
/// defaults, which an importer overrides with what its format says.
#[derive(Debug, Clone, PartialEq)]
pub struct Material {
    /// The material's name in the file, if it has one.
    pub name: Option<String>,
    /// The diffuse colour, or base colour, linear RGB.
    pub diffuse_color: Input<Vec3>,
    /// The emitted colour, linear RGB, in nits.
    pub emissive_color: Input<Vec3>,
    /// Whether `specular_color` is used, rather than `metallic`.
    pub use_specular_workflow: bool,
    /// The specular colour, linear RGB, used in the specular workflow.
    pub specular_color: Input<Vec3>,
    /// How metallic the surface is, from 0 to 1, in the metallic workflow.
    pub metallic: Input<f32>,
    /// The perceptual roughness, from 0 to 1.
    pub roughness: Input<f32>,
    /// The clearcoat layer's weight, from 0 to 1.
    pub clearcoat: Input<f32>,
    /// The clearcoat layer's roughness, from 0 to 1.
    pub clearcoat_roughness: Input<f32>,
    /// The opacity, from 0 to 1.
    pub opacity: Input<f32>,
    /// Masks by opacity, when above 0: a fragment whose opacity is below
    /// the threshold is discarded, and any other is opaque. 0 turns masking
    /// off, so an opacity below 1 blends.
    pub opacity_threshold: f32,
    /// The index of refraction.
    pub ior: f32,
    /// A tangent-space normal map, read into [-1, 1] by its scale and bias.
    pub normal: Option<TextureInput>,
    /// Ambient occlusion, from 0, occluded, to 1.
    pub occlusion: Input<f32>,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            name: None,
            diffuse_color: Input::constant(Vec3::splat(0.18)),
            emissive_color: Input::constant(Vec3::ZERO),
            use_specular_workflow: false,
            specular_color: Input::constant(Vec3::ZERO),
            metallic: Input::constant(0.0),
            roughness: Input::constant(0.5),
            clearcoat: Input::constant(0.0),
            clearcoat_roughness: Input::constant(0.01),
            opacity: Input::constant(1.0),
            opacity_threshold: 0.0,
            ior: 1.5,
            normal: None,
            occlusion: Input::constant(1.0),
        }
    }
}

/// A material input: a constant, or a texture read through `UsdUVTexture`,
/// with the constant used if the texture can't be.
#[derive(Debug, Clone, PartialEq)]
pub struct Input<T> {
    /// The input's value without a texture.
    pub value: T,
    /// The texture the input reads, if any.
    pub texture: Option<TextureInput>,
}

impl<T> Input<T> {
    /// The constant `value`, with no texture.
    pub fn constant(value: T) -> Self {
        Self {
            value,
            texture: None,
        }
    }
}

/// A texture read for one input, as `UsdUVTexture` and `UsdTransform2d`
/// read it: the channel, scaled and biased, at the transformed UVs.
#[derive(Debug, Clone, PartialEq)]
pub struct TextureInput {
    /// The image read.
    pub image: ImageId,
    /// The channel, or channels, read.
    pub channel: Channel,
    /// How the image's values are encoded.
    pub color_space: ColorSpace,
    /// Multiplies what's read, by channel, after decoding its colour space.
    pub scale: Vec4,
    /// Is added to what's read, by channel, after scaling it.
    pub bias: Vec4,
    /// The UV set the texture is read at, by its index in
    /// [`Vertices::uvs`](crate::Vertices::uvs). A submesh without that UV
    /// set reads the input's constant in its place.
    pub uv_set: u32,
    /// The transform applied to the UVs before reading, if any.
    pub transform: Option<UvTransform>,
    /// How the image is sampled.
    pub sampler: Sampler,
}

/// The channels of an image a texture input reads, as `UsdUVTexture`'s
/// outputs name them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Channel {
    /// Red.
    R,
    /// Green.
    G,
    /// Blue.
    B,
    /// Alpha.
    A,
    /// Red, green and blue.
    Rgb,
}

/// How an image's values are encoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorSpace {
    /// sRGB-encoded colour, decoded to linear when read. Alpha is linear.
    Srgb,
    /// Linear values, such as normals, roughness or occlusion.
    Linear,
}

/// A transform of texture coordinates, as `UsdTransform2d` and
/// `KHR_texture_transform` apply it: scale, then rotate, then translate.
///
/// A `KHR_texture_transform` that overrides the UV set does so in
/// [`TextureInput::uv_set`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UvTransform {
    /// The translation, in UV units.
    pub offset: Vec2,
    /// The rotation, in radians, counter-clockwise in UV space.
    pub rotation: f32,
    /// The scale along U and V.
    pub scale: Vec2,
}

/// How a texture's image is sampled. Filters the file doesn't give are
/// `None`, and left to the renderer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sampler {
    /// The filter when the image is magnified.
    pub mag_filter: Option<Filter>,
    /// The filter within a mip level when the image is minified.
    pub min_filter: Option<Filter>,
    /// How mip levels are chosen when the image is minified.
    pub mipmap_mode: Option<MipmapMode>,
    /// How U coordinates outside [0, 1] wrap.
    pub wrap_u: Wrap,
    /// How V coordinates outside [0, 1] wrap.
    pub wrap_v: Wrap,
}

impl Default for Sampler {
    /// What glTF gives a texture with no sampler: repeat wrapping, and
    /// filtering left to the renderer.
    fn default() -> Self {
        Self {
            mag_filter: None,
            min_filter: None,
            mipmap_mode: None,
            wrap_u: Wrap::Repeat,
            wrap_v: Wrap::Repeat,
        }
    }
}

/// A filter within a mip level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Filter {
    /// The nearest texel.
    Nearest,
    /// The four nearest texels, blended.
    Linear,
}

/// How mip levels are chosen when an image is minified.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MipmapMode {
    /// Only the base level is read, as glTF's `NEAREST` and `LINEAR`
    /// minification filters say.
    Disabled,
    /// The nearest level.
    Nearest,
    /// The two nearest levels, blended.
    Linear,
}

/// How texture coordinates outside [0, 1] wrap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wrap {
    /// The image repeats.
    Repeat,
    /// The image repeats, mirrored every other time.
    MirroredRepeat,
    /// The edge texels extend.
    ClampToEdge,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A default material has `UsdPreviewSurface`'s defaults, from its
    /// specification, with no textures.
    #[test]
    fn materials_default_to_usd_preview_surface() {
        let material = Material::default();
        assert_eq!(material.diffuse_color, Input::constant(Vec3::splat(0.18)));
        assert_eq!(material.emissive_color, Input::constant(Vec3::ZERO));
        assert!(!material.use_specular_workflow);
        assert_eq!(material.specular_color, Input::constant(Vec3::ZERO));
        assert_eq!(material.metallic, Input::constant(0.0));
        assert_eq!(material.roughness, Input::constant(0.5));
        assert_eq!(material.clearcoat, Input::constant(0.0));
        assert_eq!(material.clearcoat_roughness, Input::constant(0.01));
        assert_eq!(material.opacity, Input::constant(1.0));
        assert_eq!(material.opacity_threshold, 0.0);
        assert_eq!(material.ior, 1.5);
        assert_eq!(material.normal, None);
        assert_eq!(material.occlusion, Input::constant(1.0));
    }

    /// A default sampler repeats, and leaves filtering to the renderer.
    #[test]
    fn samplers_default_to_repeating() {
        let sampler = Sampler::default();
        assert_eq!(
            (sampler.wrap_u, sampler.wrap_v),
            (Wrap::Repeat, Wrap::Repeat)
        );
        assert_eq!(
            (sampler.mag_filter, sampler.min_filter, sampler.mipmap_mode),
            (None, None, None)
        );
    }
}
