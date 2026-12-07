//! Materials (design 0005, "GPU data", R5): `UsdPreviewSurface` as the
//! renderer is given it, and packed into the table shaders read.
//!
//! Every structure here is made of `float4`s and 32-bit scalars, so its
//! layout is the same in Rust and in Slang, and each has a size assertion.

use std::mem::size_of;

use bytemuck::{Pod, Zeroable};
use clockwork_types::{Channel, UvTransform};
use glam::{Vec2, Vec3, Vec4};

use crate::{SamplerId, TextureId};

/// A `UsdPreviewSurface` material to draw with, as the scene model's
/// `Material` holds it, naming textures and samplers by the renderer's
/// IDs. `Default` gives `UsdPreviewSurface`'s defaults.
///
/// It has only the inputs the renderer shades: `clearcoat` and
/// `clearcoatRoughness` are left out (design 0005, "Non-goals").
#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceMaterial {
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
    /// The opacity, from 0 to 1.
    pub opacity: Input<f32>,
    /// Masks by opacity, when above 0: a fragment whose opacity is below
    /// the threshold is discarded, and any other is opaque. 0 turns masking
    /// off, so an opacity below 1, or read from a texture, blends.
    pub opacity_threshold: f32,
    /// The index of refraction.
    pub ior: f32,
    /// A tangent-space normal map, read into [-1, 1] by its scale and bias.
    pub normal: Option<TextureInput>,
    /// Ambient occlusion, from 0, occluded, to 1.
    pub occlusion: Input<f32>,
}

impl Default for SurfaceMaterial {
    fn default() -> Self {
        Self {
            diffuse_color: Input::constant(Vec3::splat(0.18)),
            emissive_color: Input::constant(Vec3::ZERO),
            use_specular_workflow: false,
            specular_color: Input::constant(Vec3::ZERO),
            metallic: Input::constant(0.0),
            roughness: Input::constant(0.5),
            opacity: Input::constant(1.0),
            opacity_threshold: 0.0,
            ior: 1.5,
            normal: None,
            occlusion: Input::constant(1.0),
        }
    }
}

/// A material input: a constant, or a texture read as `UsdUVTexture` reads
/// it.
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
/// read it. The texture's colour space is the one it was added in.
#[derive(Debug, Clone, PartialEq)]
pub struct TextureInput {
    /// The texture read.
    pub texture: TextureId,
    /// How it's sampled.
    pub sampler: SamplerId,
    /// The channel, or channels, read.
    pub channel: Channel,
    /// Multiplies what's read, by channel, after decoding its colour space.
    pub scale: Vec4,
    /// Is added to what's read, by channel, after scaling it.
    pub bias: Vec4,
    /// The UV set read, 0 or 1, the sets meshes have on the GPU.
    pub uv_set: u32,
    /// The transform applied to the UVs before reading, if any.
    pub transform: Option<UvTransform>,
}

/// How a material's fragments are combined with what's behind them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum AlphaMode {
    /// Every fragment is opaque.
    Opaque = 0,
    /// Fragments below the opacity threshold are discarded, and the rest
    /// are opaque.
    Masked = 1,
    /// Fragments are blended by their opacity.
    Blended = 2,
}

impl SurfaceMaterial {
    /// How the material's fragments are combined: masked if it has an
    /// opacity threshold, blended if its opacity is below 1 or read from a
    /// texture, and opaque otherwise.
    pub(crate) fn alpha_mode(&self) -> AlphaMode {
        if self.opacity_threshold > 0.0 {
            AlphaMode::Masked
        } else if self.opacity.value < 1.0 || self.opacity.texture.is_some() {
            AlphaMode::Blended
        } else {
            AlphaMode::Opaque
        }
    }
}

/// What the shaders read of an input, as `GpuInput` in the shaders lays it
/// out.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub(crate) struct GpuInput {
    /// The constant, in its first components, with zeros after.
    pub(crate) constant: Vec4,
    /// Multiplies what's read from the texture.
    pub(crate) scale: Vec4,
    /// Is added to what's read, after scaling.
    pub(crate) bias: Vec4,
    /// The UV transform's first row: U' = dot(row, (u, v, 1)).
    pub(crate) uv_row_u: Vec4,
    /// The UV transform's second row: V' = dot(row, (u, v, 1)).
    pub(crate) uv_row_v: Vec4,
    /// The texture's slot in the resource heap, or [`NO_TEXTURE`].
    pub(crate) texture: u32,
    /// The sampler's slot in the sampler heap, or [`NO_TEXTURE`].
    pub(crate) sampler: u32,
    /// The channel read: 0 to 3 for R, G, B and A, or 4 for RGB.
    pub(crate) channel: u32,
    /// The UV set read.
    pub(crate) uv_set: u32,
}

// Five `float4`s and four scalars, as the shaders' `GpuInput` is.
const _: () = assert!(size_of::<GpuInput>() == 96);

/// The texture and sampler index of an input without a texture, which the
/// shaders check for.
pub(crate) const NO_TEXTURE: u32 = u32::MAX;

/// What the shaders read of a material, as `GpuMaterial` in the shaders
/// lays it out: each input, then the material's scalars.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub(crate) struct GpuMaterial {
    /// The diffuse colour.
    pub(crate) diffuse_color: GpuInput,
    /// The emitted colour.
    pub(crate) emissive_color: GpuInput,
    /// The specular colour.
    pub(crate) specular_color: GpuInput,
    /// How metallic the surface is.
    pub(crate) metallic: GpuInput,
    /// The perceptual roughness.
    pub(crate) roughness: GpuInput,
    /// The opacity.
    pub(crate) opacity: GpuInput,
    /// The normal map, with no texture if there's none.
    pub(crate) normal: GpuInput,
    /// Ambient occlusion.
    pub(crate) occlusion: GpuInput,
    /// The opacity threshold, which masked materials discard below.
    pub(crate) opacity_threshold: f32,
    /// The index of refraction.
    pub(crate) ior: f32,
    /// 1 in the specular workflow, and 0 in the metallic one.
    pub(crate) specular_workflow: u32,
    /// The [`AlphaMode`].
    pub(crate) alpha_mode: u32,
}

// Eight inputs and four scalars, as the shaders' `GpuMaterial` is.
const _: () = assert!(size_of::<GpuMaterial>() == 8 * 96 + 16);

/// The texture and sampler slots a texture input reads, which the residency
/// looks up.
pub(crate) type Slots = (u32, u32);

/// Packs `material` for the shaders, with `slots` giving each texture
/// input's texture and sampler slots.
pub(crate) fn pack(
    material: &SurfaceMaterial,
    mut slots: impl FnMut(&TextureInput) -> Slots,
) -> GpuMaterial {
    let mut input = |constant: Vec4, texture: Option<&TextureInput>| match texture {
        Some(texture) => {
            let (texture_slot, sampler_slot) = slots(texture);
            let [uv_row_u, uv_row_v] = uv_rows(texture.transform);
            GpuInput {
                constant,
                scale: texture.scale,
                bias: texture.bias,
                uv_row_u,
                uv_row_v,
                texture: texture_slot,
                sampler: sampler_slot,
                channel: channel_index(texture.channel),
                uv_set: texture.uv_set,
            }
        }
        None => {
            let [uv_row_u, uv_row_v] = uv_rows(None);
            GpuInput {
                constant,
                scale: Vec4::ONE,
                bias: Vec4::ZERO,
                uv_row_u,
                uv_row_v,
                texture: NO_TEXTURE,
                sampler: NO_TEXTURE,
                channel: 0,
                uv_set: 0,
            }
        }
    };
    let colour = |input: &Input<Vec3>| input.value.extend(0.0);
    let scalar = |input: &Input<f32>| Vec4::new(input.value, 0.0, 0.0, 0.0);
    GpuMaterial {
        diffuse_color: input(
            colour(&material.diffuse_color),
            material.diffuse_color.texture.as_ref(),
        ),
        emissive_color: input(
            colour(&material.emissive_color),
            material.emissive_color.texture.as_ref(),
        ),
        specular_color: input(
            colour(&material.specular_color),
            material.specular_color.texture.as_ref(),
        ),
        metallic: input(
            scalar(&material.metallic),
            material.metallic.texture.as_ref(),
        ),
        roughness: input(
            scalar(&material.roughness),
            material.roughness.texture.as_ref(),
        ),
        opacity: input(scalar(&material.opacity), material.opacity.texture.as_ref()),
        normal: input(Vec4::ZERO, material.normal.as_ref()),
        occlusion: input(
            scalar(&material.occlusion),
            material.occlusion.texture.as_ref(),
        ),
        opacity_threshold: material.opacity_threshold,
        ior: material.ior,
        specular_workflow: u32::from(material.use_specular_workflow),
        alpha_mode: material.alpha_mode() as u32,
    }
}

/// Every texture input of `material`, in the order [`pack`] reads them.
pub(crate) fn texture_inputs(material: &SurfaceMaterial) -> impl Iterator<Item = &TextureInput> {
    [
        material.diffuse_color.texture.as_ref(),
        material.emissive_color.texture.as_ref(),
        material.specular_color.texture.as_ref(),
        material.metallic.texture.as_ref(),
        material.roughness.texture.as_ref(),
        material.opacity.texture.as_ref(),
        material.normal.as_ref(),
        material.occlusion.texture.as_ref(),
    ]
    .into_iter()
    .flatten()
}

/// The shaders' index for `channel`.
fn channel_index(channel: Channel) -> u32 {
    match channel {
        Channel::R => 0,
        Channel::G => 1,
        Channel::B => 2,
        Channel::A => 3,
        Channel::Rgb => 4,
    }
}

/// The rows of `transform`'s matrix, which takes (u, v, 1) to the UVs it
/// gives: scaled, then rotated counter-clockwise, then offset, as
/// `KHR_texture_transform` and `UsdTransform2d` apply it. No transform is
/// the identity.
fn uv_rows(transform: Option<UvTransform>) -> [Vec4; 2] {
    let Some(transform) = transform else {
        return [Vec4::new(1.0, 0.0, 0.0, 0.0), Vec4::new(0.0, 1.0, 0.0, 0.0)];
    };
    let rotation = Vec2::from_angle(transform.rotation);
    let (cos, sin) = (rotation.x, rotation.y);
    let scale = transform.scale;
    [
        Vec4::new(cos * scale.x, -sin * scale.y, transform.offset.x, 0.0),
        Vec4::new(sin * scale.x, cos * scale.y, transform.offset.y, 0.0),
    ]
}

#[cfg(test)]
mod tests {
    use std::f32::consts::FRAC_PI_2;

    use super::*;

    /// A texture input reading `channel` of texture `n` with sampler `n`,
    /// on UV set 1, with a scale and bias.
    fn texture_input(n: u32, channel: Channel) -> TextureInput {
        TextureInput {
            texture: TextureId(n),
            sampler: SamplerId(n),
            channel,
            scale: Vec4::splat(2.0),
            bias: Vec4::splat(-1.0),
            uv_set: 1,
            transform: None,
        }
    }

    /// Packs `material`, giving each texture input the slots 100 plus its
    /// texture's ID and 200 plus its sampler's.
    fn packed(material: &SurfaceMaterial) -> GpuMaterial {
        pack(material, |input| {
            (100 + input.texture.0, 200 + input.sampler.0)
        })
    }

    /// An input without a texture is its constant, with no texture and the
    /// identity transform.
    #[test]
    fn constants_have_no_texture() {
        let gpu = packed(&SurfaceMaterial::default());
        assert_eq!(gpu.diffuse_color.constant, Vec4::new(0.18, 0.18, 0.18, 0.0));
        assert_eq!(gpu.roughness.constant, Vec4::new(0.5, 0.0, 0.0, 0.0));
        assert_eq!(gpu.occlusion.constant, Vec4::new(1.0, 0.0, 0.0, 0.0));
        for input in [gpu.diffuse_color, gpu.roughness, gpu.normal, gpu.occlusion] {
            assert_eq!((input.texture, input.sampler), (NO_TEXTURE, NO_TEXTURE));
            assert_eq!((input.uv_row_u, input.uv_row_v), (Vec4::X, Vec4::Y));
        }
        assert_eq!((gpu.opacity_threshold, gpu.ior), (0.0, 1.5));
        assert_eq!(gpu.specular_workflow, 0);
        assert_eq!(gpu.alpha_mode, AlphaMode::Opaque as u32);
    }

    /// Each input keeps its own texture, sampler, channel, UV set, scale
    /// and bias, as well as its constant.
    #[test]
    fn each_input_is_packed_apart() {
        let material = SurfaceMaterial {
            diffuse_color: Input {
                value: Vec3::new(0.1, 0.2, 0.3),
                texture: Some(texture_input(0, Channel::Rgb)),
            },
            emissive_color: Input {
                value: Vec3::ONE,
                texture: Some(texture_input(1, Channel::Rgb)),
            },
            specular_color: Input {
                value: Vec3::splat(0.04),
                texture: Some(texture_input(2, Channel::Rgb)),
            },
            metallic: Input {
                value: 1.0,
                texture: Some(texture_input(3, Channel::B)),
            },
            roughness: Input {
                value: 1.0,
                texture: Some(texture_input(4, Channel::G)),
            },
            opacity: Input {
                value: 1.0,
                texture: Some(texture_input(5, Channel::A)),
            },
            normal: Some(texture_input(6, Channel::Rgb)),
            occlusion: Input {
                value: 1.0,
                texture: Some(texture_input(7, Channel::R)),
            },
            use_specular_workflow: true,
            ..SurfaceMaterial::default()
        };
        let gpu = packed(&material);
        let inputs = [
            gpu.diffuse_color,
            gpu.emissive_color,
            gpu.specular_color,
            gpu.metallic,
            gpu.roughness,
            gpu.opacity,
            gpu.normal,
            gpu.occlusion,
        ];
        for (n, input) in (0..).zip(inputs) {
            assert_eq!((input.texture, input.sampler), (100 + n, 200 + n));
            assert_eq!(
                (input.scale, input.bias),
                (Vec4::splat(2.0), Vec4::splat(-1.0))
            );
            assert_eq!(input.uv_set, 1);
        }
        let channels = inputs.map(|input| input.channel);
        assert_eq!(channels, [4, 4, 4, 2, 1, 3, 4, 0]);
        assert_eq!(gpu.diffuse_color.constant, Vec4::new(0.1, 0.2, 0.3, 0.0));
        assert_eq!(gpu.specular_workflow, 1);
    }

    /// A threshold masks, an opacity below 1 or from a texture blends, and
    /// otherwise the material is opaque.
    #[test]
    fn alpha_modes_follow_opacity() {
        let opaque = SurfaceMaterial::default();
        let masked = SurfaceMaterial {
            opacity: Input::constant(0.25),
            opacity_threshold: 0.5,
            ..SurfaceMaterial::default()
        };
        let translucent = SurfaceMaterial {
            opacity: Input::constant(0.5),
            ..SurfaceMaterial::default()
        };
        let textured = SurfaceMaterial {
            opacity: Input {
                value: 1.0,
                texture: Some(texture_input(0, Channel::A)),
            },
            ..SurfaceMaterial::default()
        };
        assert_eq!(opaque.alpha_mode(), AlphaMode::Opaque);
        assert_eq!(masked.alpha_mode(), AlphaMode::Masked);
        assert_eq!(translucent.alpha_mode(), AlphaMode::Blended);
        assert_eq!(textured.alpha_mode(), AlphaMode::Blended);
        assert_eq!(packed(&masked).alpha_mode, 1);
        assert_eq!(packed(&masked).opacity_threshold, 0.5);
        assert_eq!(packed(&textured).alpha_mode, 2);
    }

    /// The UV rows scale, then rotate counter-clockwise, then offset, as
    /// the importer applies `KHR_texture_transform`.
    #[test]
    fn uv_rows_scale_rotate_then_offset() {
        let transform = UvTransform {
            offset: Vec2::new(0.5, 0.25),
            rotation: FRAC_PI_2,
            scale: Vec2::new(2.0, 4.0),
        };
        let [row_u, row_v] = uv_rows(Some(transform));
        let apply = |uv: Vec2| {
            let uv = uv.extend(1.0).extend(0.0);
            Vec2::new(row_u.dot(uv), row_v.dot(uv))
        };
        // (1, 0) scales to (2, 0), rotates a quarter turn to (0, 2), and is
        // offset to (0.5, 2.25).
        assert!(apply(Vec2::X).abs_diff_eq(Vec2::new(0.5, 2.25), 1e-6));
        // (0, 1) scales to (0, 4), rotates to (-4, 0), and is offset.
        assert!(apply(Vec2::Y).abs_diff_eq(Vec2::new(-3.5, 0.25), 1e-6));
    }
}
