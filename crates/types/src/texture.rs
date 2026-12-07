//! How a material's texture input reads its image, as `UsdUVTexture` and
//! `UsdTransform2d` read it.

use glam::Vec2;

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

/// A transform of texture coordinates, as `UsdTransform2d` and
/// `KHR_texture_transform` apply it: scale, then rotate, then translate.
///
/// The UV set it applies to isn't part of it: a `KHR_texture_transform`
/// that overrides the UV set does so in the texture input's `uv_set`, as
/// the scene model's `TextureInput` holds it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UvTransform {
    /// The translation, in UV units.
    pub offset: Vec2,
    /// The rotation, in radians, counter-clockwise in UV space.
    pub rotation: f32,
    /// The scale along U and V.
    pub scale: Vec2,
}
