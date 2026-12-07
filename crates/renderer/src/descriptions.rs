//! What the renderer is given to make resident (design 0005, "API"): its
//! descriptions of images, meshes and materials, which mirror the scene
//! model's but borrow the caller's arrays, so building residency copies
//! nothing but what it uploads. The plain value types inside them are
//! `clockwork-types`' (ADR 0008).

use clockwork_types::{Aabb, ColorSpace, ImageFormat};
use glam::{Vec2, Vec3, Vec4};

/// An image to upload as a texture: one level of decoded pixels, rows top
/// to bottom, tightly packed, as the scene model's `Image` holds them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImageData<'a> {
    /// The texture's name, in messages.
    pub label: &'a str,
    /// The width, in pixels, at least 1.
    pub width: u32,
    /// The height, in pixels, at least 1.
    pub height: u32,
    /// How each pixel is stored.
    pub format: ImageFormat,
    /// How the colour channels are encoded. Alpha is always linear.
    pub color_space: ColorSpace,
    /// The pixels' bytes: `width × height` pixels, each
    /// [`format.pixel_size()`](ImageFormat::pixel_size) bytes.
    pub pixels: &'a [u8],
    /// What the alpha channel holds, which decides how the mips filter
    /// colour.
    pub alpha: AlphaContent,
}

/// What an image's alpha channel holds. Only the caller knows: a material
/// can read any channel of any image, so alpha may be opacity, or data
/// packed beside unrelated colour, such as a height map in a normal map's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AlphaContent {
    /// Data, or nothing. Every channel is filtered on its own.
    Data,
    /// Opacity. Colour is weighted by alpha when filtered, as if
    /// premultiplied, so transparent texels' colour doesn't bleed into
    /// their neighbours'.
    Opacity,
    /// Opacity that a masked material compares with `threshold`. It's
    /// filtered as [`Opacity`](Self::Opacity) is, and each mip then keeps
    /// the fraction of texels whose alpha is at or above the threshold that
    /// the first level has (design 0005, "Textures and mips").
    Mask {
        /// The material's opacity threshold.
        threshold: f32,
    },
}

/// A mesh to upload: indexed triangles and their vertex attributes, as
/// the scene model's `Submesh` holds them. Every attribute has one value
/// per vertex.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshData<'a> {
    /// The mesh's name, in messages.
    pub label: &'a str,
    /// Positions, in metres.
    pub positions: &'a [Vec3],
    /// Unit normals.
    pub normals: &'a [Vec3],
    /// Tangents, with the bitangent's sign in `w`, if the mesh has them.
    /// Without them, the mesh is shaded without its material's normal map.
    pub tangents: Option<&'a [Vec4]>,
    /// Texture coordinates, for UV sets 0 and 1, the sets shaders read.
    pub uvs: [Option<&'a [Vec2]>; 2],
    /// Linear RGBA colours, if the mesh has them.
    pub colors: Option<&'a [Vec4]>,
    /// Three per triangle, counter-clockwise from the front.
    pub indices: &'a [u32],
    /// The bounding box of the positions.
    pub bounds: Aabb,
}
