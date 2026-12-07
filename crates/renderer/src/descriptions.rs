//! What the renderer is given to make resident (design 0005, "API"): its
//! descriptions of images, meshes and materials, which mirror the scene
//! model's but borrow the caller's arrays, so building residency copies
//! nothing but what it uploads. The plain value types inside them are
//! `clockwork-types`' (ADR 0008).

use clockwork_types::{ColorSpace, ImageFormat};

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
}
