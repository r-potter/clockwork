//! Images: decoded pixels that materials' textures read.

/// Decoded pixels: one level, rows top to bottom, tightly packed. The
/// renderer makes mips and compressed formats (design 0004, "Data
/// structures and layout").
#[derive(Debug, Clone, PartialEq)]
pub struct Image {
    /// The image's name in the file, or its URI's file name, if it has one.
    pub name: Option<String>,
    /// The width, in pixels.
    pub width: u32,
    /// The height, in pixels.
    pub height: u32,
    /// How each pixel is stored.
    pub format: ImageFormat,
    /// The pixels' bytes: `width × height` pixels, each
    /// [`format.pixel_size()`](ImageFormat::pixel_size) bytes.
    pub pixels: Vec<u8>,
}

/// How an image's pixels are stored. Each has four channels, RGBA, whatever
/// the file stored: images are widened on import, so a texture input can
/// read any channel of any image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageFormat {
    /// 8 bits a channel.
    Rgba8,
    /// 16 bits a channel, little-endian.
    Rgba16,
}

impl ImageFormat {
    /// The size of a pixel, in bytes.
    pub fn pixel_size(self) -> usize {
        match self {
            Self::Rgba8 => 4,
            Self::Rgba16 => 8,
        }
    }
}
