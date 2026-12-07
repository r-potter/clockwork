//! Images: decoded pixels that materials' textures read.

use clockwork_types::ImageFormat;

/// Decoded pixels: one level, rows top to bottom, tightly packed. The
/// renderer makes mips and compressed formats (design 0004, "Data
/// structures and layout"). Importers widen whatever channels the file
/// stored to the four every [`ImageFormat`] has.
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
