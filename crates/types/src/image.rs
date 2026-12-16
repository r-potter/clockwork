//! How images' pixels are stored, and how their values are encoded.

/// How an image's pixels are stored: always four channels, RGBA, so a
/// texture input can read any channel of any image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageFormat {
    /// 8 bits a channel, unsigned and normalised: 0 to 255 is 0 to 1.
    Rgba8,
    /// 16 bits a channel, little-endian, unsigned and normalised: 0 to
    /// 65535 is 0 to 1.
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

/// How an image's values are encoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColorSpace {
    /// sRGB-encoded colour, decoded to linear when read. Alpha is linear.
    Srgb,
    /// Linear values, such as normals, roughness or occlusion.
    Linear,
}
