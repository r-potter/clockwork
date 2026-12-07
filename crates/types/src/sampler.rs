//! How a texture's image is sampled, as a file describes it.

/// How a texture's image is sampled. Filters the file doesn't give are
/// `None`, and left to the renderer.
///
/// It has no `Default`: what a file means by a texture with no sampler
/// differs between formats, so each format's is a constant named for it,
/// such as [`Sampler::GLTF_DEFAULT`]. glTF repeats, but `UsdUVTexture`
/// takes its wrap modes from the image's metadata, and is transparent black
/// outside the image if it has none.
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

impl Sampler {
    /// What glTF gives a texture with no sampler: repeat wrapping, and
    /// filtering left to the renderer.
    pub const GLTF_DEFAULT: Self = Self {
        mag_filter: None,
        min_filter: None,
        mipmap_mode: None,
        wrap_u: Wrap::Repeat,
        wrap_v: Wrap::Repeat,
    };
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

    /// glTF's default sampler repeats, and leaves filtering to the renderer.
    #[test]
    fn gltfs_default_sampler_repeats() {
        let sampler = Sampler::GLTF_DEFAULT;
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
