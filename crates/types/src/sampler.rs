//! How a texture's image is sampled, as a file describes it.

/// How a texture's image is sampled. Filters the file doesn't give are
/// `None`, and left to the renderer.
///
/// It has no `Default`: what a file means by a texture with no sampler
/// differs between formats, so each importer gives its own.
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
