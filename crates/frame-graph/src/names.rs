//! The names technique files give the RHI's values (design 0003,
//! "Techniques"): each variant's name in kebab case, so
//! `Access::FragmentShaderSampledRead` is `fragment-shader-sampled-read`,
//! and `Format::Rgba16Float` is `rgba16-float`.
//!
//! One list per type gives every name. `named!` makes both directions
//! from it: an exhaustive `match` from a value to its name, so a variant
//! the RHI adds doesn't compile until it has one, and the table a name is
//! looked up in, which therefore has every variant.

use clockwork_rhi::{Access, AddressMode, Filter, Format, QueueKind, TextureDimension};

/// A type whose values technique files name.
pub(crate) trait Named: Copy + 'static {
    /// What a value of the type is, with its article, in messages:
    /// `"a format"`.
    const KIND: &'static str;
    /// Every value, with its name, in the order the type declares them.
    const TABLE: &'static [(Self, &'static str)];

    /// The value's name.
    fn name(self) -> &'static str;

    /// The value named `name`.
    ///
    /// # Errors
    ///
    /// Returns a message saying `name` isn't one, and listing those that
    /// are, if no value has it.
    fn from_name(name: &str) -> Result<Self, String> {
        Self::TABLE
            .iter()
            .find(|(_, candidate)| *candidate == name)
            .map(|(value, _)| *value)
            .ok_or_else(|| {
                let names: Vec<_> = Self::TABLE.iter().map(|(_, name)| *name).collect();
                // Quoted and escaped, since a file's string can hold a quote
                // or a line break.
                format!("{name:?} isn't {}: one of {}", Self::KIND, names.join(", "))
            })
    }
}

/// Implements [`Named`] for `$type`, a kind of value called `$kind`, with
/// its article, in messages, from a list of its variants and their names.
/// Types the files name that aren't the RHI's, such as a pass's kind, use it
/// too, beside the code that resolves them.
macro_rules! named {
    ($type:ident, $kind:literal, { $($variant:ident => $name:literal,)+ }) => {
        impl $crate::names::Named for $type {
            const KIND: &'static str = $kind;
            const TABLE: &'static [(Self, &'static str)] = &[$(($type::$variant, $name),)+];

            fn name(self) -> &'static str {
                match self {
                    $($type::$variant => $name,)+
                }
            }
        }
    };
}
pub(crate) use named;

named!(Access, "an access", {
    None => "none",
    IndirectRead => "indirect-read",
    IndexRead => "index-read",
    VertexShaderRead => "vertex-shader-read",
    FragmentShaderRead => "fragment-shader-read",
    FragmentShaderSampledRead => "fragment-shader-sampled-read",
    ComputeShaderRead => "compute-shader-read",
    ComputeShaderSampledRead => "compute-shader-sampled-read",
    ComputeShaderWrite => "compute-shader-write",
    ColorAttachmentRead => "color-attachment-read",
    ColorAttachmentWrite => "color-attachment-write",
    DepthAttachmentRead => "depth-attachment-read",
    DepthAttachmentWrite => "depth-attachment-write",
    CopyRead => "copy-read",
    CopyWrite => "copy-write",
    HostWrite => "host-write",
    HostRead => "host-read",
    Present => "present",
    Acquired => "acquired",
});

named!(Format, "a format", {
    Rgba8Unorm => "rgba8-unorm",
    Rgba8Srgb => "rgba8-srgb",
    Bgra8Unorm => "bgra8-unorm",
    Bgra8Srgb => "bgra8-srgb",
    Rgba16Float => "rgba16-float",
    Rgba32Float => "rgba32-float",
    R32Uint => "r32-uint",
    Depth32Float => "depth32-float",
    Bc1RgbaUnorm => "bc1-rgba-unorm",
    Bc1RgbaSrgb => "bc1-rgba-srgb",
    Bc3Unorm => "bc3-unorm",
    Bc3Srgb => "bc3-srgb",
    Bc4Unorm => "bc4-unorm",
    Bc4Snorm => "bc4-snorm",
    Bc5Unorm => "bc5-unorm",
    Bc5Snorm => "bc5-snorm",
    Bc6hUfloat => "bc6h-ufloat",
    Bc6hSfloat => "bc6h-sfloat",
    Bc7Unorm => "bc7-unorm",
    Bc7Srgb => "bc7-srgb",
});

named!(Filter, "a filter", {
    Nearest => "nearest",
    Linear => "linear",
});

named!(AddressMode, "an address mode", {
    Repeat => "repeat",
    MirroredRepeat => "mirrored-repeat",
    ClampToEdge => "clamp-to-edge",
});

named!(QueueKind, "a queue", {
    Graphics => "graphics",
    Compute => "compute",
    Transfer => "transfer",
});

// The one exception to kebab case: a name can start with a digit, as the
// variants can't, so `D2` is `2d`, as the design's files write it.
named!(TextureDimension, "a dimension", {
    D2 => "2d",
    D3 => "3d",
    Cube => "cube",
});

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::fmt::Debug;

    use super::*;

    /// `variant`, a variant's name in Rust, in kebab case: a hyphen before
    /// each capital but the first, with digits kept with the letters before
    /// them, so `Rgba16Float` is `rgba16-float`.
    fn kebab(variant: &str) -> String {
        let mut name = String::new();
        for (index, character) in variant.chars().enumerate() {
            if character.is_ascii_uppercase() && index > 0 {
                name.push('-');
            }
            name.push(character.to_ascii_lowercase());
        }
        name
    }

    /// Checks `T`'s table: each value's name is the one `name` gives, and
    /// looks it up, no two share a name, and, unless `T` is an exception,
    /// each is its variant's name in kebab case.
    fn check<T: Named + Debug + PartialEq>(kebab_case: bool) {
        let mut seen = HashSet::new();
        for &(value, name) in T::TABLE {
            assert_eq!(value.name(), name, "{value:?}");
            assert_eq!(T::from_name(name), Ok(value), "{name}");
            assert!(seen.insert(name), "two values are named {name}: {value:?}");
            if kebab_case {
                assert_eq!(name, kebab(&format!("{value:?}")), "{value:?}");
            }
        }
    }

    /// Every access and format, sampler setting and queue is named in kebab
    /// case, and names round-trip.
    #[test]
    fn names_are_kebab_case_and_round_trip() {
        check::<Access>(true);
        check::<Format>(true);
        check::<Filter>(true);
        check::<AddressMode>(true);
        check::<QueueKind>(true);
    }

    /// Dimensions are named as the design's files write them, starting with
    /// their digit, and round-trip.
    #[test]
    fn dimensions_are_named_as_files_write_them() {
        check::<TextureDimension>(false);
        let names: Vec<_> = TextureDimension::TABLE
            .iter()
            .map(|(_, name)| *name)
            .collect();
        assert_eq!(names, ["2d", "3d", "cube"]);
    }

    /// An unknown name is reported with every name it could have been.
    #[test]
    fn unknown_names_list_the_known_ones() {
        assert_eq!(
            Filter::from_name("cubic"),
            Err("\"cubic\" isn't a filter: one of nearest, linear".to_owned())
        );
        assert_eq!(
            AddressMode::from_name("clamp"),
            Err(
                "\"clamp\" isn't an address mode: one of repeat, mirrored-repeat, clamp-to-edge"
                    .to_owned()
            )
        );
        assert!(
            Format::from_name("Rgba16Float").is_err(),
            "names are kebab case"
        );
        assert_eq!(
            Filter::from_name("near\"est\n"),
            Err(r#""near\"est\n" isn't a filter: one of nearest, linear"#.to_owned()),
            "the name is escaped, so the message is one line"
        );
    }
}
