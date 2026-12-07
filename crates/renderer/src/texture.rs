//! How textures and samplers are made resident (design 0005, "Textures and
//! mips"): a file's sampler description translated to the RHI's.

use clockwork_rhi::{AddressMode, Filter as RhiFilter, SamplerDesc};
use clockwork_types::{Filter, MipmapMode, Sampler, Wrap};

/// A sampler that repeats and leaves every filter to the renderer, which
/// tests start from. `Sampler` has no default: each file format's importer
/// gives its own.
#[cfg(test)]
pub(crate) const REPEATING_SAMPLER: Sampler = Sampler {
    mag_filter: None,
    min_filter: None,
    mipmap_mode: None,
    wrap_u: Wrap::Repeat,
    wrap_v: Wrap::Repeat,
};

/// The RHI's description of `sampler`, labelled `label`.
///
/// Filters the file leaves to the renderer are linear, and mips are
/// blended, as trilinear filtering. A sampler with mips disabled filters
/// between them with `Nearest`, but materials read its textures through a
/// view of their first mip alone, so only that mip is sampled, as glTF's
/// `NEAREST` and `LINEAR` minification filters ask (see
/// [`is_base_mip_only`]).
pub(crate) fn sampler_desc<'a>(sampler: &Sampler, label: &'a str) -> SamplerDesc<'a> {
    let filter = |filter: Option<Filter>| match filter {
        Some(Filter::Nearest) => RhiFilter::Nearest,
        Some(Filter::Linear) | None => RhiFilter::Linear,
    };
    let mip_filter = match sampler.mipmap_mode {
        Some(MipmapMode::Disabled | MipmapMode::Nearest) => RhiFilter::Nearest,
        Some(MipmapMode::Linear) | None => RhiFilter::Linear,
    };
    SamplerDesc {
        label,
        mag_filter: filter(sampler.mag_filter),
        min_filter: filter(sampler.min_filter),
        mip_filter,
        // Textures are 2D, so W is never read.
        address_modes: [
            address_mode(sampler.wrap_u),
            address_mode(sampler.wrap_v),
            AddressMode::ClampToEdge,
        ],
    }
}

/// Whether textures read with `sampler` are read from their first mip
/// alone, as glTF's minification filters without mips ask. The RHI's
/// samplers sample every mip, so the texture's view chooses.
pub(crate) fn is_base_mip_only(sampler: &Sampler) -> bool {
    sampler.mipmap_mode == Some(MipmapMode::Disabled)
}

/// The RHI's address mode for `wrap`.
fn address_mode(wrap: Wrap) -> AddressMode {
    match wrap {
        Wrap::Repeat => AddressMode::Repeat,
        Wrap::MirroredRepeat => AddressMode::MirroredRepeat,
        Wrap::ClampToEdge => AddressMode::ClampToEdge,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Filters the file leaves to the renderer are trilinear.
    #[test]
    fn unspecified_filters_are_trilinear() {
        let desc = sampler_desc(&REPEATING_SAMPLER, "default");
        assert_eq!(
            (desc.mag_filter, desc.min_filter, desc.mip_filter),
            (RhiFilter::Linear, RhiFilter::Linear, RhiFilter::Linear)
        );
    }

    /// Each filter and wrap is translated apart, so none is taken from
    /// another.
    #[test]
    fn filters_and_wraps_are_translated_apart() {
        let desc = sampler_desc(
            &Sampler {
                mag_filter: Some(Filter::Nearest),
                min_filter: Some(Filter::Linear),
                mipmap_mode: Some(MipmapMode::Nearest),
                wrap_u: Wrap::MirroredRepeat,
                wrap_v: Wrap::ClampToEdge,
            },
            "mixed",
        );
        assert_eq!(desc.label, "mixed");
        assert_eq!(
            (desc.mag_filter, desc.min_filter, desc.mip_filter),
            (RhiFilter::Nearest, RhiFilter::Linear, RhiFilter::Nearest)
        );
        assert_eq!(
            desc.address_modes,
            [
                AddressMode::MirroredRepeat,
                AddressMode::ClampToEdge,
                AddressMode::ClampToEdge
            ]
        );
    }

    /// A sampler with mips disabled filters between them with `Nearest`,
    /// and its textures are read through views of their first mip alone.
    #[test]
    fn disabled_mips_read_the_first_mip_alone() {
        let disabled = Sampler {
            mipmap_mode: Some(MipmapMode::Disabled),
            ..REPEATING_SAMPLER
        };
        assert_eq!(
            sampler_desc(&disabled, "disabled").mip_filter,
            RhiFilter::Nearest
        );
    }
}
