//! Mip chains, made on the CPU before a texture is uploaded (design 0005,
//! "Textures and mips").
//!
//! [`generate`] is a pure function. Each level halves each dimension of the
//! one above, rounding down, to 1×1, and is the 2×2 box filter of the level
//! above. Levels are filtered from the level above before it's rounded to
//! its format, so rounding doesn't build up down the chain. Where alpha is
//! opacity, colour is weighted by it, so transparent texels' colour doesn't
//! bleed into their neighbours'. sRGB colour is filtered in linear light,
//! and 16-bit images become half floats in linear light, since
//! `Rgba16Float` has no sRGB variant.
//!
//! An image a masked material reads its opacity from keeps its alpha
//! coverage: each level's alpha is scaled so the fraction of texels at or
//! above the material's threshold matches the first level's, by Castaño's
//! method, so masked foliage doesn't thin out with distance.
//!
//! The image's own pixels are read as they're filtered, rather than
//! decoded whole, so only the second level is ever held in linear values
//! at once: a quarter of the image's texels, at 16 bytes each.

use clockwork_rhi::Format;
use clockwork_types::{ColorSpace, ImageFormat};
use glam::Vec4;
use half::f16;

use crate::{AlphaContent, ImageData};

/// A texture's levels, ready to upload.
#[derive(Debug, Clone, PartialEq)]
pub struct MipChain {
    /// The texture's format, which every level's texels are in.
    pub format: Format,
    /// The levels, largest first, ending at 1×1.
    pub levels: Vec<MipLevel>,
}

/// One level of a [`MipChain`].
#[derive(Debug, Clone, PartialEq)]
pub struct MipLevel {
    /// The width, in texels.
    pub width: u32,
    /// The height, in texels.
    pub height: u32,
    /// The texels, rows top to bottom, tightly packed, in the chain's
    /// format.
    pub texels: Vec<u8>,
}

/// The texture format an image is uploaded as (design 0005, R4): 8-bit
/// images keep their bytes, as `Rgba8Srgb` or `Rgba8Unorm`, and 16-bit
/// images become `Rgba16Float`, in linear light.
pub fn texture_format(format: ImageFormat, color_space: ColorSpace) -> Format {
    match (format, color_space) {
        (ImageFormat::Rgba8, ColorSpace::Srgb) => Format::Rgba8Srgb,
        (ImageFormat::Rgba8, ColorSpace::Linear) => Format::Rgba8Unorm,
        (ImageFormat::Rgba16, _) => Format::Rgba16Float,
    }
}

/// The number of levels in a full chain for a `width` × `height` image.
pub fn level_count(width: u32, height: u32) -> u32 {
    32 - width.max(height).leading_zeros()
}

/// Makes `image`'s full mip chain, in the format [`texture_format`] gives.
///
/// The first level of an 8-bit image is its pixels, as they are. Each
/// later level is the box filter of the level above in linear values,
/// before the level above was rounded to the format, and is then encoded
/// in the format. Alpha is averaged. Colour is averaged too, weighted by
/// alpha if the image's [`AlphaContent`] is opacity or a mask, so a transparent
/// texel's colour doesn't bleed into its neighbours'.
///
/// If the image's alpha is a [`Mask`](AlphaContent::Mask) whose threshold
/// is above 0 and at most 1, each later level's alpha is then scaled, so
/// that the fraction of its texels whose alpha is at or above the
/// threshold, as stored, is as close as it can be to the first level's.
/// Matching the first level, rather than the level above, keeps errors
/// from building up down the chain. Only the level as it's stored is
/// scaled: the next level is filtered from the level above as it was
/// before, so its colour, which alpha weights, is the same with a
/// threshold as without. Any other threshold masks every level alike, so
/// it's ignored.
///
/// # Panics
///
/// Panics if the image is empty, or its pixels aren't `width × height`
/// pixels of its format.
pub fn generate(image: &ImageData<'_>) -> MipChain {
    assert!(
        image.width > 0 && image.height > 0,
        "image {:?} is empty: {}×{}",
        image.label,
        image.width,
        image.height
    );
    let count = image.width as usize * image.height as usize;
    let expected = count * image.format.pixel_size();
    assert_eq!(
        image.pixels.len(),
        expected,
        "image {:?} has {} bytes of pixels, not the {expected} its size and format give",
        image.label,
        image.pixels.len()
    );
    let format = texture_format(image.format, image.color_space);
    let pixel = pixel_reader(image);
    let first = match image.format {
        ImageFormat::Rgba8 => image.pixels.to_vec(),
        ImageFormat::Rgba16 => {
            let mut texels = Vec::with_capacity(count * 8);
            for index in 0..count {
                encode_into(format, pixel(index), &mut texels);
            }
            texels
        }
    };
    let coverage = match image.alpha {
        AlphaContent::Mask { threshold } if threshold > 0.0 && threshold <= 1.0 => {
            let covered = (0..count)
                .filter(|&index| stored_alpha(format, pixel(index).w) >= threshold)
                .count();
            Some((threshold, covered as f32 / count as f32))
        }
        _ => None,
    };
    let mut levels = vec![MipLevel {
        width: image.width,
        height: image.height,
        texels: first,
    }];
    // The level above in linear values, before it was rounded to the
    // format, which the next level is filtered from. The first level is
    // read from the image's pixels instead.
    let mut values: Option<Vec<Vec4>> = None;
    for _ in 1..level_count(image.width, image.height) {
        let above = levels.last().expect("a chain has its first level");
        let (width, height) = (half_size(above.width), half_size(above.height));
        let sizes = ((above.width, above.height), (width, height));
        let filtered = match &values {
            None => box_filter(&pixel, sizes, image.alpha),
            Some(values) => box_filter(|index| values[index], sizes, image.alpha),
        };
        let texels = match coverage {
            None => encode(format, &filtered),
            Some((threshold, target)) => {
                let mut stored = filtered.clone();
                let scale = coverage_scale(format, &stored, threshold, target);
                for texel in &mut stored {
                    texel.w = (texel.w * scale).min(1.0);
                }
                encode(format, &stored)
            }
        };
        levels.push(MipLevel {
            width,
            height,
            texels,
        });
        values = Some(filtered);
    }
    MipChain { format, levels }
}

/// The fraction of `texels` whose alpha, multiplied by `scale`, is at or
/// above `threshold` once it's stored in `format`, as a masked material
/// reads it.
fn coverage(format: Format, texels: &[Vec4], threshold: f32, scale: f32) -> f32 {
    let covered = texels
        .iter()
        .filter(|texel| stored_alpha(format, (texel.w * scale).min(1.0)) >= threshold)
        .count();
    covered as f32 / texels.len() as f32
}

/// `alpha` as it reads once it's stored in `format`.
fn stored_alpha(format: Format, alpha: f32) -> f32 {
    match format {
        Format::Rgba16Float => f16::from_f32(alpha).to_f32(),
        _ => f32::from(unorm8(alpha)) / 255.0,
    }
}

/// The scale of `texels`' alpha that brings their [`coverage`] at
/// `threshold` closest to `target`, found by bisection, as Castaño's
/// method does.
///
/// Coverage only grows with the scale. At 0 nothing is covered, and every
/// texel with any alpha is once the smallest reaches 1, so the scale is
/// searched between the two. Reaching the threshold isn't enough, since
/// the threshold can round to just below itself when it's stored.
fn coverage_scale(format: Format, texels: &[Vec4], threshold: f32, target: f32) -> f32 {
    let smallest = texels
        .iter()
        .map(|texel| texel.w)
        .filter(|&alpha| alpha > 0.0)
        .fold(f32::INFINITY, f32::min);
    if smallest.is_infinite() {
        // No texel has any alpha, so no scale covers one.
        return 1.0;
    }
    let (mut low, mut high) = (0.0, 1.0 / smallest);
    for _ in 0..32 {
        let middle = (low + high) / 2.0;
        let covered = coverage(format, texels, threshold, middle);
        if covered < target {
            low = middle;
        } else if covered > target {
            high = middle;
        } else {
            return middle;
        }
    }
    let error = |scale| (coverage(format, texels, threshold, scale) - target).abs();
    if error(low) < error(high) { low } else { high }
}

/// The size of the next level along an axis of `size` texels.
fn half_size(size: u32) -> u32 {
    (size / 2).max(1)
}

/// The texels of the level above that texel `index` of the level below
/// covers, along one axis, from a level of `above` texels to one of
/// `below`.
///
/// Each covers two, and when `above` is odd, the last also covers the edge
/// texel the others leave, so every texel above contributes. A level 1
/// texel across is filtered into itself.
fn footprint(index: u32, above: u32, below: u32) -> std::ops::Range<u32> {
    if above == 1 {
        return 0..1;
    }
    let end = if index + 1 == below {
        above
    } else {
        2 * index + 2
    };
    2 * index..end
}

/// Box filters a level of `sizes.0` texels into one of `sizes.1`,
/// averaging each texel's [`footprint`]. `texel` gives each texel above,
/// by index, in linear values.
///
/// Alpha is averaged. Colour is averaged too, and if `alpha` is opacity
/// or a mask,
/// it's weighted by alpha, as if premultiplied, so a transparent texel's
/// colour, which can't be seen, doesn't bleed into an opaque neighbour's.
/// Where the whole footprint is transparent, its colour is averaged
/// unweighted, so it still has one.
fn box_filter(
    texel: impl Fn(usize) -> Vec4,
    (above, below): ((u32, u32), (u32, u32)),
    alpha: AlphaContent,
) -> Vec<Vec4> {
    let width = above.0 as usize;
    let mut filtered = Vec::with_capacity(below.0 as usize * below.1 as usize);
    for y in 0..below.1 {
        let rows = footprint(y, above.1, below.1);
        for x in 0..below.0 {
            let columns = footprint(x, above.0, below.0);
            let (mut sum, mut weighted) = (Vec4::ZERO, Vec4::ZERO);
            for row in rows.clone() {
                for column in columns.clone() {
                    let texel = texel(row as usize * width + column as usize);
                    sum += texel;
                    weighted += texel * texel.w;
                }
            }
            let mean = sum / (rows.len() * columns.len()) as f32;
            let colour = match alpha {
                AlphaContent::Opacity | AlphaContent::Mask { .. } if sum.w > 0.0 => {
                    weighted.truncate() / sum.w
                }
                _ => mean.truncate(),
            };
            filtered.push(colour.extend(mean.w));
        }
    }
    filtered
}

/// Reads `image`'s pixels, by index, as linear values: sRGB colour is
/// decoded, and alpha is linear. Each is read from the image's bytes when
/// it's needed, so the image is never decoded whole.
fn pixel_reader<'a>(image: &ImageData<'a>) -> impl Fn(usize) -> Vec4 + 'a {
    let is_srgb = image.color_space == ColorSpace::Srgb;
    let colour = move |value: f32| {
        if is_srgb {
            srgb_to_linear(value)
        } else {
            value
        }
    };
    // Every 8-bit value's colour, looked up rather than decoded each time.
    let table: [f32; 256] = std::array::from_fn(|byte| colour(byte as f32 / 255.0));
    let (format, pixels) = (image.format, image.pixels);
    move |index| match format {
        ImageFormat::Rgba8 => {
            let [r, g, b, a] = pixels.as_chunks::<4>().0[index];
            Vec4::new(
                table[usize::from(r)],
                table[usize::from(g)],
                table[usize::from(b)],
                f32::from(a) / 255.0,
            )
        }
        ImageFormat::Rgba16 => {
            let p = pixels.as_chunks::<8>().0[index];
            let [r, g, b, a] = std::array::from_fn(|i| {
                f32::from(u16::from_le_bytes([p[2 * i], p[2 * i + 1]])) / 65535.0
            });
            Vec4::new(colour(r), colour(g), colour(b), a)
        }
    }
}

/// Writes `values`, linear, as texels in `format`.
fn encode(format: Format, values: &[Vec4]) -> Vec<u8> {
    let texel_size = if format == Format::Rgba16Float { 8 } else { 4 };
    let mut texels = Vec::with_capacity(values.len() * texel_size);
    for &value in values {
        encode_into(format, value, &mut texels);
    }
    texels
}

/// Appends `value`, linear, to `texels` as a texel in `format`: sRGB
/// colour is encoded, and 8-bit values are clamped to [0, 1] and rounded to
/// the nearest.
fn encode_into(format: Format, value: Vec4, texels: &mut Vec<u8>) {
    match format {
        Format::Rgba8Srgb => texels.extend([
            unorm8(linear_to_srgb(value.x)),
            unorm8(linear_to_srgb(value.y)),
            unorm8(linear_to_srgb(value.z)),
            unorm8(value.w),
        ]),
        Format::Rgba8Unorm => texels.extend(value.to_array().map(unorm8)),
        Format::Rgba16Float => {
            for channel in value.to_array() {
                texels.extend(f16::from_f32(channel).to_le_bytes());
            }
        }
        _ => unreachable!("mips are only made in the formats `texture_format` gives"),
    }
}

/// A value from 0 to 1 as an 8-bit normalized integer, clamped and rounded
/// to the nearest.
fn unorm8(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Decodes an sRGB-encoded value from 0 to 1 to linear light.
fn srgb_to_linear(encoded: f32) -> f32 {
    if encoded <= 0.04045 {
        encoded / 12.92
    } else {
        ((encoded + 0.055) / 1.055).powf(2.4)
    }
}

/// Encodes a linear value from 0 to 1 as sRGB.
fn linear_to_srgb(linear: f32) -> f32 {
    if linear <= 0.003_130_8 {
        linear * 12.92
    } else {
        1.055 * linear.powf(1.0 / 2.4) - 0.055
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    /// An 8-bit image of `pixels`, `width` wide, in `color_space`.
    fn rgba8(
        width: u32,
        pixels: &[[u8; 4]],
        color_space: ColorSpace,
    ) -> (u32, u32, Vec<u8>, ColorSpace) {
        let height = pixels.len() as u32 / width;
        (width, height, pixels.concat(), color_space)
    }

    /// An 8-bit image, `width` × `height`, of `pixels`.
    fn image<'a>(
        width: u32,
        height: u32,
        pixels: &'a [u8],
        color_space: ColorSpace,
        alpha: AlphaContent,
    ) -> ImageData<'a> {
        ImageData {
            label: "test",
            width,
            height,
            format: ImageFormat::Rgba8,
            color_space,
            pixels,
            alpha,
        }
    }

    /// The chain of an 8-bit image whose alpha is data.
    fn chain_of(width: u32, height: u32, pixels: &[u8], color_space: ColorSpace) -> MipChain {
        generate(&image(
            width,
            height,
            pixels,
            color_space,
            AlphaContent::Data,
        ))
    }

    /// The chain of an 8-bit image whose alpha is opacity.
    fn opacity_chain_of(
        width: u32,
        height: u32,
        pixels: &[u8],
        color_space: ColorSpace,
    ) -> MipChain {
        generate(&image(
            width,
            height,
            pixels,
            color_space,
            AlphaContent::Opacity,
        ))
    }

    /// The sizes of a chain's levels.
    fn sizes(chain: &MipChain) -> Vec<(u32, u32)> {
        chain.levels.iter().map(|l| (l.width, l.height)).collect()
    }

    /// Each level halves each dimension, rounding down, to 1×1.
    #[test]
    fn levels_halve_to_one_by_one() {
        let pixels = vec![0; 5 * 3 * 4];
        let chain = chain_of(5, 3, &pixels, ColorSpace::Linear);
        assert_eq!(sizes(&chain), [(5, 3), (2, 1), (1, 1)]);
        let pixels = vec![0; 256 * 4];
        assert_eq!(
            chain_of(256, 1, &pixels, ColorSpace::Linear).levels.len(),
            9
        );
        assert_eq!(
            sizes(&chain_of(1, 1, &[0; 4], ColorSpace::Linear)),
            [(1, 1)]
        );
    }

    /// 8-bit images are uploaded in their colour space's format, and 16-bit
    /// images as half floats.
    #[test]
    fn formats_follow_the_image() {
        assert_eq!(
            texture_format(ImageFormat::Rgba8, ColorSpace::Srgb),
            Format::Rgba8Srgb
        );
        assert_eq!(
            texture_format(ImageFormat::Rgba8, ColorSpace::Linear),
            Format::Rgba8Unorm
        );
        assert_eq!(
            texture_format(ImageFormat::Rgba16, ColorSpace::Srgb),
            Format::Rgba16Float
        );
        assert_eq!(
            texture_format(ImageFormat::Rgba16, ColorSpace::Linear),
            Format::Rgba16Float
        );
    }

    /// An 8-bit image's first level is its pixels, byte for byte.
    #[test]
    fn first_level_keeps_the_pixels() {
        let (w, h, pixels, space) = rgba8(2, &[[1, 2, 3, 4], [5, 6, 7, 8]], ColorSpace::Srgb);
        assert_eq!(chain_of(w, h, &pixels, space).levels[0].texels, pixels);
    }

    /// A black and white sRGB checker filters to mid-grey in linear light,
    /// 188, rather than 128. A linear one filters to 128.
    #[test]
    fn srgb_is_filtered_in_linear_light() {
        let black = [0, 0, 0, 255];
        let white = [255; 4];
        let (w, h, pixels, space) = rgba8(2, &[black, white, white, black], ColorSpace::Srgb);
        assert_eq!(
            chain_of(w, h, &pixels, space).levels[1].texels,
            [188, 188, 188, 255]
        );
        let (w, h, pixels, space) = rgba8(2, &[black, white, white, black], ColorSpace::Linear);
        assert_eq!(
            chain_of(w, h, &pixels, space).levels[1].texels,
            [128, 128, 128, 255]
        );
    }

    /// Alpha is linear in an sRGB image too, so a checker of transparent
    /// and opaque texels filters to 128.
    #[test]
    fn alpha_is_filtered_linearly() {
        let (clear, opaque) = ([255, 255, 255, 0], [255; 4]);
        let (w, h, pixels, space) = rgba8(2, &[clear, opaque, opaque, clear], ColorSpace::Srgb);
        assert_eq!(
            opacity_chain_of(w, h, &pixels, space).levels[1].texels,
            [255, 255, 255, 128]
        );
    }

    /// Where alpha is opacity, colour is weighted by it, so a transparent
    /// texel's black doesn't darken its opaque red neighbours, and a
    /// footprint that's transparent throughout keeps the plain mean of its
    /// colour.
    #[test]
    fn transparent_colour_doesnt_bleed() {
        let (red, clear) = ([255, 0, 0, 255], [0; 4]);
        let (w, h, pixels, space) = rgba8(2, &[red, clear, clear, red], ColorSpace::Srgb);
        assert_eq!(
            opacity_chain_of(w, h, &pixels, space).levels[1].texels,
            [255, 0, 0, 128]
        );
        let (white, clear) = ([255, 255, 255, 0], [0; 4]);
        let (w, h, pixels, space) = rgba8(2, &[white, clear, clear, white], ColorSpace::Linear);
        assert_eq!(
            opacity_chain_of(w, h, &pixels, space).levels[1].texels,
            [128, 128, 128, 0]
        );
    }

    /// Where alpha is data, colour isn't weighted by it, so a texel whose
    /// alpha is 0 counts as fully as the others.
    #[test]
    fn data_alpha_doesnt_weight_colour() {
        let (red, black) = ([255, 0, 0, 255], [0; 4]);
        let (w, h, pixels, space) = rgba8(2, &[red, black, black, red], ColorSpace::Linear);
        assert_eq!(
            chain_of(w, h, &pixels, space).levels[1].texels,
            [128, 0, 0, 128]
        );
    }

    /// When a level is odd, the last texel below covers the edge texel too,
    /// so a row of three filters to their mean.
    #[test]
    fn odd_edges_are_filtered_in() {
        let (black, white) = ([0, 0, 0, 255], [255; 4]);
        let (w, h, pixels, space) = rgba8(3, &[black, black, white], ColorSpace::Linear);
        assert_eq!(
            chain_of(w, h, &pixels, space).levels[1].texels,
            [85, 85, 85, 255]
        );
    }

    /// The texels of a chain's level whose alpha byte is at or above
    /// `threshold`.
    fn covered(level: &MipLevel, threshold: f32) -> usize {
        level
            .texels
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|t| f32::from(t[3]) / 255.0 >= threshold)
            .count()
    }

    /// A 4×4 mask with a quarter of its texels opaque, three in one corner
    /// and one in the next, as foliage might be.
    fn foliage() -> Vec<u8> {
        let mut pixels = vec![0; 4 * 4 * 4];
        for (x, y) in [(0, 0), (1, 0), (0, 1), (2, 0)] {
            pixels[(y * 4 + x) * 4 + 3] = 255;
        }
        pixels
    }

    /// With a coverage threshold, the second level keeps the first's
    /// quarter of texels above it: its corner, at 0.75, is scaled past 0.8,
    /// and the next, at 0.25, isn't. As plain opacity, the box filter
    /// leaves no texel above it.
    #[test]
    fn coverage_is_kept_at_the_threshold() {
        let pixels = foliage();
        let mask = |alpha| image(4, 4, &pixels, ColorSpace::Srgb, alpha);
        assert_eq!(
            covered(&generate(&mask(AlphaContent::Opacity)).levels[1], 0.8),
            0
        );
        let chain = generate(&mask(AlphaContent::Mask { threshold: 0.8 }));
        assert_eq!(covered(&chain.levels[0], 0.8), 4);
        assert_eq!(covered(&chain.levels[1], 0.8), 1);
        // Only alpha is scaled.
        assert_eq!(chain.levels[1].texels[..3], [0, 0, 0]);
    }

    /// A mask covered everywhere stays covered at every level, even with a
    /// threshold that's stored as just below itself: 0.8015 is stored as
    /// 204/255, or 0.8, so scaling an alpha only up to the threshold would
    /// uncover it.
    #[test]
    fn a_covered_mask_stays_covered() {
        let mut pixels = vec![0; 4 * 4 * 4];
        for texel in pixels.as_chunks_mut::<4>().0 {
            texel[3] = 217;
        }
        let threshold = 0.8015;
        let chain = generate(&image(
            4,
            4,
            &pixels,
            ColorSpace::Linear,
            AlphaContent::Mask { threshold },
        ));
        for level in &chain.levels {
            assert_eq!(
                covered(level, threshold),
                (level.width * level.height) as usize,
                "{}×{}",
                level.width,
                level.height
            );
        }
    }

    /// A threshold of 0 turns masking off, and one above 1 masks every
    /// level alike, so neither changes the chain from plain opacity's.
    #[test]
    fn thresholds_outside_the_range_are_ignored() {
        let pixels = foliage();
        let mask = |alpha| generate(&image(4, 4, &pixels, ColorSpace::Linear, alpha));
        let plain = mask(AlphaContent::Opacity);
        assert_eq!(mask(AlphaContent::Mask { threshold: 0.0 }), plain);
        assert_eq!(mask(AlphaContent::Mask { threshold: 1.5 }), plain);
    }

    /// The halves in a 16-bit chain's texels.
    fn halves(texels: &[u8]) -> Vec<f32> {
        texels
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f16::from_le_bytes(b).to_f32())
            .collect()
    }

    /// A 16-bit pixel of `channels`, from 0 to 65535, little-endian.
    fn rgba16(channels: [u16; 4]) -> Vec<u8> {
        channels.iter().flat_map(|c| c.to_le_bytes()).collect()
    }

    /// 16-bit images become half floats: linear ones as they are, and sRGB
    /// ones decoded to linear light, since `Rgba16Float` has no sRGB
    /// variant. Alpha is linear in both.
    #[test]
    fn sixteen_bit_images_become_linear_halves() {
        let pixels = rgba16([65535, 32768, 0, 32768]);
        for (color_space, expected) in [
            (ColorSpace::Linear, [1.0, 0.5, 0.0, 0.5]),
            (
                ColorSpace::Srgb,
                [1.0, srgb_to_linear(32768.0 / 65535.0), 0.0, 0.5],
            ),
        ] {
            let chain = generate(&ImageData {
                label: "test",
                width: 1,
                height: 1,
                format: ImageFormat::Rgba16,
                color_space,
                pixels: &pixels,
                alpha: AlphaContent::Data,
            });
            assert_eq!(chain.format, Format::Rgba16Float);
            assert_eq!(chain.levels[0].texels.len(), 8);
            for (got, expected) in halves(&chain.levels[0].texels).into_iter().zip(expected) {
                assert!(
                    (got - expected).abs() < 1e-3,
                    "{color_space:?}: {got} isn't {expected}"
                );
            }
        }
    }

    /// The sRGB transfer functions match their published values, and invert
    /// each other.
    #[test]
    fn srgb_transfer_functions_invert() {
        assert!((srgb_to_linear(0.5) - 0.214_041).abs() < 1e-6);
        assert!((linear_to_srgb(0.5) - 0.735_357).abs() < 1e-6);
        for i in 0..=255 {
            let encoded = i as f32 / 255.0;
            assert!((linear_to_srgb(srgb_to_linear(encoded)) - encoded).abs() < 1e-5);
        }
    }

    /// A model of the box filter: each texel above adds to the texel below
    /// it, at half its coordinates, or the last texel if that's past the
    /// edge. If `alpha` is opacity or a mask, its colour is weighted by its alpha,
    /// unless every texel adding to that texel below is transparent.
    fn model_filter(
        above: &[Vec4],
        size: (u32, u32),
        below: (u32, u32),
        alpha: AlphaContent,
    ) -> Vec<Vec4> {
        let mut sums = vec![(Vec4::ZERO, Vec4::ZERO, 0.0); below.0 as usize * below.1 as usize];
        for y in 0..size.1 {
            for x in 0..size.0 {
                let (bx, by) = ((x / 2).min(below.0 - 1), (y / 2).min(below.1 - 1));
                let sum = &mut sums[(by * below.0 + bx) as usize];
                let texel = above[(y * size.0 + x) as usize];
                sum.0 += texel;
                sum.1 += texel * texel.w;
                sum.2 += 1.0;
            }
        }
        sums.into_iter()
            .map(|(sum, weighted, count)| {
                let colour = match alpha {
                    AlphaContent::Opacity | AlphaContent::Mask { .. } if sum.w > 0.0 => {
                        weighted.truncate() / sum.w
                    }
                    _ => sum.truncate() / count,
                };
                colour.extend(sum.w / count)
            })
            .collect()
    }

    /// The model's chain for `image`, in linear values, each level filtered
    /// from the last without rounding.
    fn model_chain(image: &ImageData<'_>) -> Vec<Vec<Vec4>> {
        let pixel = pixel_reader(image);
        let count = image.width as usize * image.height as usize;
        let mut levels = vec![(0..count).map(pixel).collect::<Vec<_>>()];
        let mut size = (image.width, image.height);
        while size != (1, 1) {
            let below = (half_size(size.0), half_size(size.1));
            levels.push(model_filter(
                levels.last().expect("a level"),
                size,
                below,
                image.alpha,
            ));
            size = below;
        }
        levels
    }

    /// `count` bytes from a fixed generator, seeded with `seed`.
    fn random_bytes(seed: u64, count: u32) -> Vec<u8> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                (state >> 56) as u8
            })
            .collect()
    }

    proptest! {
        /// Every chain halves to 1×1, and each level's texels are within
        /// one step of the model's, which filters each level from the one
        /// above without rounding, so rounding can't build up down the
        /// chain.
        #[test]
        fn levels_are_the_box_filter_of_the_level_above(
            width in 1u32..20,
            height in 1u32..20,
            srgb in any::<bool>(),
            is_opacity in any::<bool>(),
            seed in any::<u64>(),
        ) {
            let color_space = if srgb { ColorSpace::Srgb } else { ColorSpace::Linear };
            let alpha = if is_opacity { AlphaContent::Opacity } else { AlphaContent::Data };
            let pixels = random_bytes(seed, width * height * 4);
            let image = image(width, height, &pixels, color_space, alpha);
            let chain = generate(&image);
            let last = chain.levels.last().expect("a chain has a level");
            prop_assert_eq!((last.width, last.height), (1, 1));
            prop_assert_eq!(chain.levels.len() as u32, level_count(width, height));
            for pair in chain.levels.windows(2) {
                let (above, below) = (&pair[0], &pair[1]);
                prop_assert_eq!(
                    (below.width, below.height),
                    (half_size(above.width), half_size(above.height))
                );
            }
            let model = model_chain(&image);
            prop_assert_eq!(model.len(), chain.levels.len());
            for (level, values) in chain.levels.iter().zip(&model) {
                let expected = encode(chain.format, values);
                prop_assert_eq!(level.texels.len(), expected.len());
                for (got, expected) in level.texels.iter().zip(&expected) {
                    prop_assert!(got.abs_diff(*expected) <= 1, "{} isn't {}", got, expected);
                }
            }
        }

        /// A 16-bit image's levels are the model's too, in half floats, to
        /// within a half's precision.
        #[test]
        fn sixteen_bit_levels_are_the_box_filter_of_the_level_above(
            width in 1u32..20,
            height in 1u32..20,
            srgb in any::<bool>(),
            is_opacity in any::<bool>(),
            seed in any::<u64>(),
        ) {
            let color_space = if srgb { ColorSpace::Srgb } else { ColorSpace::Linear };
            let alpha = if is_opacity { AlphaContent::Opacity } else { AlphaContent::Data };
            let pixels = random_bytes(seed, width * height * 8);
            let image = ImageData {
                label: "test",
                width,
                height,
                format: ImageFormat::Rgba16,
                color_space,
                pixels: &pixels,
                alpha,
            };
            let chain = generate(&image);
            let model = model_chain(&image);
            prop_assert_eq!(model.len(), chain.levels.len());
            for (level, values) in chain.levels.iter().zip(&model) {
                let got = halves(&level.texels);
                let expected: Vec<f32> = values.iter().flat_map(|v| v.to_array()).collect();
                prop_assert_eq!(got.len(), expected.len());
                for (got, expected) in got.into_iter().zip(expected) {
                    prop_assert!((got - expected).abs() <= 1e-3, "{} isn't {}", got, expected);
                }
            }
        }

        /// With a coverage threshold, every level's texels at or above it
        /// are within one of the first level's fraction of them, or of as
        /// many as share one alpha value in the level, which a scale can't
        /// split. Its colour is the same as plain opacity's.
        #[test]
        fn coverage_stays_within_a_texel_of_the_first_level(
            width in 1u32..20,
            height in 1u32..20,
            threshold in 0.05f32..1.0,
            seed in any::<u64>(),
        ) {
            let pixels = random_bytes(seed, width * height * 4);
            let chain_with = |alpha| generate(&image(width, height, &pixels, ColorSpace::Linear, alpha));
            let chain = chain_with(AlphaContent::Mask { threshold });
            let plain = chain_with(AlphaContent::Opacity);
            let first = &chain.levels[0];
            let target = covered(first, threshold) as f32 / (first.width * first.height) as f32;
            for (level, unscaled) in chain.levels.iter().zip(&plain.levels).skip(1) {
                let mut groups = std::collections::HashMap::new();
                for texel in unscaled.texels.as_chunks::<4>().0 {
                    *groups.entry(texel[3]).or_insert(0usize) += 1;
                }
                let tied = groups.into_values().max().unwrap_or(1).max(1);
                let count = (level.width * level.height) as f32;
                let error = (covered(level, threshold) as f32 - target * count).abs();
                prop_assert!(
                    error <= tied as f32 + 1.0,
                    "{}×{}: {} texels covered, not {}",
                    level.width, level.height, covered(level, threshold), target * count
                );
                prop_assert_eq!(level.texels.len(), unscaled.texels.len());
                for (i, (got, expected)) in level.texels.iter().zip(&unscaled.texels).enumerate() {
                    if i % 4 != 3 {
                        prop_assert_eq!(got, expected);
                    }
                }
            }
        }
    }
}
