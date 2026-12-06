//! Images (design 0004, "Importing a glTF file", R8): each image that an
//! imported material's texture reads, read and decoded once, as RGBA. An
//! image that can't be read or decoded is reported, and so is one nothing
//! reads, which isn't read at all.

use std::borrow::Cow;
use std::io::Cursor;

use clockwork_assets::Source;
use clockwork_scene::{Image, ImageFormat, ImageId};
use image::error::ImageError;
use image::{DynamicImage, ImageReader, Limits};

use crate::error::as_clause;
use crate::read::{UriTarget, decode_data_uri};
use crate::{ImportIssue, ImportReport, IssueKind, SkippedFeature};

/// The most pixels an image the importer decodes has on a side: the
/// largest 2D image Vulkan implementations commonly allow.
const MAX_SIDE: u32 = 16384;

/// The most memory, in bytes, decoding one image may take: enough for an
/// image [`MAX_SIDE`] pixels a side at 16 bits a channel.
const MAX_DECODED_SIZE: u64 = 16384 * 16384 * 8;

/// The images a scene's materials read: each glTF image decoded when a
/// texture first reads it, so an image nothing reads isn't read.
pub(crate) struct SceneImages<'a> {
    /// Where the scene's other files are read from.
    source: &'a dyn Source,
    /// What each image's URI names, by the image's index, or `None` for an
    /// image in a buffer view.
    targets: Vec<Option<UriTarget<'static>>>,
    /// Each of the scene's buffers' bytes, by index.
    buffers: &'a [Vec<u8>],
    /// The decoded images, by [`ImageId`].
    images: Vec<Image>,
    /// Each glTF image's ID, by its index, once a texture reads it: `None`
    /// within if it couldn't be read or decoded.
    ids: Vec<Option<Option<ImageId>>>,
}

impl<'a> SceneImages<'a> {
    /// No images yet, for those whose URIs name `targets`, by index, read
    /// from `source`, and those in buffer views, read from `buffers`.
    pub(crate) fn new(
        source: &'a dyn Source,
        targets: Vec<Option<UriTarget<'static>>>,
        buffers: &'a [Vec<u8>],
    ) -> Self {
        Self {
            source,
            ids: vec![None; targets.len()],
            targets,
            buffers,
            images: Vec::new(),
        }
    }

    /// The ID of `image`, which a texture reads, reading and decoding it if
    /// no texture has yet, or `None` if it can't be read or decoded, which
    /// is reported once, in `report`.
    pub(crate) fn id(
        &mut self,
        image: &gltf::Image<'_>,
        report: &mut ImportReport,
    ) -> Option<ImageId> {
        if let Some(id) = self.ids[image.index()] {
            return id;
        }
        let id = match self.read(image).and_then(|(bytes, name)| {
            let mut decoded = decode(&bytes)?;
            decoded.name = image.name().map(str::to_owned).or(name);
            Ok(decoded)
        }) {
            Ok(decoded) => {
                self.images.push(decoded);
                Some(ImageId(
                    u32::try_from(self.images.len() - 1).expect("an image's index is a u32"),
                ))
            }
            Err(reason) => {
                report.issues.push(skipped(image, reason));
                None
            }
        };
        self.ids[image.index()] = Some(id);
        id
    }

    /// The decoded images, by [`ImageId`], with each image of `document`
    /// that no texture read reported as skipped in `report`.
    pub(crate) fn into_images(
        self,
        document: &gltf::Document,
        report: &mut ImportReport,
    ) -> Vec<Image> {
        for image in document.images() {
            if self.ids[image.index()].is_none() {
                report.issues.push(skipped(
                    &image,
                    "since no imported material's texture reads it".to_owned(),
                ));
            }
        }
        self.images
    }

    /// The bytes of `image`, borrowed from its buffer view, or from its
    /// data URI or its file, and the name of the file, if it's in one.
    ///
    /// # Errors
    ///
    /// Returns why the image is skipped, written to follow a comma: its
    /// buffer view reaches past the end of its buffer, its data URI can't
    /// be decoded, or its file can't be read.
    fn read(&self, image: &gltf::Image<'_>) -> Result<(Cow<'a, [u8]>, Option<String>), String> {
        let view = match image.source() {
            gltf::image::Source::View { view, .. } => view,
            gltf::image::Source::Uri { .. } => {
                return match &self.targets[image.index()] {
                    Some(UriTarget::Data(data)) => decode_data_uri(data)
                        .map(|bytes| (Cow::Owned(bytes), None))
                        .map_err(|problem| format!("since it {problem}")),
                    Some(UriTarget::File(file)) => match self.source.read(file) {
                        Ok(bytes) => Ok((Cow::Owned(bytes), Some(file.file_name().to_owned()))),
                        Err(error) => Err(with_detail(
                            format!("since {} can't be read", error.location),
                            &error.error.to_string(),
                        )),
                    },
                    None => unreachable!("an image with a URI has a target"),
                };
            }
        };
        let buffers: &'a [Vec<u8>] = self.buffers;
        let start = view.offset();
        view.length()
            .checked_add(start)
            .and_then(|end| buffers[view.buffer().index()].get(start..end))
            .map(|bytes| (Cow::Borrowed(bytes), None))
            .ok_or_else(|| {
                format!(
                    "since its buffer view, /bufferViews/{}, reaches past the end of its buffer",
                    view.index()
                )
            })
    }
}

/// `reason`, followed by a colon and a library's `detail` as a clause,
/// with [`as_clause`], unless nothing's left of it.
fn with_detail(reason: String, detail: &str) -> String {
    match as_clause(detail) {
        Some(detail) => format!("{reason}: {detail}"),
        None => reason,
    }
}

/// `bytes` decoded as a PNG or JPEG image, with no name, in RGBA with 16
/// bits a channel if it has more than 8, and 8 otherwise. Its format is
/// found from its bytes rather than its MIME type, which some files give
/// wrongly. An image more than [`MAX_SIDE`] pixels a side, or that needs
/// more than [`MAX_DECODED_SIZE`] bytes to decode, isn't decoded.
///
/// # Errors
///
/// Returns why the image is skipped, written to follow a comma: it isn't
/// a PNG or JPEG, it's larger than the importer decodes, or it can't be
/// decoded.
fn decode(bytes: &[u8]) -> Result<Image, String> {
    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .expect("reading from memory doesn't fail");
    let format = match reader.format() {
        Some(image::ImageFormat::Png) => "PNG",
        Some(image::ImageFormat::Jpeg) => "JPEG",
        _ => return Err("since it isn't a PNG or JPEG".to_owned()),
    };
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_SIDE);
    limits.max_image_height = Some(MAX_SIDE);
    limits.max_alloc = Some(MAX_DECODED_SIZE);
    reader.limits(limits);
    let decoded = reader.decode().map_err(|error| match error {
        ImageError::Limits(_) => format!(
            "since it's larger than the importer decodes: {MAX_SIDE} pixels a side, and {} GiB",
            MAX_DECODED_SIZE >> 30
        ),
        error => with_detail(
            format!("since it can't be decoded as a {format}"),
            &error.to_string(),
        ),
    })?;
    let (width, height) = (decoded.width(), decoded.height());
    let is_16_bit = matches!(
        decoded,
        DynamicImage::ImageLuma16(_)
            | DynamicImage::ImageLumaA16(_)
            | DynamicImage::ImageRgb16(_)
            | DynamicImage::ImageRgba16(_)
    );
    let (format, pixels) = if is_16_bit {
        let channels = decoded.into_rgba16().into_raw();
        let pixels = channels
            .iter()
            .flat_map(|channel| channel.to_le_bytes())
            .collect();
        (ImageFormat::Rgba16, pixels)
    } else {
        (ImageFormat::Rgba8, decoded.into_rgba8().into_raw())
    };
    Ok(Image {
        name: None,
        width,
        height,
        format,
        pixels,
    })
}

/// The report that `image` is skipped, for `reason`.
fn skipped(image: &gltf::Image<'_>, reason: String) -> ImportIssue {
    ImportIssue {
        location: format!("/images/{}", image.index()),
        name: image.name().map(str::to_owned),
        kind: IssueKind::Skipped {
            feature: SkippedFeature::Image,
            reason,
        },
    }
}

#[cfg(test)]
mod tests {
    use base64::Engine as _;
    use base64::engine::general_purpose::STANDARD;
    use clockwork_assets::{AssetPath, MemorySource};
    use image::{GrayImage, ImageBuffer, Rgb, RgbImage, Rgba};
    use serde_json::{Value, json};

    use super::*;
    use crate::gltf_builder::GltfBuilder;
    use crate::{ImportedScene, import};

    /// glTF's `componentType` for `FLOAT`.
    const FLOAT: u32 = 5126;

    /// `image` encoded as `format`.
    fn encoded(image: DynamicImage, format: image::ImageFormat) -> Vec<u8> {
        let mut bytes = Cursor::new(Vec::new());
        image
            .write_to(&mut bytes, format)
            .expect("encoding to memory doesn't fail");
        bytes.into_inner()
    }

    /// A 2×1 8-bit RGB PNG, red then green.
    fn rgb_png() -> Vec<u8> {
        let image = RgbImage::from_fn(2, 1, |x, _| {
            if x == 0 {
                Rgb([255, 0, 0])
            } else {
                Rgb([0, 255, 0])
            }
        });
        encoded(DynamicImage::ImageRgb8(image), image::ImageFormat::Png)
    }

    /// A data URI holding `bytes`.
    fn data_uri(bytes: &[u8]) -> String {
        format!("data:image/png;base64,{}", STANDARD.encode(bytes))
    }

    /// Imports `gltf`, from `scenes/images.gltf` beside `files`, with a
    /// triangle for each of `read`, whose material's base colour texture
    /// reads that image.
    fn import_images(
        mut gltf: GltfBuilder,
        read: &[usize],
        files: &[(&str, &[u8])],
    ) -> ImportedScene {
        let position = gltf.positions(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        let normal = gltf.accessor(&[[0.0_f32, 0.0, 1.0]; 3], FLOAT, "VEC3");
        let primitives: Vec<Value> = read
            .iter()
            .map(|&image| {
                let texture = gltf.push("textures", json!({ "source": image }));
                let material = gltf.push(
                    "materials",
                    json!({ "pbrMetallicRoughness": { "baseColorTexture": { "index": texture } } }),
                );
                json!({ "attributes": { "POSITION": position, "NORMAL": normal }, "material": material })
            })
            .collect();
        gltf.push("meshes", json!({ "primitives": primitives }));
        gltf.set("nodes", json!([{ "mesh": 0 }]));
        gltf.set("scenes", json!([{ "nodes": [0] }]));
        let path = AssetPath::new("scenes/images.gltf").expect("it's a valid path");
        let mut source = MemorySource::default();
        source.insert(path.clone(), gltf.gltf());
        for (name, bytes) in files {
            let file = AssetPath::new(&format!("scenes/{name}")).expect("it's a valid path");
            source.insert(file, bytes.to_vec());
        }
        import(&source, &path).unwrap_or_else(|error| panic!("{error}"))
    }

    /// The report's issues about images, as they read, without those
    /// about the materials' textures, which aren't imported yet.
    fn issues(imported: &ImportedScene) -> Vec<String> {
        let issues = &imported.report.issues;
        issues
            .iter()
            .filter(|issue| issue.location.starts_with("/images/"))
            .map(ToString::to_string)
            .collect()
    }

    /// PNGs and JPEGs are decoded from data URIs, buffer views and files,
    /// into RGBA with 8 bits a channel, or 16 for a 16-bit PNG, and named
    /// as the file names them, or by their file's name (R3, R8).
    #[test]
    fn images_are_decoded_into_rgba() {
        let mut gltf = GltfBuilder::new();
        gltf.push(
            "images",
            json!({ "name": "Flag", "uri": data_uri(&rgb_png()) }),
        );

        let deep = ImageBuffer::from_fn(1, 1, |_, _| Rgba([0x0102_u16, 0x0304, 0x0506, 0x0708]));
        let deep = encoded(DynamicImage::ImageRgba16(deep), image::ImageFormat::Png);
        let buffer = gltf.data_uri_buffer(&deep);
        let view = gltf.buffer_view(buffer, deep.len());
        gltf.push(
            "images",
            json!({ "bufferView": view, "mimeType": "image/png" }),
        );

        let grey = GrayImage::from_pixel(8, 8, image::Luma([128]));
        let grey = encoded(DynamicImage::ImageLuma8(grey), image::ImageFormat::Jpeg);
        gltf.push("images", json!({ "uri": "wood%20grain.jpg" }));

        let imported = import_images(gltf, &[0, 1, 2], &[("wood grain.jpg", &grey)]);
        let issues = issues(&imported);
        assert!(issues.is_empty(), "{issues:?}");
        let images = &imported.scene.images;
        assert_eq!(
            images[0],
            Image {
                name: Some("Flag".to_owned()),
                width: 2,
                height: 1,
                format: ImageFormat::Rgba8,
                pixels: vec![255, 0, 0, 255, 0, 255, 0, 255],
            }
        );
        assert_eq!(
            images[1],
            Image {
                name: None,
                width: 1,
                height: 1,
                format: ImageFormat::Rgba16,
                pixels: vec![2, 1, 4, 3, 6, 5, 8, 7],
            }
        );
        let jpeg = &images[2];
        assert_eq!(jpeg.name.as_deref(), Some("wood grain.jpg"));
        assert_eq!(
            (jpeg.width, jpeg.height, jpeg.format),
            (8, 8, ImageFormat::Rgba8)
        );
        for pixel in jpeg.pixels.as_chunks::<4>().0 {
            assert!(
                pixel[..3].iter().all(|&grey| grey.abs_diff(128) <= 2),
                "{pixel:?}"
            );
            assert_eq!(pixel[3], 255);
        }
    }

    /// An image is decoded once, however many textures read it, in the
    /// order they first do (R8).
    #[test]
    fn images_are_decoded_once() {
        let mut gltf = GltfBuilder::new();
        let png = data_uri(&rgb_png());
        gltf.push("images", json!({ "name": "First", "uri": png }));
        gltf.push("images", json!({ "name": "Second", "uri": png }));
        let imported = import_images(gltf, &[1, 0, 1], &[]);
        let names: Vec<Option<&str>> = imported
            .scene
            .images
            .iter()
            .map(|image| image.name.as_deref())
            .collect();
        assert_eq!(names, [Some("Second"), Some("First")]);
    }

    /// An image wider or taller than the importer decodes is skipped and
    /// reported as too large, rather than as broken (R8, R12).
    #[test]
    fn images_too_large_are_skipped() {
        let wide = GrayImage::from_pixel(MAX_SIDE + 1, 1, image::Luma([0]));
        let wide = encoded(DynamicImage::ImageLuma8(wide), image::ImageFormat::Png);
        let mut gltf = GltfBuilder::new();
        gltf.push("images", json!({ "uri": data_uri(&wide) }));
        let imported = import_images(gltf, &[0], &[]);
        assert!(imported.scene.images.is_empty());
        assert_eq!(
            issues(&imported),
            [
                "/images/0: skipped image, since it's larger than the importer decodes: 16384 pixels a side, and 2 GiB"
            ]
        );
    }

    /// A library's detail follows the reason after a colon, as a clause,
    /// and is left out, with its colon, when nothing's left of it.
    #[test]
    fn empty_details_are_left_out() {
        let reason = || "since it can't be read".to_owned();
        assert_eq!(
            with_detail(reason(), "Entity not found."),
            "since it can't be read: entity not found"
        );
        assert_eq!(with_detail(reason(), ""), "since it can't be read");
        assert_eq!(with_detail(reason(), " ."), "since it can't be read");
    }

    /// An image nothing reads, or that can't be read or decoded, is
    /// skipped and reported, and the import goes on (R8, R12).
    #[test]
    fn images_that_cant_be_used_are_skipped() {
        let mut gltf = GltfBuilder::new();
        let png = rgb_png();
        gltf.push("images", json!({ "name": "Unread", "uri": data_uri(&png) }));
        gltf.push("images", json!({ "uri": data_uri(&png[..png.len() / 2]) }));
        gltf.push("images", json!({ "uri": data_uri(b"GIF89a") }));
        gltf.push("images", json!({ "uri": "missing.png" }));
        gltf.push("images", json!({ "uri": "data:image/png,not%20base64" }));
        let buffer = gltf.data_uri_buffer(&png);
        let view = gltf.push(
            "bufferViews",
            json!({ "buffer": buffer, "byteOffset": 4, "byteLength": png.len() }),
        );
        gltf.push(
            "images",
            json!({ "bufferView": view, "mimeType": "image/png" }),
        );
        let imported = import_images(gltf, &[1, 2, 3, 4, 5], &[]);
        assert!(imported.scene.images.is_empty());
        let issues = issues(&imported);
        assert!(
            issues[0].starts_with("/images/1: skipped image, since it can't be decoded as a PNG: "),
            "{}",
            issues[0]
        );
        assert_eq!(
            issues[1..3],
            [
                "/images/2: skipped image, since it isn't a PNG or JPEG",
                "/images/3: skipped image, since scenes/missing.png in memory can't be read: entity not found",
            ]
        );
        assert_eq!(
            issues[3..],
            [
                "/images/4: skipped image, since it has a data URI that isn't base64".to_owned(),
                format!(
                    "/images/5: skipped image, since its buffer view, /bufferViews/{view}, \
                     reaches past the end of its buffer"
                ),
                "/images/0 \"Unread\": skipped image, since no imported material's texture reads \
                 it"
                .to_owned(),
            ]
        );
    }
}
