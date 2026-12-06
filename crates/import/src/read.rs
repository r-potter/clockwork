//! Reading a glTF file (design 0004, "Importing a glTF file"): the shell
//! that reads the file and its buffers through a [`Source`], and checks
//! its extensions, leaving the rest of the import to work on bytes in
//! memory.

use std::borrow::Cow;

use base64::Engine as _;
use base64::alphabet;
use base64::engine::{DecodePaddingMode, GeneralPurpose, GeneralPurposeConfig};
use clockwork_assets::{AssetPath, AssetPathProblem, Source};
use gltf::json::mesh::Semantic;
use gltf::json::validation::{self, Checked};
use gltf::{Document, Gltf, buffer, image};
use percent_encoding::percent_decode_str;

use crate::cameras::missing_projection;
use crate::error::with_detail;
use crate::textures::invalid_transform;
use crate::{ImportError, ImportIssue, ImportReport, IssueKind};

/// The extensions the importer supports. Each PR that maps one adds it
/// here and enables its feature of the `gltf` crate, whose validation
/// otherwise rejects a file that requires it. A test checks that each is
/// enabled.
const SUPPORTED_EXTENSIONS: &[&str] = &[
    "KHR_lights_punctual",
    "KHR_materials_emissive_strength",
    "KHR_materials_ior",
    "KHR_texture_transform",
];

/// Base64 as data URIs write it, with or without its padding, since writers
/// differ.
const DATA_URI_BASE64: GeneralPurpose = GeneralPurpose::new(
    &alphabet::STANDARD,
    GeneralPurposeConfig::new().with_decode_padding_mode(DecodePaddingMode::Indifferent),
);

/// How errors name the scene being imported, and the root its URIs can't
/// leave.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SceneNames {
    /// Where the scene is, as [`ImportError::asset`] gives it.
    pub(crate) asset: String,
    /// The root of the source it's read from, written to follow "leaves",
    /// such as "the source's root".
    pub(crate) root: String,
}

impl SceneNames {
    /// The names for the scene at `path` in a source, which errors name by
    /// its asset path.
    pub(crate) fn in_source(path: &AssetPath) -> Self {
        Self {
            asset: path.to_string(),
            root: "the source's root".to_owned(),
        }
    }
}

/// A glTF file read into memory: its validated document, each of its
/// buffers' bytes, and what reading it reported.
#[derive(Debug)]
pub(crate) struct GltfFile {
    /// The document, which passed the `gltf` crate's validation.
    pub(crate) document: Document,
    /// Each buffer's bytes, by index: at least as many as its `byteLength`
    /// for a buffer a buffer view uses, and none for one nothing uses,
    /// which isn't read.
    pub(crate) buffers: Vec<Vec<u8>>,
    /// What each image's URI names, by the image's index, or `None` for
    /// an image in a buffer view. Every URI is checked as the file is
    /// read, so an image that's read later can't fail the import.
    pub(crate) image_targets: Vec<Option<UriTarget<'static>>>,
    /// The extensions the file uses that aren't supported.
    pub(crate) report: ImportReport,
}

/// Reads and parses the `.gltf` or `.glb` file at `path` from `source`,
/// checks its extensions (R12), and reads the buffers its buffer views use
/// (R3): from the GLB's binary chunk, from base64 data URIs, and from
/// relative URIs, which are percent-decoded, without their query, and
/// resolved against `path`. Errors name the scene with `names`.
///
/// # Errors
///
/// Returns an [`ImportError`] if `path`'s extension isn't `gltf` or `glb`,
/// the file or a buffer can't be read, the file isn't valid glTF, it
/// requires an extension that isn't supported, a buffer's or image's URI
/// has another scheme or leaves the root, or a buffer's data is shorter
/// than its length. An image's URI is checked whether or not it's read,
/// and what it names kept, for `SceneImages` to read it later.
pub(crate) fn read_gltf(
    source: &dyn Source,
    path: &AssetPath,
    names: &SceneNames,
) -> Result<GltfFile, ImportError> {
    let asset = || names.asset.clone();
    let is_gltf = path.extension().is_some_and(|extension| {
        ["gltf", "glb"]
            .iter()
            .any(|known| extension.eq_ignore_ascii_case(known))
    });
    if !is_gltf {
        return Err(ImportError::UnsupportedFormat { asset: asset() });
    }
    let bytes = source.read(path).map_err(|error| ImportError::Read {
        asset: asset(),
        error,
    })?;
    // Validation fails a file that requires an extension the `gltf` crate
    // doesn't know, so required extensions are checked first, to name them.
    let Gltf { document, mut blob } = Gltf::from_slice_without_validation(&bytes)
        .map_err(|error| parse_error(asset(), &error))?;
    // The binary chunk was copied out, so the file's bytes aren't needed
    // while the buffers are read.
    drop(bytes);
    let root = document.into_json();
    if let Some(name) = root
        .extensions_required
        .iter()
        .find(|name| !SUPPORTED_EXTENSIONS.contains(&name.as_str()))
    {
        return Err(ImportError::RequiredExtension {
            asset: asset(),
            name: name.clone(),
        });
    }
    if let Some(pointer) = position_out_of_range(&root) {
        return Err(ImportError::Parse {
            asset: asset(),
            message: format!("invalid glTF: {pointer} is an index out of range"),
        });
    }
    let document = validated(root).map_err(|error| parse_error(asset(), &error))?;
    if let Some(pointer) = missing_projection(&document) {
        return Err(ImportError::Parse {
            asset: asset(),
            message: format!("invalid glTF: {pointer} is missing"),
        });
    }
    if let Some((pointer, error)) = invalid_transform(&document) {
        return Err(ImportError::Parse {
            asset: asset(),
            message: with_detail(format!("invalid glTF: {pointer} isn't valid"), &error),
        });
    }

    let mut report = ImportReport::default();
    let mut reported: Vec<&str> = Vec::new();
    for name in document.extensions_used() {
        if !SUPPORTED_EXTENSIONS.contains(&name) && !reported.contains(&name) {
            reported.push(name);
            report.issues.push(ImportIssue {
                location: "/extensionsUsed".to_owned(),
                name: None,
                kind: IssueKind::UnsupportedExtension {
                    name: name.to_owned(),
                },
            });
        }
    }

    // Images are read only if a texture the import keeps reads them, but
    // their URIs are checked now, so a file whose URIs are invalid fails
    // the import whatever it uses, as it does for buffers.
    let mut image_targets = Vec::with_capacity(document.images().len());
    for image in document.images() {
        image_targets.push(match image.source() {
            image::Source::Uri { uri, .. } => Some(
                uri_target(path, names, &format!("/images/{}", image.index()), uri)?.into_owned(),
            ),
            image::Source::View { .. } => None,
        });
    }

    // A buffer nothing uses adds nothing to the scene, so it isn't read,
    // and one that can't be doesn't fail the import.
    let mut is_used = vec![false; document.buffers().len()];
    for view in document.views() {
        is_used[view.buffer().index()] = true;
    }
    let mut buffers = Vec::with_capacity(is_used.len());
    for buffer in document.buffers() {
        buffers.push(if is_used[buffer.index()] {
            read_buffer(source, path, names, &buffer, &mut blob)?
        } else {
            Vec::new()
        });
    }
    Ok(GltfFile {
        document,
        buffers,
        image_targets,
        report,
    })
}

/// Reads `buffer`'s bytes, for the file at `path`. If it's the first
/// buffer, and has no URI, it takes the GLB's binary chunk from `blob`,
/// rather than copying it.
fn read_buffer(
    source: &dyn Source,
    path: &AssetPath,
    names: &SceneNames,
    buffer: &buffer::Buffer<'_>,
    blob: &mut Option<Vec<u8>>,
) -> Result<Vec<u8>, ImportError> {
    let invalid = |problem: String| ImportError::Invalid {
        asset: names.asset.clone(),
        location: format!("/buffers/{}", buffer.index()),
        problem,
    };
    let bytes = match buffer.source() {
        // Only the first buffer can be the binary chunk.
        buffer::Source::Bin if buffer.index() != 0 => {
            return Err(invalid(
                "has no URI, and only the first buffer can be the binary chunk".to_owned(),
            ));
        }
        buffer::Source::Bin => blob
            .take()
            .ok_or_else(|| invalid("has no URI, and the file has no binary chunk".to_owned()))?,
        buffer::Source::Uri(uri) => {
            match uri_target(path, names, &format!("/buffers/{}", buffer.index()), uri)? {
                UriTarget::Data(data) => decode_data_uri(&data).map_err(invalid)?,
                UriTarget::File(file) => source.read(&file).map_err(|error| ImportError::Read {
                    asset: names.asset.clone(),
                    error,
                })?,
            }
        }
    };
    if bytes.len() < buffer.length() {
        return Err(invalid(format!(
            "is {} bytes long, but its data is {} bytes",
            buffer.length(),
            bytes.len()
        )));
    }
    Ok(bytes)
}

/// What a buffer's or image's URI names: data of its own, or a file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum UriTarget<'a> {
    /// A data URI's data, what follows `data:`, which
    /// [`decode_data_uri`] decodes.
    Data(Cow<'a, str>),
    /// The file a relative URI names, resolved against the scene.
    File(AssetPath),
}

impl UriTarget<'_> {
    /// The same target, holding its own copy of a data URI's data, so it
    /// can outlive the document.
    pub(crate) fn into_owned(self) -> UriTarget<'static> {
        match self {
            Self::Data(data) => UriTarget::Data(Cow::Owned(data.into_owned())),
            Self::File(file) => UriTarget::File(file),
        }
    }
}

/// What `uri`, the URI of the buffer or image at the JSON pointer
/// `location`, in the scene at `path`, names. A relative URI is
/// percent-decoded, without its query, and resolved against `path`.
///
/// # Errors
///
/// Returns [`ImportError::Invalid`] if `uri` has a scheme other than
/// `data`, isn't UTF-8 once percent-decoded, or isn't a relative asset
/// path, or leaves the root, which errors name with `names`.
fn uri_target<'a>(
    path: &AssetPath,
    names: &SceneNames,
    location: &str,
    uri: &'a str,
) -> Result<UriTarget<'a>, ImportError> {
    let invalid = |problem: String| ImportError::Invalid {
        asset: names.asset.clone(),
        location: location.to_owned(),
        problem,
    };
    if let Some(data) = strip_data_scheme(uri) {
        return Ok(UriTarget::Data(Cow::Borrowed(data)));
    }
    if let Some(scheme) = scheme(uri) {
        return Err(invalid(format!(
            "has a URI with the scheme {scheme}, and only data URIs and relative ones can be read"
        )));
    }
    // A query means nothing to a file, and no asset's name has a `?`, so
    // it's dropped. A `#` is kept: it's more likely an unencoded character
    // of a file's name, as exporters write them, than a fragment, which a
    // buffer or image has no use for.
    let uri = uri.split_once('?').map_or(uri, |(uri, _)| uri);
    let reference = percent_decode_str(uri)
        .decode_utf8()
        .map_err(|_| invalid("has a URI that isn't UTF-8 once percent-decoded".to_owned()))?;
    let file = path.resolve(&reference).map_err(|error| {
        if error.problem() == AssetPathProblem::LeavesRoot {
            invalid(format!("has a URI that leaves {}", names.root))
        } else {
            invalid(format!(
                "has a URI that isn't a relative asset path: {error}"
            ))
        }
    })?;
    Ok(UriTarget::File(file))
}

/// What follows `data:` in `uri`, if it's a data URI. Schemes ignore case.
fn strip_data_scheme(uri: &str) -> Option<&str> {
    let (scheme, rest) = uri.split_at_checked(5)?;
    scheme.eq_ignore_ascii_case("data:").then_some(rest)
}

/// The bytes of a data URI's `data`, the part after `data:`, which glTF
/// writes as `[media type];base64,{base64}`. The base64 may be
/// percent-encoded, as any URI's data may be (RFC 2397).
///
/// # Errors
///
/// Returns why it can't be decoded, written to follow the URI's owner,
/// such as "has a data URI that isn't base64".
pub(crate) fn decode_data_uri(data: &str) -> Result<Vec<u8>, String> {
    let (header, encoded) = data
        .split_once(',')
        .ok_or_else(|| "has a data URI with no comma before its data".to_owned())?;
    let is_base64 = header
        .rsplit(';')
        .next()
        .is_some_and(|parameter| parameter.eq_ignore_ascii_case("base64"));
    if !is_base64 {
        return Err("has a data URI that isn't base64".to_owned());
    }
    let encoded: Cow<'_, [u8]> = percent_decode_str(encoded).into();
    // The `base64` crate's messages are capitalised and end in a full stop,
    // so they're left out (R13).
    DATA_URI_BASE64
        .decode(encoded)
        .map_err(|_| "has a data URI whose base64 isn't valid".to_owned())
}

/// `uri`'s scheme, if it has one: letters, digits, `+`, `-` and `.`,
/// starting with a letter, before a `:` (RFC 3986, section 3.1). A relative
/// reference has none.
fn scheme(uri: &str) -> Option<&str> {
    let (scheme, _) = uri.split_once(':')?;
    let mut chars = scheme.chars();
    let is_scheme = chars
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic())
        && chars.all(|c| c.is_ascii_alphanumeric() || "+-.".contains(c));
    is_scheme.then_some(scheme)
}

/// `root` as a document, if it passes the `gltf` crate's validation, but
/// for two of its rules that glTF doesn't have: glTF allows an accessor
/// with neither a buffer view nor a sparse substitution, whose values are
/// all zeros, and a primitive without `POSITION`, which the meshes skip and
/// report. Every error is collected before the document is used, so
/// leaving those out skips no other check.
fn validated(root: gltf::json::Root) -> Result<Document, gltf::Error> {
    use gltf::json::validation::Validate as _;
    let mut errors = Vec::new();
    root.validate(&root, gltf::json::Path::new, &mut |path, error| {
        let path = path();
        if !is_allowed_by_gltf(path.as_str(), &error) {
            errors.push((path, error));
        }
    });
    if errors.is_empty() {
        Ok(Document::from_json_without_validation(root))
    } else {
        Err(gltf::Error::Validation(errors))
    }
}

/// Whether the `gltf` crate's validation `error` at `path` breaks only a
/// rule of the crate's, not glTF's: a missing `bufferView`, which the crate
/// reports for an accessor only when it has no sparse substitution either,
/// or a primitive's missing `POSITION`.
fn is_allowed_by_gltf(path: &str, error: &validation::Error) -> bool {
    *error == validation::Error::Missing
        && ((path.starts_with("accessors[") && path.ends_with("].bufferView"))
            || (path.starts_with("meshes[") && path.ends_with(".attributes[\"POSITION\"]")))
}

/// The [`ImportError::Parse`] for the scene at `asset` that `error`
/// describes. Validation errors are rewritten in R13's form, each at its
/// JSON pointer, since the `gltf` crate writes them capitalised, at paths
/// such as `scenes[0].nodes[0]`.
fn parse_error(asset: String, error: &gltf::Error) -> ImportError {
    let gltf::Error::Validation(problems) = error else {
        return ImportError::parse(asset, &error.to_string());
    };
    let problems: Vec<String> = problems
        .iter()
        .map(|(path, problem)| {
            let problem = match problem {
                validation::Error::IndexOutOfBounds => "is an index out of range",
                validation::Error::Invalid => "isn't a valid value",
                validation::Error::Missing => "is missing",
                validation::Error::Oversize => "is too large for this system",
                validation::Error::Unsupported => "is an extension that isn't supported",
            };
            format!("{} {problem}", json_pointer(path.as_str()))
        })
        .collect();
    ImportError::Parse {
        asset,
        message: format!("invalid glTF: {}", problems.join(", ")),
    }
}

/// The JSON pointer of the first primitive's `POSITION` that isn't the
/// index of an accessor, if any. The `gltf` crate's validation indexes the
/// accessors with it unchecked, to check its bounds, and panics if it's out
/// of range, so it's checked first.
fn position_out_of_range(root: &gltf::json::Root) -> Option<String> {
    root.meshes.iter().enumerate().find_map(|(mesh, value)| {
        value
            .primitives
            .iter()
            .enumerate()
            .find_map(|(primitive, value)| {
                let index = value.attributes.get(&Checked::Valid(Semantic::Positions))?;
                (index.value() >= root.accessors.len())
                    .then(|| format!("/meshes/{mesh}/primitives/{primitive}/attributes/POSITION"))
            })
    })
}

/// The JSON pointer of the `gltf` crate's `path`, such as
/// `/meshes/0/primitives/1/attributes/POSITION` for
/// `meshes[0].primitives[1].attributes["POSITION"]`. A value the path
/// shows after ` = ` is dropped, and an extension's name, which the path
/// writes as a field in camel case, is written as in the file.
fn json_pointer(path: &str) -> String {
    let path = path.split_once(" = ").map_or(path, |(path, _)| path);
    let mut pointer = String::new();
    let mut rest = path;
    while !rest.is_empty() {
        let (token, next) = if let Some(key) = rest.strip_prefix("[\"") {
            let (key, next) = key.split_once("\"]").unwrap_or((key, ""));
            (key.to_owned(), next)
        } else if let Some(index) = rest.strip_prefix('[') {
            let (index, next) = index.split_once(']').unwrap_or((index, ""));
            (index.to_owned(), next)
        } else {
            let field = rest.strip_prefix('.').unwrap_or(rest);
            let (field, next) = field.split_at(field.find(['.', '[']).unwrap_or(field.len()));
            (
                extension_name(field).unwrap_or_else(|| field.to_owned()),
                next,
            )
        };
        pointer.push('/');
        pointer.push_str(&token.replace('~', "~0").replace('/', "~1"));
        rest = next;
    }
    pointer
}

/// The name in the file of the extension the `gltf` crate's path writes
/// as `field`, in camel case, such as `KHR_lights_punctual` for
/// `khrLightsPunctual`, or `None` if `field` doesn't name one.
fn extension_name(field: &str) -> Option<String> {
    let rest = field.strip_prefix("khr")?;
    if !rest.starts_with(|first: char| first.is_ascii_uppercase()) {
        return None;
    }
    let mut name = "KHR".to_owned();
    for character in rest.chars() {
        if character.is_ascii_uppercase() {
            name.push('_');
        }
        name.push(character.to_ascii_lowercase());
    }
    Some(name)
}

#[cfg(test)]
mod tests {
    use clockwork_assets::MemorySource;
    use serde_json::json;

    use super::*;
    use crate::gltf_builder::GltfBuilder;

    /// The path `path`, which the test expects to be valid.
    fn path(path: &str) -> AssetPath {
        AssetPath::new(path).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Reads the scene at `scene` from a source holding `files`.
    fn read(scene: &str, files: &[(&str, &[u8])]) -> Result<GltfFile, ImportError> {
        let mut source = MemorySource::default();
        for &(file, bytes) in files {
            source.insert(path(file), bytes);
        }
        let scene = path(scene);
        read_gltf(&source, &scene, &SceneNames::in_source(&scene))
    }

    /// The message of the error reading the scene at `scene` from `files`.
    fn error(scene: &str, files: &[(&str, &[u8])]) -> String {
        read(scene, files)
            .expect_err("the scene can't be read")
            .to_string()
    }

    /// A `.gltf` is read as JSON, and a `.glb` with its binary chunk. The
    /// file's extension is matched in any case.
    #[test]
    fn gltf_and_glb_files_are_read() {
        let mut gltf = GltfBuilder::new();
        gltf.push("nodes", json!({ "name": "Helmet" }));
        let file = read("helmet.GLTF", &[("helmet.GLTF", &gltf.gltf())])
            .unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(file.document.nodes().len(), 1);
        assert_eq!(file.report, ImportReport::default());

        let buffer = gltf.chunk_buffer(b"chunk");
        gltf.buffer_view(buffer, 5);
        let file = read("helmet.glb", &[("helmet.glb", &gltf.glb())])
            .unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(file.document.nodes().len(), 1);
        // The chunk is padded to four bytes, which its length leaves out.
        assert_eq!(file.buffers, [b"chunk\0\0\0".to_vec()]);
    }

    /// A file that isn't `.gltf` or `.glb` isn't read, and one that can't be
    /// read, or isn't glTF, is an error naming the scene (R13).
    #[test]
    fn files_that_arent_gltf_are_errors() {
        assert_eq!(
            error("helmet.obj", &[("helmet.obj", b"")]),
            "can't import helmet.obj: only .gltf and .glb files can be imported"
        );
        assert_eq!(
            error("README", &[]),
            "can't import README: only .gltf and .glb files can be imported"
        );
        assert!(
            error("helmet.gltf", &[])
                .starts_with("can't import helmet.gltf: can't read helmet.gltf in memory: ")
        );
        assert_eq!(
            error("helmet.gltf", &[("helmet.gltf", b"{")]),
            "can't import helmet.gltf: EOF while parsing an object at line 1 column 1"
        );
        assert_eq!(
            error("helmet.glb", &[("helmet.glb", b"glTF\x01\0\0\0\x0c\0\0\0")]),
            "can't import helmet.glb: unsupported version"
        );
    }

    /// The `gltf` crate's validation errors are written at their JSON
    /// pointers, lowercase (R13).
    #[test]
    fn invalid_documents_are_errors() {
        let mut gltf = GltfBuilder::new();
        gltf.push("scenes", json!({ "nodes": [3] }));
        gltf.push("samplers", json!({ "magFilter": 1 }));
        assert_eq!(
            error("helmet.gltf", &[("helmet.gltf", &gltf.gltf())]),
            "can't import helmet.gltf: invalid glTF: /samplers/0/magFilter isn't a valid value, \
             /scenes/0/nodes/0 is an index out of range"
        );
    }

    /// glTF allows an accessor with neither a buffer view nor a sparse
    /// substitution, and a primitive without `POSITION`, which the `gltf`
    /// crate's validation doesn't, so those are read. Its other rules
    /// still apply, including that `POSITION` has bounds.
    #[test]
    fn rules_gltf_doesnt_have_are_left_out() {
        let mut gltf = GltfBuilder::new();
        gltf.push(
            "accessors",
            json!({ "count": 3, "componentType": 5126, "type": "VEC3" }),
        );
        gltf.push(
            "meshes",
            json!({ "primitives": [{ "attributes": { "NORMAL": 0 } }] }),
        );
        let file = read("helmet.gltf", &[("helmet.gltf", &gltf.gltf())])
            .unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(file.document.accessors().len(), 1);

        gltf.push(
            "meshes",
            json!({ "primitives": [{ "attributes": { "POSITION": 0 } }] }),
        );
        assert_eq!(
            error("helmet.gltf", &[("helmet.gltf", &gltf.gltf())]),
            "can't import helmet.gltf: invalid glTF: /meshes/1/primitives/0/attributes/POSITION/min is missing, /meshes/1/primitives/0/attributes/POSITION/max is missing"
        );
    }

    /// A primitive's `POSITION` out of range is an error, rather than the
    /// panic the `gltf` crate's validation gives it.
    #[test]
    fn positions_out_of_range_are_errors() {
        let mut gltf = GltfBuilder::new();
        gltf.push(
            "accessors",
            json!({ "count": 3, "componentType": 5126, "type": "VEC3" }),
        );
        gltf.push(
            "meshes",
            json!({ "primitives": [{ "attributes": { "POSITION": 0 } }, { "attributes": { "POSITION": 1 } }] }),
        );
        assert_eq!(
            error("helmet.gltf", &[("helmet.gltf", &gltf.gltf())]),
            "can't import helmet.gltf: invalid glTF: /meshes/0/primitives/1/attributes/POSITION \
             is an index out of range"
        );
    }

    /// The `gltf` crate's paths become JSON pointers, with `~` and `/`
    /// escaped, any value they show dropped, and the extension names it
    /// writes in camel case as the file writes them, while a key keeps its
    /// own.
    #[test]
    fn paths_become_json_pointers() {
        assert_eq!(json_pointer("scenes[0].nodes[0]"), "/scenes/0/nodes/0");
        assert_eq!(
            json_pointer("meshes[0].primitives[1].attributes[\"POSITION\"]"),
            "/meshes/0/primitives/1/attributes/POSITION"
        );
        assert_eq!(
            json_pointer("extensionsRequired[0] = \"KHR_draco_mesh_compression\""),
            "/extensionsRequired/0"
        );
        assert_eq!(json_pointer("extras[\"a/b~c\"]"), "/extras/a~1b~0c");
        assert_eq!(
            json_pointer("nodes[0].extensions.khrLightsPunctual.light"),
            "/nodes/0/extensions/KHR_lights_punctual/light"
        );
        assert_eq!(
            json_pointer("extras[\"khrLightsPunctual\"]"),
            "/extras/khrLightsPunctual"
        );
        assert_eq!(json_pointer(""), "");
    }

    /// A required extension that isn't supported fails the import, and one
    /// that's used is reported once, at `/extensionsUsed`, while supported
    /// ones are neither (R12).
    #[test]
    fn extensions_are_checked() {
        let mut gltf = GltfBuilder::new();
        gltf.set(
            "extensionsUsed",
            json!([
                "KHR_materials_sheen",
                "KHR_materials_ior",
                "EXT_meshopt_compression",
                "KHR_materials_sheen"
            ]),
        );
        gltf.set("extensionsRequired", json!(["KHR_materials_ior"]));
        let file = read("helmet.gltf", &[("helmet.gltf", &gltf.gltf())])
            .unwrap_or_else(|error| panic!("{error}"));
        let issues: Vec<String> = file.report.issues.iter().map(ToString::to_string).collect();
        assert_eq!(
            issues,
            [
                "/extensionsUsed: KHR_materials_sheen isn't supported, so what it adds is left out",
                "/extensionsUsed: EXT_meshopt_compression isn't supported, so what it adds is left \
                 out",
            ]
        );

        gltf.set("extensionsRequired", json!(["KHR_draco_mesh_compression"]));
        assert_eq!(
            error("helmet.gltf", &[("helmet.gltf", &gltf.gltf())]),
            "can't import helmet.gltf: it requires KHR_draco_mesh_compression, which isn't \
             supported"
        );
    }

    /// Each supported extension has its feature of the `gltf` crate enabled,
    /// so validation accepts a file that requires it.
    #[test]
    fn supported_extensions_are_enabled() {
        for name in SUPPORTED_EXTENSIONS {
            assert!(
                gltf::json::extensions::ENABLED_EXTENSIONS.contains(name),
                "enable the gltf crate's {name} feature"
            );
        }
    }

    /// A buffer's bytes are read from a GLB's binary chunk, a data URI, or
    /// a relative URI, percent-decoded and resolved against the scene, which
    /// can reach up a directory if it stays in the root (R3). A relative
    /// URI's query is dropped, and a `#` is kept as part of a file's name.
    /// A data URI's base64 may be percent-encoded.
    #[test]
    fn buffers_are_read_from_each_place() {
        let mut gltf = GltfBuilder::new();
        let buffers = [
            gltf.chunk_buffer(b"chunk"),
            gltf.data_uri_buffer(b"embedded"),
            gltf.uri_buffer("helmet%20mesh.bin", 4),
            gltf.uri_buffer("../shared/./common.bin?version=2", 6),
            gltf.uri_buffer("part#2.bin", 4),
            gltf.uri_buffer("data:application/octet-stream;base64,bWU%3D", 2),
        ];
        for buffer in buffers {
            gltf.buffer_view(buffer, 2);
        }
        let glb = gltf.glb();
        let file = read(
            "scenes/helmet.glb",
            &[
                ("scenes/helmet.glb", &glb),
                ("scenes/helmet mesh.bin", b"mesh"),
                ("shared/common.bin", b"common"),
                ("scenes/part#2.bin", b"part"),
            ],
        )
        .unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(file.buffers[0][..5], *b"chunk");
        assert_eq!(
            file.buffers[1..],
            [&b"embedded"[..], b"mesh", b"common", b"part", b"me"]
        );
    }

    /// A buffer no buffer view uses isn't read, so one that can't be
    /// doesn't fail the import.
    #[test]
    fn unused_buffers_arent_read() {
        let mut gltf = GltfBuilder::new();
        gltf.uri_buffer("missing.bin", 4);
        gltf.uri_buffer("https://example.com/old.bin", 4);
        let used = gltf.data_uri_buffer(b"mesh");
        gltf.buffer_view(used, 4);
        let file = read("helmet.gltf", &[("helmet.gltf", &gltf.gltf())])
            .unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(file.buffers, [vec![], vec![], b"mesh".to_vec()]);
    }

    /// An image's URI with another scheme, or that leaves the root, is an
    /// error at the image's JSON pointer, even if nothing reads it, as a
    /// buffer's is (R3, R13).
    #[test]
    fn image_uris_are_checked() {
        let mut gltf = GltfBuilder::new();
        gltf.push("images", json!({ "uri": "textures/wood.png" }));
        gltf.push("images", json!({ "uri": "https://example.com/wood.png" }));
        assert_eq!(
            error("helmet.gltf", &[("helmet.gltf", &gltf.gltf())]),
            "can't import helmet.gltf: /images/1 has a URI with the scheme https, and only data \
             URIs and relative ones can be read"
        );
        gltf.set("images", json!([{ "uri": "../wood.png" }]));
        assert_eq!(
            error("helmet.gltf", &[("helmet.gltf", &gltf.gltf())]),
            "can't import helmet.gltf: /images/0 has a URI that leaves the source's root"
        );
    }

    /// A buffer that can't be read is an error at its JSON pointer, or
    /// naming the file that's missing (R3, R13).
    #[test]
    fn buffers_that_cant_be_read_are_errors() {
        let scene = "scenes/helmet.gltf";
        let error_with = |uri: Option<&str>, length: usize| {
            let mut gltf = GltfBuilder::new();
            let buffer = match uri {
                Some(uri) => gltf.uri_buffer(uri, length),
                None => gltf.push("buffers", json!({ "byteLength": length })),
            };
            gltf.buffer_view(buffer, length);
            let bytes = gltf.gltf();
            error(scene, &[(scene, &bytes), ("scenes/mesh.bin", b"mesh")])
        };
        let cases = [
            (
                Some("../../mesh.bin"),
                "/buffers/0 has a URI that leaves the source's root",
            ),
            (
                Some("%2E%2E/%2E%2E/mesh.bin"),
                "/buffers/0 has a URI that leaves the source's root",
            ),
            (
                Some("https://example.com/mesh.bin"),
                "/buffers/0 has a URI with the scheme https, and only data URIs and relative \
                 ones can be read",
            ),
            (
                Some("/mesh.bin"),
                "/buffers/0 has a URI that isn't a relative asset path: invalid asset path \
                 \"/mesh.bin\" relative to scenes/helmet.gltf: it's absolute",
            ),
            (
                Some("%FF.bin"),
                "/buffers/0 has a URI that isn't UTF-8 once percent-decoded",
            ),
            (
                Some("data:text/plain,mesh"),
                "/buffers/0 has a data URI that isn't base64",
            ),
            (
                Some("data:;base64,!!"),
                "/buffers/0 has a data URI whose base64 isn't valid",
            ),
            (
                Some("data:base64"),
                "/buffers/0 has a data URI with no comma before its data",
            ),
            (
                Some("mesh.bin"),
                "/buffers/0 is 5 bytes long, but its data is 4 bytes",
            ),
            (
                None,
                "/buffers/0 has no URI, and the file has no binary chunk",
            ),
        ];
        for (uri, problem) in cases {
            let length = if uri == Some("mesh.bin") { 5 } else { 4 };
            assert_eq!(
                error_with(uri, length),
                format!("can't import {scene}: {problem}"),
                "{uri:?}"
            );
        }
        assert!(error_with(Some("missing.bin"), 4).starts_with(
            "can't import scenes/helmet.gltf: can't read scenes/missing.bin in memory: "
        ));
    }

    /// Only a GLB's first buffer can be its binary chunk.
    #[test]
    fn only_the_first_buffer_is_the_binary_chunk() {
        let mut gltf = GltfBuilder::new();
        let chunk = gltf.chunk_buffer(b"mesh");
        let other = gltf.push("buffers", json!({ "byteLength": 4 }));
        gltf.buffer_view(chunk, 4);
        gltf.buffer_view(other, 4);
        assert_eq!(
            error("helmet.glb", &[("helmet.glb", &gltf.glb())]),
            "can't import helmet.glb: /buffers/1 has no URI, and only the first buffer can be \
             the binary chunk"
        );
    }

    /// Schemes are found as RFC 3986 defines them, so a relative path with a
    /// colon after a slash has none.
    #[test]
    fn schemes_are_found() {
        assert_eq!(scheme("https://example.com"), Some("https"));
        assert_eq!(scheme("svn+ssh:x"), Some("svn+ssh"));
        assert_eq!(scheme("C:/mesh.bin"), Some("C"));
        assert_eq!(scheme("mesh.bin"), None);
        assert_eq!(scheme("meshes/a:b.bin"), None);
        assert_eq!(scheme("1http:x"), None);
        assert_eq!(strip_data_scheme("DATA:,x"), Some(",x"));
        assert_eq!(strip_data_scheme("dat"), None);
    }
}
