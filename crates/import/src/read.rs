//! Reading a glTF file (design 0004, "Importing a glTF file"): the shell
//! that reads the file through a [`Source`], parses it, and checks its
//! extensions, leaving the rest of the import to work on bytes in memory.

use clockwork_assets::{AssetPath, Source};
use gltf::json::mesh::Semantic;
use gltf::json::validation::{self, Checked};
use gltf::{Document, Gltf};

use crate::{ImportError, ImportIssue, ImportReport, IssueKind};

/// The extensions the importer supports. Each slice that maps one adds it,
/// such as `KHR_materials_ior` with the materials, and enables its feature
/// of the `gltf` crate, whose validation otherwise rejects a file that
/// requires it. A test checks that each is enabled.
const SUPPORTED_EXTENSIONS: &[&str] = &[];

/// How errors name the scene being imported.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SceneNames {
    /// Where the scene is, as [`ImportError::asset`] gives it.
    pub(crate) asset: String,
}

impl SceneNames {
    /// The names for the scene at `path` in a source, which errors name by
    /// its asset path.
    pub(crate) fn in_source(path: &AssetPath) -> Self {
        Self {
            asset: path.to_string(),
        }
    }
}

/// A glTF file read into memory: its validated document, its GLB binary
/// chunk if it has one, and what reading it reported.
#[derive(Debug)]
pub(crate) struct GltfFile {
    /// The document, which passed the `gltf` crate's validation.
    pub(crate) document: Document,
    /// The GLB's binary chunk, if the file is a GLB with one.
    pub(crate) blob: Option<Vec<u8>>,
    /// The extensions the file uses that aren't supported.
    pub(crate) report: ImportReport,
}

/// Reads and parses the `.gltf` or `.glb` file at `path` from `source`,
/// and checks its extensions (R12). Errors name the scene with `names`.
///
/// # Errors
///
/// Returns an [`ImportError`] if `path`'s extension isn't `gltf` or `glb`,
/// the file can't be read, it isn't valid glTF, or it requires an extension
/// that isn't supported.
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
    let Gltf { document, blob } = Gltf::from_slice_without_validation(&bytes)
        .map_err(|error| parse_error(asset(), &error))?;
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
    let document = Document::from_json(root).map_err(|error| parse_error(asset(), &error))?;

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
    Ok(GltfFile {
        document,
        blob,
        report,
    })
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
/// shows after ` = ` is dropped.
fn json_pointer(path: &str) -> String {
    let path = path.split_once(" = ").map_or(path, |(path, _)| path);
    let mut pointer = String::new();
    let mut rest = path;
    while !rest.is_empty() {
        let (token, next) = if let Some(key) = rest.strip_prefix("[\"") {
            key.split_once("\"]").unwrap_or((key, ""))
        } else if let Some(index) = rest.strip_prefix('[') {
            index.split_once(']').unwrap_or((index, ""))
        } else {
            let field = rest.strip_prefix('.').unwrap_or(rest);
            field.split_at(field.find(['.', '[']).unwrap_or(field.len()))
        };
        pointer.push('/');
        pointer.push_str(&token.replace('~', "~0").replace('/', "~1"));
        rest = next;
    }
    pointer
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
        gltf.chunk_buffer(b"chunk");
        gltf.push("nodes", json!({ "name": "Helmet" }));

        let file = read("helmet.GLTF", &[("helmet.GLTF", &gltf.gltf())])
            .unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(file.document.nodes().len(), 1);
        assert_eq!(file.blob, None);
        assert_eq!(file.report, ImportReport::default());

        let file = read("helmet.glb", &[("helmet.glb", &gltf.glb())])
            .unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(file.document.nodes().len(), 1);
        // The chunk is padded to four bytes.
        assert_eq!(file.blob.as_deref(), Some(&b"chunk\0\0\0"[..]));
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
    /// escaped, and any value they show dropped.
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
        assert_eq!(json_pointer(""), "");
    }

    /// A required extension that isn't supported fails the import, and one
    /// that's used is reported once, at `/extensionsUsed` (R12).
    #[test]
    fn extensions_are_checked() {
        let mut gltf = GltfBuilder::new();
        gltf.set(
            "extensionsUsed",
            json!([
                "KHR_materials_sheen",
                "EXT_meshopt_compression",
                "KHR_materials_sheen"
            ]),
        );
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
}
