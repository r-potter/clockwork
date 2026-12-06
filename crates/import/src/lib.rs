//! The importers (design 0004): glTF files read through a [`Source`] into a
//! [`Scene`], with a report of everything that wasn't imported as it is.
//!
//! An import fails with an [`ImportError`] only when there's no scene to
//! import. Anything less, such as an animation or an unsupported extension,
//! is left out and listed in the [`ImportReport`], which the caller logs.

mod accessors;
mod cameras;
mod error;
mod geometry;
#[cfg(test)]
mod gltf_builder;
mod images;
mod lights;
mod materials;
mod meshes;
mod nodes;
mod read;
mod report;
mod textures;
mod unused;

use std::io;
use std::path::Path;

use clockwork_assets::{AssetPath, DirectorySource, ReadError, Source};
use clockwork_scene::{MeshId, Scene};

pub use error::ImportError;
pub use report::{GeneratedData, ImportIssue, ImportReport, IssueKind, SkippedFeature};

/// Imports the scene at `path` from `source`, choosing the importer by its
/// extension: `gltf` or `glb`.
///
/// The scene's nodes are imported, with their meshes and those meshes'
/// materials, textures and images, their cameras, and their
/// `KHR_lights_punctual` lights.
///
/// # Errors
///
/// Returns an [`ImportError`] if the file can't be read or parsed, has an
/// unknown extension, requires an extension that isn't supported, or is
/// invalid in a way that leaves no scene to import.
///
/// # Panics
///
/// In debug builds, panics if the scene fails [`Scene::check`], which
/// would be a bug in the importer.
pub fn import(source: &dyn Source, path: &AssetPath) -> Result<ImportedScene, ImportError> {
    import_named(source, path, &read::SceneNames::in_source(path))
}

/// Imports the scene in the file at `path`, reading it and the files it
/// names through a [`DirectorySource`] rooted at `path`'s directory, so the
/// directory the caller chose is never part of an asset path, and neither
/// the case check nor [`AssetPath`]'s rules apply to it (R3). Errors name
/// the scene by `path`.
///
/// # Errors
///
/// Returns an [`ImportError`] as [`import`] does. A file whose name isn't
/// an asset path, or a path with no file name, can't be read. A URI that
/// leaves `path`'s directory, such as `../textures/wood.png`, is invalid,
/// and the error names the directory: to import such a scene, call
/// [`import`] with a source rooted higher.
///
/// # Panics
///
/// In debug builds, panics if the scene fails [`Scene::check`], which
/// would be a bug in the importer.
pub fn import_file(path: &Path) -> Result<ImportedScene, ImportError> {
    let asset = path.display().to_string();
    let unreadable = |problem: String| ImportError::Read {
        asset: asset.clone(),
        error: ReadError {
            location: asset.clone(),
            error: io::Error::new(io::ErrorKind::InvalidInput, problem),
        },
    };
    let name = path
        .file_name()
        .ok_or_else(|| unreadable("it isn't a file's path".to_owned()))?;
    let name = name
        .to_str()
        .ok_or_else(|| unreadable("its name isn't UTF-8".to_owned()))?;
    let scene = AssetPath::new(name)
        .map_err(|error| unreadable(format!("its name isn't an asset path: {error}")))?;
    let directory = scene_directory(path);
    let source = DirectorySource::new(directory);
    let names = read::SceneNames {
        asset,
        root: directory_name(directory),
    };
    import_named(&source, &scene, &names)
}

/// The directory of the scene file at `path`, which its source is rooted
/// at: `path`'s parent, or `.` for a bare file name, whose parent is empty
/// and names no directory, so the case check couldn't list it.
fn scene_directory(path: &Path) -> &Path {
    match path.parent() {
        Some(directory) if !directory.as_os_str().is_empty() => directory,
        _ => Path::new("."),
    }
}

/// `directory` as errors name it, with `.` written out as the current
/// directory, which reads better at the end of a message.
fn directory_name(directory: &Path) -> String {
    if directory == Path::new(".") {
        "the current directory".to_owned()
    } else {
        directory.display().to_string()
    }
}

/// Imports the scene at `path` from `source`, as [`import`] does, with
/// errors naming the scene and its source's root as `names` says.
fn import_named(
    source: &dyn Source,
    path: &AssetPath,
    names: &read::SceneNames,
) -> Result<ImportedScene, ImportError> {
    let read::GltfFile {
        document,
        buffers,
        image_targets,
        mut report,
    } = read::read_gltf(source, path, names)?;
    let mut hierarchy = nodes::convert_nodes(&document, names, &mut report)?;

    // Each mesh the imported nodes use is converted once, in the order
    // they first use it. A mesh nothing uses adds nothing to the scene.
    let gltf_nodes: Vec<gltf::Node<'_>> = document.nodes().collect();
    let gltf_meshes: Vec<gltf::Mesh<'_>> = document.meshes().collect();
    let mut mesh_ids: Vec<Option<MeshId>> = vec![None; gltf_meshes.len()];
    let mut meshes = Vec::new();
    let images = images::SceneImages::new(source, image_targets, &buffers);
    let textures = textures::SceneTextures::new(&document, images);
    let mut materials = materials::SceneMaterials::new(&document, textures);
    let mut cameras = cameras::SceneCameras::new(&document);
    let mut lights = lights::SceneLights::new(&document);
    for (node, &index) in hierarchy.nodes.iter_mut().zip(&hierarchy.gltf_indices) {
        if gltf_nodes[index].weights().is_some() {
            report
                .issues
                .push(unused::skipped_node_weights(&gltf_nodes[index]));
        }
        if let Some(camera) = gltf_nodes[index].camera() {
            node.camera = cameras.id(&camera, &mut report);
        }
        if let Some(light) = gltf_nodes[index].light() {
            node.light = lights.id(&light, &mut report);
        }
        let Some(mesh) = gltf_nodes[index].mesh() else {
            continue;
        };
        let id = *mesh_ids[mesh.index()].get_or_insert_with(|| {
            meshes.push(meshes::convert_mesh(
                &gltf_meshes[mesh.index()],
                &buffers,
                &mut materials,
                &mut report,
            ));
            MeshId(u32::try_from(meshes.len() - 1).expect("a mesh's index is a u32"))
        });
        node.mesh = Some(id);
    }
    let (materials, images) = materials.into_materials_and_images(&document, &mut report);
    unused::report_animations_and_skins(&document, &mut report);

    let scene = Scene {
        nodes: hierarchy.nodes,
        roots: hierarchy.roots,
        meshes,
        materials,
        images,
        cameras: cameras.into_cameras(),
        lights: lights.into_lights(),
    };
    if cfg!(debug_assertions)
        && let Err(error) = scene.check()
    {
        panic!("the importer built an invalid scene from {path}: {error}");
    }
    Ok(ImportedScene { scene, report })
}

/// A scene, and what wasn't imported of it.
#[derive(Debug, Clone, PartialEq)]
pub struct ImportedScene {
    /// The scene, which passes [`Scene::check`].
    pub scene: Scene,
    /// Everything the import skipped or generated.
    pub report: ImportReport,
}

// An import's results are plain data, which can move between threads
// (design 0004, "Threading").
const _: () = {
    /// Compiles only for types that are `Send` and `Sync`.
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ImportedScene>();
    assert_send_sync::<ImportError>();
};

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use clockwork_scene::ImageFormat;
    use glam::{Vec2, Vec3};

    use super::*;

    /// The directory of the files the tests import.
    fn testdata() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata")
    }

    /// A `.gltf`, with its buffer and its PNG, each named with a space and
    /// percent-encoded in its URI, imports from a directory, and a `.glb`
    /// of the same document, with the PNG in its binary chunk, imports the
    /// same scene (R3, R8).
    #[test]
    fn files_import_from_their_directory() {
        let gltf =
            import_file(&testdata().join("quad.gltf")).unwrap_or_else(|error| panic!("{error}"));
        let glb =
            import_file(&testdata().join("quad.glb")).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(gltf, glb);
        assert!(gltf.report.issues.is_empty(), "{:?}", gltf.report);
        let submesh = &gltf.scene.meshes[0].submeshes[0];
        assert_eq!(submesh.vertices.positions[2], Vec3::new(1.0, 1.0, 0.0));
        assert_eq!(submesh.indices, [0, 1, 2, 0, 2, 3]);
        assert_eq!(submesh.vertices.uvs[0][2], Vec2::ONE);
        let texture = gltf.scene.materials[submesh.material.0 as usize]
            .diffuse_color
            .texture
            .as_ref()
            .expect("the base colour is textured");
        let image = &gltf.scene.images[texture.image.0 as usize];
        assert_eq!(image.name.as_deref(), Some("Colours"));
        assert_eq!((image.width, image.height), (2, 2));
        assert_eq!(image.format, ImageFormat::Rgba8);
        // Red and green, then blue and white.
        assert_eq!(
            image.pixels,
            [
                255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255
            ]
        );
    }

    /// A URI that leaves the scene's directory is an error naming the
    /// directory, even if the file it names exists, and errors name the
    /// scene by the path it was imported from (R3, R13).
    #[test]
    fn uris_cant_leave_the_scenes_directory() {
        let directory = testdata().join("escapes");
        let scene = directory.join("escapes.gltf");
        let error = import_file(&scene).expect_err("the URI leaves the directory");
        assert_eq!(
            error.to_string(),
            format!(
                "can't import {}: /buffers/0 has a URI that leaves {}",
                scene.display(),
                directory.display()
            )
        );
    }

    /// A file that's missing, or whose name isn't an asset path, can't be
    /// read, and the error names it as it was given.
    #[test]
    fn files_that_cant_be_read_are_errors() {
        let missing = testdata().join("missing.gltf");
        let error = import_file(&missing).expect_err("the file is missing");
        let prefix = format!(
            "can't import {}: can't read {}: ",
            missing.display(),
            missing.display()
        );
        assert!(error.to_string().starts_with(&prefix), "{error}");

        let error = import_file(Path::new("nul.gltf")).expect_err("it's a device's name");
        assert!(
            error.to_string().starts_with(
                "can't import nul.gltf: can't read nul.gltf: its name isn't an asset path: "
            ),
            "{error}"
        );
        let error = import_file(Path::new("/")).expect_err("it's a directory");
        assert!(
            error.to_string().ends_with(": it isn't a file's path"),
            "{error}"
        );
    }

    /// A scene file is read from its path's directory, or from the
    /// current directory for a bare file name, which errors name as such.
    #[test]
    fn scenes_are_read_from_their_directory() {
        assert_eq!(scene_directory(Path::new("quad.gltf")), Path::new("."));
        assert_eq!(
            scene_directory(Path::new("testdata/quad.gltf")),
            Path::new("testdata")
        );
        let absolute = testdata().join("quad.gltf");
        assert_eq!(scene_directory(&absolute), testdata());
        assert_eq!(directory_name(Path::new(".")), "the current directory");
        assert_eq!(directory_name(Path::new("testdata")), "testdata");
    }

    /// On Windows, a scene file named in another case than the file
    /// system's is an error, as it would be on Linux.
    #[cfg(windows)]
    #[test]
    fn file_names_are_case_checked() {
        let scene = testdata().join("QUAD.gltf");
        let error = import_file(&scene).expect_err("the case differs");
        assert!(
            error
                .to_string()
                .starts_with(&format!("can't import {}: ", scene.display())),
            "{error}"
        );
    }
}
