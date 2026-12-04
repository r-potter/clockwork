//! The importers (design 0004): glTF files read through a [`Source`] into a
//! [`Scene`], with a report of everything that wasn't imported as it is.
//!
//! An import fails with an [`ImportError`] only when there's no scene to
//! import. Anything less, such as an animation or an unsupported extension,
//! is left out and listed in the [`ImportReport`], which the caller logs.

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "the meshes, in the next PR, read accessors")
)]
mod accessors;
mod error;
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the glTF importer, in a later PR, processes meshes"
    )
)]
mod geometry;
#[cfg(test)]
mod gltf_builder;
mod nodes;
mod read;
mod report;

use clockwork_assets::{AssetPath, Source};
use clockwork_scene::Scene;

pub use error::ImportError;
pub use report::{GeneratedData, ImportIssue, ImportReport, IssueKind, SkippedFeature};

/// Imports the scene at `path` from `source`, choosing the importer by its
/// extension: `gltf` or `glb`.
///
/// The scene's nodes are imported so far. Their meshes, materials, cameras
/// and lights are imported as the slices that convert them land (design
/// 0004, "Implementation slices").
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
    let names = read::SceneNames::in_source(path);
    let read::GltfFile {
        document,
        buffers: _,
        mut report,
    } = read::read_gltf(source, path, &names)?;
    let hierarchy = nodes::convert_nodes(&document, &names, &mut report)?;
    let scene = Scene {
        nodes: hierarchy.nodes,
        roots: hierarchy.roots,
        ..Scene::default()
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
