//! The importers (design 0004): glTF files read through a [`Source`] into a
//! [`Scene`], with a report of everything that wasn't imported as it is.
//!
//! An import fails with an [`ImportError`] only when there's no scene to
//! import. Anything less, such as an animation or an unsupported extension,
//! is left out and listed in the [`ImportReport`], which the caller logs.

mod accessors;
mod error;
mod geometry;
#[cfg(test)]
mod gltf_builder;
mod meshes;
mod nodes;
mod read;
mod report;
mod unused;

use clockwork_assets::{AssetPath, Source};
use clockwork_scene::{MaterialId, MeshId, Scene};

pub use error::ImportError;
pub use report::{GeneratedData, ImportIssue, ImportReport, IssueKind, SkippedFeature};

/// Imports the scene at `path` from `source`, choosing the importer by its
/// extension: `gltf` or `glb`.
///
/// The scene's nodes and meshes are imported so far, with every submesh
/// shaded with glTF's default material. Materials, cameras and lights are
/// imported as the slices that convert them land (design 0004,
/// "Implementation slices").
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
        buffers,
        mut report,
    } = read::read_gltf(source, path, &names)?;
    let mut hierarchy = nodes::convert_nodes(&document, &names, &mut report)?;

    // Each mesh the imported nodes use is converted once, in the order
    // they first use it. A mesh nothing uses adds nothing to the scene.
    let gltf_nodes: Vec<gltf::Node<'_>> = document.nodes().collect();
    let gltf_meshes: Vec<gltf::Mesh<'_>> = document.meshes().collect();
    let mut mesh_ids: Vec<Option<MeshId>> = vec![None; gltf_meshes.len()];
    let mut meshes = Vec::new();
    for (node, &index) in hierarchy.nodes.iter_mut().zip(&hierarchy.gltf_indices) {
        if gltf_nodes[index].weights().is_some() {
            report
                .issues
                .push(unused::skipped_node_weights(&gltf_nodes[index]));
        }
        let Some(mesh) = gltf_nodes[index].mesh() else {
            continue;
        };
        let id = *mesh_ids[mesh.index()].get_or_insert_with(|| {
            meshes.push(meshes::convert_mesh(
                &gltf_meshes[mesh.index()],
                &buffers,
                MaterialId(0),
                &mut report,
            ));
            MeshId(u32::try_from(meshes.len() - 1).expect("a mesh's index is a u32"))
        });
        node.mesh = Some(id);
    }
    unused::report_animations_and_skins(&document, &mut report);
    let materials = if meshes.is_empty() {
        Vec::new()
    } else {
        vec![meshes::gltf_default_material()]
    };

    let scene = Scene {
        nodes: hierarchy.nodes,
        roots: hierarchy.roots,
        meshes,
        materials,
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
