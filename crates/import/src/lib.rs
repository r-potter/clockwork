//! The importers (design 0004): glTF files read through a
//! [`Source`](clockwork_assets::Source) into a [`Scene`], with a report of
//! everything that wasn't imported as it is.
//!
//! An import fails with an [`ImportError`] only when there's no scene to
//! import. Anything less, such as an animation or an unsupported extension,
//! is left out and listed in the [`ImportReport`], which the caller logs.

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
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "the glTF importer, in a later PR, reads files")
)]
mod read;
mod report;

use clockwork_scene::Scene;

pub use error::ImportError;
pub use report::{GeneratedData, ImportIssue, ImportReport, IssueKind, SkippedFeature};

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
