//! Helpers for other crates' tests of code that names the renderer's
//! assets.
//!
//! Compiled for other crates' tests with the `test-support` feature, which
//! they enable only in their `[dev-dependencies]` (ADR 0006). They get
//! [`unissued_mesh`], [`unissued_material`], [`unissued_texture`] and
//! [`unissued_sampler`], so their T0 tests can build and compare snapshots
//! and materials that name assets, with no device, as the RHI's
//! `test_support` does for its handles.

use crate::{MaterialId, MeshId, SamplerId, TextureId};

/// A mesh ID no builder issued, distinct for each `index`. It names a mesh
/// only in assets with more than `index` meshes, so `prepare` panics on it
/// for any other, as for an ID the assets didn't issue.
pub fn unissued_mesh(index: u32) -> MeshId {
    MeshId(index)
}

/// A material ID no builder issued, distinct for each `index`, as
/// [`unissued_mesh`] is for meshes.
pub fn unissued_material(index: u32) -> MaterialId {
    MaterialId(index)
}

/// A texture ID no builder issued, distinct for each `index`, as
/// [`unissued_mesh`] is for meshes.
pub fn unissued_texture(index: u32) -> TextureId {
    TextureId(index)
}

/// A sampler ID no builder issued, distinct for each `index`, as
/// [`unissued_mesh`] is for meshes.
pub fn unissued_sampler(index: u32) -> SamplerId {
    SamplerId(index)
}
