//! The residency (design 0005, "API"): the GPU's copies of a scene's
//! meshes, each named by a typed ID.
//!
//! Assets are added from the renderer's descriptions, which borrow the
//! caller's arrays, and uploaded through the caller's [`Uploader`], so
//! they can be built on any thread (design 0005, "Threading").

use std::sync::Arc;

use clockwork_rhi::{
    Access, Buffer, BufferDesc, BufferUsage, GpuResources, MemoryLocation, RhiResult, Uploader,
};

use crate::MeshData;
use crate::mesh::{self, MeshLayout};

/// A mesh in a [`RenderAssets`], which issued it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MeshId(u32);

/// The GPU's copies of a scene's meshes.
///
/// It owns every buffer it creates, and destroys them when it's dropped,
/// through the RHI's deferred destruction, so frames in flight finish with
/// them (design 0005, "Ownership and lifetimes").
#[derive(Debug)]
pub struct RenderAssets {
    /// Where the assets are created.
    resources: Arc<dyn GpuResources>,
    /// Every mesh, by [`MeshId`].
    pub(crate) meshes: Vec<MeshEntry>,
}

/// A mesh's buffers.
#[derive(Debug)]
pub(crate) struct MeshEntry {
    /// Its [`GpuMesh`](crate::mesh::GpuMesh), then its attributes, in
    /// GPU-only memory.
    pub(crate) vertices: Buffer,
    /// Its indices, in GPU-only memory.
    pub(crate) indices: Buffer,
}

impl RenderAssets {
    /// No assets, created on `resources`.
    pub fn new(resources: Arc<dyn GpuResources>) -> Self {
        Self {
            resources,
            meshes: Vec::new(),
        }
    }

    /// Uploads a mesh's vertices and indices, for shaders to read by
    /// address and draws to bind (design 0005, R3).
    ///
    /// The upload is part of `uploader`'s next flush, whose [`Upload`] the
    /// first frame that draws the mesh acquires.
    ///
    /// # Errors
    ///
    /// Returns an error if a buffer can't be created, or the upload fails.
    /// Buffers created before an upload fails are kept, and destroyed with
    /// the assets.
    ///
    /// # Panics
    ///
    /// Panics if the mesh has no triangles, an attribute doesn't have a
    /// value per vertex, or an index is past the vertices, or if the assets
    /// already have 2^32 meshes.
    ///
    /// [`Upload`]: clockwork_rhi::Upload
    pub fn add_mesh(&mut self, mesh: &MeshData<'_>, uploader: &mut Uploader) -> RhiResult<MeshId> {
        mesh::check(mesh);
        let id = MeshId(u32::try_from(self.meshes.len()).expect("fewer than 2^32 meshes"));
        let layout = MeshLayout::of(mesh);
        let vertices = self.resources.create_buffer(&BufferDesc {
            label: &format!("{} vertices", mesh.label),
            size: layout.size,
            usage: BufferUsage::STORAGE,
            location: MemoryLocation::Device,
        })?;
        let indices = self.resources.create_buffer(&BufferDesc {
            label: &format!("{} indices", mesh.label),
            size: size_of_val(mesh.indices) as u64,
            usage: BufferUsage::INDEX,
            location: MemoryLocation::Device,
        });
        let indices = match indices {
            Ok(indices) => indices,
            Err(error) => {
                self.resources.destroy_buffer(vertices);
                return Err(error);
            }
        };
        self.meshes.push(MeshEntry { vertices, indices });
        let contents = layout.contents(mesh, self.resources.buffer_address(vertices));
        uploader.upload_buffer(vertices, 0, &contents, Access::VertexShaderRead)?;
        uploader.upload_buffer(
            indices,
            0,
            bytemuck::cast_slice(mesh.indices),
            Access::IndexRead,
        )?;
        Ok(id)
    }
}

impl Drop for RenderAssets {
    fn drop(&mut self) {
        for mesh in &self.meshes {
            self.resources.destroy_buffer(mesh.vertices);
            self.resources.destroy_buffer(mesh.indices);
        }
    }
}

// Residency is built on the loading thread and moved to the main thread
// (design 0005, "Threading").
const _: () = {
    /// Compiles only for types that are `Send`.
    const fn assert_send<T: Send>() {}
    assert_send::<RenderAssets>();
};
