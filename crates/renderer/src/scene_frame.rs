//! A frame of a scene, prepared for the scene technique's recorders
//! (design 0005, "Architecture", "API").
//!
//! [`SceneFrame::prepare`] writes the snapshot's constants, instances and
//! lights into the frame's transient memory, and sorts its draws, each
//! with the addresses, index buffer and render state it needs. It copies
//! what it needs from the residency, so the frame borrows nothing, and the
//! application keeps one from frame to frame, reusing its lists.
#![cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the scene's recorders read the frame, later in render-technique"
    )
)]

use std::mem::size_of;

use bytemuck::Pod;
use clockwork_rhi::{Extent2d, GpuAddress, RhiResult, TransientFrame};

use crate::draws::{Draw, DrawOrder, DrawState};
use crate::gpu_frame::{DrawPushData, FrameConstants, GpuInstance, GpuLight};
use crate::material::GpuMaterial;
use crate::{MaterialId, MeshId, RenderAssets, RenderSnapshot};

/// The alignment of what `prepare` writes into transient memory: enough
/// for the `float4`s and matrices the structures hold.
const ALIGNMENT: u64 = 16;

/// A frame of a scene, prepared for the scene technique's recorders: the
/// sorted draws, each with the addresses, index buffer and render state it
/// needs, and the address of the frame's constants.
///
/// It borrows nothing, so the application keeps one, with one set of
/// recorders, from frame to frame, and its lists' allocations are reused.
/// The transient addresses it holds are valid until the transient frame
/// they were written into ends.
#[derive(Debug, Default)]
pub struct SceneFrame {
    /// The address of the frame's [`FrameConstants`], or 0 before the
    /// first frame is prepared.
    pub(crate) constants: u64,
    /// The draws, sorted, before their addresses are filled in.
    order: DrawOrder,
    /// The opaque and masked draws, in the order the depth prepass and the
    /// forward pass draw them.
    pub(crate) opaque: Vec<PreparedDraw>,
    /// The blended draws, furthest first, which the forward pass draws
    /// after the others.
    pub(crate) blended: Vec<PreparedDraw>,
}

/// A draw, with everything its recorder needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PreparedDraw {
    /// How it's drawn.
    pub(crate) state: DrawState,
    /// Its push data: the addresses of what its shaders read.
    pub(crate) push_data: DrawPushData,
    /// Its mesh's index buffer.
    pub(crate) indices: GpuAddress,
    /// How many indices it draws: its mesh's.
    pub(crate) index_count: u32,
}

impl SceneFrame {
    /// Writes `snapshot`'s constants, instances and lights into
    /// `transient`, and sorts its draws, for an output of `extent`,
    /// replacing the last frame's. The addresses it keeps are valid until
    /// `transient` ends.
    ///
    /// # Errors
    ///
    /// Returns an error if transient memory can't be allocated.
    ///
    /// # Panics
    ///
    /// Panics if the snapshot names a mesh or material `assets` didn't
    /// issue, which is a bug in whatever built it, or if `extent` is
    /// empty, which a caller skips a frame for.
    pub fn prepare(
        &mut self,
        assets: &RenderAssets,
        snapshot: &RenderSnapshot,
        transient: &TransientFrame,
        extent: Extent2d,
    ) -> RhiResult<()> {
        assert!(
            extent.width > 0 && extent.height > 0,
            "a scene frame is prepared for an empty output, {extent:?}"
        );
        let mesh = |id: MeshId| {
            assets
                .meshes
                .get(id.0 as usize)
                .unwrap_or_else(|| panic!("a snapshot names {id:?}, which the assets didn't issue"))
        };
        let alpha_mode = |id: MaterialId| {
            *assets
                .alpha_modes
                .get(id.0 as usize)
                .unwrap_or_else(|| panic!("a snapshot names {id:?}, which the assets didn't issue"))
        };
        let aspect = extent.width as f32 / extent.height as f32;
        let view = snapshot.camera.transform.inverse();
        self.order
            .sort(&snapshot.instances, view, |id| mesh(id).bounds, alpha_mode);

        let lights = write_all(transient, snapshot.lights.iter().map(GpuLight::new))?;
        let constants = FrameConstants::new(snapshot, aspect, lights);
        self.constants = write_all(transient, [constants].into_iter())?.0;
        let instances = write_all(transient, snapshot.instances.iter().map(GpuInstance::new))?;

        let resources = &*assets.resources;
        // Only a material's ID is checked above, so a snapshot with
        // instances has materials, and so a table.
        let materials = assets
            .material_table
            .map(|table| resources.buffer_address(table).0);
        let prepare = |draw: &Draw| {
            let entry = mesh(draw.mesh);
            let materials = materials.expect("assets that issued a material have a table");
            PreparedDraw {
                state: draw.state,
                push_data: DrawPushData {
                    frame: self.constants,
                    instance: instances.0
                        + u64::from(draw.instance) * size_of::<GpuInstance>() as u64,
                    mesh: resources.buffer_address(entry.vertices).0,
                    material: materials
                        + u64::from(draw.material.0) * size_of::<GpuMaterial>() as u64,
                },
                indices: resources.buffer_address(entry.indices),
                index_count: entry.index_count,
            }
        };
        self.opaque.clear();
        self.opaque.extend(self.order.opaque.iter().map(prepare));
        self.blended.clear();
        self.blended.extend(self.order.blended.iter().map(prepare));
        Ok(())
    }
}

/// Writes `items` one after another into an allocation from `transient`,
/// and returns its address, or 0 if there are none.
///
/// # Errors
///
/// Returns an error if the allocation fails.
fn write_all<T: Pod>(
    transient: &TransientFrame,
    items: impl ExactSizeIterator<Item = T>,
) -> RhiResult<GpuAddress> {
    if items.len() == 0 {
        return Ok(GpuAddress(0));
    }
    let size = size_of::<T>();
    let mut allocation = transient.allocate((items.len() * size) as u64, ALIGNMENT)?;
    let bytes = allocation.bytes_mut();
    for (item, slot) in items.zip(bytes.chunks_exact_mut(size)) {
        slot.copy_from_slice(bytemuck::bytes_of(&item));
    }
    Ok(allocation.address())
}

// The application prepares the frame on one thread, and the frame graph's
// workers read it (design 0005, "Threading").
const _: () = {
    /// Compiles only for types that are `Send` and `Sync`.
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<SceneFrame>();
};
