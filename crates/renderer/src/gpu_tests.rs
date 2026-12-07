//! T1 tests of residency, on a headless backend (design 0005, "Test plan").

use std::sync::Arc;

use clockwork_diagnostics::capture::TestSession;
use clockwork_rhi::test_support::backend_options;
use clockwork_rhi::{
    Access, Barrier, Buffer, BufferDesc, BufferUsage, CommandList, GraphicsApi, MemoryLocation,
    QueueKind, RenderHardwareInterface, SubmitDesc, Upload, Uploader,
};
use clockwork_types::Aabb;
use glam::{Vec2, Vec3, Vec4};

use crate::mesh::MeshLayout;
use crate::{MeshData, RenderAssets};

/// A headless Vulkan backend, failing the test on any warning it logs.
fn backend(session: &TestSession) -> Box<dyn RenderHardwareInterface> {
    clockwork_rhi::create(GraphicsApi::Vulkan, None, &backend_options(session))
        .expect("failed to create a headless Vulkan backend")
}

/// An uploader on `rhi`'s transfer and graphics queues.
fn uploader(rhi: &dyn RenderHardwareInterface) -> Uploader {
    Uploader::new(
        Arc::clone(rhi.resources()),
        Arc::clone(rhi.queue(QueueKind::Transfer)),
        Arc::clone(rhi.queue(QueueKind::Graphics)),
        "assets",
    )
}

/// Reads back `buffers`, each uploaded by `upload` for the access given
/// with it, once the upload completes: their bytes, in order.
fn read_back(
    rhi: &dyn RenderHardwareInterface,
    upload: &Upload,
    buffers: &[(Buffer, Access)],
) -> Vec<Vec<u8>> {
    let resources = rhi.resources();
    let graphics = rhi.queue(QueueKind::Graphics);
    let sizes: Vec<u64> = buffers
        .iter()
        .map(|&(b, _)| resources.buffer_size(b))
        .collect();
    let readback = resources
        .create_buffer(&BufferDesc {
            label: "readback",
            size: sizes.iter().sum(),
            usage: BufferUsage::COPIES,
            location: MemoryLocation::Readback,
        })
        .unwrap();
    let mut commands = CommandList::new("read back");
    commands.barrier(&upload.acquire);
    let to_copy: Vec<_> = buffers
        .iter()
        .map(|&(buffer, then)| Barrier::buffer(buffer, then, Access::CopyRead))
        .collect();
    commands.barrier(&to_copy);
    let mut offset = 0;
    for (&(buffer, _), &size) in buffers.iter().zip(&sizes) {
        commands.copy_buffer(
            resources.buffer_address(buffer),
            clockwork_rhi::GpuAddress(resources.buffer_address(readback).0 + offset),
            size,
        );
        offset += size;
    }
    commands.barrier(&[Barrier::buffer(
        readback,
        Access::CopyWrite,
        Access::HostRead,
    )]);
    let done = graphics
        .submit(SubmitDesc {
            command_buffers: vec![graphics.translate_lists(&[&commands]).unwrap()],
            wait_for: &[upload.timepoint],
        })
        .unwrap();
    graphics.wait(done).unwrap();
    let mut offset = 0;
    let contents = sizes
        .iter()
        .map(|&size| {
            let mut bytes = vec![0; size as usize];
            resources.read_buffer(readback, offset, &mut bytes).unwrap();
            offset += size;
            bytes
        })
        .collect();
    resources.destroy_buffer(readback);
    contents
}

/// A mesh's vertex buffer holds its `GpuMesh` and attributes, as its
/// layout places them at the buffer's address, and its index buffer holds
/// its indices.
#[test]
fn meshes_are_uploaded_as_laid_out() {
    let session = TestSession::new();
    let rhi = backend(&session);
    let mut uploader = uploader(&*rhi);
    let mut assets = RenderAssets::new(Arc::clone(rhi.resources()));
    let positions = [Vec3::ZERO, Vec3::X, Vec3::Y];
    let uvs = [Vec2::ZERO, Vec2::X, Vec2::Y];
    let colors = [Vec4::new(1.0, 0.5, 0.25, 1.0); 3];
    let mesh = MeshData {
        label: "triangle",
        positions: &positions,
        normals: &[Vec3::Z; 3],
        tangents: None,
        uvs: [Some(&uvs), None],
        colors: Some(&colors),
        indices: &[0, 1, 2],
        bounds: Aabb::from_points(positions).unwrap(),
    };
    assets.add_mesh(&mesh, &mut uploader).unwrap();
    let upload = uploader.flush().unwrap();

    let entry = &assets.meshes[0];
    let contents = read_back(
        &*rhi,
        &upload,
        &[
            (entry.vertices, Access::VertexShaderRead),
            (entry.indices, Access::IndexRead),
        ],
    );
    let base = rhi.resources().buffer_address(entry.vertices);
    assert_eq!(contents[0], MeshLayout::of(&mesh).contents(&mesh, base));
    assert_eq!(contents[1], bytemuck::cast_slice::<u32, u8>(&[0, 1, 2]));
}
