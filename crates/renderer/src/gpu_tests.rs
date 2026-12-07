//! T1 tests of residency, on a headless backend (design 0005, "Test plan").

use std::sync::Arc;

use clockwork_diagnostics::capture::TestSession;
use clockwork_rhi::test_support::backend_options;
use clockwork_rhi::{
    Access, Barrier, Buffer, BufferDesc, BufferUsage, CommandList, GraphicsApi, MemoryLocation,
    QueueKind, RenderHardwareInterface, SubmitDesc, Upload, Uploader,
};
use clockwork_rhi::{Subresource, TextureView};
use clockwork_types::{Aabb, Channel, ColorSpace, ImageFormat, MipmapMode, Sampler, Wrap};
use glam::{Vec2, Vec3, Vec4};

use crate::material::{self, GpuMaterial};
use crate::mesh::MeshLayout;
use crate::{
    AlphaContent, ImageData, Input, MeshData, RenderAssetsBuilder, SurfaceMaterial, TextureInput,
};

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
    let mut builder = RenderAssetsBuilder::new(Arc::clone(rhi.resources()));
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
    builder.add_mesh(&mesh, &mut uploader).unwrap();
    let assets = builder.finish(&mut uploader).unwrap();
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

/// Waits for `upload`, then acquires it on the graphics queue, as the first
/// frame that uses it would.
fn acquire(rhi: &dyn RenderHardwareInterface, upload: &Upload) {
    let graphics = rhi.queue(QueueKind::Graphics);
    let mut commands = CommandList::new("acquire");
    commands.barrier(&upload.acquire);
    let done = graphics
        .submit(SubmitDesc {
            command_buffers: vec![graphics.translate_lists(&[&commands]).unwrap()],
            wait_for: &[upload.timepoint],
        })
        .unwrap();
    graphics.wait(done).unwrap();
}

/// Textures are created with their full mip chains, in their images'
/// formats, and uploaded without a validation message, 8-bit and 16-bit,
/// odd-sized and masked alike.
#[test]
fn textures_are_uploaded_with_their_mips() {
    let session = TestSession::new();
    let rhi = backend(&session);
    let resources = Arc::clone(rhi.resources());
    let mut uploader = uploader(&*rhi);
    let mut builder = RenderAssetsBuilder::new(Arc::clone(&resources));
    let rgba8 = vec![200; 5 * 3 * 4];
    let rgba16 = vec![100; 4 * 4 * 8];
    let images = [
        (
            5,
            3,
            ImageFormat::Rgba8,
            ColorSpace::Srgb,
            &rgba8,
            AlphaContent::Mask { threshold: 0.5 },
        ),
        (
            5,
            3,
            ImageFormat::Rgba8,
            ColorSpace::Linear,
            &rgba8,
            AlphaContent::Data,
        ),
        (
            4,
            4,
            ImageFormat::Rgba16,
            ColorSpace::Srgb,
            &rgba16,
            AlphaContent::Opacity,
        ),
    ];
    for (width, height, format, color_space, pixels, alpha) in images {
        builder
            .add_texture(
                &ImageData {
                    label: "texture",
                    width,
                    height,
                    format,
                    color_space,
                    pixels,
                    alpha,
                },
                &mut uploader,
            )
            .unwrap();
    }
    let assets = builder.finish(&mut uploader).unwrap();
    let upload = uploader.flush().unwrap();
    acquire(&*rhi, &upload);

    let infos: Vec<_> = assets
        .textures
        .iter()
        .map(|&texture| resources.texture_info(texture))
        .collect();
    let formats: Vec<_> = infos.iter().map(|info| info.format).collect();
    assert_eq!(
        formats,
        [
            clockwork_rhi::Format::Rgba8Srgb,
            clockwork_rhi::Format::Rgba8Unorm,
            clockwork_rhi::Format::Rgba16Float
        ]
    );
    let mips: Vec<_> = infos.iter().map(|info| info.mip_levels).collect();
    assert_eq!(mips, [3, 3, 3]);
}

/// Samplers with the same description are shared, and others aren't.
#[test]
fn samplers_are_shared() {
    let session = TestSession::new();
    let rhi = backend(&session);
    let mut builder = RenderAssetsBuilder::new(Arc::clone(rhi.resources()));
    let repeating = builder.add_sampler(&Sampler::GLTF_DEFAULT).unwrap();
    let clamped = Sampler {
        wrap_u: Wrap::ClampToEdge,
        ..Sampler::GLTF_DEFAULT
    };
    let without_mips = Sampler {
        mipmap_mode: Some(MipmapMode::Disabled),
        ..Sampler::GLTF_DEFAULT
    };
    let clamped = builder.add_sampler(&clamped).unwrap();
    let without_mips = builder.add_sampler(&without_mips).unwrap();
    assert_ne!(repeating, clamped);
    assert_ne!(clamped, without_mips);
    assert_ne!(repeating, without_mips);
    assert_eq!(
        builder.add_sampler(&Sampler::GLTF_DEFAULT).unwrap(),
        repeating
    );
}

/// The material table holds each material as `pack` packs it, with each
/// texture input reading every mip of its texture, or only the first if
/// its sampler disables mips.
#[test]
fn materials_are_packed_into_the_table() {
    let session = TestSession::new();
    let rhi = backend(&session);
    let resources = Arc::clone(rhi.resources());
    let mut uploader = uploader(&*rhi);
    let mut builder = RenderAssetsBuilder::new(Arc::clone(&resources));
    let pixels = vec![255; 4 * 4 * 4];
    let texture = builder
        .add_texture(
            &ImageData {
                label: "white",
                width: 4,
                height: 4,
                format: ImageFormat::Rgba8,
                color_space: ColorSpace::Srgb,
                pixels: &pixels,
                alpha: AlphaContent::Opacity,
            },
            &mut uploader,
        )
        .unwrap();
    let trilinear = builder.add_sampler(&Sampler::GLTF_DEFAULT).unwrap();
    let without_mips = builder
        .add_sampler(&Sampler {
            mipmap_mode: Some(MipmapMode::Disabled),
            ..Sampler::GLTF_DEFAULT
        })
        .unwrap();
    let read = |sampler| TextureInput {
        texture,
        sampler,
        channel: Channel::Rgb,
        scale: Vec4::ONE,
        bias: Vec4::ZERO,
        uv_set: 0,
        transform: None,
    };
    let materials = [
        SurfaceMaterial::default(),
        SurfaceMaterial {
            diffuse_color: Input {
                value: Vec3::ONE,
                texture: Some(read(trilinear)),
            },
            emissive_color: Input {
                value: Vec3::ONE,
                texture: Some(read(without_mips)),
            },
            ..SurfaceMaterial::default()
        },
    ];
    for material in &materials {
        builder.add_material(material);
    }
    let assets = builder.finish(&mut uploader).unwrap();
    let upload = uploader.flush().unwrap();

    let table = assets.material_table.expect("the materials have a table");
    let contents = read_back(&*rhi, &upload, &[(table, Access::FragmentShaderRead)]);
    let texture = assets.textures[0];
    let every_mip = resources
        .texture_index(texture, TextureView::sampled())
        .unwrap()
        .0;
    let first_mip = resources
        .texture_index(texture, TextureView::Sampled(Subresource::mip(0)))
        .unwrap()
        .0;
    assert_ne!(every_mip, first_mip);
    let sampler_slot =
        |id: crate::SamplerId| resources.sampler_index(assets.samplers[id.0 as usize].1).0;
    let expected: Vec<GpuMaterial> = materials
        .iter()
        .map(|surface| {
            material::pack(surface, |input| {
                let texture_slot = if input.sampler == without_mips {
                    first_mip
                } else {
                    every_mip
                };
                (texture_slot, sampler_slot(input.sampler))
            })
        })
        .collect();
    assert_eq!(
        contents[0],
        bytemuck::cast_slice::<GpuMaterial, u8>(&expected)
    );
}
