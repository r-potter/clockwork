//! T1 tests of the renderer, on a headless backend (design 0005, "Test
//! plan"): residency here, and the scene technique in `scene_tests`.

mod scene_tests;

use std::path::Path;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use clockwork_assets::AssetPath;
use clockwork_diagnostics::capture::TestSession;
use clockwork_frame_graph::{
    Assets, Frame, FrameGraph, OutputDesc, PassContext, RasterCommands, Recorders, SerialPool,
    Technique,
};
use clockwork_rhi::test_support::backend_options;
use clockwork_rhi::{
    Access, Barrier, Buffer, BufferDesc, BufferUsage, CommandList, GraphicsApi, MemoryLocation,
    QueueKind, RenderHardwareInterface, SubmitDesc, Upload, Uploader,
};
use clockwork_rhi::{
    CullMode, Extent2d, Extent3d, Format, RenderState, RhiResult, Subresource, Texture,
    TextureCopy, TextureDataLayout, TextureDesc, TextureDimension, TextureUsage, TextureView,
};
use clockwork_types::{Aabb, Channel, ColorSpace, Filter, ImageFormat, MipmapMode, Sampler, Wrap};
use glam::{Mat4, Vec2, Vec3, Vec4};

use crate::draws::DrawState;
use crate::gpu_frame::{FrameConstants, GpuInstance, GpuLight};
use crate::material::{self, AlphaMode, GpuMaterial};
use crate::mesh::MeshLayout;
use crate::mips::{self, MipChain};
use crate::{
    AlphaContent, ImageData, Input, Instance, Light, LightKind, MeshData, RenderAssetsBuilder,
    RenderSnapshot, SceneFrame, SurfaceMaterial, TextureId, TextureInput,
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
    assert_eq!((entry.index_count, entry.bounds), (3, mesh.bounds));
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

    assert_eq!(assets.alpha_modes, [AlphaMode::Opaque; 2]);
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

/// What the mip-sampling technique's shader reads, as `PushData` in
/// `tests/techniques/shaders/sample_mip.slang` lays it out.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct SampledMip {
    /// The texture's slot, for a sampled view of every mip.
    texture: u32,
    /// The nearest sampler's slot.
    sampler: u32,
    /// The mip sampled.
    mip: u32,
}

/// Records the mip-sampling technique's draw: a triangle covering the
/// output, sampling the mip `sampled` names.
fn record_sampled_mip(
    pass: &PassContext<'_>,
    sampled: &SampledMip,
    commands: &mut RasterCommands<'_>,
) -> RhiResult<()> {
    commands.bind_program(pass.program("sample_mip"));
    commands.set_render_state(&RenderState::default().cull(CullMode::None).depth(None));
    commands.push_data(0, bytemuck::bytes_of(sampled));
    commands.draw(3, 1);
    Ok(())
}

/// Renders `sampled` through `frame_graph`, which runs the mip-sampling
/// technique, into an output of `format` and `extent`, acquiring `uploads`
/// first, and returns the output's texels, tightly packed.
fn render_mip(
    rhi: &dyn RenderHardwareInterface,
    frame_graph: &mut FrameGraph,
    uploads: &[Upload],
    sampled: &SampledMip,
    format: Format,
    extent: Extent3d,
) -> Vec<u8> {
    let resources = rhi.resources();
    let graphics = rhi.queue(QueueKind::Graphics);
    let output = resources
        .create_texture(&TextureDesc {
            label: "sampled mip",
            dimension: TextureDimension::D2,
            format,
            extent,
            mip_levels: 1,
            array_layers: 1,
            usage: TextureUsage::COLOUR_ATTACHMENT | TextureUsage::COPY_SOURCE,
        })
        .unwrap();
    let layout = TextureDataLayout::tightly_packed(format, extent);
    let size = u64::from(layout.bytes_per_row * extent.height);
    let readback = resources
        .create_buffer(&BufferDesc {
            label: "readback",
            size,
            usage: BufferUsage::COPIES,
            location: MemoryLocation::Readback,
        })
        .unwrap();
    let mut recorders = Recorders::new();
    recorders.raster("sample", record_sampled_mip);
    let transient = resources.begin_transient_frame();
    let batch = frame_graph
        .execute(
            &Frame {
                output,
                imports: &[],
                uploads,
                transient: &transient,
            },
            &OutputDesc {
                format,
                extent: Extent2d {
                    width: extent.width,
                    height: extent.height,
                },
                before: Access::None.into(),
                after: Access::CopyRead.into(),
            },
            &recorders,
            sampled,
            &SerialPool,
        )
        .expect("the frame executes");
    let mut commands = CommandList::new("read back");
    commands.copy_texture_to_buffer(
        TextureCopy {
            texture: output,
            mip: 0,
            layers: 0..1,
            origin: [0, 0, 0],
            extent,
        },
        resources.buffer_address(readback),
        layout,
    );
    commands.barrier(&[Barrier::buffer(
        readback,
        Access::CopyWrite,
        Access::HostRead,
    )]);
    let mut command_buffers = batch.command_buffers;
    command_buffers.push(graphics.translate_lists(&[&commands]).unwrap());
    let done = graphics
        .submit(SubmitDesc {
            command_buffers,
            wait_for: &batch.wait_for,
        })
        .unwrap();
    frame_graph.submitted(done);
    resources.end_transient_frame(transient);
    graphics.wait(done).unwrap();
    let mut texels = vec![0; size as usize];
    resources.read_buffer(readback, 0, &mut texels).unwrap();
    resources.destroy_buffer(readback);
    resources.destroy_texture(output);
    texels
}

/// Bytes from a fixed seed, so a failure repeats.
fn noise(len: usize, seed: u64) -> Vec<u8> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 56) as u8
        })
        .collect()
}

/// Every mip of an uploaded texture, sampled at its own level with a
/// nearest sampler, is what `mips::generate` made for it: 8-bit sRGB with
/// coverage preserved, 8-bit linear, and 16-bit sRGB decoded to linear
/// half floats, each at an odd size (design 0005, R4).
#[test]
fn each_mip_is_sampled() {
    let session = TestSession::new();
    let rhi = backend(&session);
    let resources = Arc::clone(rhi.resources());
    let mut uploader = uploader(&*rhi);
    let mut builder = RenderAssetsBuilder::new(Arc::clone(&resources));
    let srgb = noise(5 * 3 * 4, 1);
    let linear = noise(7 * 2 * 4, 2);
    let wide = noise(3 * 5 * 8, 3);
    let images = [
        (
            5,
            3,
            ImageFormat::Rgba8,
            ColorSpace::Srgb,
            &srgb,
            AlphaContent::Mask { threshold: 0.5 },
        ),
        (
            7,
            2,
            ImageFormat::Rgba8,
            ColorSpace::Linear,
            &linear,
            AlphaContent::Data,
        ),
        (
            3,
            5,
            ImageFormat::Rgba16,
            ColorSpace::Srgb,
            &wide,
            AlphaContent::Opacity,
        ),
    ];
    let mut chains: Vec<(TextureId, MipChain)> = Vec::new();
    for (width, height, format, color_space, pixels, alpha) in images {
        let image = ImageData {
            label: "noise",
            width,
            height,
            format,
            color_space,
            pixels,
            alpha,
        };
        let texture = builder.add_texture(&image, &mut uploader).unwrap();
        chains.push((texture, mips::generate(&image)));
    }
    let nearest = builder
        .add_sampler(&Sampler {
            mag_filter: Some(Filter::Nearest),
            min_filter: Some(Filter::Nearest),
            mipmap_mode: Some(MipmapMode::Nearest),
            wrap_u: Wrap::ClampToEdge,
            wrap_v: Wrap::ClampToEdge,
        })
        .unwrap();
    let assets = builder.finish(&mut uploader).unwrap();
    let textures: Vec<(Texture, MipChain)> = chains
        .into_iter()
        .map(|(id, chain)| (assets.textures[id.0 as usize], chain))
        .collect();
    let sampler = resources
        .sampler_index(assets.samplers[nearest.0 as usize].1)
        .0;
    let mut uploads = vec![uploader.flush().unwrap()];

    let fixtures = Assets::new(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/techniques"));
    let path = AssetPath::new("sample_mip.toml").expect("the technique's path is valid");
    let technique = Technique::load(&path, &fixtures, &resources, &SerialPool)
        .unwrap_or_else(|error| panic!("the technique doesn't load:\n{error}"));
    let queues = QueueKind::ALL.map(|kind| Arc::clone(rhi.queue(kind)));
    let mut frame_graph = FrameGraph::new(Arc::clone(&resources), queues, "mips");
    frame_graph.set_technique(technique);

    for (texture, chain) in &textures {
        let slot = resources
            .texture_index(*texture, TextureView::sampled())
            .unwrap()
            .0;
        for (mip, level) in (0..).zip(&chain.levels) {
            let sampled = SampledMip {
                texture: slot,
                sampler,
                mip,
            };
            let extent = Extent3d::new_2d(level.width, level.height);
            let texels = render_mip(
                &*rhi,
                &mut frame_graph,
                &std::mem::take(&mut uploads),
                &sampled,
                chain.format,
                extent,
            );
            let what = format!("{:?} mip {mip}", chain.format);
            if chain.format == Format::Rgba16Float {
                assert_eq!(texels, level.texels, "{what}");
            } else {
                // Decoding an sRGB texel and encoding it again may round.
                let close = texels
                    .iter()
                    .zip(&level.texels)
                    .all(|(got, expected)| got.abs_diff(*expected) <= 1);
                assert!(close, "{what} is {texels:?}, not {:?}", level.texels);
            }
        }
    }
}

/// `prepare` writes the frame's constants, instances and lights into
/// transient memory, as `FrameConstants`, `GpuInstance` and `GpuLight`
/// lay them out, and gives each draw the addresses of its constants,
/// instance, mesh and material, and its mesh's index buffer, with blended
/// instances apart from the others.
#[test]
fn prepare_writes_the_frame() {
    let session = TestSession::new();
    let rhi = backend(&session);
    let resources = Arc::clone(rhi.resources());
    let mut uploader = uploader(&*rhi);
    let mut builder = RenderAssetsBuilder::new(Arc::clone(&resources));
    let positions = [Vec3::ZERO, Vec3::X, Vec3::Y];
    let mesh = builder
        .add_mesh(
            &MeshData {
                label: "triangle",
                positions: &positions,
                normals: &[Vec3::Z; 3],
                tangents: None,
                uvs: [None, None],
                colors: None,
                indices: &[0, 1, 2],
                bounds: Aabb::from_points(positions).unwrap(),
            },
            &mut uploader,
        )
        .unwrap();
    let opaque = builder.add_material(&SurfaceMaterial::default());
    let blended = builder.add_material(&SurfaceMaterial {
        opacity: Input::constant(0.5),
        ..SurfaceMaterial::default()
    });
    let assets = builder.finish(&mut uploader).unwrap();
    acquire(&*rhi, &uploader.flush().unwrap());

    let instance = |material, x: f32| Instance {
        mesh,
        material,
        transform: Mat4::from_translation(Vec3::new(x, 0.0, -2.0)),
        double_sided: false,
    };
    let snapshot = RenderSnapshot {
        instances: vec![instance(blended, 1.0), instance(opaque, -1.0)],
        lights: vec![
            Light {
                kind: LightKind::Directional { illuminance: 3.0 },
                colour: Vec3::ONE,
                transform: Mat4::IDENTITY,
            },
            Light {
                kind: LightKind::Point {
                    intensity: 10.0,
                    range: Some(5.0),
                },
                colour: Vec3::X,
                transform: Mat4::from_translation(Vec3::Y),
            },
        ],
        ev100: 1.0,
        ..RenderSnapshot::default()
    };
    let extent = Extent2d {
        width: 64,
        height: 32,
    };
    let transient = resources.begin_transient_frame();
    let mut frame = SceneFrame::default();
    frame
        .prepare(&assets, &snapshot, &transient, extent)
        .unwrap();

    assert_eq!((frame.opaque.len(), frame.blended.len()), (1, 1));
    let entry = &assets.meshes[0];
    let table = resources.buffer_address(assets.material_table.unwrap()).0;
    for (draw, material) in [(frame.opaque[0], 0), (frame.blended[0], 1)] {
        let push = draw.push_data;
        assert_eq!(push.frame, frame.constants);
        assert_eq!(push.mesh, resources.buffer_address(entry.vertices).0);
        assert_eq!(
            push.material,
            table + material * size_of::<GpuMaterial>() as u64
        );
        assert_eq!(draw.indices, resources.buffer_address(entry.indices));
        assert_eq!(draw.index_count, 3);
    }
    let instances = frame.blended[0].push_data.instance;
    assert_eq!(
        frame.opaque[0].push_data.instance,
        instances + size_of::<GpuInstance>() as u64
    );
    let unmasked = DrawState {
        masked: false,
        double_sided: false,
        mirrored: false,
    };
    assert_eq!(
        (frame.opaque[0].state, frame.blended[0].state),
        (unmasked, unmasked)
    );

    // The lights' address is in the constants, so they're read back first.
    let read = |address: u64, size: usize| -> Vec<u8> {
        let readback = resources
            .create_buffer(&BufferDesc {
                label: "readback",
                size: size as u64,
                usage: BufferUsage::COPIES,
                location: MemoryLocation::Readback,
            })
            .unwrap();
        let graphics = rhi.queue(QueueKind::Graphics);
        let mut commands = CommandList::new("read back");
        commands.copy_buffer(
            clockwork_rhi::GpuAddress(address),
            resources.buffer_address(readback),
            size as u64,
        );
        commands.barrier(&[Barrier::buffer(
            readback,
            Access::CopyWrite,
            Access::HostRead,
        )]);
        let done = graphics
            .submit(SubmitDesc {
                command_buffers: vec![graphics.translate_lists(&[&commands]).unwrap()],
                wait_for: &[],
            })
            .unwrap();
        graphics.wait(done).unwrap();
        let mut bytes = vec![0; size];
        resources.read_buffer(readback, 0, &mut bytes).unwrap();
        resources.destroy_buffer(readback);
        bytes
    };
    let constants: FrameConstants =
        bytemuck::pod_read_unaligned(&read(frame.constants, size_of::<FrameConstants>()));
    let lights = clockwork_rhi::GpuAddress(constants.lights);
    assert_eq!(constants, FrameConstants::new(&snapshot, 2.0, lights));
    let expected: Vec<GpuLight> = snapshot.lights.iter().map(GpuLight::new).collect();
    assert_eq!(
        read(lights.0, 2 * size_of::<GpuLight>()),
        bytemuck::cast_slice::<GpuLight, u8>(&expected)
    );
    let expected: Vec<GpuInstance> = snapshot.instances.iter().map(GpuInstance::new).collect();
    assert_eq!(
        read(instances, 2 * size_of::<GpuInstance>()),
        bytemuck::cast_slice::<GpuInstance, u8>(&expected)
    );
    resources.end_transient_frame(transient);
}
