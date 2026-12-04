//! T1 tests of executing frames on a device. They need a driver, so
//! `cargo xtask check` skips them by this module's name, and
//! `cargo xtask check --gpu` runs them.
//!
//! Each runs in a [`TestSession`], with validation required, so a missing
//! or wrong barrier, or anything else a backend logs, fails the test.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use clockwork_assets::AssetPath;
use clockwork_diagnostics::capture::TestSession;
use clockwork_rhi::test_support::backend_options;
use clockwork_rhi::{
    Access, AddressMode, Barrier, Blend, BlendComponent, BlendFactor, BlendOp, Buffer, BufferDesc,
    BufferUsage, ColourWrite, CommandList, CullMode, Extent2d, Extent3d, Filter, Format,
    GpuAddress, GpuResources, GraphicsApi, MemoryLocation, QueueKind, RenderHardwareInterface,
    RenderState, RhiError, SamplerDesc, SubmitDesc, Texture, TextureCopy, TextureDataLayout,
    TextureDesc, TextureDimension, TextureUsage, TextureView, Upload, Uploader, create,
};

use crate::programs::CompiledProgram;
use crate::test_shaders;
use crate::{
    Assets, Attachment, ComputeRecorder, Constant, DispatchSize, ExecuteError, Frame, FrameGraph,
    GraphDesc, ImportDesc, OUTPUT, OutputDesc, Recorders, Resource, ResourceUse, SamplerSettings,
    SerialPool, TargetMip, Technique, TextureId, TextureSize, TransientTexture, WorkerPool,
};

/// The output's width and height, in texels.
const SIZE: u32 = 4;

/// The output's format.
const FORMAT: Format = Format::Rgba8Unorm;

/// The output's size.
const EXTENT: Extent3d = Extent3d::new_2d(SIZE, SIZE);

/// How many bytes the output's texels take, tightly packed.
const BYTES: u64 = (SIZE * SIZE * 4) as u64;

/// What a test gives the frames [`render_with`] renders, made on its device.
#[derive(Default)]
struct Inputs {
    /// The resources the graph imports, by name, given every frame.
    imports: Vec<(&'static str, Resource)>,
    /// The uploads the first frame acquires and waits for.
    uploads: Vec<Upload>,
    /// Textures to destroy once the frames finish.
    textures: Vec<Texture>,
    /// Buffers to destroy once the frames finish.
    buffers: Vec<Buffer>,
    /// The uploader that made the uploads, kept until the frames finish.
    uploader: Option<Uploader>,
    /// The worker pool the frames record and translate on, or `None` for
    /// [`SerialPool`].
    workers: Option<Box<dyn WorkerPool>>,
    /// How many commands a translation unit holds, or `None` for the
    /// default.
    unit_commands: Option<usize>,
}

/// A worker pool over a `rayon` thread pool, as the application's will be
/// (design 0003, "Threading"), so recording and translating run in
/// parallel. Each job runs in the span that was current where `for_each`
/// was called, so its messages stay in the test's session.
struct Rayon(rayon::ThreadPool);

impl Rayon {
    /// A pool of four threads.
    fn new() -> Self {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("the thread pool is created");
        Self(pool)
    }
}

impl WorkerPool for Rayon {
    fn for_each(&self, count: usize, job: &(dyn Fn(usize) + Sync)) {
        let span = tracing::Span::current();
        self.0.scope(|scope| {
            for index in 0..count {
                let span = &span;
                scope.spawn(move |_| {
                    let _entered = span.enter();
                    job(index);
                });
            }
        });
    }
}

/// Renders `frames` frames of `graph` with `programs`, created for its
/// technique, and `recorders`, to a 4 × 4 RGBA8 output, created for it,
/// waiting for each, and returns the output's texels after the last, or the
/// error of the first frame that fails. Everything it creates is destroyed
/// either way.
fn render(
    graph: GraphDesc,
    programs: &[(&str, CompiledProgram)],
    recorders: &Recorders<()>,
    frames: usize,
) -> Result<Vec<u8>, ExecuteError> {
    render_with(graph, programs, recorders, frames, |_| Inputs::default())
}

/// [`render`], with the imports and uploads `inputs` makes on the device.
fn render_with(
    graph: GraphDesc,
    programs: &[(&str, CompiledProgram)],
    recorders: &Recorders<()>,
    frames: usize,
    inputs: impl FnOnce(&dyn RenderHardwareInterface) -> Inputs,
) -> Result<Vec<u8>, ExecuteError> {
    let mut rendered = render_frames(
        built(graph, programs),
        recorders,
        frames,
        Pacing::WaitForEach,
        inputs,
        |_, _, _| {},
    )?;
    Ok(rendered.frames.pop().expect("a frame is rendered"))
}

/// What [`render_frames`] rendered.
#[derive(Debug)]
struct Rendered {
    /// The output's texels after each frame read back.
    frames: Vec<Vec<u8>>,
    /// How many command buffers each frame's final batch had.
    command_buffers: Vec<usize>,
}

/// A technique for `graph`, with `programs` created through `resources`.
fn technique(
    resources: &Arc<dyn GpuResources>,
    graph: GraphDesc,
    programs: &[(&str, CompiledProgram)],
) -> Technique {
    let programs = programs
        .iter()
        .map(|(name, program)| {
            let created = program
                .create(resources.as_ref())
                .expect("the program is created");
            ((*name).to_owned(), created)
        })
        .collect();
    Technique::new(graph, programs, resources).expect("the technique is created")
}

/// Builds a technique for `graph`, with `programs`, for [`render_frames`].
fn built<'a>(
    graph: GraphDesc,
    programs: &'a [(&str, CompiledProgram)],
) -> impl FnOnce(&Arc<dyn GpuResources>) -> Technique + 'a {
    move |resources| technique(resources, graph, programs)
}

/// Loads the technique `file` from `assets`, for [`render_frames`].
fn loaded(assets: Assets, file: &str) -> impl FnOnce(&Arc<dyn GpuResources>) -> Technique + '_ {
    move |resources| {
        let path = AssetPath::new(file).expect("the technique's path is valid");
        Technique::load(&path, &assets, resources, &SerialPool)
            .unwrap_or_else(|error| panic!("{file} doesn't load:\n{error}"))
    }
}

/// The source tree's `assets/`, with the application's techniques.
fn application_assets() -> Assets {
    Assets::new(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets"))
}

/// The tests' techniques, in `tests/techniques/`.
fn fixtures() -> Assets {
    Assets::new(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/techniques"))
}

/// How [`render_frames`] paces its frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pacing {
    /// Each frame is waited for before the next, and read back.
    WaitForEach,
    /// The frames are submitted without waiting between them, so they're in
    /// flight together, and only the last is read back.
    InFlight,
}

/// [`render_with`], with the technique `technique` builds, calling
/// `before_frame` with each frame's number, the frame graph and the
/// device's resources before the frame, so a test can replace the
/// technique, and returning the output's texels after every frame, or
/// after the last one only if they're paced [`InFlight`](Pacing::InFlight),
/// and how many command buffers each frame's final batch had.
///
/// A decoy texture view and sampler take the first slots of the heaps,
/// before the graph's, so a pass that reads slot 0, as one with missing
/// push data would, doesn't read what it should by chance.
fn render_frames(
    technique: impl FnOnce(&Arc<dyn GpuResources>) -> Technique,
    recorders: &Recorders<()>,
    frames: usize,
    pacing: Pacing,
    inputs: impl FnOnce(&dyn RenderHardwareInterface) -> Inputs,
    mut before_frame: impl FnMut(usize, &mut FrameGraph, &Arc<dyn GpuResources>),
) -> Result<Rendered, ExecuteError> {
    let session = TestSession::new();
    let rhi = create(GraphicsApi::Vulkan, None, &backend_options(&session))
        .expect("the backend is created");
    let resources = Arc::clone(rhi.resources());
    let graphics = Arc::clone(rhi.queue(QueueKind::Graphics));
    let output = resources
        .create_texture(&TextureDesc {
            label: "output",
            dimension: TextureDimension::D2,
            format: FORMAT,
            extent: EXTENT,
            mip_levels: 1,
            array_layers: 1,
            usage: TextureUsage::COLOUR_ATTACHMENT
                | TextureUsage::COPY_DESTINATION
                | TextureUsage::COPY_SOURCE,
        })
        .expect("the output is created");
    let readback = resources
        .create_buffer(&BufferDesc {
            label: "readback",
            size: BYTES,
            usage: BufferUsage::COPIES,
            location: MemoryLocation::Readback,
        })
        .expect("the readback buffer is created");
    let decoy = resources
        .create_texture(&TextureDesc {
            label: "decoy",
            dimension: TextureDimension::D2,
            format: FORMAT,
            extent: Extent3d::new_2d(1, 1),
            mip_levels: 1,
            array_layers: 1,
            usage: TextureUsage::SAMPLED,
        })
        .expect("the decoy texture is created");
    resources
        .texture_index(decoy, TextureView::sampled())
        .expect("the decoy view is written");
    let decoy_sampler = resources
        .create_sampler(&SamplerDesc {
            label: "decoy",
            mag_filter: Filter::Linear,
            min_filter: Filter::Linear,
            mip_filter: Filter::Linear,
            address_modes: [AddressMode::Repeat; 3],
        })
        .expect("the decoy sampler is created");
    let output_desc = OutputDesc {
        format: FORMAT,
        extent: Extent2d {
            width: SIZE,
            height: SIZE,
        },
        before: Access::CopyRead.into(),
        after: Access::CopyRead.into(),
    };
    // Every frame finds the output where the last left it, after its copy
    // to the readback buffer, so frames in flight together are ordered on
    // it. The first finds it there too, after this.
    let mut prepare = CommandList::new("prepare the output");
    prepare.barrier(&[Barrier::texture(output, Access::None, Access::CopyRead)]);
    graphics
        .submit(SubmitDesc::new(vec![
            graphics
                .translate_lists(&[&prepare])
                .expect("it translates"),
        ]))
        .expect("the output is prepared");

    let inputs = inputs(&*rhi);
    let queues = QueueKind::ALL.map(|kind| Arc::clone(rhi.queue(kind)));
    let mut frame_graph = FrameGraph::new(Arc::clone(&resources), queues, "test");
    if let Some(unit_commands) = inputs.unit_commands {
        frame_graph.set_unit_commands(unit_commands);
    }
    let workers: &dyn WorkerPool = inputs.workers.as_deref().unwrap_or(&SerialPool);
    frame_graph.set_technique(technique(&resources));
    let mut failed = None;
    let mut rendered = Rendered {
        frames: Vec::with_capacity(frames),
        command_buffers: Vec::with_capacity(frames),
    };
    for frame in 0..frames {
        before_frame(frame, &mut frame_graph, &resources);
        let transient = resources.begin_transient_frame();
        let executed = frame_graph.execute(
            &Frame {
                output,
                imports: &inputs.imports,
                uploads: if frame == 0 { &inputs.uploads } else { &[] },
                transient: &transient,
            },
            &output_desc,
            recorders,
            &(),
            workers,
        );
        let batch = match executed {
            Ok(batch) => batch,
            Err(error) => {
                resources.end_transient_frame(transient);
                failed = Some(error);
                break;
            }
        };
        // The last frame's copy wrote the readback buffer, which the host
        // may have read since.
        let mut list = CommandList::new("read back");
        list.barrier(&[Barrier::buffer(
            readback,
            Access::HostRead,
            Access::CopyWrite,
        )]);
        list.copy_texture_to_buffer(
            TextureCopy {
                texture: output,
                mip: 0,
                layers: 0..1,
                origin: [0; 3],
                extent: EXTENT,
            },
            resources.buffer_address(readback),
            TextureDataLayout::tightly_packed(FORMAT, EXTENT),
        );
        list.barrier(&[Barrier::buffer(
            readback,
            Access::CopyWrite,
            Access::HostRead,
        )]);
        let mut command_buffers = batch.command_buffers;
        rendered.command_buffers.push(command_buffers.len());
        command_buffers.push(graphics.translate_lists(&[&list]).expect("it translates"));
        let done = graphics
            .submit(SubmitDesc {
                command_buffers,
                wait_for: &batch.wait_for,
            })
            .expect("the frame is submitted");
        frame_graph.submitted(done);
        resources.end_transient_frame(transient);
        if pacing == Pacing::WaitForEach || frame + 1 == frames {
            graphics.wait(done).expect("the frame finishes");
            let mut texels = vec![0; BYTES as usize];
            resources
                .read_buffer(readback, 0, &mut texels)
                .expect("the texels are read");
            rendered.frames.push(texels);
        }
    }

    let texels = match failed {
        Some(error) => Err(error),
        None => Ok(rendered),
    };
    drop(frame_graph);
    drop(inputs.uploader);
    for texture in inputs.textures {
        resources.destroy_texture(texture);
    }
    for buffer in inputs.buffers {
        resources.destroy_buffer(buffer);
    }
    resources.destroy_buffer(readback);
    resources.destroy_texture(output);
    resources.destroy_texture(decoy);
    resources.destroy_sampler(decoy_sampler);
    texels
}

/// A graph whose one pass, "fill", writes the output by copying, with the
/// transfer recorder "fill".
fn one_transfer_pass() -> GraphDesc {
    let mut graph = GraphDesc::new("one pass");
    let output = graph.output();
    graph
        .transfer_pass("fill", "fill")
        .write(output, Access::CopyWrite);
    graph
}

/// Transfer passes' recorders run in order, with the barriers between them
/// the graph derives: one fills a transient buffer with red, and the next
/// copies it to the output. A second frame orders the first pass after the
/// last frame's.
#[test]
fn recorders_fill_and_copy_offscreen() {
    let mut graph = GraphDesc::new("copies");
    let colour = graph.transient_buffer("colour", BYTES);
    graph
        .transfer_pass("fill", "fill")
        .write(colour, Access::CopyWrite);
    let output = graph.output();
    graph
        .transfer_pass("show", "show")
        .read(colour, Access::CopyRead)
        .write(output, Access::CopyWrite);

    let mut recorders = Recorders::new();
    recorders.transfer("fill", |context, (), commands| {
        commands.fill_buffer(context.buffer_address("colour"), BYTES, 0xFF00_00FF);
        Ok(())
    });
    recorders.transfer("show", |context, (), commands| {
        commands.copy_buffer_to_texture(
            context.buffer_address("colour"),
            TextureDataLayout::tightly_packed(FORMAT, EXTENT),
            TextureCopy {
                texture: context.texture(OUTPUT),
                mip: 0,
                layers: 0..1,
                origin: [0; 3],
                extent: EXTENT,
            },
        );
        Ok(())
    });

    let texels = render(graph, &[], &recorders, 2).expect("the frames render");
    assert_eq!(texels, [255, 0, 0, 255].repeat((SIZE * SIZE) as usize));
}

/// A raster pass begins its render pass, so its colour attachment is
/// cleared, whatever its recorder draws.
#[test]
fn raster_passes_clear_their_attachments() {
    let mut graph = GraphDesc::new("clear");
    let output = graph.output();
    graph
        .raster_pass("clear", "nothing")
        .colour(output, Attachment::Clear([0.0, 1.0, 0.0, 1.0]));

    let mut recorders = Recorders::new();
    recorders.raster("nothing", |_, (), _| Ok(()));

    let texels = render(graph, &[], &recorders, 1).expect("the frame renders");
    assert_eq!(texels, [0, 255, 0, 255].repeat((SIZE * SIZE) as usize));
}

/// A recorder's error is returned from `execute`, and no frame runs.
#[test]
fn a_recorders_error_is_returned() {
    let mut recorders = Recorders::new();
    recorders.transfer("fill", |_, (), _| Err(RhiError::DeviceLost));

    let error = render(one_transfer_pass(), &[], &recorders, 1).unwrap_err();
    assert!(
        matches!(error, ExecuteError::Rhi(RhiError::DeviceLost)),
        "{error:?}"
    );
}

/// A pass whose recorder isn't registered panics, naming both.
#[test]
#[should_panic(
    expected = "pass \"fill\" is recorded by the transfer recorder \"fill\", which isn't registered"
)]
fn a_missing_recorder_panics() {
    let _ = render(one_transfer_pass(), &[], &Recorders::new(), 1);
}

/// A recorder that returns with a debug region open panics, naming its
/// pass.
#[test]
#[should_panic(expected = "the recorder of pass \"fill\" returns with 1 debug region still open")]
fn a_recorder_leaving_a_region_open_panics() {
    let mut recorders = Recorders::new();
    recorders.transfer("fill", |_, (), commands| {
        commands.begin_debug_region("left open");
        Ok(())
    });
    let _ = render(one_transfer_pass(), &[], &recorders, 1);
}

/// A fullscreen pass draws the fullscreen triangle with its program, whose
/// push data holds the constant its binding gives.
#[test]
fn fullscreen_passes_fill_their_attachments() {
    let mut graph = GraphDesc::new("fill");
    let output = graph.output();
    graph
        .fullscreen_pass("fill", "fill colour")
        .colour(output, Attachment::Discard)
        .bind_constant(Constant::Float4([0.0, 0.0, 1.0, 1.0]));

    let texels = render(
        graph,
        &[("fill colour", test_shaders::fill_colour())],
        &Recorders::new(),
        1,
    )
    .expect("the frame renders");
    assert_eq!(texels, [0, 0, 255, 255].repeat((SIZE * SIZE) as usize));
}

/// A fullscreen pass's push data holds the heap indices of the texture and
/// sampler it binds, so its program samples the texture an earlier pass
/// wrote, after the barrier the graph derives from the binding's access.
/// The texture's top half is red and its bottom half blue, so the output
/// shows which way the fullscreen triangle's texture coordinates run.
#[test]
fn fullscreen_passes_sample_what_they_bind() {
    let mut graph = GraphDesc::new("sample");
    let nearest = graph.sampler(
        "nearest",
        SamplerSettings::new(Filter::Nearest, AddressMode::ClampToEdge),
    );
    let texels = graph.transient_buffer("texels", BYTES);
    let source = graph.transient_texture(
        "source",
        TransientTexture::new(FORMAT, TextureSize::Fixed(EXTENT)),
    );
    graph
        .transfer_pass("fill", "fill")
        .write(texels, Access::CopyWrite);
    graph
        .transfer_pass("upload", "upload")
        .read(texels, Access::CopyRead)
        .write(source, Access::CopyWrite);
    let output = graph.output();
    graph
        .fullscreen_pass("copy", "sample texture")
        .colour(output, Attachment::Discard)
        .bind(source, Access::FragmentShaderSampledRead)
        .bind_sampler(nearest);

    let mut recorders = Recorders::new();
    recorders.transfer("fill", |context, (), commands| {
        let texels = context.buffer_address("texels");
        let half = BYTES / 2;
        commands.fill_buffer(texels, half, 0xFF00_00FF);
        commands.fill_buffer(GpuAddress(texels.0 + half), half, 0xFFFF_0000);
        Ok(())
    });
    recorders.transfer("upload", |context, (), commands| {
        commands.copy_buffer_to_texture(
            context.buffer_address("texels"),
            TextureDataLayout::tightly_packed(FORMAT, EXTENT),
            TextureCopy {
                texture: context.texture("source"),
                mip: 0,
                layers: 0..1,
                origin: [0; 3],
                extent: EXTENT,
            },
        );
        Ok(())
    });

    let texels = render(
        graph,
        &[("sample texture", test_shaders::sample_texture())],
        &recorders,
        1,
    )
    .expect("the frame renders");
    let half = (SIZE * SIZE / 2) as usize;
    let mut expected = [255, 0, 0, 255].repeat(half);
    expected.extend([0, 0, 255, 255].repeat(half));
    assert_eq!(texels, expected);
}

/// A fullscreen pass's push data holds the address of the buffer it binds,
/// aligned to 8 after a 4-byte constant, as Slang lays them out: its
/// program reads a colour of halves through the address, and doubles it
/// by the constant, to white.
#[test]
fn fullscreen_passes_read_the_buffers_they_bind() {
    let mut graph = GraphDesc::new("buffer");
    let colour = graph.transient_buffer("colour", 16);
    graph
        .transfer_pass("fill", "fill")
        .write(colour, Access::CopyWrite);
    let output = graph.output();
    graph
        .fullscreen_pass("show", "buffer colour")
        .colour(output, Attachment::Discard)
        .bind_constant(Constant::Float(2.0))
        .bind(colour, Access::FragmentShaderRead);

    let mut recorders = Recorders::new();
    recorders.transfer("fill", |context, (), commands| {
        commands.fill_buffer(context.buffer_address("colour"), 16, 0.5_f32.to_bits());
        Ok(())
    });

    let texels = render(
        graph,
        &[("buffer colour", test_shaders::buffer_colour())],
        &recorders,
        1,
    )
    .expect("the frame renders");
    assert_eq!(texels, [255; 4].repeat((SIZE * SIZE) as usize));
}

/// Renders a compute pass the graph dispatches, with `size`, given the
/// texture "image", which writes every texel of the 4 × 4 "image" with its
/// coordinates through the storage view it binds, in workgroups of 3 × 3,
/// then a fullscreen pass that copies it to the output, after the barrier
/// the graph derives between them. Returns the output's texels.
fn dispatch_and_copy(size: impl FnOnce(TextureId) -> DispatchSize) -> Vec<u8> {
    let mut graph = GraphDesc::new("dispatch");
    let nearest = graph.sampler(
        "nearest",
        SamplerSettings::new(Filter::Nearest, AddressMode::ClampToEdge),
    );
    let image = graph.transient_texture(
        "image",
        TransientTexture::new(FORMAT, TextureSize::Fixed(EXTENT)),
    );
    graph
        .compute_pass("fill", ComputeRecorder::dispatch("fill texels"))
        .dispatch(size(image))
        .bind(image.mip(0), Access::ComputeShaderWrite);
    let output = graph.output();
    graph
        .fullscreen_pass("copy", "sample texture")
        .colour(output, Attachment::Discard)
        .bind(image, Access::FragmentShaderSampledRead)
        .bind_sampler(nearest);

    render(
        graph,
        &[
            ("fill texels", test_shaders::fill_texels()),
            ("sample texture", test_shaders::sample_texture()),
        ],
        &Recorders::new(),
        1,
    )
    .expect("the frame renders")
}

/// The texels [`dispatch_and_copy`] gives when every texel is written:
/// texel (x, y) is (x / 3, y / 3, 0, 1).
fn coordinate_texels() -> Vec<u8> {
    (0..SIZE)
        .flat_map(|y| (0..SIZE).flat_map(move |x| [x as u8 * 85, y as u8 * 85, 0, 255]))
        .collect()
}

/// A compute pass the graph dispatches, sized by a mip, runs enough
/// workgroups to cover it, rounding up: two workgroups of 3 × 3 along each
/// axis of a 4 × 4 texture, so every texel is written.
#[test]
fn dispatched_passes_cover_their_mip() {
    let texels = dispatch_and_copy(|image| DispatchSize::MipOf {
        texture: image,
        mip: TargetMip::Index(0),
        group: [3, 3, 1],
    });
    assert_eq!(texels, coordinate_texels());
}

/// A compute pass the graph dispatches with a fixed size runs that many
/// workgroups.
#[test]
fn dispatched_passes_run_a_fixed_size() {
    let texels = dispatch_and_copy(|_| DispatchSize::Groups([2, 2, 1]));
    assert_eq!(texels, coordinate_texels());
}

/// Texels for the 4 × 4 output: the top half red and the bottom half blue.
fn halves() -> Vec<u8> {
    let half = (SIZE * SIZE / 2) as usize;
    let mut texels = [255, 0, 0, 255].repeat(half);
    texels.extend([0, 0, 255, 255].repeat(half));
    texels
}

/// A 4 × 4 texture of the output's format that's copied to and sampled.
fn sampled_texture(label: &str) -> TextureDesc<'_> {
    TextureDesc {
        label,
        dimension: TextureDimension::D2,
        format: FORMAT,
        extent: EXTENT,
        mip_levels: 1,
        array_layers: 1,
        usage: TextureUsage::COPY_DESTINATION | TextureUsage::SAMPLED,
    }
}

/// Adds to `graph` a fullscreen pass that copies `source` to the output,
/// sampling it with a nearest sampler.
fn show(graph: &mut GraphDesc, source: impl Into<ResourceUse>) {
    let nearest = graph.sampler(
        "nearest",
        SamplerSettings::new(Filter::Nearest, AddressMode::ClampToEdge),
    );
    let output = graph.output();
    graph
        .fullscreen_pass("show", "sample texture")
        .colour(output, Attachment::Discard)
        .bind(source, Access::FragmentShaderSampledRead)
        .bind_sampler(nearest);
}

/// The caller's buffer and texture are used by the passes that import
/// them, from the accesses their imports say they're in, and left in those
/// they say after: a pass copies a buffer the host wrote to an imported
/// texture, which a fullscreen pass samples, over two frames.
#[test]
fn imported_resources_are_read_and_written() {
    let mut graph = GraphDesc::new("imports");
    let colours = graph.import_buffer(
        "colours",
        ImportDesc {
            before: Access::HostWrite.into(),
            after: Access::HostWrite.into(),
        },
    );
    let canvas = graph.import_texture(
        "canvas",
        ImportDesc {
            before: Access::None.into(),
            after: Access::FragmentShaderSampledRead.into(),
        },
    );
    graph
        .transfer_pass("copy", "copy")
        .read(colours, Access::CopyRead)
        .write(canvas, Access::CopyWrite);
    show(&mut graph, canvas);

    let mut recorders = Recorders::new();
    recorders.transfer("copy", |context, (), commands| {
        commands.copy_buffer_to_texture(
            context.buffer_address("colours"),
            TextureDataLayout::tightly_packed(FORMAT, EXTENT),
            TextureCopy {
                texture: context.texture("canvas"),
                mip: 0,
                layers: 0..1,
                origin: [0; 3],
                extent: EXTENT,
            },
        );
        Ok(())
    });

    let texels = render_with(
        graph,
        &[("sample texture", test_shaders::sample_texture())],
        &recorders,
        2,
        |rhi| {
            let resources = rhi.resources();
            let colours = resources
                .create_buffer(&BufferDesc {
                    label: "colours",
                    size: BYTES,
                    usage: BufferUsage::COPIES,
                    location: MemoryLocation::Upload,
                })
                .expect("the buffer is created");
            resources.write_buffer(colours, 0, &halves());
            let canvas = resources
                .create_texture(&sampled_texture("canvas"))
                .expect("the texture is created");
            Inputs {
                imports: vec![
                    ("colours", Resource::Buffer(colours)),
                    ("canvas", Resource::Texture(canvas)),
                ],
                textures: vec![canvas],
                buffers: vec![colours],
                ..Inputs::default()
            }
        },
    )
    .expect("the frames render");
    assert_eq!(texels, halves());
}

/// A frame's uploads are acquired before its first pass, which waits for
/// them: a fullscreen pass samples a texture uploaded with the RHI's
/// uploader, which the graph imports in the accesses the upload leaves it
/// in.
#[test]
fn uploads_are_acquired_and_waited_for() {
    let mut graph = GraphDesc::new("upload");
    let picture = graph.import_texture(
        "picture",
        ImportDesc {
            before: Access::FragmentShaderSampledRead.into(),
            after: Access::FragmentShaderSampledRead.into(),
        },
    );
    show(&mut graph, picture);

    let texels = render_with(
        graph,
        &[("sample texture", test_shaders::sample_texture())],
        &Recorders::new(),
        1,
        |rhi| {
            let resources = Arc::clone(rhi.resources());
            let picture = resources
                .create_texture(&sampled_texture("picture"))
                .expect("the texture is created");
            let mut uploader = Uploader::new(
                Arc::clone(&resources),
                Arc::clone(rhi.queue(QueueKind::Transfer)),
                Arc::clone(rhi.queue(QueueKind::Graphics)),
                "uploads",
            );
            uploader
                .upload_texture(
                    TextureCopy {
                        texture: picture,
                        mip: 0,
                        layers: 0..1,
                        origin: [0; 3],
                        extent: EXTENT,
                    },
                    &halves(),
                    Access::FragmentShaderSampledRead,
                )
                .expect("the upload is recorded");
            let upload = uploader.flush().expect("the upload is flushed");
            Inputs {
                imports: vec![("picture", Resource::Texture(picture))],
                uploads: vec![upload],
                textures: vec![picture],
                uploader: Some(uploader),
                ..Inputs::default()
            }
        },
    )
    .expect("the frame renders");
    assert_eq!(texels, halves());
}

/// A frame that gives an import's name twice panics, naming it.
#[test]
#[should_panic(expected = "frame gives \"canvas\" to frame graph \"twice\" twice")]
fn an_import_given_twice_panics() {
    let mut graph = GraphDesc::new("twice");
    let canvas = graph.import_texture(
        "canvas",
        ImportDesc {
            before: Access::None.into(),
            after: Access::FragmentShaderSampledRead.into(),
        },
    );
    show(&mut graph, canvas);
    let _ = render_with(
        graph,
        &[("sample texture", test_shaders::sample_texture())],
        &Recorders::new(),
        1,
        |rhi| {
            let resources = rhi.resources();
            let first = resources
                .create_texture(&sampled_texture("first"))
                .expect("the texture is created");
            let second = resources
                .create_texture(&sampled_texture("second"))
                .expect("the texture is created");
            Inputs {
                imports: vec![
                    ("canvas", Resource::Texture(first)),
                    ("canvas", Resource::Texture(second)),
                ],
                textures: vec![first, second],
                ..Inputs::default()
            }
        },
    );
}

/// The colour `assets/techniques/triangle.toml` clears its scene to, 0.02,
/// 0.05 and 0.1, as the 8-bit output stores it.
const CLEAR: [u8; 4] = [5, 13, 26, 255];

/// The triangle's corners, as the application uploads them: a clip-space
/// position, then a colour, each four `f32`s. Red at the top, then green
/// and blue at the bottom right and bottom left.
///
/// It mirrors `VERTICES` in `src/triangle.rs`, and both lay out the
/// `Vertex` of `assets/shaders/triangle.slang`, which loading the
/// technique compiles, so a change to the shader's `Vertex` changes both.
const TRIANGLE: [[f32; 8]; 3] = [
    [0.0, -0.5, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0],
    [0.5, 0.5, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
    [-0.5, 0.5, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0],
];

/// The texel at `x`, `y` of the 4 × 4 output's `texels`.
fn texel(texels: &[u8], x: u32, y: u32) -> [u8; 4] {
    let at = ((y * SIZE + x) * 4) as usize;
    texels[at..at + 4].try_into().expect("a texel is 4 bytes")
}

/// Whether `actual` is `expected`, give or take one in each channel, as
/// rounding a colour to 8 bits allows.
fn is_near(actual: [u8; 4], expected: [u8; 4]) -> bool {
    actual
        .iter()
        .zip(expected)
        .all(|(&actual, expected)| actual.abs_diff(expected) <= 1)
}

/// The application's technique, `assets/techniques/triangle.toml`, loaded
/// as the application loads it: a raster pass draws the triangle into a
/// transient texture the output's size, reading its vertices through the
/// address its recorder pushes, from a buffer the uploader filled, which
/// the first frame acquires, and a fullscreen pass copies the texture to
/// the output. It's rendered offscreen and read back. Then `set_technique`
/// replaces it with one that clears the output to green, which the next
/// frame shows, so a replaced technique's plan is compiled again.
#[test]
fn graph_renders_offscreen() {
    let mut cleared = GraphDesc::new("cleared");
    let output = cleared.output();
    cleared
        .raster_pass("clear", "nothing")
        .colour(output, Attachment::Clear([0.0, 1.0, 0.0, 1.0]));

    // The vertices are created with the frames' device, after the
    // recorders, so the recorder reads their address from here.
    let vertices = Arc::new(AtomicU64::new(0));
    let mut recorders = Recorders::new();
    let address = Arc::clone(&vertices);
    recorders.raster("triangle", move |context, (), commands| {
        // The corners are clockwise on screen, which the default state
        // culls, and there's no depth attachment.
        commands.bind_program(context.program("triangle"));
        commands.set_render_state(&RenderState::default().cull(CullMode::None).depth(None));
        commands.push_data(0, &address.load(Ordering::Relaxed).to_ne_bytes());
        commands.draw(3, 1);
        Ok(())
    });
    recorders.raster("nothing", |_, (), _| Ok(()));

    let mut cleared = Some(cleared);
    let frames = render_frames(
        loaded(application_assets(), "techniques/triangle.toml"),
        &recorders,
        2,
        Pacing::WaitForEach,
        |rhi| {
            let resources = Arc::clone(rhi.resources());
            let bytes: Vec<u8> = TRIANGLE
                .iter()
                .flatten()
                .flat_map(|value| value.to_ne_bytes())
                .collect();
            let buffer = resources
                .create_buffer(&BufferDesc {
                    label: "vertices",
                    size: bytes.len() as u64,
                    usage: BufferUsage::STORAGE,
                    location: MemoryLocation::Device,
                })
                .expect("the vertex buffer is created");
            vertices.store(resources.buffer_address(buffer).0, Ordering::Relaxed);
            let mut uploader = Uploader::new(
                Arc::clone(&resources),
                Arc::clone(rhi.queue(QueueKind::Transfer)),
                Arc::clone(rhi.queue(QueueKind::Graphics)),
                "vertices",
            );
            uploader
                .upload_buffer(buffer, 0, &bytes, Access::VertexShaderRead)
                .expect("the upload is recorded");
            let upload = uploader.flush().expect("the upload is flushed");
            Inputs {
                uploads: vec![upload],
                buffers: vec![buffer],
                uploader: Some(uploader),
                ..Inputs::default()
            }
        },
        |frame, frame_graph, resources| {
            if frame == 1 {
                let graph = cleared.take().expect("the technique is replaced once");
                frame_graph.set_technique(technique(resources, graph, &[]));
            }
        },
    )
    .expect("the frames render");

    let first = &frames.frames[0];
    for (x, y) in [(0, 0), (3, 0), (0, 3), (3, 3)] {
        let actual = texel(first, x, y);
        assert!(
            is_near(actual, CLEAR),
            "corner ({x}, {y}) is {actual:?}, not cleared"
        );
    }
    // The texels whose centres are at (±0.25, 0.25) in clip space are
    // inside the triangle, so they're its corners' colours blended. At
    // (0.25, 0.25), the red corner's weight is 0.25, the green's 0.625 and
    // the blue's 0.125, and at (-0.25, 0.25) green and blue swap.
    for (x, y, expected) in [(2, 2, [64, 159, 32, 255]), (1, 2, [64, 32, 159, 255])] {
        let actual = texel(first, x, y);
        assert!(
            is_near(actual, expected),
            "texel ({x}, {y}) is {actual:?}, not {expected:?}, its corners' colours blended"
        );
    }
    assert_eq!(
        frames.frames[1],
        [0, 255, 0, 255].repeat((SIZE * SIZE) as usize)
    );
}

/// A compute pass repeated down a mip chain builds the chain in one
/// technique, loaded from `tests/techniques/mip_chain.toml`: one pass
/// writes mip 0 of a 4 × 4 texture with its texels' coordinates, a
/// repeated pass averages each mip from the one above it, each repetition
/// dispatched for its own mip, and the smallest mip, read back through a
/// fullscreen pass, is the average of mip 0.
#[test]
fn mip_chain_in_graph() {
    let texels = render_frames(
        loaded(fixtures(), "mip_chain.toml"),
        &Recorders::new(),
        1,
        Pacing::WaitForEach,
        |_| Inputs::default(),
        |_, _, _| {},
    )
    .expect("the frame renders")
    .frames
    .pop()
    .expect("a frame is rendered");
    // Mip 0's red runs 0, 85, 170 and 255 across, and its green down, so
    // their average is half, about 128 after rounding at each mip.
    for y in 0..SIZE {
        for x in 0..SIZE {
            let [red, green, blue, alpha] = texel(&texels, x, y);
            assert!(
                red.abs_diff(128) <= 2 && green.abs_diff(128) <= 2 && blue == 0 && alpha == 255,
                "texel ({x}, {y}) is {:?}, the average of mip 0",
                [red, green, blue, alpha]
            );
        }
    }
}

/// A persistent texture keeps its contents from one frame to the next. A
/// technique clears its red to 10 in the first frame, after sampling it to
/// the output, so the texture ends that frame as an attachment. Then a
/// technique with the same texture, which keeps it with its contents, has
/// a raster pass add 1 to its red each frame, by blending, and a fullscreen
/// pass copies it to the output, so frame n reads back 10 + n.
///
/// New memory is often zeroed, so starting from 10 shows the switch kept
/// the texture rather than creating it again, and the new technique
/// expects it sampled at the end of a frame, so the switch hands it over
/// from the attachment the old technique left it as.
#[test]
fn persistent_texture_accumulates() {
    /// A graph whose raster pass renders to the persistent texture
    /// "history", starting as `attachment` says, with the recorder
    /// `recorder`, and that copies it to the output: after the raster pass
    /// if `then_show`, and before it if not, so it ends the frame as an
    /// attachment, and is used the same ways either way.
    fn accumulating(
        attachment: Attachment<[f32; 4]>,
        recorder: &str,
        then_show: bool,
    ) -> GraphDesc {
        let mut graph = GraphDesc::new("accumulate");
        let history = graph.persistent_texture(
            "history",
            TransientTexture::new(FORMAT, TextureSize::Fixed(EXTENT)),
        );
        if !then_show {
            show(&mut graph, history);
        }
        graph
            .raster_pass("accumulate", recorder)
            .colour(history, attachment)
            .side_effects();
        if then_show {
            show(&mut graph, history);
        }
        graph
    }

    let mut recorders = Recorders::new();
    recorders.raster("nothing", |_, (), _| Ok(()));
    recorders.raster("add", |context, (), commands| {
        let add = BlendComponent {
            source: BlendFactor::One,
            destination: BlendFactor::One,
            operation: BlendOp::Add,
        };
        let blend = ColourWrite {
            blend: Some(Blend {
                colour: add,
                alpha: add,
            }),
            ..ColourWrite::default()
        };
        commands.bind_program(context.program("fill colour"));
        commands.set_render_state(
            &RenderState::default()
                .cull(CullMode::None)
                .depth(None)
                .colour(0, blend),
        );
        let one: [f32; 4] = [1.0 / 255.0, 0.0, 0.0, 0.0];
        let bytes: Vec<u8> = one.iter().flat_map(|value| value.to_ne_bytes()).collect();
        commands.push_data(0, &bytes);
        commands.draw(3, 1);
        Ok(())
    });

    let programs = [
        ("fill colour", test_shaders::fill_colour()),
        ("sample texture", test_shaders::sample_texture()),
    ];
    let frames = render_frames(
        built(
            accumulating(
                Attachment::Clear([10.0 / 255.0, 0.0, 0.0, 1.0]),
                "nothing",
                false,
            ),
            &programs,
        ),
        &recorders,
        4,
        Pacing::WaitForEach,
        |_| Inputs::default(),
        |frame, frame_graph, resources| {
            if frame == 1 {
                let graph = accumulating(Attachment::Keep, "add", true);
                frame_graph.set_technique(technique(resources, graph, &programs));
            }
        },
    )
    .expect("the frames render");
    // The first frame shows the texture before it's cleared, so only the
    // frames after are checked.
    for (frame, texels) in frames.frames.iter().enumerate().skip(1) {
        let red = 10 + u8::try_from(frame).expect("there are few frames");
        assert_eq!(
            *texels,
            [red, 0, 0, 255].repeat((SIZE * SIZE) as usize),
            "frame {frame}"
        );
    }
}

/// A graph that fills the transient buffer "texels" with red and blue
/// halves, copies it to the transient texture "image", and samples that to
/// the output, with its recorders. The fill's recorder times its first
/// half in a scope of its own, nested in the pass's.
fn fill_upload_show() -> (GraphDesc, Recorders<()>) {
    let mut graph = GraphDesc::new("fill, upload, show");
    let texels = graph.transient_buffer("texels", BYTES);
    let image = graph.transient_texture(
        "image",
        TransientTexture::new(FORMAT, TextureSize::Output { scale: 1.0 }),
    );
    graph
        .transfer_pass("fill", "fill")
        .write(texels, Access::CopyWrite);
    graph
        .transfer_pass("upload", "upload")
        .read(texels, Access::CopyRead)
        .write(image, Access::CopyWrite);
    show(&mut graph, image);

    let mut recorders = Recorders::new();
    recorders.transfer("fill", |context, (), commands| {
        let texels = context.buffer_address("texels");
        let half = BYTES / 2;
        commands.begin_timing("top half");
        commands.fill_buffer(texels, half, 0xFF00_00FF);
        commands.end_timing();
        commands.fill_buffer(GpuAddress(texels.0 + half), half, 0xFFFF_0000);
        Ok(())
    });
    recorders.transfer("upload", |context, (), commands| {
        commands.copy_buffer_to_texture(
            context.buffer_address("texels"),
            TextureDataLayout::tightly_packed(FORMAT, EXTENT),
            TextureCopy {
                texture: context.texture("image"),
                mip: 0,
                layers: 0..1,
                origin: [0; 3],
                extent: EXTENT,
            },
        );
        Ok(())
    });
    (graph, recorders)
}

/// Frames in flight together each use the graph's transient resources
/// safely: three frames of [`fill_upload_show`] are submitted without
/// waiting between them, so each frame's first uses are ordered after the
/// last frame's, with no validation messages, and the last is read back.
#[test]
fn transients_survive_frames_in_flight() {
    let (graph, recorders) = fill_upload_show();
    let frames = render_frames(
        built(graph, &[("sample texture", test_shaders::sample_texture())]),
        &recorders,
        3,
        Pacing::InFlight,
        |_| Inputs::default(),
        |_, _, _| {},
    )
    .expect("the frames render");
    assert_eq!(frames.frames, [halves()]);
}

/// Every pass of a frame has a GPU time once the frame completes, and
/// the caller reports its submission: after three frames of
/// [`fill_upload_show`], each waited for, the timings are an earlier
/// frame's, one per pass in the order they ran, without the fill's
/// recorder's own nested scope. Each has a duration if the graphics queue
/// writes timestamps, and none if it doesn't.
#[test]
fn pass_timings_are_reported() {
    let (graph, recorders) = fill_upload_show();
    let mut timings = None;
    let mut timestamps = false;
    render_frames(
        built(graph, &[("sample texture", test_shaders::sample_texture())]),
        &recorders,
        3,
        Pacing::WaitForEach,
        |rhi| {
            timestamps = rhi
                .queue(QueueKind::Graphics)
                .timestamp_period_ns()
                .is_some();
            Inputs::default()
        },
        |frame, frame_graph, _| {
            if frame == 0 {
                assert!(frame_graph.timings().is_none(), "no frame has completed");
            }
            if frame == 2 {
                timings = frame_graph.timings().cloned();
            }
        },
    )
    .expect("the frames render");

    let timings = timings.expect("an earlier frame's timings are collected");
    let passes: Vec<_> = timings
        .passes()
        .iter()
        .map(|timing| timing.pass.as_str())
        .collect();
    assert_eq!(passes, ["fill", "upload", "show"]);
    for timing in timings.passes() {
        assert_eq!(
            timing.duration.is_some(),
            timestamps,
            "pass \"{}\" has a duration if and only if the graphics queue writes timestamps",
            timing.pass
        );
    }
}

/// A graph whose four transfer passes each fill a row of the transient
/// buffer "texels" with a colour of their own, red, green, blue and white
/// from the top, and that copies it to a transient texture and samples
/// that to the output, with its recorders, and the output's texels.
fn stripes() -> (GraphDesc, Recorders<()>, Vec<u8>) {
    /// Each row's colour, as its texels' bytes.
    const ROWS: [(&str, u32); 4] = [
        ("red", 0xFF00_00FF),
        ("green", 0xFF00_FF00),
        ("blue", 0xFFFF_0000),
        ("white", 0xFFFF_FFFF),
    ];
    let mut graph = GraphDesc::new("stripes");
    let texels = graph.transient_buffer("texels", BYTES);
    let image = graph.transient_texture(
        "image",
        TransientTexture::new(FORMAT, TextureSize::Output { scale: 1.0 }),
    );
    let mut recorders = Recorders::new();
    let row_bytes = BYTES / u64::from(SIZE);
    for (row, (name, colour)) in (0_u64..).zip(ROWS) {
        graph
            .transfer_pass(name, name)
            .write(texels, Access::CopyWrite);
        recorders.transfer(name, move |context, (), commands| {
            let start = context.buffer_address("texels").0 + row * row_bytes;
            commands.fill_buffer(GpuAddress(start), row_bytes, colour);
            Ok(())
        });
    }
    graph
        .transfer_pass("upload", "upload")
        .read(texels, Access::CopyRead)
        .write(image, Access::CopyWrite);
    recorders.transfer("upload", |context, (), commands| {
        commands.copy_buffer_to_texture(
            context.buffer_address("texels"),
            TextureDataLayout::tightly_packed(FORMAT, EXTENT),
            TextureCopy {
                texture: context.texture("image"),
                mip: 0,
                layers: 0..1,
                origin: [0; 3],
                extent: EXTENT,
            },
        );
        Ok(())
    });
    show(&mut graph, image);
    let expected = ROWS
        .iter()
        .flat_map(|&(_, colour)| colour.to_le_bytes().repeat(SIZE as usize))
        .collect();
    (graph, recorders, expected)
}

/// The same frame renders the same whether its passes are recorded and
/// translated in turn on [`SerialPool`] or in parallel on a `rayon` pool, with
/// every list in a unit of its own there, so units are translated in
/// parallel too.
#[test]
fn parallel_recording_matches_serial() {
    let (graph, recorders, expected) = stripes();
    let programs = [("sample texture", test_shaders::sample_texture())];
    let serial = render(graph.clone(), &programs, &recorders, 2).expect("the frames render");
    let parallel = render_with(graph, &programs, &recorders, 2, |_| Inputs {
        workers: Some(Box::new(Rayon::new())),
        unit_commands: Some(1),
        ..Inputs::default()
    })
    .expect("the frames render");
    assert_eq!(serial, expected);
    assert_eq!(parallel, serial);
}

/// Coalescing passes' lists into translation units changes nothing they
/// render, nor their timings: the same frames render the same with every
/// list in a unit of its own, with the default threshold, and with each
/// batch in one unit, and each reports every pass's time. A unit is a
/// command buffer, so the frame's command buffers show the threshold took
/// effect: many with a unit per list, and one with a unit per batch.
#[test]
fn coalescing_renders_the_same() {
    let (graph, recorders, expected) = stripes();
    let programs = [("sample texture", test_shaders::sample_texture())];
    let mut command_buffers = Vec::new();
    for unit_commands in [Some(1), None, Some(usize::MAX)] {
        let mut timings = None;
        let frames = render_frames(
            built(graph.clone(), &programs),
            &recorders,
            3,
            Pacing::WaitForEach,
            |_| Inputs {
                unit_commands,
                ..Inputs::default()
            },
            |frame, frame_graph, _| {
                if frame == 2 {
                    timings = frame_graph.timings().cloned();
                }
            },
        )
        .expect("the frames render");
        assert_eq!(
            frames.frames.last(),
            Some(&expected),
            "with units of {unit_commands:?} commands"
        );
        let timings = timings.expect("an earlier frame's timings are collected");
        let passes: Vec<_> = timings
            .passes()
            .iter()
            .map(|timing| timing.pass.as_str())
            .collect();
        assert_eq!(
            passes,
            ["red", "green", "blue", "white", "upload", "show"],
            "with units of {unit_commands:?} commands"
        );
        command_buffers.push(frames.command_buffers[2]);
    }
    // Six passes' lists, and the end of the frame's, in a unit each, then
    // all in one, which the default threshold also gives lists this small.
    assert_eq!(command_buffers, [7, 1, 1]);
}
