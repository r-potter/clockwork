//! T1 tests of executing frames on a device. They need a driver, so
//! `cargo xtask check` skips them by this module's name, and
//! `cargo xtask check --gpu` runs them.
//!
//! Each runs in a [`TestSession`], with validation required, so a missing
//! or wrong barrier, or anything else a backend logs, fails the test.

use std::sync::Arc;

use clockwork_diagnostics::capture::TestSession;
use clockwork_rhi::test_support::backend_options;
use clockwork_rhi::{
    Access, Barrier, BufferDesc, BufferUsage, CommandList, Extent2d, Extent3d, Format, GraphicsApi,
    MemoryLocation, QueueKind, RhiError, SubmitDesc, TextureCopy, TextureDataLayout, TextureDesc,
    TextureDimension, TextureUsage, create,
};

use crate::{
    Attachment, ExecuteError, Frame, FrameGraph, GraphDesc, OUTPUT, OutputDesc, Recorders, Serial,
    Technique,
};

/// The output's width and height, in texels.
const SIZE: u32 = 4;

/// The output's format.
const FORMAT: Format = Format::Rgba8Unorm;

/// The output's size.
const EXTENT: Extent3d = Extent3d::new_2d(SIZE, SIZE);

/// How many bytes the output's texels take, tightly packed.
const BYTES: u64 = (SIZE * SIZE * 4) as u64;

/// Renders `frames` frames of `graph` with `recorders` to a 4 × 4 RGBA8
/// output, created for it, waiting for each, and returns the output's
/// texels after the last, or the error of the first frame that fails.
/// Everything it creates is destroyed either way.
fn render(
    graph: GraphDesc,
    recorders: &Recorders<()>,
    frames: usize,
) -> Result<Vec<u8>, ExecuteError> {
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
    let output_desc = OutputDesc {
        format: FORMAT,
        extent: Extent2d {
            width: SIZE,
            height: SIZE,
        },
        before: Access::None.into(),
        after: Access::CopyRead.into(),
    };

    let queues = QueueKind::ALL.map(|kind| Arc::clone(rhi.queue(kind)));
    let mut frame_graph = FrameGraph::new(Arc::clone(&resources), queues, "test");
    frame_graph.set_technique(
        Technique::new(graph, Vec::new(), &resources).expect("the technique is created"),
    );
    let mut failed = None;
    for frame in 0..frames {
        let transient = resources.begin_transient_frame();
        let executed = frame_graph.execute(
            &Frame {
                output,
                transient: &transient,
            },
            &output_desc,
            recorders,
            &(),
            &Serial,
        );
        let batch = match executed {
            Ok(batch) => batch,
            Err(error) => {
                resources.end_transient_frame(transient);
                failed = Some(error);
                break;
            }
        };
        let mut list = CommandList::new("read back");
        if frame + 1 == frames {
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
        }
        let mut command_buffers = batch.command_buffers;
        command_buffers.push(graphics.translate_lists(&[&list]).expect("it translates"));
        let done = graphics
            .submit(SubmitDesc {
                command_buffers,
                wait_for: &batch.wait_for,
            })
            .expect("the frame is submitted");
        resources.end_transient_frame(transient);
        graphics.wait(done).expect("the frame finishes");
    }

    let texels = match failed {
        Some(error) => Err(error),
        None => {
            let mut texels = vec![0; BYTES as usize];
            resources
                .read_buffer(readback, 0, &mut texels)
                .expect("the texels are read");
            Ok(texels)
        }
    };
    drop(frame_graph);
    resources.destroy_buffer(readback);
    resources.destroy_texture(output);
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

    let texels = render(graph, &recorders, 2).expect("the frames render");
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

    let texels = render(graph, &recorders, 1).expect("the frame renders");
    assert_eq!(texels, [0, 255, 0, 255].repeat((SIZE * SIZE) as usize));
}

/// A recorder's error is returned from `execute`, and no frame runs.
#[test]
fn a_recorders_error_is_returned() {
    let mut recorders = Recorders::new();
    recorders.transfer("fill", |_, (), _| Err(RhiError::DeviceLost));

    let error = render(one_transfer_pass(), &recorders, 1).unwrap_err();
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
    let _ = render(one_transfer_pass(), &Recorders::new(), 1);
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
    let _ = render(one_transfer_pass(), &recorders, 1);
}
