//! The triangle: a placeholder for the renderer, drawn through the frame
//! graph by the technique `assets/techniques/triangle.toml` (design 0003,
//! R16). `0005-scene-rendering`'s renderer replaces it.
//!
//! It draws three vertices from a GPU-only vertex buffer, filled through an
//! [`Uploader`], which its shader reads through the buffer's address in
//! push data, so every frame exercises device addresses and the uploader.
//! The technique draws it into a scene texture, then copies that to the
//! output, and the graph derives every barrier. The triangle only records
//! its draw, in [`record`].

use std::mem::size_of;
use std::sync::Arc;

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use clockwork_frame_graph::{PassContext, RasterCommands, Recorders};
use clockwork_rhi::{
    Access, Buffer, BufferDesc, BufferUsage, CullMode, GpuResources, MemoryLocation, QueueKind,
    RenderHardwareInterface, RenderState, RhiResult, Upload, Uploader,
};
use glam::Vec4;

/// The technique that draws the triangle, in the assets directory.
pub(crate) const TECHNIQUE: &str = "techniques/triangle.toml";

/// One corner of the triangle, as `Vertex` in the shader lays it out.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct Vertex {
    /// Clip-space position. Vulkan's clip space has +Y pointing down.
    position: Vec4,
    /// Linear RGBA colour, interpolated across the triangle.
    colour: Vec4,
}

// Two `float4`s, as the shader's `Vertex` is.
const _: () = assert!(size_of::<Vertex>() == 32);

/// The shader's push data, as `PushData` in the shader lays it out.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct PushData {
    /// The address of the three vertices.
    vertices: u64,
}

// One pointer, as the shader's `PushData` is.
const _: () = assert!(size_of::<PushData>() == 8);

/// The corners: red at the top, then green and blue at the bottom right and
/// bottom left.
const VERTICES: [Vertex; 3] = [
    Vertex {
        position: Vec4::new(0.0, -0.5, 0.0, 1.0),
        colour: Vec4::new(1.0, 0.0, 0.0, 1.0),
    },
    Vertex {
        position: Vec4::new(0.5, 0.5, 0.0, 1.0),
        colour: Vec4::new(0.0, 1.0, 0.0, 1.0),
    },
    Vertex {
        position: Vec4::new(-0.5, 0.5, 0.0, 1.0),
        colour: Vec4::new(0.0, 0.0, 1.0, 1.0),
    },
];

/// The triangle's vertex buffer, destroyed when it's dropped.
#[derive(Debug)]
pub(crate) struct Triangle {
    /// Where the vertex buffer was created.
    resources: Arc<dyn GpuResources>,
    /// The three vertices, in GPU-only memory.
    vertices: Buffer,
    /// The vertices' upload, until the first frame takes it.
    upload: Option<Upload>,
}

impl Triangle {
    /// Creates the triangle's vertex buffer on `rhi`, and starts uploading
    /// the vertices on its transfer queue.
    ///
    /// # Errors
    ///
    /// Returns an error if the buffer can't be created, or the upload
    /// fails.
    pub(crate) fn new(rhi: &dyn RenderHardwareInterface) -> Result<Self> {
        let resources = Arc::clone(rhi.resources());
        let bytes = bytemuck::bytes_of(&VERTICES);
        let vertices = resources.create_buffer(&BufferDesc {
            label: "triangle vertices",
            size: bytes.len() as u64,
            usage: BufferUsage::STORAGE,
            location: MemoryLocation::Device,
        })?;
        // Destroys the buffer if the upload fails.
        let mut triangle = Self {
            resources: Arc::clone(&resources),
            vertices,
            upload: None,
        };
        let mut uploader = Uploader::new(
            resources,
            Arc::clone(rhi.queue(QueueKind::Transfer)),
            Arc::clone(rhi.queue(QueueKind::Graphics)),
            "triangle",
        );
        uploader.upload_buffer(vertices, 0, bytes, Access::VertexShaderRead)?;
        triangle.upload = Some(uploader.flush()?);
        Ok(triangle)
    }

    /// The vertices' upload, for the first frame to acquire and wait for.
    /// Later calls return `None`.
    pub(crate) fn take_upload(&mut self) -> Option<Upload> {
        self.upload.take()
    }

    /// The push data the shader reads the vertices through.
    fn push_data(&self) -> PushData {
        PushData {
            vertices: self.resources.buffer_address(self.vertices).0,
        }
    }
}

impl Drop for Triangle {
    fn drop(&mut self) {
        self.resources.destroy_buffer(self.vertices);
    }
}

/// The recorders of the technique's passes the graph doesn't record
/// itself: the triangle's draw, which reads the frame's [`Triangle`].
pub(crate) fn recorders() -> Recorders<Triangle> {
    let mut recorders = Recorders::new();
    recorders.raster("triangle", record);
    recorders
}

/// Records the triangle's draw, in the pass `pass`, into `commands`. The
/// graph has begun the render pass, which clears the scene, and set the
/// viewport and scissor to cover it.
///
/// The vertices are read through their address, which the pass doesn't
/// declare: the first frame acquires their upload, and nothing writes them
/// after, so they need no barriers (design 0003, "Recorders").
///
/// # Errors
///
/// None: it returns a result because every recorder does.
fn record(
    pass: &PassContext<'_>,
    triangle: &Triangle,
    commands: &mut RasterCommands<'_>,
) -> RhiResult<()> {
    commands.bind_program(pass.program("triangle"));
    // The corners are clockwise on screen, which the default state would
    // cull as a back face, so culling is off. There's no depth attachment,
    // so there's no depth test either.
    commands.set_render_state(&RenderState::default().cull(CullMode::None).depth(None));
    commands.push_data(0, bytemuck::bytes_of(&triangle.push_data()));
    commands.draw(3, 1);
    Ok(())
}

#[cfg(test)]
mod gpu_tests {
    //! T1 tests of the triangle, on a headless backend.

    use std::path::Path;

    use clockwork_assets::AssetPath;
    use clockwork_diagnostics::capture::TestSession;
    use clockwork_frame_graph::{Assets, Frame, FrameGraph, OutputDesc, SerialPool, Technique};
    use clockwork_rhi::test_support::backend_options;
    use clockwork_rhi::{
        Barrier, CommandList, Extent2d, Extent3d, Format, GraphicsApi, SubmitDesc, TextureCopy,
        TextureDataLayout, TextureDesc, TextureDimension, TextureUsage,
    };

    use super::*;

    /// The offscreen output's width and height, in pixels. Odd, so the
    /// centre pixel's centre is at the centre of clip space.
    const SIZE: u32 = 63;

    /// The colour the technique clears its scene to, as linear RGBA.
    const CLEAR_COLOUR: [f32; 4] = [0.02, 0.05, 0.1, 1.0];

    /// The triangle renders through its technique, loaded from the source
    /// tree's `assets/` as the application loads it, to an offscreen
    /// output: the centre pixel is its corners' colours blended, and a
    /// corner pixel is the clear colour.
    #[test]
    fn triangle_renders_offscreen() {
        let session = TestSession::new();
        let rhi = clockwork_rhi::create(GraphicsApi::Vulkan, None, &backend_options(&session))
            .expect("failed to create a headless Vulkan backend");
        let resources = Arc::clone(rhi.resources());
        let graphics = Arc::clone(rhi.queue(QueueKind::Graphics));
        let mut triangle = Triangle::new(&*rhi).unwrap();
        let assets = Assets::new(Path::new(env!("CARGO_MANIFEST_DIR")).join("assets"));
        let path = AssetPath::new(TECHNIQUE).expect("the technique's path is valid");
        let technique = Technique::load(&path, &assets, &resources, &SerialPool)
            .unwrap_or_else(|error| panic!("the technique doesn't load:\n{error}"));
        let queues = QueueKind::ALL.map(|kind| Arc::clone(rhi.queue(kind)));
        let mut frame_graph = FrameGraph::new(Arc::clone(&resources), queues, "triangle");
        frame_graph.set_technique(technique);

        let extent = Extent3d::new_2d(SIZE, SIZE);
        let output = resources
            .create_texture(&TextureDesc {
                label: "offscreen",
                dimension: TextureDimension::D2,
                format: Format::Rgba8Unorm,
                extent,
                mip_levels: 1,
                array_layers: 1,
                usage: TextureUsage::COLOUR_ATTACHMENT | TextureUsage::COPY_SOURCE,
            })
            .unwrap();
        let layout = TextureDataLayout::tightly_packed(Format::Rgba8Unorm, extent);
        let readback = resources
            .create_buffer(&BufferDesc {
                label: "readback",
                size: u64::from(layout.bytes_per_row * SIZE),
                usage: BufferUsage::COPIES,
                location: MemoryLocation::Readback,
            })
            .unwrap();

        let uploads: Vec<_> = triangle.take_upload().into_iter().collect();
        assert_eq!(uploads.len(), 1, "the first frame acquires the upload");
        let transient = resources.begin_transient_frame();
        let batch = frame_graph
            .execute(
                &Frame {
                    output,
                    imports: &[],
                    uploads: &uploads,
                    transient: &transient,
                },
                &OutputDesc {
                    format: Format::Rgba8Unorm,
                    extent: Extent2d {
                        width: SIZE,
                        height: SIZE,
                    },
                    before: Access::None.into(),
                    after: Access::CopyRead.into(),
                },
                &recorders(),
                &triangle,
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

        let mut pixels = vec![0; (layout.bytes_per_row * SIZE) as usize];
        resources.read_buffer(readback, 0, &mut pixels).unwrap();
        let pixel = |x: u32, y: u32| {
            let start = (y * layout.bytes_per_row + x * 4) as usize;
            <[u8; 4]>::try_from(&pixels[start..start + 4]).unwrap()
        };
        // The centre is half way down from the top corner to the middle of
        // the bottom edge, so it's half the top's colour and a quarter of
        // each bottom corner's.
        let centre = [0.5, 0.25, 0.25, 1.0];
        assert_close(pixel(SIZE / 2, SIZE / 2), centre, 1, "the centre");
        assert_close(pixel(0, 0), CLEAR_COLOUR, 1, "a corner");

        drop(frame_graph);
        resources.destroy_buffer(readback);
        resources.destroy_texture(output);
    }

    /// Asserts that every channel of `actual`, a `Rgba8Unorm` pixel, is
    /// within `tolerance` of `expected`'s.
    fn assert_close(actual: [u8; 4], expected: [f32; 4], tolerance: u8, what: &str) {
        let expected = expected.map(|channel| (channel * 255.0).round() as u8);
        let close = actual
            .iter()
            .zip(expected)
            .all(|(&actual, expected)| actual.abs_diff(expected) <= tolerance);
        assert!(
            close,
            "{what} is {actual:?}, but should be about {expected:?}"
        );
    }
}
