//! Benchmarks of recording the scene technique's draws (design 0005,
//! "Performance", R15), measured through the public API, as callers pay
//! for it: executing a frame of [`DRAWS`] instances through the frame
//! graph with the renderer's recorders, on one thread, beside a frame with
//! none, and the allocations a frame makes in steady state.
//!
//! The design asks for the forward recorder alone, with fake resources, as
//! the frame graph's executing benchmark does. But that benchmark runs on
//! a backend too, since the frame graph's fake resources, and the pass
//! contexts recorders are given, are private to it. So this one executes
//! the whole technique, on a headless backend: the prepass's draws, the
//! forward pass's, and the tone mapping pass, and the RHI's translation of
//! them all. Its time is an upper bound on the forward recorder's, and
//! the frame with no draws gives what the technique costs without them.
//!
//! The backend is created without validation, since the validation layers
//! would time themselves rather than the recorders. It's created in a
//! [`TestSession`], as the T1 tests' backends are, so a warning or error
//! it logs fails the run when the session ends.
//!
//! Each frame is prepared, and waited for, outside the time, so every
//! frame starts from the same state.
//!
//! Run them with `cargo bench -p clockwork-renderer -- record`. They need
//! a GPU.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use clockwork_assets::AssetPath;
use clockwork_diagnostics::capture::TestSession;
use clockwork_frame_graph::{
    Assets, Frame, FrameGraph, OutputDesc, Recorders, SerialPool, Technique,
};
use clockwork_renderer::{
    Aabb, CameraView, Input, Instance, Lens, Light, LightKind, MaterialId, MeshData, MeshId,
    RenderAssets, RenderAssetsBuilder, RenderSnapshot, SceneFrame, SurfaceMaterial, TECHNIQUE,
    recorders,
};
use clockwork_rhi::{
    Access, BackendOptions, Barrier, CommandList, Extent2d, Extent3d, Format, GraphicsApi, Queue,
    QueueKind, RenderHardwareInterface, SubmitDesc, Texture, TextureDesc, TextureDimension,
    TextureUsage, Upload, Uploader, Validation, create,
};
use criterion::Criterion;
use glam::{Mat4, Vec2, Vec3};

/// How many instances a benchmarked frame draws, about as many as
/// Sponza's draws, which design 0005's budget is for.
const DRAWS: usize = 1000;

/// How many meshes the instances share, so the recorders bind index
/// buffers as often as a scene's would.
const MESHES: usize = 16;

/// How many materials the instances share.
const MATERIALS: usize = 32;

/// The output's size. Recording doesn't depend on it, so it's small, to
/// keep the GPU's share of each frame, which is waited for, short.
const OUTPUT: Extent2d = Extent2d {
    width: 64,
    height: 64,
};

/// The output's format.
const FORMAT: Format = Format::Rgba8Srgb;

/// Counts the allocations the process makes, so a benchmark can count a
/// frame's.
struct Counting;

/// How many allocations have been made since the process started.
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Every method forwards to `System`, which upholds `GlobalAlloc`'s
// contract, after counting.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: The caller upholds `alloc`'s contract, which `System`'s
        // has too.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: As above, for `dealloc`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: As above, for `realloc`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

/// The allocator, which counts.
#[global_allocator]
static GLOBAL: Counting = Counting;

/// A box from -`half` to `half` on each axis, as six quads facing out,
/// each wound counter-clockwise seen from outside.
fn add_cube(builder: &mut RenderAssetsBuilder, uploader: &mut Uploader, half: f32) -> MeshId {
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();
    for normal in [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::Z,
        Vec3::NEG_Z,
    ] {
        let (u, v) = normal.any_orthonormal_pair();
        let base = positions.len() as u32;
        for (corner, uv) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
            .into_iter()
            .zip([
                Vec2::new(0.0, 1.0),
                Vec2::ONE,
                Vec2::new(1.0, 0.0),
                Vec2::ZERO,
            ])
        {
            positions.push((normal + u * corner.0 + v * corner.1) * half);
            normals.push(normal);
            uvs.push(uv);
        }
        indices.extend([0, 1, 2, 0, 2, 3].map(|index| base + index));
    }
    builder
        .add_mesh(
            &MeshData {
                label: "cube",
                bounds: Aabb::from_points(positions.iter().copied()).unwrap(),
                positions: &positions,
                normals: &normals,
                tangents: None,
                uvs: [Some(&uvs), None],
                colors: None,
                indices: &indices,
            },
            uploader,
        )
        .expect("the mesh is added")
}

/// The `index`th of [`MATERIALS`] materials: mostly opaque, with every
/// eighth masked and every eighth blended, as a scene's foliage and glass
/// would be, so the draws sort into all three of the recorders' lists.
fn material(index: usize) -> SurfaceMaterial {
    let shade = index as f32 / MATERIALS as f32;
    let mut material = SurfaceMaterial {
        diffuse_color: Input::constant(Vec3::new(shade, 0.5, 1.0 - shade)),
        roughness: Input::constant(0.2 + 0.6 * shade),
        ..SurfaceMaterial::default()
    };
    match index % 8 {
        3 => {
            material.opacity = Input::constant(0.8);
            material.opacity_threshold = 0.5;
        }
        7 => material.opacity = Input::constant(0.5),
        _ => {}
    }
    material
}

/// [`MESHES`] meshes and [`MATERIALS`] materials, built on `rhi`, and the
/// upload of them.
fn build_assets(
    rhi: &dyn RenderHardwareInterface,
) -> (RenderAssets, Vec<MeshId>, Vec<MaterialId>, Upload) {
    let mut uploader = Uploader::new(
        Arc::clone(rhi.resources()),
        Arc::clone(rhi.queue(QueueKind::Transfer)),
        Arc::clone(rhi.queue(QueueKind::Graphics)),
        "assets",
    );
    let mut builder = RenderAssetsBuilder::new(Arc::clone(rhi.resources()));
    let meshes = (0..MESHES)
        .map(|index| add_cube(&mut builder, &mut uploader, 0.02 + 0.002 * index as f32))
        .collect();
    let materials = (0..MATERIALS)
        .map(|index| builder.add_material(&material(index)))
        .collect();
    let assets = builder.finish(&mut uploader).expect("the assets are built");
    let upload = uploader.flush().expect("the assets are uploaded");
    (assets, meshes, materials, upload)
}

/// A snapshot of `draws` instances in a grid in front of the camera, of
/// `meshes` and `materials` in turn, every fifth double-sided and every
/// seventh mirrored, so the recorders change state as a scene's would,
/// lit by a sun and a point light.
fn snapshot(draws: usize, meshes: &[MeshId], materials: &[MaterialId]) -> RenderSnapshot {
    let side = (DRAWS as f32).sqrt().ceil() as usize;
    let instances = (0..draws)
        .map(|index| {
            let position = Vec3::new(
                (index % side) as f32 / side as f32 * 1.8 - 0.9,
                (index / side) as f32 / side as f32 * 1.8 - 0.9,
                (index % 13) as f32 * -0.1,
            );
            let mirror = if index % 7 == 0 { -1.0 } else { 1.0 };
            Instance {
                mesh: meshes[index % meshes.len()],
                material: materials[index * 5 % materials.len()],
                transform: Mat4::from_translation(position)
                    * Mat4::from_scale(Vec3::new(mirror, 1.0, 1.0))
                    * Mat4::from_rotation_y(index as f32),
                double_sided: index % 5 == 0,
            }
        })
        .collect();
    RenderSnapshot {
        camera: CameraView {
            transform: Mat4::from_translation(Vec3::new(0.0, 0.0, 5.0)),
            lens: Lens {
                vertical_aperture: 20.0,
                projection: clockwork_renderer::Projection::Orthographic,
                clipping_range: (0.1, 100.0),
                ..Lens::default()
            },
        },
        instances,
        lights: vec![
            Light {
                kind: LightKind::Directional { illuminance: 10.0 },
                colour: Vec3::ONE,
                transform: Mat4::from_rotation_x(-0.8),
            },
            Light {
                kind: LightKind::Point {
                    intensity: 4.0,
                    range: Some(3.0),
                },
                colour: Vec3::ONE,
                transform: Mat4::from_translation(Vec3::new(0.3, 0.2, 1.0)),
            },
        ],
        ev100: 2.0,
        ..RenderSnapshot::default()
    }
}

/// What every benchmark is given.
struct Context {
    /// The frame graph, running the scene technique.
    frame_graph: FrameGraph,
    /// The renderer's recorders.
    recorders: Recorders<SceneFrame>,
    /// The frame's prepared draws, reused from frame to frame, as the
    /// application reuses them.
    frame: SceneFrame,
    /// The meshes and materials drawn.
    assets: RenderAssets,
    /// The texture frames render to.
    output: Texture,
    /// The backend.
    rhi: Box<dyn RenderHardwareInterface>,
}

impl Context {
    /// The graphics queue.
    fn graphics(&self) -> &Arc<dyn Queue> {
        self.rhi.queue(QueueKind::Graphics)
    }

    /// Prepares `snapshot`, acquiring `uploads`, then executes a frame of
    /// it, submits it, and waits for it. Returns the time `execute` took,
    /// and how many allocations it made.
    fn frame(&mut self, snapshot: &RenderSnapshot, uploads: &[Upload]) -> (Duration, usize) {
        let resources = Arc::clone(self.rhi.resources());
        let transient = resources.begin_transient_frame();
        self.frame
            .prepare(&self.assets, snapshot, &transient, OUTPUT)
            .expect("the frame is prepared");
        let output = OutputDesc {
            format: FORMAT,
            extent: OUTPUT,
            before: Access::CopyRead.into(),
            after: Access::CopyRead.into(),
        };
        let allocations = ALLOCATIONS.load(Ordering::Relaxed);
        let start = Instant::now();
        let batch = self
            .frame_graph
            .execute(
                &Frame {
                    output: self.output,
                    imports: &[],
                    uploads,
                    transient: &transient,
                },
                &output,
                &self.recorders,
                &self.frame,
                &SerialPool,
            )
            .expect("the frame executes");
        let elapsed = start.elapsed();
        let allocations = ALLOCATIONS.load(Ordering::Relaxed) - allocations;
        let done = self
            .graphics()
            .submit(SubmitDesc {
                command_buffers: batch.command_buffers,
                wait_for: &batch.wait_for,
            })
            .expect("the frame is submitted");
        self.frame_graph.submitted(done);
        resources.end_transient_frame(transient);
        self.graphics().wait(done).expect("the frame finishes");
        (elapsed, allocations)
    }
}

/// Benchmarks executing frames of `snapshot`, as `name`.
fn bench_record(
    criterion: &mut Criterion,
    context: &mut Context,
    name: &str,
    snapshot: &RenderSnapshot,
) {
    criterion.bench_function(name, |bencher| {
        bencher.iter_custom(|iters| {
            (0..iters)
                .map(|_| black_box(context.frame(snapshot, &[]).0))
                .sum()
        });
    });
}

/// Prints how many allocations `execute` makes for a frame of `snapshot`
/// in steady state, after a few frames, as `name`.
fn count_allocations(context: &mut Context, name: &str, snapshot: &RenderSnapshot) {
    for _ in 0..4 {
        context.frame(snapshot, &[]);
    }
    let (_, allocations) = context.frame(snapshot, &[]);
    println!("{name}: {allocations} allocations in execute");
}

/// Creates the backend, the technique, the assets and the output, then
/// runs every benchmark.
fn main() {
    let session = TestSession::new();
    let options = BackendOptions {
        session: session.id(),
        device_filter: None,
        validation: Validation::Off,
    };
    let rhi = create(GraphicsApi::Vulkan, None, &options).expect("the backend is created");
    let resources = Arc::clone(rhi.resources());
    let technique = Technique::load(
        &AssetPath::new(TECHNIQUE).expect("the technique's path is valid"),
        &Assets::new(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets")),
        &resources,
        &SerialPool,
    )
    .unwrap_or_else(|error| panic!("the technique doesn't load:\n{error}"));
    let queues = QueueKind::ALL.map(|kind| Arc::clone(rhi.queue(kind)));
    let mut frame_graph = FrameGraph::new(Arc::clone(&resources), queues, "benchmark");
    frame_graph.set_technique(technique);
    let (assets, meshes, materials, upload) = build_assets(&*rhi);
    let output = resources
        .create_texture(&TextureDesc {
            label: "output",
            dimension: TextureDimension::D2,
            format: FORMAT,
            extent: Extent3d::new_2d(OUTPUT.width, OUTPUT.height),
            mip_levels: 1,
            array_layers: 1,
            usage: TextureUsage::COLOUR_ATTACHMENT | TextureUsage::COPY_SOURCE,
        })
        .expect("the output is created");
    let mut context = Context {
        frame_graph,
        recorders: recorders(),
        frame: SceneFrame::default(),
        assets,
        output,
        rhi,
    };
    // Every frame finds the output where the last left it.
    let mut prepare = CommandList::new("prepare the output");
    prepare.barrier(&[Barrier::texture(output, Access::None, Access::CopyRead)]);
    let graphics = context.graphics();
    let prepared = graphics
        .submit(SubmitDesc::new(vec![
            graphics
                .translate_lists(&[&prepare])
                .expect("it translates"),
        ]))
        .expect("the output is prepared");
    graphics.wait(prepared).expect("the output is prepared");

    let full = snapshot(DRAWS, &meshes, &materials);
    let empty = snapshot(0, &meshes, &materials);
    // The first frame acquires the assets' upload, so later frames don't.
    context.frame(&full, &[upload]);
    count_allocations(&mut context, "record/no draws", &empty);
    count_allocations(&mut context, "record/1000 draws", &full);
    let mut criterion = Criterion::default().configure_from_args();
    bench_record(&mut criterion, &mut context, "record/no draws", &empty);
    bench_record(&mut criterion, &mut context, "record/1000 draws", &full);
    criterion.final_summary();
    resources.destroy_texture(output);
}
