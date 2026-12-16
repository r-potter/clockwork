//! T1 tests of the scene technique (design 0005, "Test plan"), loaded from
//! `assets/techniques/scene.toml`, on a headless backend: scenes rendered
//! through it and the renderer's recorders, whose texels are compared with
//! the CPU reference's.
//!
//! Each scene is seen by an orthographic camera at +Z looking down -Z, 2
//! metres high, so a texel's world position and direction to the viewer
//! are known, and quads facing it fill the frame or a known part of it.

use std::path::Path;
use std::sync::Arc;

use clockwork_assets::AssetPath;
use clockwork_diagnostics::capture::TestSession;
use clockwork_frame_graph::{Assets, Frame, FrameGraph, OutputDesc, SerialPool, Technique};
use clockwork_rhi::{
    Access, Barrier, BufferDesc, BufferUsage, CommandList, Extent2d, Extent3d, Format,
    MemoryLocation, QueueKind, RenderHardwareInterface, SubmitDesc, TextureCopy, TextureDataLayout,
    TextureDesc, TextureDimension, TextureUsage, Upload,
};
use glam::{Mat4, Quat, Vec2, Vec3};

use super::{backend, uploader};
use crate::reference::{self, SurfacePoint, ToneCurve, View};
use crate::{
    Aabb, CameraView, Input, Instance, Lens, Light, LightKind, MaterialId, MeshData, MeshId,
    Projection, RenderAssets, RenderAssetsBuilder, RenderSnapshot, SceneFrame, SurfaceMaterial,
    exposure_scale, recorders,
};

/// The output's width and height, in texels.
const SIZE: u32 = 64;

/// How far an output texel may be from the reference's, in 8-bit sRGB
/// steps: the HDR target's half floats, and the GPU's approximate
/// transcendental functions, move a texel by a fraction of a step.
const TOLERANCE: u8 = 2;

/// The orthographic camera every test sees through: at z = 5, looking down
/// -Z, seeing 2 metres in each direction from -1 to 1.
fn camera() -> CameraView {
    CameraView {
        transform: Mat4::from_translation(Vec3::new(0.0, 0.0, 5.0)),
        lens: Lens {
            projection: Projection::Orthographic,
            vertical_aperture: 20.0,
            clipping_range: (0.1, 100.0),
            ..Lens::default()
        },
    }
}

/// The world position, on the plane z = `z`, at the centre of the output
/// texel at column `x` and row `y`, counting rows down from the top.
fn texel_position(x: u32, y: u32, z: f32) -> Vec3 {
    let scale = 2.0 / SIZE as f32;
    Vec3::new(
        -1.0 + (x as f32 + 0.5) * scale,
        1.0 - (y as f32 + 0.5) * scale,
        z,
    )
}

/// The technique at `path`, in the source tree's `assets/`, loaded on
/// `rhi` as the application loads it.
///
/// # Panics
///
/// Panics if it doesn't load, with the technique's errors.
fn load_technique(rhi: &dyn RenderHardwareInterface, path: &str) -> Technique {
    let assets = Assets::new(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets"));
    let path = AssetPath::new(path).expect("the technique's path is valid");
    Technique::load(&path, &assets, rhi.resources(), &SerialPool)
        .unwrap_or_else(|error| panic!("the technique doesn't load:\n{error}"))
}

/// The scene technique loads: its shaders compile, the backend creates
/// its programs without a validation message, and its passes name only
/// the programs and textures it declares (design 0005, R7).
#[test]
fn scene_technique_loads() {
    let session = TestSession::new();
    let rhi = backend(&session);
    load_technique(&*rhi, crate::TECHNIQUE);
}

/// The headless backend and a frame graph running the scene technique,
/// loaded from the source tree's `assets/`, as the application loads it.
struct SceneRenderer {
    /// The frame graph, which runs the technique.
    frame_graph: FrameGraph,
    /// The backend.
    rhi: Box<dyn RenderHardwareInterface>,
    /// The test session, which fails the test on any warning the backend
    /// logs. Declared last, so it outlives the backend.
    _session: TestSession,
}

impl SceneRenderer {
    /// A backend running the technique at `technique`, in the assets
    /// directory.
    fn new(technique: &str) -> Self {
        let session = TestSession::new();
        let rhi = backend(&session);
        let technique = load_technique(&*rhi, technique);
        let resources = Arc::clone(rhi.resources());
        let queues = QueueKind::ALL.map(|kind| Arc::clone(rhi.queue(kind)));
        let mut frame_graph = FrameGraph::new(resources, queues, "scene");
        frame_graph.set_technique(technique);
        Self {
            frame_graph,
            rhi,
            _session: session,
        }
    }

    /// The backend.
    fn rhi(&self) -> &dyn RenderHardwareInterface {
        &*self.rhi
    }

    /// Renders `snapshot` of `assets` into a `SIZE` by `SIZE` `Rgba8Srgb`
    /// output, acquiring `uploads` first, and returns its texels' red,
    /// green and blue, row by row from the top.
    fn render(
        &mut self,
        assets: &RenderAssets,
        uploads: &[Upload],
        snapshot: &RenderSnapshot,
    ) -> Vec<[u8; 3]> {
        let resources = Arc::clone(self.rhi.resources());
        let graphics = Arc::clone(self.rhi.queue(QueueKind::Graphics));
        let format = Format::Rgba8Srgb;
        let extent = Extent3d::new_2d(SIZE, SIZE);
        let output = resources
            .create_texture(&TextureDesc {
                label: "scene output",
                dimension: TextureDimension::D2,
                format,
                extent,
                mip_levels: 1,
                array_layers: 1,
                usage: TextureUsage::COLOUR_ATTACHMENT | TextureUsage::COPY_SOURCE,
            })
            .unwrap();
        let layout = TextureDataLayout::tightly_packed(format, extent);
        let size = u64::from(layout.bytes_per_row * SIZE);
        let readback = resources
            .create_buffer(&BufferDesc {
                label: "readback",
                size,
                usage: BufferUsage::COPIES,
                location: MemoryLocation::Readback,
            })
            .unwrap();
        let output_extent = Extent2d {
            width: SIZE,
            height: SIZE,
        };
        let transient = resources.begin_transient_frame();
        let mut frame = SceneFrame::default();
        frame
            .prepare(assets, snapshot, &transient, output_extent)
            .unwrap();
        let batch = self
            .frame_graph
            .execute(
                &Frame {
                    output,
                    imports: &[],
                    uploads,
                    transient: &transient,
                },
                &OutputDesc {
                    format,
                    extent: output_extent,
                    before: Access::None.into(),
                    after: Access::CopyRead.into(),
                },
                &recorders(),
                &frame,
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
        self.frame_graph.submitted(done);
        resources.end_transient_frame(transient);
        graphics.wait(done).unwrap();
        let mut texels = vec![0; size as usize];
        resources.read_buffer(readback, 0, &mut texels).unwrap();
        resources.destroy_buffer(readback);
        resources.destroy_texture(output);
        texels
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&[red, green, blue, _]| [red, green, blue])
            .collect()
    }
}

/// A square in the plane z = `z`, facing +Z, from -`half` to `half` on X
/// and Y, wound counter-clockwise seen from the front.
fn add_quad(
    builder: &mut RenderAssetsBuilder,
    uploader: &mut clockwork_rhi::Uploader,
    half: f32,
    z: f32,
) -> MeshId {
    let positions = [
        Vec3::new(-half, -half, z),
        Vec3::new(half, -half, z),
        Vec3::new(half, half, z),
        Vec3::new(-half, half, z),
    ];
    let uvs = [
        Vec2::new(0.0, 1.0),
        Vec2::ONE,
        Vec2::new(1.0, 0.0),
        Vec2::ZERO,
    ];
    builder
        .add_mesh(
            &MeshData {
                label: "quad",
                positions: &positions,
                normals: &[Vec3::Z; 4],
                tangents: None,
                uvs: [Some(&uvs), None],
                colors: None,
                indices: &[0, 1, 2, 0, 2, 3],
                bounds: Aabb::from_points(positions).unwrap(),
            },
            uploader,
        )
        .unwrap()
}

/// A light of `kind` at `position`, pointing along `direction`.
fn light(kind: LightKind, colour: Vec3, position: Vec3, direction: Vec3) -> Light {
    Light {
        kind,
        colour,
        transform: Mat4::from_rotation_translation(
            Quat::from_rotation_arc(Vec3::NEG_Z, direction.normalize()),
            position,
        ),
    }
}

/// The surface the reference shades for `material`, whose inputs are all
/// constants.
fn surface_point(material: &SurfaceMaterial) -> SurfacePoint {
    SurfacePoint {
        diffuse: material.diffuse_color.value,
        emissive: material.emissive_color.value,
        specular_workflow: material.use_specular_workflow,
        specular: material.specular_color.value,
        metallic: material.metallic.value,
        roughness: material.roughness.value,
        ior: material.ior,
        occlusion: material.occlusion.value,
    }
}

/// The texel the reference expects where the camera sees `surface` at
/// `position`, facing +Z, in `snapshot`, tone mapped with `curve`.
fn expected_texel(
    surface: &SurfacePoint,
    position: Vec3,
    snapshot: &RenderSnapshot,
    curve: ToneCurve,
) -> [u8; 3] {
    let view = View {
        position,
        normal: Vec3::Z,
        to_viewer: Vec3::Z,
    };
    let radiance = reference::radiance(surface, &view, &snapshot.lights, &snapshot.ambient);
    let scale = exposure_scale(snapshot.ev100, snapshot.camera.lens.exposure);
    reference::srgb8(curve.apply(reference::exposed(radiance, scale)))
}

/// The texel the reference expects where the camera sees nothing in
/// `snapshot`: its background, exposed and tone mapped with `curve`.
fn background_texel(snapshot: &RenderSnapshot, curve: ToneCurve) -> [u8; 3] {
    let scale = exposure_scale(snapshot.ev100, snapshot.camera.lens.exposure);
    reference::srgb8(curve.apply(reference::exposed(snapshot.background, scale)))
}

/// Whether the texel at column `x` and row `y` has its centre inside the
/// square of half-width `half` about `centre`, on X and Y.
fn is_inside(x: u32, y: u32, centre: Vec2, half: f32) -> bool {
    let position = texel_position(x, y, 0.0).truncate();
    (position - centre).abs().max_element() < half
}

/// Asserts that every texel of `texels` is within [`TOLERANCE`] of
/// `expected`'s for its column and row, naming the first that isn't.
fn assert_texels(texels: &[[u8; 3]], expected: impl Fn(u32, u32) -> [u8; 3], what: &str) {
    for (index, texel) in (0..).zip(texels) {
        let (x, y) = (index % SIZE, index / SIZE);
        let expected = expected(x, y);
        let close = texel
            .iter()
            .zip(expected)
            .all(|(&got, expected)| got.abs_diff(expected) <= TOLERANCE);
        assert!(
            close,
            "{what}: texel ({x}, {y}) is {texel:?}, but the reference gives {expected:?}"
        );
    }
}

/// A quad filling the frame, lit by each kind of light in turn, in each
/// workflow, under the default ambient light, matches the reference at
/// every texel, through exposure, PBR Neutral and sRGB encoding (design
/// 0005, R8, R9 and R11).
#[test]
fn lit_quad_matches_reference() {
    let mut renderer = SceneRenderer::new(crate::TECHNIQUE);
    let mut uploader = uploader(renderer.rhi());
    let mut builder = RenderAssetsBuilder::new(Arc::clone(renderer.rhi().resources()));
    let quad = add_quad(&mut builder, &mut uploader, 1.5, 0.0);
    let materials = [
        SurfaceMaterial {
            diffuse_color: Input::constant(Vec3::new(0.8, 0.3, 0.1)),
            metallic: Input::constant(0.3),
            roughness: Input::constant(0.4),
            emissive_color: Input::constant(Vec3::new(0.0, 0.002, 0.004)),
            occlusion: Input::constant(0.7),
            ..SurfaceMaterial::default()
        },
        SurfaceMaterial {
            diffuse_color: Input::constant(Vec3::new(0.1, 0.4, 0.6)),
            use_specular_workflow: true,
            specular_color: Input::constant(Vec3::new(0.5, 0.4, 0.2)),
            roughness: Input::constant(0.25),
            ..SurfaceMaterial::default()
        },
    ];
    let ids: Vec<MaterialId> = materials
        .iter()
        .map(|material| builder.add_material(material))
        .collect();
    let assets = builder.finish(&mut uploader).unwrap();
    let mut uploads = vec![uploader.flush().unwrap()];

    let lights = [
        light(
            LightKind::Directional { illuminance: 10.0 },
            Vec3::new(1.0, 0.9, 0.8),
            Vec3::ZERO,
            Vec3::new(0.3, -0.4, -1.0),
        ),
        light(
            LightKind::Point {
                intensity: 4.0,
                range: Some(2.5),
            },
            Vec3::ONE,
            Vec3::new(0.3, 0.2, 0.8),
            Vec3::NEG_Z,
        ),
        light(
            LightKind::Spot {
                intensity: 6.0,
                range: None,
                inner_cone_angle: 0.3,
                outer_cone_angle: 0.6,
            },
            Vec3::new(0.9, 1.0, 1.0),
            Vec3::new(-0.2, 0.1, 1.5),
            Vec3::NEG_Z,
        ),
    ];
    for (material, &id) in materials.iter().zip(&ids) {
        for light in lights {
            let snapshot = RenderSnapshot {
                camera: camera(),
                instances: vec![Instance {
                    mesh: quad,
                    material: id,
                    transform: Mat4::IDENTITY,
                    double_sided: false,
                }],
                lights: vec![light],
                ev100: 1.5,
                ..RenderSnapshot::default()
            };
            let texels = renderer.render(&assets, &std::mem::take(&mut uploads), &snapshot);
            let surface = surface_point(material);
            assert_texels(
                &texels,
                |x, y| {
                    expected_texel(
                        &surface,
                        texel_position(x, y, 0.0),
                        &snapshot,
                        ToneCurve::PbrNeutral,
                    )
                },
                &format!("{:?} on material {}", light.kind, id.0),
            );
        }
    }
}

/// Of two overlapping quads, the nearer is drawn wherever they overlap,
/// even drawn first, and the background wherever neither is: the prepass's
/// reverse-Z test keeps the nearest surface, the forward pass shades only
/// it, and the background is kept only where nothing was drawn (design
/// 0005, R7).
#[test]
fn nearest_surface_wins_with_reverse_z() {
    let mut renderer = SceneRenderer::new(crate::TECHNIQUE);
    let mut uploader = uploader(renderer.rhi());
    let mut builder = RenderAssetsBuilder::new(Arc::clone(renderer.rhi().resources()));
    // The nearer quad's mesh is added first, so the draws, sorted by mesh,
    // draw it first, and only the depth test can keep it.
    let near = add_quad(&mut builder, &mut uploader, 0.5, 0.5);
    let far = add_quad(&mut builder, &mut uploader, 0.75, -1.0);
    let materials = [
        SurfaceMaterial {
            diffuse_color: Input::constant(Vec3::new(0.1, 0.7, 0.2)),
            ..SurfaceMaterial::default()
        },
        SurfaceMaterial {
            diffuse_color: Input::constant(Vec3::new(0.8, 0.1, 0.1)),
            ..SurfaceMaterial::default()
        },
    ];
    let ids: Vec<MaterialId> = materials
        .iter()
        .map(|material| builder.add_material(material))
        .collect();
    let assets = builder.finish(&mut uploader).unwrap();
    let uploads = [uploader.flush().unwrap()];

    let instance = |mesh, material| Instance {
        mesh,
        material,
        transform: Mat4::IDENTITY,
        double_sided: false,
    };
    let snapshot = RenderSnapshot {
        camera: camera(),
        instances: vec![instance(far, ids[1]), instance(near, ids[0])],
        lights: vec![light(
            LightKind::Point {
                intensity: 3.0,
                range: None,
            },
            Vec3::ONE,
            Vec3::new(0.2, 0.3, 2.0),
            Vec3::NEG_Z,
        )],
        background: Vec3::new(0.05, 0.1, 0.3),
        ev100: 0.5,
        ..RenderSnapshot::default()
    };
    let texels = renderer.render(&assets, &uploads, &snapshot);
    let [near_surface, far_surface] = materials.each_ref().map(surface_point);
    assert_texels(
        &texels,
        |x, y| {
            if is_inside(x, y, Vec2::ZERO, 0.5) {
                let position = texel_position(x, y, 0.5);
                expected_texel(&near_surface, position, &snapshot, ToneCurve::PbrNeutral)
            } else if is_inside(x, y, Vec2::ZERO, 0.75) {
                let position = texel_position(x, y, -1.0);
                expected_texel(&far_surface, position, &snapshot, ToneCurve::PbrNeutral)
            } else {
                background_texel(&snapshot, ToneCurve::PbrNeutral)
            }
        },
        "two quads over the background",
    );
}

/// Quads in each quarter of the frame, seen from behind or mirrored: a
/// double-sided quad seen from behind is drawn, lit on the side that's
/// seen, a single-sided one isn't, and a mirrored quad is drawn and lit as
/// an unmirrored one is, whichever side is seen (design 0005, R10).
#[test]
fn double_sided_and_mirrored_instances_face_the_camera() {
    let mut renderer = SceneRenderer::new(crate::TECHNIQUE);
    let mut uploader = uploader(renderer.rhi());
    let mut builder = RenderAssetsBuilder::new(Arc::clone(renderer.rhi().resources()));
    let quad = add_quad(&mut builder, &mut uploader, 0.375, 0.0);
    let material = SurfaceMaterial {
        diffuse_color: Input::constant(Vec3::new(0.7, 0.5, 0.2)),
        roughness: Input::constant(0.3),
        ..SurfaceMaterial::default()
    };
    let id = builder.add_material(&material);
    let assets = builder.finish(&mut uploader).unwrap();
    let uploads = [uploader.flush().unwrap()];

    let behind = Mat4::from_rotation_y(std::f32::consts::PI);
    let mirror = Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0));
    // Each quarter's centre, its transform about it, whether it's double
    // sided, and whether it's drawn.
    let quarters = [
        (Vec2::new(-0.5, 0.5), behind, true, true),
        (Vec2::new(0.5, 0.5), behind, false, false),
        (Vec2::new(-0.5, -0.5), mirror, false, true),
        (Vec2::new(0.5, -0.5), mirror * behind, true, true),
    ];
    let snapshot = RenderSnapshot {
        camera: camera(),
        instances: quarters
            .iter()
            .map(|&(centre, transform, double_sided, _)| Instance {
                mesh: quad,
                material: id,
                transform: Mat4::from_translation(centre.extend(0.0)) * transform,
                double_sided,
            })
            .collect(),
        lights: vec![light(
            LightKind::Point {
                intensity: 2.0,
                range: None,
            },
            Vec3::ONE,
            Vec3::new(-0.1, 0.2, 1.0),
            Vec3::NEG_Z,
        )],
        background: Vec3::new(0.3, 0.05, 0.3),
        ev100: 0.0,
        ..RenderSnapshot::default()
    };
    let texels = renderer.render(&assets, &uploads, &snapshot);
    let surface = surface_point(&material);
    assert_texels(
        &texels,
        |x, y| {
            let drawn = quarters
                .iter()
                .any(|&(centre, _, _, drawn)| drawn && is_inside(x, y, centre, 0.375));
            if drawn {
                let position = texel_position(x, y, 0.0);
                expected_texel(&surface, position, &snapshot, ToneCurve::PbrNeutral)
            } else {
                background_texel(&snapshot, ToneCurve::PbrNeutral)
            }
        },
        "quads seen from behind and mirrored",
    );
}
