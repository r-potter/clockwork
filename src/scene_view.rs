//! The interim snapshot builder (design 0005, "Loading and residency", ADR
//! 0007): a scene model's residency, and its static instances, lights and
//! cameras, built on the loading thread, then a render snapshot of them each
//! frame. The ECS's extraction replaces it.
//!
//! Every image, sampler, mesh and material the scene uses is added to a
//! [`RenderAssetsBuilder`]. Two things are matched to how the scene's
//! materials read their textures, which `add_material` can't check, since a
//! texture can be shared: each image's [`AlphaContent`], and the UV sets
//! inputs read.
#![expect(
    dead_code,
    reason = "the loading thread builds the residency and the view, later in render-viewer"
)]

use std::collections::HashMap;
use std::sync::Arc;

use clockwork_renderer::{
    Aabb, AlphaContent, CameraView, ImageData, Instance, Light, LightKind, MaterialId, MeshData,
    MeshId, RenderAssets, RenderAssetsBuilder, RenderSnapshot, SurfaceMaterial, metered_ev100,
};
use clockwork_rhi::{GpuResources, RhiResult, Upload, Uploader};
use clockwork_scene::{Channel, ImageFormat, Material, Scene, Submesh, TextureInput};
use glam::{EulerRot, Mat4, Quat};
use tracing::info;

/// The most bytes staged between the uploader's flushes, so that loading a
/// large scene doesn't hold all of it in staging memory at once.
const FLUSH_BYTES: u64 = 64 << 20;

/// The illuminance of the light a scene with none is given, in lux.
const DEFAULT_ILLUMINANCE: f32 = 3.0;

/// How far above the horizon the default light shines from, in degrees.
const DEFAULT_ELEVATION: f32 = 50.0;

/// How far to the right of the scene's front, its +Z, the default light
/// shines from, in degrees, so faces the framing camera sees, from the
/// front and to the right, are lit unevenly enough to read their shape.
const DEFAULT_AZIMUTH: f32 = 30.0;

/// One submesh of a scene's mesh, as the renderer draws it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SubmeshDraw {
    /// Its vertices and indices.
    pub(crate) mesh: MeshId,
    /// Its material.
    pub(crate) material: MaterialId,
    /// Whether both sides of its triangles are drawn.
    pub(crate) double_sided: bool,
}

/// A scene's residency: the assets, the uploads that fill them, which the
/// first frame that draws them acquires, and what each of the scene's
/// meshes draws.
#[derive(Debug)]
pub(crate) struct SceneAssets {
    /// The meshes, textures, samplers and materials.
    pub(crate) assets: RenderAssets,
    /// The uploads that fill them, in the order they were flushed.
    pub(crate) uploads: Vec<Upload>,
    /// Each of the scene's meshes' submeshes, by the scene's `MeshId`.
    pub(crate) meshes: Vec<Vec<SubmeshDraw>>,
}

/// Builds `scene`'s residency on `resources`, uploading through `uploader`
/// and flushing it whenever [`FLUSH_BYTES`] are staged.
///
/// # Errors
///
/// Returns an error if a texture, sampler or buffer can't be created, or an
/// upload fails. What was created is destroyed.
///
/// # Panics
///
/// Panics as the [`RenderAssetsBuilder`]'s methods do, which a scene that
/// passes `Scene::check` doesn't.
pub(crate) fn build_assets(
    scene: &Scene,
    resources: Arc<dyn GpuResources>,
    uploader: &mut Uploader,
) -> RhiResult<SceneAssets> {
    let mut builder = RenderAssetsBuilder::new(resources);
    let mut budget = FlushBudget::default();
    let mut uploads = Vec::new();
    let mut stage = |bytes: u64, uploader: &mut Uploader| -> RhiResult<()> {
        if budget.is_full_before(bytes) {
            uploads.push(uploader.flush()?);
        }
        Ok(())
    };

    let alpha = alpha_contents(scene);
    let mut textures = HashMap::new();
    let mut materials = Vec::with_capacity(scene.materials.len());
    for (index, material) in scene.materials.iter().enumerate() {
        let material_label = label(material.name.as_deref(), "material", index);
        let converted = surface_material(material, &material_label, |input| {
            let key = (input.image, input.color_space);
            let texture = match textures.get(&key) {
                Some(&texture) => texture,
                None => {
                    let image = &scene.images[input.image.index()];
                    stage(texture_bytes(image.width, image.height), uploader)?;
                    let texture = builder.add_texture(
                        &ImageData {
                            label: &label(image.name.as_deref(), "image", input.image.index()),
                            width: image.width,
                            height: image.height,
                            format: image.format,
                            color_space: input.color_space,
                            pixels: &image.pixels,
                            alpha: alpha[input.image.index()],
                        },
                        uploader,
                    )?;
                    textures.insert(key, texture);
                    texture
                }
            };
            Ok(clockwork_renderer::TextureInput {
                texture,
                sampler: builder.add_sampler(&input.sampler)?,
                channel: input.channel,
                scale: input.scale,
                bias: input.bias,
                uv_set: input.uv_set,
                transform: input.transform,
            })
        })?;
        materials.push(builder.add_material(&converted));
    }

    let mut meshes = Vec::with_capacity(scene.meshes.len());
    for (index, mesh) in scene.meshes.iter().enumerate() {
        let mesh_label = label(mesh.name.as_deref(), "mesh", index);
        let mut draws = Vec::with_capacity(mesh.submeshes.len());
        for submesh in &mesh.submeshes {
            stage(mesh_bytes(submesh), uploader)?;
            let vertices = &submesh.vertices;
            let id = builder.add_mesh(
                &MeshData {
                    label: &mesh_label,
                    positions: &vertices.positions,
                    normals: &vertices.normals,
                    tangents: vertices.tangents.as_deref(),
                    uvs: [0, 1].map(|set| vertices.uvs.get(set).map(Vec::as_slice)),
                    colors: vertices.colors.as_deref(),
                    indices: &submesh.indices,
                    bounds: submesh.bounds,
                },
                uploader,
            )?;
            draws.push(SubmeshDraw {
                mesh: id,
                material: materials[submesh.material.index()],
                double_sided: submesh.double_sided,
            });
        }
        meshes.push(draws);
    }

    let assets = builder.finish(uploader)?;
    uploads.push(uploader.flush()?);
    Ok(SceneAssets {
        assets,
        uploads,
        meshes,
    })
}

/// A scene's static content, built once when it loads, and the snapshot
/// of it each frame draws.
#[derive(Debug, Default)]
pub(crate) struct SceneView {
    /// The snapshot: the scene's instances and lights, with the default
    /// ambient light, whose camera and exposure each frame sets. Kept from
    /// frame to frame, so its lists aren't copied.
    snapshot: RenderSnapshot,
    /// The file's cameras, in the order of the nodes they're on.
    cameras: Vec<CameraView>,
    /// The bounds of every instance, or `None` if there are none.
    bounds: Option<Aabb>,
}

impl SceneView {
    /// `scene`'s instances, lights and cameras, placed by their nodes' world
    /// transforms, drawing what `meshes` says each of its meshes draws, as
    /// [`build_assets`] built them (R12). A scene without lights is given
    /// the default light, which is reported.
    pub(crate) fn new(scene: &Scene, meshes: &[Vec<SubmeshDraw>]) -> Self {
        let transforms = scene.world_transforms();
        let mut snapshot = RenderSnapshot::default();
        let mut cameras = Vec::new();
        for (node, &transform) in scene.nodes.iter().zip(&transforms) {
            if let Some(mesh) = node.mesh {
                snapshot
                    .instances
                    .extend(meshes[mesh.index()].iter().map(|draw| Instance {
                        mesh: draw.mesh,
                        material: draw.material,
                        transform,
                        double_sided: draw.double_sided,
                    }));
            }
            if let Some(light) = node.light {
                let light = &scene.lights[light.index()];
                snapshot.lights.push(Light {
                    kind: light.kind,
                    colour: light.color,
                    transform,
                });
            }
            if let Some(camera) = node.camera {
                cameras.push(CameraView {
                    transform: without_scale(transform),
                    lens: scene.cameras[camera.index()].lens,
                });
            }
        }
        if snapshot.lights.is_empty() {
            info!(
                "the scene has no lights, so it's lit by a default light of {DEFAULT_ILLUMINANCE} \
                 lux from {DEFAULT_ELEVATION}° above the horizon"
            );
            snapshot.lights.push(default_light());
        }
        Self {
            snapshot,
            cameras,
            bounds: scene.bounds(),
        }
    }

    /// The file's cameras, in the order of the nodes they're on.
    pub(crate) fn cameras(&self) -> &[CameraView] {
        &self.cameras
    }

    /// The bounds of every instance, or `None` if there are none.
    pub(crate) fn bounds(&self) -> Option<Aabb> {
        self.bounds
    }

    /// The exposure the scene's lights and ambient light meter, in EV100.
    pub(crate) fn metered_ev100(&self) -> f32 {
        metered_ev100(&self.snapshot.lights, &self.snapshot.ambient, self.bounds)
    }

    /// The snapshot of a frame seen through `camera` at `ev100`.
    pub(crate) fn snapshot(&mut self, camera: CameraView, ev100: f32) -> &RenderSnapshot {
        self.snapshot.camera = camera;
        self.snapshot.ev100 = ev100;
        &self.snapshot
    }
}

/// The light a scene without lights is given: a directional light of
/// [`DEFAULT_ILLUMINANCE`], shining from [`DEFAULT_ELEVATION`] above the
/// horizon, and [`DEFAULT_AZIMUTH`] to the right of the scene's front.
fn default_light() -> Light {
    Light {
        kind: LightKind::Directional {
            illuminance: DEFAULT_ILLUMINANCE,
        },
        colour: glam::Vec3::ONE,
        transform: Mat4::from_quat(Quat::from_euler(
            EulerRot::YXZ,
            DEFAULT_AZIMUTH.to_radians(),
            -DEFAULT_ELEVATION.to_radians(),
            0.0,
        )),
    }
}

/// `transform` without its scale, so a camera on a scaled node sees as its
/// lens says, rather than through a scaled view.
fn without_scale(transform: Mat4) -> Mat4 {
    let (_, rotation, translation) = transform.to_scale_rotation_translation();
    Mat4::from_rotation_translation(rotation, translation)
}

/// A label for an asset: its `name`, or else `kind` and its index.
fn label(name: Option<&str>, kind: &str, index: usize) -> String {
    name.map_or_else(|| format!("{kind} {index}"), str::to_owned)
}

/// How many bytes are staged since the uploader's last flush, so it's
/// flushed before staging more would pass [`FLUSH_BYTES`].
#[derive(Debug, Default)]
struct FlushBudget {
    /// The bytes staged since the last flush.
    staged: u64,
}

impl FlushBudget {
    /// Counts `bytes` more staged, and returns whether the uploader must be
    /// flushed before they are, since they'd take what's staged past
    /// [`FLUSH_BYTES`]. Something larger than the budget alone is staged
    /// on its own, after a flush if anything was staged before it.
    fn is_full_before(&mut self, bytes: u64) -> bool {
        let is_full = self.staged > 0 && self.staged + bytes > FLUSH_BYTES;
        if is_full {
            self.staged = 0;
        }
        self.staged += bytes;
        is_full
    }
}

/// The bytes a texture of `width` by `height` stages: its full mip chain,
/// at the 16-bit formats' 8 bytes a texel, so 8-bit images, at 4, are
/// overestimated rather than any image under.
fn texture_bytes(width: u32, height: u32) -> u64 {
    let (mut width, mut height) = (u64::from(width), u64::from(height));
    let mut texels = width * height;
    while width > 1 || height > 1 {
        width = (width / 2).max(1);
        height = (height / 2).max(1);
        texels += width * height;
    }
    texels * ImageFormat::Rgba16.pixel_size() as u64
}

/// The bytes `submesh`'s vertices and indices stage, with only the two UV
/// sets meshes have on the GPU.
fn mesh_bytes(submesh: &Submesh) -> u64 {
    let vertices = &submesh.vertices;
    let floats = 3
        + 3
        + vertices.tangents.as_ref().map_or(0, |_| 4)
        + 2 * vertices.uvs.len().min(2)
        + vertices.colors.as_ref().map_or(0, |_| 4);
    let vertex_bytes = vertices.positions.len() * floats * size_of::<f32>();
    (vertex_bytes + submesh.indices.len() * size_of::<u32>()) as u64
}

/// What each of `scene`'s images' alpha holds, by `ImageId`: a mask at the
/// threshold of the first masked material that reads opacity from its
/// alpha, or else opacity if a blended material reads opacity from it, or
/// else data. An opacity read from another channel leaves alpha alone.
fn alpha_contents(scene: &Scene) -> Vec<AlphaContent> {
    let mut alpha = vec![AlphaContent::Data; scene.images.len()];
    for material in &scene.materials {
        let Some(input) = &material.opacity.texture else {
            continue;
        };
        if input.channel != Channel::A {
            continue;
        }
        let content = &mut alpha[input.image.index()];
        if material.opacity_threshold > 0.0 {
            if !matches!(content, AlphaContent::Mask { .. }) {
                *content = AlphaContent::Mask {
                    threshold: material.opacity_threshold,
                };
            }
        } else if *content == AlphaContent::Data {
            *content = AlphaContent::Opacity;
        }
    }
    alpha
}

/// `material` as the renderer draws it, labelled `label`, with each
/// texture input converted by `texture`. An input reading a UV set other
/// than 0 or 1, the sets meshes have on the GPU, reads its constant
/// instead, and is reported, as is a clearcoat, which the renderer doesn't
/// shade (design 0005, "Error handling").
///
/// # Errors
///
/// Returns `texture`'s errors.
fn surface_material(
    material: &Material,
    label: &str,
    texture: impl FnMut(&TextureInput) -> RhiResult<clockwork_renderer::TextureInput>,
) -> RhiResult<SurfaceMaterial> {
    if material.clearcoat.value != 0.0 || material.clearcoat.texture.is_some() {
        info!("material {label:?}: its clearcoat is ignored, since the renderer doesn't shade it");
    }
    let mut inputs = InputConverter { label, texture };
    Ok(SurfaceMaterial {
        diffuse_color: inputs.input("diffuse colour", &material.diffuse_color)?,
        emissive_color: inputs.input("emissive colour", &material.emissive_color)?,
        use_specular_workflow: material.use_specular_workflow,
        specular_color: inputs.input("specular colour", &material.specular_color)?,
        metallic: inputs.input("metallic", &material.metallic)?,
        roughness: inputs.input("roughness", &material.roughness)?,
        opacity: inputs.input("opacity", &material.opacity)?,
        opacity_threshold: material.opacity_threshold,
        ior: material.ior,
        normal: inputs.texture("normal map", material.normal.as_ref())?,
        occlusion: inputs.input("occlusion", &material.occlusion)?,
    })
}

/// Converts a material's inputs, for [`surface_material`].
struct InputConverter<'a, F> {
    /// The material's label, for what's reported.
    label: &'a str,
    /// Converts a texture input the renderer can read.
    texture: F,
}

impl<F> InputConverter<'_, F>
where
    F: FnMut(&TextureInput) -> RhiResult<clockwork_renderer::TextureInput>,
{
    /// The input `input`, named `name`, as the renderer reads it.
    fn input<T: Copy>(
        &mut self,
        name: &str,
        input: &clockwork_scene::Input<T>,
    ) -> RhiResult<clockwork_renderer::Input<T>> {
        Ok(clockwork_renderer::Input {
            value: input.value,
            texture: self.texture(name, input.texture.as_ref())?,
        })
    }

    /// The texture `input`, named `name`, as the renderer reads it, or
    /// `None` if there's none, or it reads a UV set meshes don't have on
    /// the GPU.
    fn texture(
        &mut self,
        name: &str,
        input: Option<&TextureInput>,
    ) -> RhiResult<Option<clockwork_renderer::TextureInput>> {
        let Some(input) = input else {
            return Ok(None);
        };
        if input.uv_set > 1 {
            info!(
                "material {:?}: its {name} reads UV set {}, but meshes have only sets 0 and 1 \
                 on the GPU, so it reads its constant",
                self.label, input.uv_set
            );
            return Ok(None);
        }
        (self.texture)(input).map(Some)
    }
}

#[cfg(test)]
mod tests {
    use clockwork_renderer::test_support::{
        unissued_material, unissued_mesh, unissued_sampler, unissued_texture,
    };
    use clockwork_scene::{
        Camera, ColorSpace, Image, ImageId, Input, Lens, Mesh, Node, NodeId, Sampler, Transform,
        Vertices,
    };
    use glam::{Vec2, Vec3, Vec4};

    use super::*;

    /// A texture input reading `channel` of the image `image` at UV set
    /// `uv_set`.
    fn read(image: u32, channel: Channel, uv_set: u32) -> TextureInput {
        TextureInput {
            image: ImageId(image),
            channel,
            color_space: ColorSpace::Linear,
            scale: Vec4::ONE,
            bias: Vec4::ZERO,
            uv_set,
            transform: None,
            sampler: Sampler::GLTF_DEFAULT,
        }
    }

    /// A material reading opacity from `opacity`, masked at `threshold` if
    /// it's above 0, and blended otherwise.
    fn reading_opacity(opacity: TextureInput, threshold: f32) -> Material {
        Material {
            opacity: Input {
                value: 1.0,
                texture: Some(opacity),
            },
            opacity_threshold: threshold,
            ..Material::default()
        }
    }

    /// A 1×1 image.
    fn image() -> Image {
        Image {
            name: None,
            width: 1,
            height: 1,
            format: ImageFormat::Rgba8,
            pixels: vec![255; 4],
        }
    }

    /// Small uploads share a flush, and the uploader is flushed before one
    /// that would take what's staged past the budget.
    #[test]
    fn uploads_are_flushed_before_passing_the_budget() {
        let mut budget = FlushBudget::default();
        assert!(!budget.is_full_before(FLUSH_BYTES / 2));
        assert!(!budget.is_full_before(FLUSH_BYTES / 2));
        assert!(budget.is_full_before(1));
        assert!(!budget.is_full_before(FLUSH_BYTES - 1));
        assert!(budget.is_full_before(2));
    }

    /// An upload larger than the budget is staged alone: after a flush if
    /// anything is staged, and with a flush before whatever follows it.
    #[test]
    fn a_large_upload_is_staged_alone() {
        let mut budget = FlushBudget::default();
        assert!(!budget.is_full_before(FLUSH_BYTES * 2));
        assert!(budget.is_full_before(1));
        assert!(budget.is_full_before(FLUSH_BYTES * 2));
    }

    /// A texture stages its whole mip chain, at 8 bytes a texel.
    #[test]
    fn a_texture_stages_its_mip_chain() {
        assert_eq!(texture_bytes(1, 1), 8);
        // 4×2, 2×1 and 1×1.
        assert_eq!(texture_bytes(4, 2), (8 + 2 + 1) * 8);
    }

    /// A mesh stages each attribute it has, two UV sets at most, and its
    /// indices.
    #[test]
    fn a_mesh_stages_its_attributes_and_indices() {
        let mut submesh = Submesh {
            vertices: Vertices {
                positions: vec![Vec3::ZERO; 3],
                normals: vec![Vec3::Z; 3],
                ..Vertices::default()
            },
            indices: vec![0, 1, 2],
            material: clockwork_scene::MaterialId(0),
            double_sided: false,
            bounds: Aabb::from_points([Vec3::ZERO]).unwrap(),
        };
        assert_eq!(mesh_bytes(&submesh), 3 * 24 + 12);
        submesh.vertices.tangents = Some(vec![Vec4::X; 3]);
        submesh.vertices.uvs = vec![vec![Vec2::ZERO; 3]; 3];
        submesh.vertices.colors = Some(vec![Vec4::ONE; 3]);
        assert_eq!(mesh_bytes(&submesh), 3 * (24 + 16 + 16 + 16) + 12);
    }

    /// An image whose alpha a masked material reads opacity from is a mask
    /// at the first such material's threshold, one only blended materials
    /// read it from is opacity, and one read otherwise, or not at all, is
    /// data.
    #[test]
    fn alpha_content_follows_how_materials_read_opacity() {
        let scene = Scene {
            images: vec![image(); 5],
            materials: vec![
                reading_opacity(read(0, Channel::A, 0), 0.0),
                reading_opacity(read(0, Channel::A, 0), 0.4),
                reading_opacity(read(0, Channel::A, 0), 0.7),
                reading_opacity(read(1, Channel::A, 0), 0.0),
                reading_opacity(read(1, Channel::A, 0), 0.0),
                reading_opacity(read(2, Channel::R, 0), 0.5),
                Material {
                    diffuse_color: Input {
                        value: Vec3::ONE,
                        texture: Some(read(3, Channel::Rgb, 0)),
                    },
                    ..Material::default()
                },
            ],
            ..Scene::default()
        };
        assert_eq!(
            alpha_contents(&scene),
            [
                AlphaContent::Mask { threshold: 0.4 },
                AlphaContent::Opacity,
                AlphaContent::Data,
                AlphaContent::Data,
                AlphaContent::Data,
            ]
        );
    }

    /// The texture input every converted input reads, standing in for one
    /// [`build_assets`] adds, with the UV set it was given.
    fn converted(input: &TextureInput) -> RhiResult<clockwork_renderer::TextureInput> {
        Ok(clockwork_renderer::TextureInput {
            texture: unissued_texture(input.image.0),
            sampler: unissued_sampler(0),
            channel: input.channel,
            scale: input.scale,
            bias: input.bias,
            uv_set: input.uv_set,
            transform: input.transform,
        })
    }

    /// Every input the renderer shades keeps its constant and its texture,
    /// and the material's other values are kept.
    #[test]
    fn a_material_keeps_every_input_the_renderer_shades() {
        let textured = |value, image| Input {
            value,
            texture: Some(read(image, Channel::R, 1)),
        };
        let material = Material {
            diffuse_color: Input {
                value: Vec3::new(0.1, 0.2, 0.3),
                texture: Some(read(0, Channel::Rgb, 0)),
            },
            emissive_color: Input {
                value: Vec3::new(0.4, 0.5, 0.6),
                texture: Some(read(1, Channel::Rgb, 0)),
            },
            use_specular_workflow: true,
            specular_color: Input {
                value: Vec3::splat(0.7),
                texture: Some(read(2, Channel::Rgb, 1)),
            },
            metallic: textured(0.8, 3),
            roughness: textured(0.9, 4),
            opacity: textured(0.25, 5),
            opacity_threshold: 0.5,
            ior: 1.33,
            normal: Some(read(6, Channel::Rgb, 0)),
            occlusion: textured(0.35, 7),
            ..Material::default()
        };
        let surface = surface_material(&material, "every input", converted).unwrap();
        let texture = |image| converted(&read(image, Channel::R, 1)).ok();
        let colour = |image, uv_set| converted(&read(image, Channel::Rgb, uv_set)).ok();
        assert_eq!(
            surface,
            SurfaceMaterial {
                diffuse_color: clockwork_renderer::Input {
                    value: Vec3::new(0.1, 0.2, 0.3),
                    texture: colour(0, 0),
                },
                emissive_color: clockwork_renderer::Input {
                    value: Vec3::new(0.4, 0.5, 0.6),
                    texture: colour(1, 0),
                },
                use_specular_workflow: true,
                specular_color: clockwork_renderer::Input {
                    value: Vec3::splat(0.7),
                    texture: colour(2, 1),
                },
                metallic: clockwork_renderer::Input {
                    value: 0.8,
                    texture: texture(3),
                },
                roughness: clockwork_renderer::Input {
                    value: 0.9,
                    texture: texture(4),
                },
                opacity: clockwork_renderer::Input {
                    value: 0.25,
                    texture: texture(5),
                },
                opacity_threshold: 0.5,
                ior: 1.33,
                normal: colour(6, 0),
                occlusion: clockwork_renderer::Input {
                    value: 0.35,
                    texture: texture(7),
                },
            }
        );
    }

    /// An input reading a UV set past 1 reads its constant, and its texture
    /// isn't added.
    #[test]
    fn an_input_reading_a_uv_set_past_1_reads_its_constant() {
        let material = Material {
            roughness: Input {
                value: 0.3,
                texture: Some(read(0, Channel::G, 2)),
            },
            normal: Some(read(1, Channel::Rgb, 3)),
            ..Material::default()
        };
        let surface = surface_material(&material, "third set", |input| {
            panic!("the texture {:?} was added", input.image)
        })
        .unwrap();
        assert_eq!(surface.roughness, clockwork_renderer::Input::constant(0.3));
        assert_eq!(surface.normal, None);
    }

    /// A texture that can't be added fails the material.
    #[test]
    fn a_texture_that_fails_fails_the_material() {
        let material = Material {
            occlusion: Input {
                value: 1.0,
                texture: Some(read(0, Channel::R, 0)),
            },
            ..Material::default()
        };
        let error = surface_material(&material, "failing", |_| {
            Err(clockwork_rhi::RhiError::OutOfDeviceMemory {
                label: "a texture".to_owned(),
            })
        });
        assert!(error.is_err());
    }

    /// A submesh of one triangle, from the origin to (1, 1, 0), with the
    /// scene's first material.
    fn triangle() -> Submesh {
        let positions = vec![Vec3::ZERO, Vec3::X, Vec3::new(1.0, 1.0, 0.0)];
        Submesh {
            bounds: Aabb::from_points(positions.iter().copied()).unwrap(),
            vertices: Vertices {
                normals: vec![Vec3::Z; 3],
                positions,
                ..Vertices::default()
            },
            indices: vec![0, 1, 2],
            material: clockwork_scene::MaterialId(0),
            double_sided: false,
        }
    }

    /// A node with `transform` and `children`, and nothing on it.
    fn node(transform: Transform, children: &[u32]) -> Node {
        Node {
            transform,
            children: children.iter().copied().map(NodeId).collect(),
            ..Node::default()
        }
    }

    /// A translation by `offset`.
    fn moved(offset: Vec3) -> Transform {
        Transform {
            translation: offset,
            ..Transform::IDENTITY
        }
    }

    /// The draws of a scene whose one mesh has two submeshes, the second
    /// double-sided.
    fn draws() -> Vec<Vec<SubmeshDraw>> {
        vec![vec![
            SubmeshDraw {
                mesh: unissued_mesh(0),
                material: unissued_material(0),
                double_sided: false,
            },
            SubmeshDraw {
                mesh: unissued_mesh(1),
                material: unissued_material(1),
                double_sided: true,
            },
        ]]
    }

    /// A scene of one mesh of two submeshes on a node scaled by `scale`,
    /// the child of a node moved by (1, 2, 3).
    fn placed_mesh(scale: Vec3) -> Scene {
        let mut child = node(
            Transform {
                scale,
                ..Transform::IDENTITY
            },
            &[],
        );
        child.mesh = Some(clockwork_scene::MeshId(0));
        Scene {
            nodes: vec![node(moved(Vec3::new(1.0, 2.0, 3.0)), &[1]), child],
            roots: vec![NodeId(0)],
            meshes: vec![Mesh {
                name: None,
                submeshes: vec![triangle(), triangle()],
            }],
            materials: vec![Material::default()],
            ..Scene::default()
        }
    }

    /// Each submesh of a mesh on a node is an instance at the node's world
    /// transform, with its own mesh, material and sidedness, and the bounds
    /// are the instances' (R12).
    #[test]
    fn instances_are_placed_by_their_world_transforms() {
        let mut view = SceneView::new(&placed_mesh(Vec3::splat(2.0)), &draws());
        let transform =
            Mat4::from_translation(Vec3::new(1.0, 2.0, 3.0)) * Mat4::from_scale(Vec3::splat(2.0));
        let snapshot = view.snapshot(CameraView::default(), 0.0);
        assert_eq!(
            snapshot.instances,
            [
                Instance {
                    mesh: unissued_mesh(0),
                    material: unissued_material(0),
                    transform,
                    double_sided: false,
                },
                Instance {
                    mesh: unissued_mesh(1),
                    material: unissued_material(1),
                    transform,
                    double_sided: true,
                },
            ]
        );
        let bounds = view.bounds().unwrap();
        assert_eq!(
            (bounds.min, bounds.max),
            (Vec3::new(1.0, 2.0, 3.0), Vec3::new(3.0, 4.0, 3.0))
        );
    }

    /// A node that mirrors gives its instances a transform that mirrors,
    /// from which the renderer flips their winding (R10, R12).
    #[test]
    fn mirrored_nodes_give_mirrored_instances() {
        let mut view = SceneView::new(&placed_mesh(Vec3::new(-1.0, 1.0, 1.0)), &draws());
        let snapshot = view.snapshot(CameraView::default(), 0.0);
        for instance in &snapshot.instances {
            assert!(instance.transform.determinant() < 0.0, "{instance:?}");
        }
    }

    /// A light is at its node's world position, pointing down its node's
    /// world -Z, with its kind and colour (R12).
    #[test]
    fn lights_are_placed_by_their_world_transforms() {
        let kind = LightKind::Spot {
            intensity: 40.0,
            range: Some(5.0),
            inner_cone_angle: 0.2,
            outer_cone_angle: 0.5,
        };
        let mut lamp = node(
            Transform {
                rotation: Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2),
                ..Transform::IDENTITY
            },
            &[],
        );
        lamp.light = Some(clockwork_scene::LightId(0));
        let scene = Scene {
            nodes: vec![node(moved(Vec3::new(0.0, 4.0, 0.0)), &[1]), lamp],
            roots: vec![NodeId(0)],
            lights: vec![clockwork_scene::Light {
                name: None,
                color: Vec3::new(1.0, 0.5, 0.25),
                kind,
            }],
            ..Scene::default()
        };
        let mut view = SceneView::new(&scene, &[]);
        let snapshot = view.snapshot(CameraView::default(), 0.0);
        let [light] = snapshot.lights.as_slice() else {
            panic!("{:?}", snapshot.lights);
        };
        assert_eq!(light.kind, kind);
        assert_eq!(light.colour, Vec3::new(1.0, 0.5, 0.25));
        assert!(
            light
                .transform
                .w_axis
                .truncate()
                .abs_diff_eq(Vec3::new(0.0, 4.0, 0.0), 1e-6)
        );
        let direction = light.transform.transform_vector3(Vec3::NEG_Z);
        assert!(direction.abs_diff_eq(Vec3::NEG_Y, 1e-6), "{direction}");
    }

    /// A scene with no lights is lit by a 3 lux directional light, from 50°
    /// above the horizon and in front, which meters EV100 0.66 with the
    /// default ambient light, as `metered_ev100`'s tests expect (R12).
    #[test]
    fn a_scene_without_lights_gets_the_default_light() {
        let mut view = SceneView::new(&placed_mesh(Vec3::ONE), &draws());
        assert!(
            (view.metered_ev100() - 0.66).abs() < 0.01,
            "{}",
            view.metered_ev100()
        );
        let snapshot = view.snapshot(CameraView::default(), 0.0);
        let [light] = snapshot.lights.as_slice() else {
            panic!("{:?}", snapshot.lights);
        };
        assert_eq!(light.kind, LightKind::Directional { illuminance: 3.0 });
        let towards = -light.transform.transform_vector3(Vec3::NEG_Z);
        assert!(
            (towards.y.asin().to_degrees() - 50.0).abs() < 1e-3,
            "{towards}"
        );
        assert!(towards.z > 0.0 && towards.x > 0.0, "{towards}");
    }

    /// The file's cameras are kept in the order of their nodes, at their
    /// world transforms, without their nodes' scale.
    #[test]
    fn cameras_are_kept_in_node_order_without_scale() {
        let lens = |focal_length| Lens {
            focal_length,
            ..Lens::default()
        };
        let mut first = node(moved(Vec3::Z), &[]);
        first.camera = Some(clockwork_scene::CameraId(1));
        let mut second = node(
            Transform {
                translation: Vec3::X,
                scale: Vec3::splat(3.0),
                ..Transform::IDENTITY
            },
            &[],
        );
        second.camera = Some(clockwork_scene::CameraId(0));
        let scene = Scene {
            nodes: vec![first, second],
            roots: vec![NodeId(0), NodeId(1)],
            cameras: vec![
                Camera {
                    name: None,
                    lens: lens(20.0),
                },
                Camera {
                    name: None,
                    lens: lens(80.0),
                },
            ],
            ..Scene::default()
        };
        let view = SceneView::new(&scene, &[]);
        assert_eq!(
            view.cameras(),
            [
                CameraView {
                    transform: Mat4::from_translation(Vec3::Z),
                    lens: lens(80.0),
                },
                CameraView {
                    transform: Mat4::from_translation(Vec3::X),
                    lens: lens(20.0),
                },
            ]
        );
        assert_eq!(view.bounds(), None);
    }

    /// Each frame's snapshot is seen through the camera and at the exposure
    /// it's given, and keeps the default ambient light.
    #[test]
    fn a_snapshot_has_the_frames_camera_and_exposure() {
        let mut view = SceneView::new(&placed_mesh(Vec3::ONE), &draws());
        let camera = CameraView {
            transform: Mat4::from_translation(Vec3::new(0.0, 1.0, 5.0)),
            lens: Lens::default(),
        };
        let snapshot = view.snapshot(camera, 4.5);
        assert_eq!(snapshot.camera, camera);
        assert_eq!(snapshot.ev100, 4.5);
        assert_eq!(
            snapshot.ambient,
            clockwork_renderer::AmbientLight::default()
        );
    }

    /// Unnamed assets are labelled by kind and index.
    #[test]
    fn unnamed_assets_are_labelled_by_index() {
        assert_eq!(label(Some("Wood"), "material", 3), "Wood");
        assert_eq!(label(None, "mesh", 2), "mesh 2");
    }
}

#[cfg(test)]
mod gpu_tests {
    //! T1 tests of building residency, on a headless backend.

    use std::path::Path;

    use clockwork_diagnostics::capture::TestSession;
    use clockwork_rhi::test_support::backend_options;
    use clockwork_rhi::{GraphicsApi, QueueKind};

    use super::*;

    /// Builds the residency of the scene at `path`, relative to the source
    /// tree, on a headless backend, then waits for its uploads, and returns
    /// how many submeshes each of its meshes has.
    fn build(path: &str) -> Vec<usize> {
        let session = TestSession::new();
        let rhi = clockwork_rhi::create(GraphicsApi::Vulkan, None, &backend_options(&session))
            .expect("failed to create a headless Vulkan backend");
        let imported =
            clockwork_import::import_file(&Path::new(env!("CARGO_MANIFEST_DIR")).join(path))
                .unwrap_or_else(|error| panic!("{error}"));
        let transfer = Arc::clone(rhi.queue(QueueKind::Transfer));
        let mut uploader = Uploader::new(
            Arc::clone(rhi.resources()),
            Arc::clone(&transfer),
            Arc::clone(rhi.queue(QueueKind::Graphics)),
            "scene",
        );
        let built = build_assets(&imported.scene, Arc::clone(rhi.resources()), &mut uploader)
            .expect("the residency is built");
        assert!(!built.uploads.is_empty(), "nothing was uploaded");
        for upload in &built.uploads {
            transfer.wait(upload.timepoint).unwrap();
        }
        built.meshes.iter().map(Vec::len).collect()
    }

    /// The default scene's box, and its texture, are built without a
    /// validation message.
    #[test]
    fn the_default_scene_is_built() {
        assert_eq!(build("assets/scenes/BoxTextured/BoxTextured.gltf"), [1]);
    }

    /// The smoke runs' textured quad is built without a validation message.
    #[test]
    fn the_quad_is_built() {
        assert_eq!(build("crates/import/testdata/quad.gltf"), [1]);
    }
}
