//! What the scene's shaders read each frame (design 0005, "GPU data"): a
//! draw's push data, the frame's constants, and its instances and lights.
//!
//! Each structure is laid out as its namesake in the shaders is, with a
//! size assertion beside it. Matrices are column-major, as `glam` stores
//! them. `SceneFrame::prepare` writes them into the transient frame.
#![cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "`SceneFrame::prepare` writes them, later in render-technique"
    )
)]

use std::mem::size_of;

use bytemuck::{Pod, Zeroable};
use clockwork_rhi::GpuAddress;
use glam::{Mat3, Mat4, Vec3, Vec4};

use crate::{Instance, Light, LightKind, Projection, RenderSnapshot, exposure_scale};

/// A draw's push data, as `DrawPushData` in the shaders lays it out: the
/// addresses of everything it reads.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub(crate) struct DrawPushData {
    /// The frame's [`FrameConstants`].
    pub(crate) frame: u64,
    /// The instance's [`GpuInstance`].
    pub(crate) instance: u64,
    /// The mesh's `GpuMesh`, at the start of its vertex buffer.
    pub(crate) mesh: u64,
    /// The material's `GpuMaterial`, in the material table.
    pub(crate) material: u64,
}

// Four pointers, as the shaders' `DrawPushData` is.
const _: () = assert!(size_of::<DrawPushData>() == 32);

/// What every draw in a frame reads, as `FrameConstants` in the shaders
/// lays it out.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub(crate) struct FrameConstants {
    /// From world space to view space.
    pub(crate) view: Mat4,
    /// From view space to clip space, with reverse-Z.
    pub(crate) projection: Mat4,
    /// From world space to clip space: `projection * view`.
    pub(crate) view_projection: Mat4,
    /// Where surfaces are seen from: the camera's position, with w 1, for
    /// a perspective camera, or for an orthographic one the direction it
    /// looks from, its +Z, with w 0. The direction to the viewer from a
    /// point `p` is then `normalize(eye.xyz - p * eye.w)`.
    pub(crate) eye: Vec4,
    /// The sky's radiance, as linear RGB, in nits.
    pub(crate) ambient_sky: Vec3,
    /// How many [`GpuLight`]s there are at `lights`.
    pub(crate) light_count: u32,
    /// The ground's radiance, as linear RGB, in nits.
    pub(crate) ambient_ground: Vec3,
    /// What the forward pass multiplies radiance by, from
    /// [`exposure_scale`].
    pub(crate) exposure_scale: f32,
    /// The colour where nothing is drawn, as linear RGB radiance, in nits.
    pub(crate) background: Vec3,
    /// Keeps `lights` 16-byte aligned.
    pub(crate) padding_0: u32,
    /// The address of the frame's [`GpuLight`]s.
    pub(crate) lights: u64,
    /// Rounds the size up to 16 bytes.
    pub(crate) padding_1: u64,
}

// Three matrices and five 16-byte rows, as the shaders' `FrameConstants` is.
const _: () = assert!(size_of::<FrameConstants>() == 3 * 64 + 5 * 16);

impl FrameConstants {
    /// The constants for `snapshot`, seen in a viewport of `aspect`, width
    /// over height, with its lights written at `lights`.
    pub(crate) fn new(snapshot: &RenderSnapshot, aspect: f32, lights: GpuAddress) -> Self {
        let camera = &snapshot.camera;
        let view = camera.transform.inverse();
        let projection = camera.lens.projection(aspect);
        Self {
            view,
            projection,
            view_projection: projection * view,
            eye: match camera.lens.projection {
                Projection::Perspective => camera.transform.w_axis,
                Projection::Orthographic => {
                    camera.transform.z_axis.truncate().normalize().extend(0.0)
                }
            },
            ambient_sky: snapshot.ambient.sky,
            light_count: u32::try_from(snapshot.lights.len())
                .expect("a snapshot has fewer than 2³² lights"),
            ambient_ground: snapshot.ambient.ground,
            exposure_scale: exposure_scale(snapshot.ev100, camera.lens.exposure),
            background: snapshot.background,
            padding_0: 0,
            lights: lights.0,
            padding_1: 0,
        }
    }
}

/// [`GpuInstance::flags`]: the instance's transform mirrors, so its
/// triangles' winding is flipped.
pub(crate) const INSTANCE_MIRRORED: u32 = 1;

/// [`GpuInstance::flags`]: both sides of the instance's triangles are
/// drawn, each lit from the side that's seen.
pub(crate) const INSTANCE_DOUBLE_SIDED: u32 = 2;

/// What the shaders read of an instance, as `GpuInstance` in the shaders
/// lays it out.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub(crate) struct GpuInstance {
    /// From the mesh's space to the world's.
    pub(crate) transform: Mat4,
    /// Transforms the mesh's normals into the world's, up to a positive
    /// scale, which the shaders normalize away: the transform's inverse
    /// transpose, as its cofactor matrix. Its three columns are `float4`s,
    /// whose last components are 0.
    pub(crate) normal_matrix: [Vec4; 3],
    /// [`INSTANCE_MIRRORED`] and [`INSTANCE_DOUBLE_SIDED`].
    pub(crate) flags: u32,
    /// Rounds the size up to 16 bytes.
    pub(crate) padding: [u32; 3],
}

// A matrix, three columns and a row of flags, as the shaders' `GpuInstance`
// is.
const _: () = assert!(size_of::<GpuInstance>() == 64 + 3 * 16 + 16);

impl GpuInstance {
    /// What the shaders read of `instance`.
    pub(crate) fn new(instance: &Instance) -> Self {
        let linear = Mat3::from_mat4(instance.transform);
        let [x, y, z] = [linear.x_axis, linear.y_axis, linear.z_axis];
        let determinant = linear.determinant();
        // The cofactor matrix is the inverse transpose times the
        // determinant, so it needs no division, stays finite for a
        // transform that flattens the mesh, and maps the normals of a
        // flattened plane's own triangles correctly. Its sign is the
        // determinant's, which would turn a mirrored instance's normals
        // inwards, so it's taken away.
        let sign = if determinant < 0.0 { -1.0 } else { 1.0 };
        let normal_matrix =
            [y.cross(z), z.cross(x), x.cross(y)].map(|column| (column * sign).extend(0.0));
        let mut flags = 0;
        if determinant < 0.0 {
            flags |= INSTANCE_MIRRORED;
        }
        if instance.double_sided {
            flags |= INSTANCE_DOUBLE_SIDED;
        }
        Self {
            transform: instance.transform,
            normal_matrix,
            flags,
            padding: [0; 3],
        }
    }
}

/// [`GpuLight::kind`] for a directional light.
pub(crate) const LIGHT_DIRECTIONAL: u32 = 0;

/// [`GpuLight::kind`] for a point light.
pub(crate) const LIGHT_POINT: u32 = 1;

/// [`GpuLight::kind`] for a spot light.
pub(crate) const LIGHT_SPOT: u32 = 2;

/// The smallest difference between a spot light's inner and outer cones'
/// cosines that its cone scale divides by, as `KHR_lights_punctual`
/// suggests, so equal angles give a hard edge rather than a division by 0.
const MIN_CONE_COSINE_DIFFERENCE: f32 = 0.001;

/// What the shaders read of a light, as `GpuLight` in the shaders lays it
/// out.
///
/// The shaders apply the range window and cone attenuation to every point
/// and spot light: a light without a range has an inverse range of 0,
/// whose window is 1, and a point light's cone scale and offset are 0 and
/// 1, whose attenuation is 1.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub(crate) struct GpuLight {
    /// Its colour times its illuminance, in lux, or its intensity, in
    /// candela.
    pub(crate) colour: Vec3,
    /// [`LIGHT_DIRECTIONAL`], [`LIGHT_POINT`] or [`LIGHT_SPOT`].
    pub(crate) kind: u32,
    /// Its position, in world space. A directional light's isn't used.
    pub(crate) position: Vec3,
    /// 1 over its range, in metres, or 0 if it reaches everywhere. The
    /// range window is `clamp(1 − (d × inverse_range)⁴, 0, 1)²`.
    pub(crate) inverse_range: f32,
    /// The direction its light travels, its transform's -Z, normalized,
    /// in world space. A point light's isn't used.
    pub(crate) direction: Vec3,
    /// With `cone_offset`, gives the cone attenuation for a direction at
    /// cosine `c` from the axis: `clamp(c × scale + offset, 0, 1)²`.
    pub(crate) cone_scale: f32,
    /// See `cone_scale`.
    pub(crate) cone_offset: f32,
    /// Rounds the size up to 16 bytes.
    pub(crate) padding: [u32; 3],
}

// Four 16-byte rows, as the shaders' `GpuLight` is.
const _: () = assert!(size_of::<GpuLight>() == 4 * 16);

impl GpuLight {
    /// What the shaders read of `light`.
    pub(crate) fn new(light: &Light) -> Self {
        let inverse = |range: Option<f32>| range.map_or(0.0, f32::recip);
        let (kind, intensity, inverse_range, cone_scale, cone_offset) = match light.kind {
            LightKind::Directional { illuminance } => {
                (LIGHT_DIRECTIONAL, illuminance, 0.0, 0.0, 1.0)
            }
            LightKind::Point { intensity, range } => {
                (LIGHT_POINT, intensity, inverse(range), 0.0, 1.0)
            }
            LightKind::Spot {
                intensity,
                range,
                inner_cone_angle,
                outer_cone_angle,
            } => {
                let (inner, outer) = (inner_cone_angle.cos(), outer_cone_angle.cos());
                let scale = 1.0 / (inner - outer).max(MIN_CONE_COSINE_DIFFERENCE);
                (LIGHT_SPOT, intensity, inverse(range), scale, -outer * scale)
            }
        };
        Self {
            colour: light.colour * intensity,
            kind,
            position: light.transform.w_axis.truncate(),
            inverse_range,
            direction: (-light.transform.z_axis.truncate()).normalize_or_zero(),
            cone_scale,
            cone_offset,
            padding: [0; 3],
        }
    }

    /// The cone attenuation for a direction at cosine `cosine` from the
    /// light's axis, as the shaders compute it.
    #[cfg(test)]
    fn cone_attenuation(&self, cosine: f32) -> f32 {
        (cosine * self.cone_scale + self.cone_offset)
            .clamp(0.0, 1.0)
            .powi(2)
    }

    /// The range window at `distance`, in metres, as the shaders compute
    /// it.
    #[cfg(test)]
    fn range_window(&self, distance: f32) -> f32 {
        (1.0 - (distance * self.inverse_range).powi(4))
            .clamp(0.0, 1.0)
            .powi(2)
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::FRAC_PI_4;

    use glam::Quat;

    use super::*;
    use crate::{AmbientLight, CameraView, Lens, MaterialId, MeshId};

    /// An instance of mesh and material 0 at `transform`.
    fn instance(transform: Mat4) -> Instance {
        Instance {
            mesh: MeshId(0),
            material: MaterialId(0),
            transform,
            double_sided: false,
        }
    }

    /// A white light of `kind`, at (1, 2, 3), pointing down the world's -Y.
    fn light(kind: LightKind) -> Light {
        Light {
            kind,
            colour: Vec3::ONE,
            transform: Mat4::from_rotation_translation(
                Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2),
                Vec3::new(1.0, 2.0, 3.0),
            ),
        }
    }

    /// Asserts that two vectors are equal to within rounding.
    fn assert_near(actual: Vec3, expected: Vec3) {
        assert!(actual.abs_diff_eq(expected, 1e-5), "{actual} != {expected}");
    }

    /// The constants carry the camera's matrices and eye, the exposure
    /// with the lens's compensation, the ambient light, the background and
    /// the lights.
    #[test]
    fn frame_constants_carry_the_snapshot() {
        let transform =
            Mat4::from_rotation_translation(Quat::from_rotation_y(0.5), Vec3::new(1.0, 2.0, 3.0));
        let lens = Lens {
            exposure: 1.0,
            ..Lens::default()
        };
        let snapshot = RenderSnapshot {
            camera: CameraView { transform, lens },
            lights: vec![light(LightKind::Directional { illuminance: 1.0 }); 3],
            ambient: AmbientLight {
                sky: Vec3::X,
                ground: Vec3::Y,
            },
            background: Vec3::Z,
            ev100: 2.0,
            ..RenderSnapshot::default()
        };
        let constants = FrameConstants::new(&snapshot, 1.5, GpuAddress(0x2000));
        assert!((constants.view * transform).abs_diff_eq(Mat4::IDENTITY, 1e-5));
        assert_eq!(constants.projection, lens.projection(1.5));
        assert_eq!(
            constants.view_projection,
            constants.projection * constants.view
        );
        assert_eq!(constants.eye, Vec4::new(1.0, 2.0, 3.0, 1.0));
        assert_eq!(constants.exposure_scale, exposure_scale(2.0, 1.0));
        assert_eq!(
            (
                constants.ambient_sky,
                constants.ambient_ground,
                constants.background
            ),
            (Vec3::X, Vec3::Y, Vec3::Z)
        );
        assert_eq!((constants.light_count, constants.lights), (3, 0x2000));
    }

    /// An orthographic camera is seen from the direction it looks from,
    /// rather than from its position.
    #[test]
    fn orthographic_cameras_are_seen_from_a_direction() {
        let lens = Lens {
            projection: Projection::Orthographic,
            ..Lens::default()
        };
        let transform = Mat4::from_rotation_translation(
            Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
            Vec3::new(1.0, 2.0, 3.0),
        );
        let snapshot = RenderSnapshot {
            camera: CameraView { transform, lens },
            ..RenderSnapshot::default()
        };
        let constants = FrameConstants::new(&snapshot, 1.0, GpuAddress(0));
        // Turned a quarter about +Y, the camera's +Z is the world's +X.
        assert!(
            constants.eye.abs_diff_eq(Vec4::X, 1e-6),
            "{}",
            constants.eye
        );
    }

    /// The normal matrix keeps normals perpendicular to the surface under a
    /// non-uniform scale, which the transform itself doesn't.
    #[test]
    fn normals_stay_perpendicular_under_non_uniform_scale() {
        let transform = Mat4::from_rotation_z(0.3) * Mat4::from_scale(Vec3::new(4.0, 1.0, 1.0));
        let gpu = GpuInstance::new(&instance(transform));
        let normal_matrix = Mat3::from_cols(
            gpu.normal_matrix[0].truncate(),
            gpu.normal_matrix[1].truncate(),
            gpu.normal_matrix[2].truncate(),
        );
        // The diagonal face x + y = 0 has the normal (1, 1, 0).
        let along_face = transform.transform_vector3(Vec3::new(1.0, -1.0, 0.0));
        let normal = normal_matrix * Vec3::new(1.0, 1.0, 0.0);
        assert!(
            along_face.dot(normal).abs() < 1e-4,
            "{}",
            along_face.dot(normal)
        );
        assert!(gpu.normal_matrix.iter().all(|column| column.w == 0.0));
        assert_eq!(gpu.flags, 0);
    }

    /// A mirrored instance is flagged, and its normals still point out of
    /// the surface, as the mirrored surface's do.
    #[test]
    fn mirrored_instances_are_flagged_with_outward_normals() {
        let gpu = GpuInstance::new(&instance(Mat4::from_scale(Vec3::new(-2.0, 1.0, 1.0))));
        assert_eq!(gpu.flags, INSTANCE_MIRRORED);
        // The face x = 1 mirrors to x = -2, facing -X.
        let normal = gpu.normal_matrix[0].truncate();
        assert!(
            normal.x < 0.0 && normal.y == 0.0 && normal.z == 0.0,
            "{normal}"
        );
    }

    /// A transform that flattens a mesh onto a plane keeps the normals of
    /// triangles in that plane, finite, where an inverse would divide by 0.
    #[test]
    fn flattened_instances_keep_their_planes_normals() {
        let gpu = GpuInstance::new(&instance(Mat4::from_scale(Vec3::new(1.0, 1.0, 0.0))));
        let normal = gpu.normal_matrix[2].truncate();
        assert_eq!(normal, Vec3::Z);
        assert!(gpu.normal_matrix.iter().all(|column| column.is_finite()));
    }

    /// A double-sided instance is flagged, as well as mirrored if it is.
    #[test]
    fn double_sided_instances_are_flagged() {
        let mut mirrored = instance(Mat4::from_scale(Vec3::new(1.0, -1.0, 1.0)));
        mirrored.double_sided = true;
        assert_eq!(
            GpuInstance::new(&mirrored).flags,
            INSTANCE_MIRRORED | INSTANCE_DOUBLE_SIDED
        );
    }

    /// A directional light is its colour times its illuminance, travelling
    /// down its -Z, with no range or cone.
    #[test]
    fn directional_lights_carry_illuminance_and_direction() {
        let mut sun = light(LightKind::Directional { illuminance: 5.0 });
        sun.colour = Vec3::new(1.0, 0.5, 0.25);
        let gpu = GpuLight::new(&sun);
        assert_eq!(gpu.kind, LIGHT_DIRECTIONAL);
        assert_eq!(gpu.colour, Vec3::new(5.0, 2.5, 1.25));
        assert_near(gpu.direction, Vec3::NEG_Y);
        assert_eq!(
            (gpu.range_window(1e6), gpu.cone_attenuation(-1.0)),
            (1.0, 1.0)
        );
    }

    /// A point light is at its transform's translation, its window reaching
    /// 0 at its range, or never without one, and its cone has no effect.
    #[test]
    fn point_lights_fall_off_within_their_range() {
        let gpu = GpuLight::new(&light(LightKind::Point {
            intensity: 100.0,
            range: Some(10.0),
        }));
        assert_eq!(gpu.kind, LIGHT_POINT);
        assert_eq!(
            (gpu.colour, gpu.position),
            (Vec3::splat(100.0), Vec3::new(1.0, 2.0, 3.0))
        );
        assert_eq!(gpu.range_window(0.0), 1.0);
        assert!(gpu.range_window(5.0) > 0.0 && gpu.range_window(5.0) < 1.0);
        assert_eq!(gpu.range_window(10.0), 0.0);
        assert_eq!(gpu.cone_attenuation(-1.0), 1.0);
        let unbounded = GpuLight::new(&light(LightKind::Point {
            intensity: 100.0,
            range: None,
        }));
        assert_eq!(
            (unbounded.inverse_range, unbounded.range_window(1e6)),
            (0.0, 1.0)
        );
    }

    /// A spot light is full inside its inner cone, dark outside its outer
    /// cone, and in between at the cosines between.
    #[test]
    fn spot_lights_fall_off_between_their_cones() {
        let (inner, outer) = (FRAC_PI_4 / 2.0, FRAC_PI_4);
        let gpu = GpuLight::new(&light(LightKind::Spot {
            intensity: 100.0,
            range: None,
            inner_cone_angle: inner,
            outer_cone_angle: outer,
        }));
        assert_eq!(gpu.kind, LIGHT_SPOT);
        assert_near(gpu.direction, Vec3::NEG_Y);
        assert_eq!(gpu.cone_attenuation(1.0), 1.0);
        assert!((gpu.cone_attenuation(inner.cos()) - 1.0).abs() < 1e-5);
        assert!(gpu.cone_attenuation(outer.cos()).abs() < 1e-5);
        assert_eq!(gpu.cone_attenuation(0.0), 0.0);
        let between = gpu.cone_attenuation(((inner + outer) / 2.0).cos());
        assert!(between > 0.0 && between < 1.0, "{between}");
    }

    /// A spot light whose cones are equal has a hard edge, rather than
    /// dividing by 0.
    #[test]
    fn spot_lights_with_equal_cones_have_a_hard_edge() {
        let gpu = GpuLight::new(&light(LightKind::Spot {
            intensity: 1.0,
            range: None,
            inner_cone_angle: FRAC_PI_4,
            outer_cone_angle: FRAC_PI_4,
        }));
        assert!(gpu.cone_scale.is_finite() && gpu.cone_offset.is_finite());
        assert_eq!(gpu.cone_attenuation((FRAC_PI_4 - 0.01).cos()), 1.0);
        assert_eq!(gpu.cone_attenuation((FRAC_PI_4 + 0.01).cos()), 0.0);
    }
}
