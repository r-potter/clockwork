//! The framing camera (design 0005, R2): the camera a scene is viewed
//! through when its file has none.

use glam::{Mat4, Vec3};

use crate::{Aabb, CameraView, Lens};

/// The framing camera's focal length, in millimetres. On `UsdGeomCamera`'s
/// default 35 mm film gate, it gives a vertical field of view of about 46°,
/// wider than the default 50 mm lens's 17°, which suits looking around a
/// scene.
const FOCAL_LENGTH: f32 = 18.0;

/// How far round to the right of the scene's front the framing camera is,
/// in degrees. The front faces +Z, as glTF's does.
const YAW: f32 = 30.0;

/// How far above the scene's centre the framing camera is, in degrees.
const PITCH: f32 = 20.0;

/// The bounding sphere's least radius, in metres, so that a scene that's a
/// single point is framed from a distance that isn't zero.
const MIN_RADIUS: f32 = 0.01;

/// The near plane's distance from the camera, as a fraction of the
/// bounding sphere's radius. The camera starts about 2.6 radii from the
/// sphere's centre, so this is far closer than anything in the scene, and
/// stays small enough to see what's close by once the camera moves into
/// it. The far plane is infinite, which reverse-Z keeps precise.
const NEAR: f32 = 0.001;

/// A camera that frames `bounds`, in world space, from the front, above
/// and to the right, with the whole bounding sphere in view for a viewport
/// at least as wide as it's tall. With no bounds, as for an empty scene,
/// it frames a sphere of radius 1 at the origin.
///
/// The camera's transform must be finite, so debug builds panic on bounds
/// that would make it infinite or NaN: bounds that aren't finite, and
/// finite ones so large that their centre or radius overflows.
#[must_use]
pub fn framing_camera(bounds: Option<Aabb>) -> CameraView {
    let (centre, radius) = bounds.map_or((Vec3::ZERO, 1.0), |bounds| {
        (bounds.centre(), bounds.radius().max(MIN_RADIUS))
    });
    let lens = Lens {
        focal_length: FOCAL_LENGTH,
        clipping_range: (radius * NEAR, f32::INFINITY),
        ..Lens::default()
    };
    // The sphere just fills the vertical field of view, which, for a
    // viewport at least as wide as it's tall, is the narrower one, when
    // its radius subtends half that field.
    let half_field = (lens.vertical_aperture / 2.0 / lens.focal_length).atan();
    let distance = radius / half_field.sin();
    let (yaw, pitch) = (YAW.to_radians(), PITCH.to_radians());
    let direction = Vec3::new(
        yaw.sin() * pitch.cos(),
        pitch.sin(),
        yaw.cos() * pitch.cos(),
    );
    // The camera looks down its -Z, so its Z axis points away from the
    // centre. Its X axis is level, so the camera doesn't roll.
    let x_axis = Vec3::Y.cross(direction).normalize();
    let y_axis = direction.cross(x_axis);
    let transform = Mat4::from_cols(
        x_axis.extend(0.0),
        y_axis.extend(0.0),
        direction.extend(0.0),
        (centre + direction * distance).extend(1.0),
    );
    // Only the position can fail to be finite. Checking it, rather than
    // the centre and radius, covers every way the position can overflow,
    // and a NaN radius, which `max` above turns into `MIN_RADIUS`.
    debug_assert!(
        transform.is_finite(),
        "can't frame bounds that put the camera at {}: {bounds:?}",
        transform.w_axis.truncate()
    );
    CameraView { transform, lens }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::PI;

    use super::*;

    /// How far outside the image a point may project, for rounding.
    const TOLERANCE: f32 = 1e-4;

    /// A scene's bounds, away from the origin and not a cube.
    fn bounds() -> Aabb {
        Aabb {
            min: Vec3::new(10.0, -2.0, 3.0),
            max: Vec3::new(14.0, 6.0, 5.0),
        }
    }

    /// Points spread over the sphere at `centre` with `radius`: a Fibonacci
    /// lattice, with the poles.
    fn sphere(centre: Vec3, radius: f32) -> Vec<Vec3> {
        let count = 500;
        let mut points: Vec<Vec3> = (0..count)
            .map(|i| {
                let y = 1.0 - 2.0 * (i as f32 + 0.5) / count as f32;
                let around = PI * (3.0 - 5.0_f32.sqrt()) * i as f32;
                let across = (1.0 - y * y).sqrt();
                Vec3::new(across * around.cos(), y, across * around.sin())
            })
            .collect();
        points.extend([Vec3::Y, Vec3::NEG_Y]);
        points
            .iter()
            .map(|point| centre + *point * radius)
            .collect()
    }

    /// The camera looks at the bounds' centre from the front, above and to
    /// the right, with no roll: its X axis is level.
    #[test]
    fn framing_cameras_look_from_the_front_above_and_right() {
        let camera = framing_camera(Some(bounds()));
        let position = camera.transform.transform_point3(Vec3::ZERO);
        let from_centre = position - bounds().centre();
        assert!(from_centre.x > 0.0 && from_centre.y > 0.0 && from_centre.z > 0.0);
        let forward = camera.transform.transform_vector3(Vec3::NEG_Z);
        assert!(forward.normalize().dot(-from_centre.normalize()) > 1.0 - 1e-6);
        assert!(camera.transform.transform_vector3(Vec3::X).y.abs() < 1e-6);
        assert!(camera.transform.transform_vector3(Vec3::Y).y > 0.0);
    }

    /// Every point of the bounding sphere is in the image, and between the
    /// clipping planes, for square and wide viewports, and the sphere
    /// reaches the image's top and bottom.
    #[test]
    fn framing_cameras_see_the_whole_bounding_sphere() {
        let camera = framing_camera(Some(bounds()));
        let points = sphere(bounds().centre(), bounds().radius());
        for aspect in [1.0, 16.0 / 9.0, 3.0] {
            let to_clip = camera.lens.projection(aspect) * camera.transform.inverse();
            let mut top = 0.0_f32;
            for point in &points {
                let clip = to_clip * point.extend(1.0);
                let ndc = clip.truncate() / clip.w;
                assert!(
                    ndc.x.abs() <= 1.0 + TOLERANCE && ndc.y.abs() <= 1.0 + TOLERANCE,
                    "{point} projects to {ndc} at aspect {aspect}"
                );
                assert!(ndc.z > 0.0 && ndc.z <= 1.0, "{point}'s depth is {}", ndc.z);
                top = top.max(ndc.y.abs());
            }
            assert!(top > 0.95, "the sphere reaches only {top} of the way up");
        }
    }

    /// With no bounds, as for an empty scene, the camera frames the unit
    /// sphere at the origin.
    #[test]
    fn empty_scenes_frame_the_unit_sphere() {
        let unit = Aabb {
            min: Vec3::splat(-1.0 / 3.0_f32.sqrt()),
            max: Vec3::splat(1.0 / 3.0_f32.sqrt()),
        };
        let empty = framing_camera(None);
        assert!(empty.transform.is_finite());
        assert!(
            empty
                .transform
                .abs_diff_eq(framing_camera(Some(unit)).transform, 1e-5)
        );
    }

    /// Bounds that aren't finite can't be framed, which debug builds catch.
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "can't frame bounds that put the camera at")]
    fn infinite_bounds_cant_be_framed() {
        let _ = framing_camera(Some(Aabb {
            min: Vec3::ZERO,
            max: Vec3::INFINITY,
        }));
    }

    /// Finite bounds so large that their radius overflows can't be framed
    /// either, which debug builds catch.
    #[test]
    #[cfg(debug_assertions)]
    fn overflowing_bounds_cant_be_framed() {
        // The extent, `max - min`, overflows, and the centre is the origin.
        let extent = Aabb {
            min: Vec3::splat(-f32::MAX),
            max: Vec3::splat(f32::MAX),
        };
        // The extent is finite, but its length, squared on the way, isn't.
        let length = Aabb {
            min: Vec3::ZERO,
            max: Vec3::splat(1e20),
        };
        assert!((length.max - length.min).is_finite() && length.centre().is_finite());
        for bounds in [extent, length] {
            let framed = std::panic::catch_unwind(|| framing_camera(Some(bounds)));
            assert!(framed.is_err(), "{bounds:?} was framed");
        }
    }

    /// A scene that's a single point is framed from close by, but not from
    /// the point itself.
    #[test]
    fn points_are_framed_from_close_by() {
        let point = Vec3::new(1.0, 2.0, 3.0);
        let camera = framing_camera(Some(Aabb {
            min: point,
            max: point,
        }));
        assert!(camera.transform.is_finite());
        let distance = camera
            .transform
            .transform_point3(Vec3::ZERO)
            .distance(point);
        assert!(distance > MIN_RADIUS && distance < 1.0, "{distance}");
        assert!(camera.lens.clipping_range.0 > 0.0);
    }
}
