//! Cameras, as `UsdGeomCamera` describes them (`CLAUDE.md`, "Camera"), and
//! the projections derived from them.

use glam::{Mat4, Vec4};

/// The far plane given to an orthographic camera whose far plane is
/// infinite, in metres: `UsdGeomCamera`'s default. An orthographic
/// projection maps distance to depth linearly, so it needs a finite range.
/// Neither glTF nor USD gives an orthographic camera an infinite one.
const ORTHOGRAPHIC_FAR: f32 = 1_000_000.0;

/// How far a fixed aspect may differ from its apertures' ratio, as a
/// fraction of it, for rounding: an importer computes one from the other.
const ASPECT_TOLERANCE: f32 = 1e-4;

/// A camera's lens and film, as `UsdGeomCamera` describes them: everything
/// about a camera but its name and where it is, which the scene model and
/// the renderer both describe a camera with. A camera looks down its local
/// -Z, with +Y up. `Default` gives `UsdGeomCamera`'s defaults.
///
/// A perspective camera's apertures and focal length are in millimetres,
/// and only their ratio changes what's seen. An orthographic camera's
/// apertures are its extent, in tenths of a world unit, as in USD.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lens {
    /// How the camera projects.
    pub projection: Projection,
    /// The aperture's width: in millimetres, or tenths of a world unit when
    /// orthographic.
    pub horizontal_aperture: f32,
    /// The aperture's height: in millimetres, or tenths of a world unit
    /// when orthographic.
    pub vertical_aperture: f32,
    /// The aperture's horizontal offset, in the aperture's units. A
    /// positive offset moves what's seen to the right, so the image moves
    /// left.
    pub horizontal_aperture_offset: f32,
    /// The aperture's vertical offset, in the aperture's units. A positive
    /// offset moves what's seen up, so the image moves down.
    pub vertical_aperture_offset: f32,
    /// The focal length, in millimetres.
    pub focal_length: f32,
    /// Near and far, in metres. The far plane may be infinite.
    pub clipping_range: (f32, f32),
    /// The lens's f-number. 0 turns depth of field off.
    pub f_stop: f32,
    /// The distance in focus, in metres.
    pub focus_distance: f32,
    /// When the shutter opens, in frames relative to the frame's time.
    pub shutter_open: f64,
    /// When the shutter closes, in frames relative to the frame's time.
    pub shutter_close: f64,
    /// An exposure adjustment, in stops.
    pub exposure: f32,
    /// Width over height, if the file fixes it, which is then
    /// `horizontal_aperture / vertical_aperture`. The projection fits the
    /// apertures themselves, and debug builds check the two agree. `None`
    /// fits the camera to
    /// the viewport: the vertical aperture is kept, and
    /// `horizontal_aperture` is ignored, replaced by the vertical aperture
    /// times the viewport's aspect.
    pub aspect: Option<f32>,
}

impl Default for Lens {
    fn default() -> Self {
        Self {
            projection: Projection::Perspective,
            horizontal_aperture: 20.955,
            vertical_aperture: 15.2908,
            horizontal_aperture_offset: 0.0,
            vertical_aperture_offset: 0.0,
            focal_length: 50.0,
            clipping_range: (1.0, 1_000_000.0),
            f_stop: 0.0,
            focus_distance: 0.0,
            shutter_open: 0.0,
            shutter_close: 0.0,
            exposure: 0.0,
            aspect: None,
        }
    }
}

impl Lens {
    /// The projection from view space to clip space, with reverse-Z, for
    /// a viewport of `aspect`, width over height (design 0005, R1).
    ///
    /// - **Depth:** the near plane maps to depth 1, and the far plane, or
    ///   infinity, to 0.
    /// - **Up:** Y is negated, since Vulkan's clip space has +Y down, so up
    ///   in view space is up in the image. Triangles counter-clockwise from
    ///   the front stay counter-clockwise as seen, so the RHI's default
    ///   front face holds.
    /// - **Fitting:** with no fixed aspect, the vertical aperture is kept,
    ///   and the horizontal one is fitted to the viewport. With a fixed
    ///   aspect, the whole aperture stays in view, extended in whichever
    ///   direction the viewport has room to spare, so the image isn't
    ///   stretched. The offsets shift the fitted aperture.
    ///
    /// `aspect` must be positive and finite, so a caller skips a frame
    /// whose viewport is empty, as a minimized window's is. The near plane
    /// must be before the far plane, and a perspective camera's must be in
    /// front of it, above 0. Otherwise the matrix holds infinities or NaNs,
    /// so debug builds panic.
    #[must_use]
    pub fn projection(&self, aspect: f32) -> Mat4 {
        debug_assert!(
            aspect.is_finite() && aspect > 0.0,
            "a viewport's aspect must be positive and finite, not {aspect}"
        );
        let (near, far) = match self.clipping_range {
            (near, far) if self.projection == Projection::Orthographic && far.is_infinite() => {
                (near, ORTHOGRAPHIC_FAR)
            }
            range => range,
        };
        debug_assert!(
            near < far && (near > 0.0 || self.projection == Projection::Orthographic),
            "{:?} cameras can't clip to {near}..{far}",
            self.projection
        );
        let (width, height) = self.fitted_aperture(aspect);
        // The offsets, as fractions of the aperture's half-extents: where
        // the centre of what's seen moves to, in normalized device
        // coordinates.
        let offset_x = 2.0 * self.horizontal_aperture_offset / width;
        let offset_y = 2.0 * self.vertical_aperture_offset / height;
        match self.projection {
            Projection::Perspective => {
                let scale_x = 2.0 * self.focal_length / width;
                let scale_y = 2.0 * self.focal_length / height;
                // Depth is (a z + b) / -z, which is 1 at the near plane
                // and 0 at the far plane: near / -z with no far plane.
                let (a, b) = if far.is_finite() {
                    (near / (far - near), near * far / (far - near))
                } else {
                    (0.0, near)
                };
                Mat4::from_cols(
                    Vec4::new(scale_x, 0.0, 0.0, 0.0),
                    Vec4::new(0.0, -scale_y, 0.0, 0.0),
                    Vec4::new(offset_x, -offset_y, a, -1.0),
                    Vec4::new(0.0, 0.0, b, 0.0),
                )
            }
            Projection::Orthographic => {
                // The apertures are in tenths of a world unit, so half the
                // width is width / 20 world units.
                let scale_x = 20.0 / width;
                let scale_y = 20.0 / height;
                Mat4::from_cols(
                    Vec4::new(scale_x, 0.0, 0.0, 0.0),
                    Vec4::new(0.0, -scale_y, 0.0, 0.0),
                    Vec4::new(0.0, 0.0, 1.0 / (far - near), 0.0),
                    Vec4::new(-offset_x, offset_y, far / (far - near), 1.0),
                )
            }
        }
    }

    /// The aperture's width and height, in its units, fitted to a viewport
    /// of `aspect`, as [`Lens::projection`] describes.
    fn fitted_aperture(&self, aspect: f32) -> (f32, f32) {
        let height = self.vertical_aperture;
        if let Some(fixed) = self.aspect {
            let apertures = self.horizontal_aperture / height;
            debug_assert!(
                (apertures - fixed).abs() <= ASPECT_TOLERANCE * fixed,
                "a fixed aspect of {fixed} disagrees with apertures of {apertures}"
            );
        }
        match self.aspect {
            // A fixed aperture wider than the viewport keeps its width, and
            // gains height.
            Some(_) if self.horizontal_aperture > height * aspect => {
                (self.horizontal_aperture, self.horizontal_aperture / aspect)
            }
            // Otherwise the height is kept, and the width is fitted to the
            // viewport: widening a fixed aperture, or in place of the
            // horizontal aperture when the aspect isn't fixed.
            _ => (height * aspect, height),
        }
    }
}

/// How a camera projects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Projection {
    /// Things further away are smaller.
    Perspective,
    /// Things are the same size at every distance.
    Orthographic,
}

#[cfg(test)]
mod tests {
    use glam::{Vec2, Vec3};
    use proptest::prelude::*;

    use super::*;

    /// How close projected coordinates must be to what's expected.
    const TOLERANCE: f32 = 1e-5;

    /// Where `lens` projects `point`, in view space, for a viewport of
    /// `aspect`: in normalized device coordinates, with +Y down, and depth.
    fn project(lens: &Lens, aspect: f32, point: Vec3) -> Vec3 {
        let clip = lens.projection(aspect) * point.extend(1.0);
        clip.truncate() / clip.w
    }

    /// Asserts that `actual` is within [`TOLERANCE`] of `expected`.
    #[track_caller]
    fn assert_near(actual: Vec3, expected: Vec3) {
        assert!(
            actual.abs_diff_eq(expected, TOLERANCE),
            "{actual} isn't {expected}"
        );
    }

    /// A perspective lens with a 2 metre clipping range, for the depth tests.
    fn perspective() -> Lens {
        Lens {
            clipping_range: (0.5, 2.5),
            ..Lens::default()
        }
    }

    /// An orthographic lens, 4 metres wide and 2 metres high, with a fixed
    /// aspect, as glTF's orthographic cameras have.
    fn orthographic() -> Lens {
        Lens {
            projection: Projection::Orthographic,
            horizontal_aperture: 40.0,
            vertical_aperture: 20.0,
            clipping_range: (0.5, 2.5),
            aspect: Some(2.0),
            ..Lens::default()
        }
    }

    /// The near plane maps to depth 1 and the far plane to 0, in each
    /// projection.
    #[test]
    fn near_is_one_and_far_is_zero() {
        for lens in [perspective(), orthographic()] {
            assert_near(project(&lens, 2.0, Vec3::new(0.0, 0.0, -0.5)), Vec3::Z);
            assert_near(project(&lens, 2.0, Vec3::new(0.0, 0.0, -2.5)), Vec3::ZERO);
        }
    }

    /// With no far plane, a perspective projection maps the near plane to
    /// depth 1, and depth falls as near over distance, towards 0 at
    /// infinity.
    #[test]
    fn infinite_far_planes_approach_zero() {
        let lens = Lens {
            clipping_range: (0.1, f32::INFINITY),
            ..Lens::default()
        };
        assert_near(project(&lens, 1.0, Vec3::new(0.0, 0.0, -0.1)), Vec3::Z);
        assert_near(
            project(&lens, 1.0, Vec3::new(0.0, 0.0, -1000.0)),
            Vec3::new(0.0, 0.0, 1e-4),
        );
        assert!(project(&lens, 1.0, Vec3::new(0.0, 0.0, -1e30)).z >= 0.0);
    }

    /// An orthographic camera with no far plane is given `UsdGeomCamera`'s
    /// default one.
    #[test]
    fn orthographic_infinite_far_planes_are_usds_default() {
        let lens = Lens {
            clipping_range: (0.5, f32::INFINITY),
            ..orthographic()
        };
        assert_near(project(&lens, 2.0, Vec3::new(0.0, 0.0, -0.5)), Vec3::Z);
        let far = project(&lens, 2.0, Vec3::new(0.0, 0.0, -ORTHOGRAPHIC_FAR));
        assert!(far.z.abs() < TOLERANCE, "{far}");
    }

    /// A perspective camera's vertical field of view is what its vertical
    /// aperture and focal length give: a point at the top of it lands on
    /// the image's top edge, and one above the view axis in the image's top
    /// half, which is -Y in Vulkan's normalized device coordinates.
    #[test]
    fn perspective_field_of_view_is_the_apertures() {
        let lens = Lens::default();
        let tan_half = lens.vertical_aperture / 2.0 / lens.focal_length;
        assert_near(
            project(&lens, 1.5, Vec3::new(0.0, 3.0 * tan_half, -3.0)),
            project(&lens, 1.5, Vec3::new(0.0, 0.0, -3.0)) - Vec3::Y,
        );
        assert!(project(&lens, 1.5, Vec3::new(0.0, 0.1, -3.0)).y < 0.0);
        // With no fixed aspect, the horizontal aperture is fitted to the
        // viewport, so the image's right edge is 1.5 times as far out.
        let right = project(&lens, 1.5, Vec3::new(3.0 * 1.5 * tan_half, 0.0, -3.0));
        assert!((right.x - 1.0).abs() < TOLERANCE, "{right}");
    }

    /// An orthographic camera's extent is its apertures, in tenths of a
    /// world unit, and the image is up the right way.
    #[test]
    fn orthographic_extent_is_the_apertures() {
        let lens = orthographic();
        let corner = project(&lens, 2.0, Vec3::new(2.0, 1.0, -1.0));
        assert_near(
            Vec3::new(corner.x, corner.y, 0.0),
            Vec3::new(1.0, -1.0, 0.0),
        );
        assert!(project(&lens, 2.0, Vec3::new(0.0, 0.1, -1.0)).y < 0.0);
    }

    /// Lenses with a fixed 2:1 aperture, 40 by 20 in its units, one for
    /// each projection. They see the same at a distance of 1 metre: the
    /// perspective lens's 10 mm focal length makes its field 4 metres wide
    /// there, as the orthographic lens is everywhere.
    fn fixed() -> [Lens; 2] {
        let perspective = Lens {
            horizontal_aperture: 40.0,
            vertical_aperture: 20.0,
            focal_length: 10.0,
            aspect: Some(2.0),
            ..perspective()
        };
        [perspective, orthographic()]
    }

    /// Where `lens` projects `point`, 1 metre in front of it, in the image,
    /// for a viewport of `aspect`.
    fn image_point(lens: &Lens, aspect: f32, point: Vec2) -> Vec2 {
        project(lens, aspect, point.extend(-1.0)).truncate()
    }

    /// A fixed aspect keeps the whole aperture in view, however the
    /// viewport's aspect differs, extending it in the direction the
    /// viewport has room to spare rather than stretching it, in each
    /// projection.
    #[test]
    fn fixed_apertures_stay_in_view() {
        for lens in fixed() {
            // A square viewport: the 4 metre width is kept, and the height
            // grows to match it.
            assert_near(
                image_point(&lens, 1.0, Vec2::new(2.0, 2.0)).extend(0.0),
                Vec3::new(1.0, -1.0, 0.0),
            );
            // A wider viewport: the 2 metre height is kept, and the width
            // grows.
            assert_near(
                image_point(&lens, 4.0, Vec2::new(4.0, 1.0)).extend(0.0),
                Vec3::new(1.0, -1.0, 0.0),
            );
        }
    }

    /// Positive aperture offsets move what's seen right and up, so a point
    /// on the view axis moves left and down in the image, by the offset's
    /// fraction of the half-aperture, in each projection. On a fitted
    /// aperture, it's a fraction of the fitted aperture.
    #[test]
    fn offsets_shift_the_image() {
        for lens in fixed() {
            let shifted = Lens {
                horizontal_aperture_offset: 10.0,
                vertical_aperture_offset: 5.0,
                ..lens
            };
            // The aperture as it is: a quarter of each extent moves the
            // centre halfway to the edge.
            assert_near(
                image_point(&shifted, 2.0, Vec2::ZERO).extend(0.0),
                Vec3::new(-0.5, 0.5, 0.0),
            );
            // Fitted to a square viewport, the aperture is 40 high, so the
            // vertical offset is an eighth of it.
            assert_near(
                image_point(&shifted, 1.0, Vec2::ZERO).extend(0.0),
                Vec3::new(-0.5, 0.25, 0.0),
            );
        }
    }

    /// A triangle counter-clockwise as seen from the camera is
    /// counter-clockwise as Vulkan reckons it, in framebuffer coordinates
    /// with +Y down, which the RHI's default front face draws.
    #[test]
    fn counter_clockwise_triangles_stay_counter_clockwise() {
        for lens in [perspective(), orthographic()] {
            let corners = [Vec3::ZERO, Vec3::X, Vec3::Y]
                .map(|corner| project(&lens, 2.0, corner * 0.2 - Vec3::Z).truncate());
            // Vulkan's signed area, which is positive for a
            // counter-clockwise triangle.
            let area = -0.5
                * (0..3)
                    .map(|i| corners[i].perp_dot(corners[(i + 1) % 3]))
                    .sum::<f32>();
            assert!(area > 0.0, "{corners:?}");
        }
    }

    /// An empty viewport, as a minimized window has, has no aspect to fit
    /// to, which debug builds catch.
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "a viewport's aspect must be positive and finite, not NaN")]
    fn empty_viewports_have_no_projection() {
        let _ = Lens::default().projection(f32::NAN);
    }

    /// A perspective camera can't clip at or behind its own position, which
    /// debug builds catch.
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "Perspective cameras can't clip to 0..100")]
    fn perspective_cameras_clip_in_front() {
        let lens = Lens {
            clipping_range: (0.0, 100.0),
            ..Lens::default()
        };
        let _ = lens.projection(1.0);
    }

    /// An orthographic camera may clip at its own position, or behind it,
    /// but its near plane must still be before its far plane.
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "Orthographic cameras can't clip to 2..1")]
    fn clipping_ranges_run_forwards() {
        let lens = Lens {
            clipping_range: (-1.0, 1.0),
            ..orthographic()
        };
        assert!(lens.projection(2.0).is_finite());
        let lens = Lens {
            clipping_range: (2.0, 1.0),
            ..orthographic()
        };
        let _ = lens.projection(2.0);
    }

    /// A fixed aspect that disagrees with the apertures, which debug builds
    /// catch.
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "a fixed aspect of 1.7777778 disagrees with apertures of")]
    fn fixed_aspects_match_the_apertures() {
        let lens = Lens {
            aspect: Some(16.0 / 9.0),
            ..Lens::default()
        };
        let _ = lens.projection(1.0);
    }

    proptest! {
        /// Depth is in [0, 1] between the clipping planes, and falls with
        /// distance, in each projection.
        #[test]
        fn depth_falls_with_distance(
            orthographic in any::<bool>(),
            near in 0.01_f32..10.0,
            range in 0.1_f32..1000.0,
            infinite in any::<bool>(),
            a in 0.0_f32..1.0,
            b in 0.0_f32..1.0,
        ) {
            let far = near + range;
            let lens = Lens {
                projection: if orthographic {
                    Projection::Orthographic
                } else {
                    Projection::Perspective
                },
                clipping_range: (near, if infinite { f32::INFINITY } else { far }),
                ..Lens::default()
            };
            let (nearer, further) = (a.min(b), a.max(b));
            let depth = |t: f32| project(&lens, 1.0, Vec3::new(0.0, 0.0, -(near + t * range))).z;
            let in_range = -TOLERANCE..=1.0 + TOLERANCE;
            prop_assert!(in_range.contains(&depth(nearer)), "{}", depth(nearer));
            prop_assert!(in_range.contains(&depth(further)), "{}", depth(further));
            prop_assert!(depth(further) <= depth(nearer));
        }
    }

    /// A default lens has every one of `UsdGeomCamera`'s defaults, as the
    /// scene model's default camera does: a 50 mm lens on a 35 mm film
    /// gate, with depth of field off, and no aspect fixed.
    #[test]
    fn lenses_default_to_usd_geom_camera() {
        assert_eq!(
            Lens::default(),
            Lens {
                projection: Projection::Perspective,
                horizontal_aperture: 20.955,
                vertical_aperture: 15.2908,
                horizontal_aperture_offset: 0.0,
                vertical_aperture_offset: 0.0,
                focal_length: 50.0,
                clipping_range: (1.0, 1_000_000.0),
                f_stop: 0.0,
                focus_distance: 0.0,
                shutter_open: 0.0,
                shutter_close: 0.0,
                exposure: 0.0,
                aspect: None,
            }
        );
    }
}
