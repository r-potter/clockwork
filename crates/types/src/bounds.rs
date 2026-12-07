//! Axis-aligned bounding boxes: a mesh's bounds, and what a camera frames.

use glam::{Mat4, Vec3};

/// An axis-aligned bounding box.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb {
    /// The corner with the least coordinates.
    pub min: Vec3,
    /// The corner with the greatest coordinates.
    pub max: Vec3,
}

impl Aabb {
    /// The box's centre.
    #[must_use]
    pub fn centre(&self) -> Vec3 {
        (self.min + self.max) / 2.0
    }

    /// The radius of the smallest sphere about the centre that holds the
    /// box: half its diagonal.
    #[must_use]
    pub fn radius(&self) -> f32 {
        (self.max - self.min).length() / 2.0
    }

    /// The smallest box containing `points`, or `None` if there are none,
    /// or one isn't finite, which no box can hold.
    pub fn from_points(points: impl IntoIterator<Item = Vec3>) -> Option<Self> {
        let mut points = points.into_iter();
        let first = points.next().filter(|point| point.is_finite())?;
        points.try_fold(
            Self {
                min: first,
                max: first,
            },
            |bounds, point| {
                point.is_finite().then(|| Self {
                    min: bounds.min.min(point),
                    max: bounds.max.max(point),
                })
            },
        )
    }

    /// The smallest box containing both `self` and `other`.
    #[must_use]
    pub fn union(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    /// The smallest axis-aligned box containing `self` transformed by the
    /// affine `transform`, which may rotate, scale or mirror it.
    ///
    /// The centre is transformed, and each axis of the result reaches as far
    /// as the box's extents, projected onto it, do: Arvo's method, exact for
    /// the box's eight corners.
    #[must_use]
    pub fn transformed(self, transform: &Mat4) -> Self {
        let centre = transform.transform_point3(self.centre());
        let extent = (self.max - self.min) * 0.5;
        let linear = transform.transpose();
        let extent = Vec3::new(
            linear.x_axis.truncate().abs().dot(extent),
            linear.y_axis.truncate().abs().dot(extent),
            linear.z_axis.truncate().abs().dot(extent),
        );
        Self {
            min: centre - extent,
            max: centre + extent,
        }
    }

    /// Whether `point` is in the box, or on its surface.
    pub fn contains(&self, point: Vec3) -> bool {
        point.cmpge(self.min).all() && point.cmple(self.max).all()
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::FRAC_PI_4;

    use glam::Quat;

    use super::*;

    /// A box from points is the smallest that holds them, and there's none
    /// for no points, or for a point that isn't finite.
    #[test]
    fn boxes_hold_their_points() {
        let points = [Vec3::new(1.0, -2.0, 0.5), Vec3::new(-1.0, 3.0, 0.0)];
        let bounds = Aabb::from_points(points).expect("there are points");
        assert_eq!(
            bounds,
            Aabb {
                min: Vec3::new(-1.0, -2.0, 0.0),
                max: Vec3::new(1.0, 3.0, 0.5),
            }
        );
        assert!(points.iter().all(|&point| bounds.contains(point)));
        assert!(!bounds.contains(Vec3::new(0.0, 3.5, 0.0)));
        assert_eq!(Aabb::from_points([]), None);
        assert_eq!(Aabb::from_points([Vec3::ZERO, Vec3::NAN]), None);
        assert_eq!(Aabb::from_points([Vec3::INFINITY, Vec3::ZERO]), None);
        let other = Aabb {
            min: Vec3::splat(2.0),
            max: Vec3::splat(4.0),
        };
        assert_eq!(
            bounds.union(other),
            Aabb {
                min: Vec3::new(-1.0, -2.0, 0.0),
                max: Vec3::new(4.0, 4.0, 4.0),
            }
        );
    }

    /// A box's centre is halfway between its corners, and its radius
    /// reaches them.
    #[test]
    fn spheres_reach_the_corners() {
        let bounds = Aabb {
            min: Vec3::new(-1.0, 0.0, 2.0),
            max: Vec3::new(1.0, 4.0, 6.0),
        };
        assert_eq!(bounds.centre(), Vec3::new(0.0, 2.0, 4.0));
        assert_eq!(bounds.radius(), 3.0);
    }

    /// A transformed box holds the transformed corners and no more: a unit
    /// cube turned 45 degrees about Y reaches √2/2 along X and Z, and a
    /// mirror and a translation move it without growing it.
    #[test]
    fn transformed_boxes_fit_their_corners() {
        let cube = Aabb {
            min: Vec3::splat(-0.5),
            max: Vec3::splat(0.5),
        };
        let turned = cube.transformed(&Mat4::from_quat(Quat::from_rotation_y(FRAC_PI_4)));
        let reach = std::f32::consts::SQRT_2 / 2.0;
        assert!(
            turned.max.abs_diff_eq(Vec3::new(reach, 0.5, reach), 1e-6),
            "{turned:?}"
        );
        assert!(turned.min.abs_diff_eq(-turned.max, 1e-6), "{turned:?}");

        let moved = cube.transformed(&Mat4::from_scale_rotation_translation(
            Vec3::new(-2.0, 1.0, 1.0),
            Quat::IDENTITY,
            Vec3::new(10.0, 0.0, 0.0),
        ));
        assert_eq!(
            moved,
            Aabb {
                min: Vec3::new(9.0, -0.5, -0.5),
                max: Vec3::new(11.0, 0.5, 0.5),
            }
        );
    }
}
