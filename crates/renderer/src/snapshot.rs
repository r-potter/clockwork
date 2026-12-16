//! The render snapshot (design 0005, "The render snapshot"): what to draw
//! in one frame, naming the residency's assets by ID.
//!
//! The application builds it from a scene model until the ECS exists, and
//! extraction builds it after (ADR 0007). Every type here is plain data,
//! `Send` and `Sync`, and borrows nothing.

use glam::{Mat4, Vec3};

use crate::{CameraView, LightKind, MaterialId, MeshId};

/// What to draw in one frame: the camera, the instances, the lights, the
/// ambient light, the background and the exposure.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RenderSnapshot {
    /// The camera the frame is seen through.
    pub camera: CameraView,
    /// The meshes to draw, each with a material at a world transform.
    pub instances: Vec<Instance>,
    /// The punctual lights.
    pub lights: Vec<Light>,
    /// The light from the sky and the ground.
    pub ambient: AmbientLight,
    /// The colour where nothing is drawn, as linear RGB radiance, in nits.
    pub background: Vec3,
    /// The exposure, in EV100, before the camera's compensation, which is
    /// its lens's `exposure`, in stops.
    pub ev100: f32,
}

/// A mesh drawn with a material at a world transform.
///
/// The renderer derives the rest of what it needs: whether the instance
/// mirrors, from the transform's determinant, and whether it's masked or
/// blended, from its material.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Instance {
    /// The mesh drawn.
    pub mesh: MeshId,
    /// The material it's drawn with.
    pub material: MaterialId,
    /// From the mesh's space to the world's.
    pub transform: Mat4,
    /// Whether both sides of its triangles are drawn, each lit from the
    /// side that's seen.
    pub double_sided: bool,
}

/// A punctual light, in photometric units. It points down its transform's
/// -Z, as `KHR_lights_punctual`'s lights do.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Light {
    /// What kind of light it is, with its intensity.
    pub kind: LightKind,
    /// Its colour, linear RGB, which its intensity scales.
    pub colour: Vec3,
    /// From the light's space to the world's. Only its translation and
    /// direction are used: its scale isn't.
    pub transform: Mat4,
}

/// Ambient light: a uniform radiance from the sky above and another from
/// the ground below, which shading blends by the normal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmbientLight {
    /// The sky's radiance, as linear RGB, in nits.
    pub sky: Vec3,
    /// The ground's radiance, as linear RGB, in nits.
    pub ground: Vec3,
}

impl Default for AmbientLight {
    /// Light that shows materials in a scene without lights: 0.3 nits of
    /// pale blue from the sky, and 0.1 nits of grey from the ground
    /// (design 0005, "Shading").
    fn default() -> Self {
        let pale_blue = Vec3::new(0.8, 0.9, 1.0);
        Self {
            sky: pale_blue * (0.3 / luminance(pale_blue)),
            ground: Vec3::splat(0.1),
        }
    }
}

/// The luminance of `colour`, linear RGB with the sRGB primaries, by
/// Rec. 709's weights: what it reads as in nits, if it's radiance in nits.
pub(crate) fn luminance(colour: Vec3) -> f32 {
    colour.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}

// The snapshot is built on one thread and read on another.
const _: () = {
    /// Compiles only for types that are `Send` and `Sync`.
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<RenderSnapshot>();
};

#[cfg(test)]
mod tests {
    use super::*;

    /// The default ambient light is 0.3 nits of pale blue from the sky and
    /// 0.1 nits of grey from the ground.
    #[test]
    fn default_ambient_light_is_a_pale_sky_over_grey_ground() {
        let ambient = AmbientLight::default();
        assert!((luminance(ambient.sky) - 0.3).abs() < 1e-6);
        assert!(ambient.sky.z > ambient.sky.y && ambient.sky.y > ambient.sky.x);
        assert!((luminance(ambient.ground) - 0.1).abs() < 1e-6);
        assert_eq!(ambient.ground, Vec3::splat(ambient.ground.x));
    }

    /// Luminance weighs green most and blue least, and white's is its
    /// value.
    #[test]
    fn luminance_weighs_the_primaries() {
        assert!((luminance(Vec3::ONE) - 1.0).abs() < 1e-6);
        let [red, green, blue] = [Vec3::X, Vec3::Y, Vec3::Z].map(luminance);
        assert!(green > red && red > blue);
    }

    /// A default snapshot draws nothing, under the default ambient light,
    /// over a black background, at EV100 0.
    #[test]
    fn default_snapshot_is_empty_black_and_unexposed() {
        let snapshot = RenderSnapshot::default();
        assert!(snapshot.instances.is_empty() && snapshot.lights.is_empty());
        assert_eq!(snapshot.ambient, AmbientLight::default());
        assert_eq!(snapshot.background, Vec3::ZERO);
        assert_eq!(snapshot.ev100, 0.0);
    }
}
