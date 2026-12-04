//! Punctual lights, in photometric units (design 0004, "Lights").

use glam::Vec3;

/// A punctual light, in photometric units. It points down its node's -Z.
///
/// Importers keep the bounds `KHR_lights_punctual` sets, which the fields
/// give, so the renderer can rely on them: a finite intensity of at least
/// 0, a finite range above 0, and spot cone angles with
/// 0 ≤ inner < outer ≤ π/2.
#[derive(Debug, Clone, PartialEq)]
pub struct Light {
    /// The light's name in the file, if it has one.
    pub name: Option<String>,
    /// The light's colour, linear RGB, each component usually from 0 to 1,
    /// and white if the file gives none. It tints the light: how bright it
    /// is is its intensity's to say.
    pub color: Vec3,
    /// What kind of light it is, with its intensity.
    pub kind: LightKind,
}

/// What kind of light a light is, with its intensity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LightKind {
    /// Parallel light from infinitely far away.
    Directional {
        /// The illuminance on a surface facing the light, in lux,
        /// finite and at least 0.
        illuminance: f32,
    },
    /// Light from a point, in every direction.
    Point {
        /// The luminous intensity, in candela, finite and at least 0.
        intensity: f32,
        /// The distance beyond which the light has no effect, in metres,
        /// finite and above 0, or `None` if it reaches everywhere.
        range: Option<f32>,
    },
    /// Light from a point, in a cone.
    Spot {
        /// The luminous intensity, in candela, finite and at least 0.
        intensity: f32,
        /// The distance beyond which the light has no effect, in metres,
        /// finite and above 0, or `None` if it reaches everywhere.
        range: Option<f32>,
        /// The angle from the axis at which the light starts to fall off,
        /// in radians, at least 0 and less than `outer_cone_angle`.
        inner_cone_angle: f32,
        /// The angle from the axis at which the light reaches zero, in
        /// radians, at most π/2.
        outer_cone_angle: f32,
    },
}
