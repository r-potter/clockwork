//! Kinds of punctual light, in photometric units.

/// What kind of light a light is, with its intensity.
///
/// The fields' bounds are the ones `KHR_lights_punctual` sets. The type
/// doesn't enforce them: whoever makes a `LightKind` keeps them, as the
/// scene model's importers do and its check verifies, so the renderer can
/// rely on them.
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
