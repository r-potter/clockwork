//! Punctual lights, in photometric units (design 0004, "Lights").

use clockwork_types::LightKind;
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
