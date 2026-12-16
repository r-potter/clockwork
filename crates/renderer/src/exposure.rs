//! Exposure (design 0005, "Shading", R11): metering a scene's light as an
//! EV100, and the scale the forward pass applies for it.
//!
//! An EV100 is the exposure value a camera at ISO 100 would use. The
//! lights are photometric, so a scene lit by the sun meters about 15, as a
//! photographer's meter would read it, and an indoor scene a few stops
//! less.

use std::f32::consts::PI;

use crate::snapshot::luminance;
use crate::{Aabb, AmbientLight, Light, LightKind};

/// An incident-light meter's calibration constant, C, in lux seconds: a
/// meter reads EV100 = log₂(E × 100 / C) for an illuminance E.
const INCIDENT_CALIBRATION: f32 = 250.0;

/// The distance, in metres, at which a point or spot light is measured if
/// the scene's bounds don't give one: if there are none, or they're a
/// single point.
const LIGHT_DISTANCE_WITHOUT_BOUNDS: f32 = 1.0;

/// The EV100 an incident-light meter reads for a scene lit by `lights` and
/// `ambient`, whose content is within `bounds`.
///
/// It sums the illuminance each light gives, by its colour's luminance:
/// - a directional light, its illuminance;
/// - a point or spot light, its intensity over the squared distance from
///   it to the bounds' centre, or to the bounds' radius if that's further,
///   so a light inside the scene isn't infinitely bright;
/// - ambient light, π times the sky's luminance, the illuminance on a
///   surface facing the sky.
///
/// Under one directional light alone, a white Lambertian surface facing it
/// is then about 0.66 before tone mapping, whatever the light's
/// illuminance. A scene with no light at all is given EV100 0.
pub fn metered_ev100(lights: &[Light], ambient: &AmbientLight, bounds: Option<Aabb>) -> f32 {
    let (centre, radius) = bounds.map_or((glam::Vec3::ZERO, 0.0), |b| (b.centre(), b.radius()));
    let nearest = if radius > 0.0 {
        radius
    } else {
        LIGHT_DISTANCE_WITHOUT_BOUNDS
    };
    // Summed in f64, where nothing finite lights give can overflow, and a
    // distance of at least `nearest`, which is above 0, can't square to 0.
    let lit: f64 = lights
        .iter()
        .map(|light| {
            let illuminance = match light.kind {
                LightKind::Directional { illuminance } => f64::from(illuminance),
                LightKind::Point { intensity, .. } | LightKind::Spot { intensity, .. } => {
                    let position = light.transform.w_axis.truncate();
                    let distance = f64::from(position.distance(centre).max(nearest));
                    f64::from(intensity) / (distance * distance)
                }
            };
            illuminance * f64::from(luminance(light.colour))
        })
        .sum();
    let illuminance = lit + f64::from(PI * luminance(ambient.sky));
    if illuminance > 0.0 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "an EV100 is at most about 425, which an f32 holds"
        )]
        let ev100 = (illuminance * 100.0 / f64::from(INCIDENT_CALIBRATION)).log2() as f32;
        ev100
    } else {
        0.0
    }
}

/// The scale the forward pass multiplies radiance by, in nits, for an
/// exposure of `ev100`, with `compensation` stops added, as a camera's
/// `exposure` adds them: 2^compensation / (1.2 × 2^EV100), the standard
/// output-saturation scale.
pub fn exposure_scale(ev100: f32, compensation: f32) -> f32 {
    (compensation - ev100).exp2() / 1.2
}

#[cfg(test)]
mod tests {
    use glam::{Mat4, Vec3};

    use super::*;

    /// A white directional light of `illuminance` lux.
    fn sun(illuminance: f32) -> Light {
        Light {
            kind: LightKind::Directional { illuminance },
            colour: Vec3::ONE,
            transform: Mat4::IDENTITY,
        }
    }

    /// A white point light of `intensity` candela at `position`.
    fn point(intensity: f32, position: Vec3) -> Light {
        Light {
            kind: LightKind::Point {
                intensity,
                range: None,
            },
            colour: Vec3::ONE,
            transform: Mat4::from_translation(position),
        }
    }

    /// No ambient light.
    const DARK: AmbientLight = AmbientLight {
        sky: Vec3::ZERO,
        ground: Vec3::ZERO,
    };

    /// A 100,000 lux sun meters EV100 15.3, close to the "sunny 16" rule.
    #[test]
    fn sunlight_meters_about_fifteen() {
        let ev100 = metered_ev100(&[sun(100_000.0)], &DARK, None);
        assert!((ev100 - 15.29).abs() < 0.01, "{ev100}");
    }

    /// The default light, 3 lux, with the default ambient light, meters
    /// about EV100 0.7.
    #[test]
    fn default_lighting_meters_about_point_seven() {
        let ev100 = metered_ev100(&[sun(3.0)], &AmbientLight::default(), None);
        assert!((ev100 - 0.66).abs() < 0.01, "{ev100}");
    }

    /// Under one directional light alone, a white Lambertian surface facing
    /// it, whose radiance is E/π, is about 0.66 once exposed, whatever E is.
    #[test]
    fn a_white_surface_under_one_light_is_exposed_to_point_six_six() {
        for illuminance in [0.1, 3.0, 400.0, 100_000.0] {
            let ev100 = metered_ev100(&[sun(illuminance)], &DARK, None);
            let exposed = illuminance / PI * exposure_scale(ev100, 0.0);
            assert!(
                (exposed - 0.663).abs() < 0.001,
                "{illuminance} lux: {exposed}"
            );
        }
    }

    /// A point light is measured at the bounds' centre, or at their radius
    /// if it's inside them.
    #[test]
    fn point_lights_are_measured_at_the_bounds() {
        let bounds = Aabb::from_points([Vec3::splat(-1.0), Vec3::splat(1.0)]);
        let radius = 3.0f32.sqrt();
        let meter = |light| metered_ev100(&[light], &DARK, bounds);
        let at = |distance: f32| (1000.0 / (distance * distance) * 0.4).log2();
        let outside = meter(point(1000.0, Vec3::new(0.0, 0.0, 10.0)));
        assert!((outside - at(10.0)).abs() < 1e-4, "{outside}");
        let inside = meter(point(1000.0, Vec3::new(0.0, 0.0, 0.5)));
        assert!((inside - at(radius)).abs() < 1e-4, "{inside}");
        // Without bounds, a light at the origin is measured at a metre.
        let unbounded = metered_ev100(&[point(1000.0, Vec3::ZERO)], &DARK, None);
        assert!((unbounded - at(1.0)).abs() < 1e-4, "{unbounded}");
    }

    /// Bounds whose radius is above 0 but squares to 0 in an f32, so a
    /// light at their centre would divide by 0, and its radius.
    fn tiny_bounds() -> (Aabb, f32) {
        let bounds = Aabb::from_points([Vec3::ZERO, Vec3::new(4e-23, 0.0, 0.0)])
            .expect("the points are finite");
        let radius = bounds.radius();
        assert!(radius > 0.0 && radius * radius == 0.0, "{radius}");
        (bounds, radius)
    }

    /// A point light at the centre of bounds so small that its illuminance
    /// would overflow an f32 meters a very high EV100, rather than the 0
    /// of an unlit scene.
    #[test]
    fn tiny_bounds_meter_high() {
        let (bounds, radius) = tiny_bounds();
        let ev100 = metered_ev100(&[point(1000.0, bounds.centre())], &DARK, Some(bounds));
        let expected = (1000.0 / f64::from(radius).powi(2) * 0.4).log2();
        assert!((f64::from(ev100) - expected).abs() < 1e-3, "{ev100}");
    }

    /// A dark point light at the centre of the same bounds meters 0, as an
    /// unlit scene does, rather than dividing 0 by 0.
    #[test]
    fn a_dark_light_in_tiny_bounds_meters_zero() {
        let (bounds, _) = tiny_bounds();
        let ev100 = metered_ev100(&[point(0.0, bounds.centre())], &DARK, Some(bounds));
        assert_eq!(ev100, 0.0);
    }

    /// Lights add: two equal lights meter a stop above one.
    #[test]
    fn lights_add() {
        let one = metered_ev100(&[sun(500.0)], &DARK, None);
        let two = metered_ev100(&[sun(500.0), sun(500.0)], &DARK, None);
        assert!((two - one - 1.0).abs() < 1e-5);
    }

    /// A light's colour counts by its luminance, so a red light meters
    /// below a white one of the same intensity.
    #[test]
    fn colour_counts_by_luminance() {
        let red = Light {
            colour: Vec3::X,
            ..sun(1000.0)
        };
        let white = metered_ev100(&[sun(1000.0)], &DARK, None);
        let reddened = metered_ev100(&[red], &DARK, None);
        assert!((white - reddened - 0.2126f32.log2().abs()).abs() < 1e-4);
    }

    /// A scene with no light at all is given EV100 0, rather than an
    /// infinite exposure.
    #[test]
    fn an_unlit_scene_meters_zero() {
        assert_eq!(metered_ev100(&[], &DARK, None), 0.0);
    }

    /// The scale is 1/1.2 at EV100 0, halves with each stop of EV100, and
    /// doubles with each stop of compensation.
    #[test]
    fn exposure_scale_follows_stops() {
        assert!((exposure_scale(0.0, 0.0) - 1.0 / 1.2).abs() < 1e-6);
        assert!((exposure_scale(1.0, 0.0) * 2.0 - exposure_scale(0.0, 0.0)).abs() < 1e-6);
        assert!((exposure_scale(0.0, 1.0) - 2.0 * exposure_scale(0.0, 0.0)).abs() < 1e-6);
    }
}
