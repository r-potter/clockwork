//! The CPU reference (design 0005, "Shading"): the scene's shading, in
//! Rust, for the T1 tests to compare the GPU's texels with. Compiled only
//! for tests.
//!
//! It implements what `assets/shaders/` does, from the same formulas, but
//! from the snapshot's own types: lights as `Light`s, inputs as
//! `TextureInput`s. It doesn't share the GPU structures' precomputation,
//! so a mistake there shows as a difference from the reference. It's
//! tested itself against closed forms: Lambert's 1/π, the inverse square
//! law, and the white furnace's energy bound.

use std::f32::consts::PI;

use clockwork_types::Channel;
use glam::{Vec2, Vec3, Vec4};

use crate::{AmbientLight, Light, LightKind, TextureInput};

/// The least perceptual roughness shaded, as Filament's
/// `MIN_PERCEPTUAL_ROUGHNESS`: GGX's distribution is a spike at 0, which
/// single-precision floats can't represent. The shaders use the same.
pub(crate) const MIN_ROUGHNESS: f32 = 0.045;

/// The least squared distance to a point or spot light, in square
/// metres, so a surface at the light isn't infinitely bright. The shaders
/// use the same.
pub(crate) const MIN_SQUARED_DISTANCE: f32 = 1e-4;

/// A surface's `UsdPreviewSurface` inputs at a point, read from their
/// constants or textures, with vertex colours applied.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SurfacePoint {
    /// The diffuse colour, linear RGB.
    pub(crate) diffuse: Vec3,
    /// The emitted radiance, linear RGB, in nits.
    pub(crate) emissive: Vec3,
    /// Whether `specular` is used, rather than `metallic`.
    pub(crate) specular_workflow: bool,
    /// The specular colour, used in the specular workflow.
    pub(crate) specular: Vec3,
    /// How metallic it is, in the metallic workflow.
    pub(crate) metallic: f32,
    /// The perceptual roughness.
    pub(crate) roughness: f32,
    /// The index of refraction, used in the metallic workflow.
    pub(crate) ior: f32,
    /// Ambient occlusion.
    pub(crate) occlusion: f32,
}

impl Default for SurfacePoint {
    /// `UsdPreviewSurface`'s defaults.
    fn default() -> Self {
        Self {
            diffuse: Vec3::splat(0.18),
            emissive: Vec3::ZERO,
            specular_workflow: false,
            specular: Vec3::ZERO,
            metallic: 0.0,
            roughness: 0.5,
            ior: 1.5,
            occlusion: 1.0,
        }
    }
}

/// Where a surface is seen: its position, its unit shading normal, and
/// the unit direction from it to the viewer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct View {
    /// The point, in world space.
    pub(crate) position: Vec3,
    /// The shading normal, after normal mapping and facing.
    pub(crate) normal: Vec3,
    /// The direction to the viewer.
    pub(crate) to_viewer: Vec3,
}

/// The UVs `input` reads at `uv`, after its transform: scaled, then
/// rotated counter-clockwise, then offset, as `UsdTransform2d` applies it.
pub(crate) fn transformed_uv(input: &TextureInput, uv: Vec2) -> Vec2 {
    match input.transform {
        None => uv,
        Some(transform) => {
            Vec2::from_angle(transform.rotation).rotate(uv * transform.scale) + transform.offset
        }
    }
}

/// What `input` reads from a texel `texel`, decoded to linear: scaled and
/// biased, then its channel, in the first component, or RGB in the first
/// three.
pub(crate) fn read(input: &TextureInput, texel: Vec4) -> Vec4 {
    let value = texel * input.scale + input.bias;
    match input.channel {
        Channel::R => Vec4::new(value.x, 0.0, 0.0, 0.0),
        Channel::G => Vec4::new(value.y, 0.0, 0.0, 0.0),
        Channel::B => Vec4::new(value.z, 0.0, 0.0, 0.0),
        Channel::A => Vec4::new(value.w, 0.0, 0.0, 0.0),
        Channel::Rgb => value.truncate().extend(0.0),
    }
}

/// The reflectance at normal incidence, and the diffuse colour, of
/// `surface`: in the metallic workflow, F0 from the index of refraction,
/// mixed towards the diffuse colour by metallic, which scales diffuse by
/// 1 − metallic.
fn reflectances(surface: &SurfacePoint) -> (Vec3, Vec3) {
    if surface.specular_workflow {
        (surface.specular, surface.diffuse)
    } else {
        let dielectric = ((surface.ior - 1.0) / (surface.ior + 1.0)).powi(2);
        (
            Vec3::splat(dielectric).lerp(surface.diffuse, surface.metallic),
            surface.diffuse * (1.0 - surface.metallic),
        )
    }
}

/// GGX's α for `roughness`: its square, after clamping to
/// [`MIN_ROUGHNESS`].
fn alpha(roughness: f32) -> f32 {
    roughness.clamp(MIN_ROUGHNESS, 1.0).powi(2)
}

/// Schlick's Fresnel for `f0`, at the cosine `cosine` between the view
/// and half vectors.
fn fresnel(f0: Vec3, cosine: f32) -> Vec3 {
    f0 + (Vec3::ONE - f0) * (1.0 - cosine).clamp(0.0, 1.0).powi(5)
}

/// The BRDF of `surface`, times the cosine to the light, for unit
/// directions to the light and the viewer: GGX specular, with
/// height-correlated Smith visibility and Schlick's Fresnel, and
/// Lambertian diffuse, weighted by what the specular lobe doesn't reflect
/// of uniform light, from [`environment_brdf`], so the two together
/// reflect no more than they receive.
pub(crate) fn brdf_cosine(
    surface: &SurfacePoint,
    normal: Vec3,
    to_light: Vec3,
    to_viewer: Vec3,
) -> Vec3 {
    let n_dot_l = normal.dot(to_light);
    let n_dot_v = normal.dot(to_viewer).max(1e-4);
    if n_dot_l <= 0.0 {
        return Vec3::ZERO;
    }
    let half = (to_light + to_viewer).normalize_or(normal);
    let n_dot_h = normal.dot(half).max(0.0);
    let v_dot_h = to_viewer.dot(half).max(0.0);
    let (f0, diffuse) = reflectances(surface);
    let a2 = alpha(surface.roughness).powi(2);
    let distribution = a2 / (PI * (n_dot_h * n_dot_h * (a2 - 1.0) + 1.0).powi(2));
    let visibility = 0.5
        / (n_dot_l * (n_dot_v * n_dot_v * (1.0 - a2) + a2).sqrt()
            + n_dot_v * (n_dot_l * n_dot_l * (1.0 - a2) + a2).sqrt());
    let specular = fresnel(f0, v_dot_h) * (distribution * visibility);
    (diffuse / PI * (Vec3::ONE - specular_albedo(surface, n_dot_v)) + specular) * n_dot_l
}

/// The fraction of uniform light `surface`'s specular lobe reflects, seen
/// at the cosine `n_dot_v` to the normal: F0 scaled and biased by
/// [`environment_brdf`], clamped to [0, 1], which the approximation
/// strays just outside for rough dielectrics.
fn specular_albedo(surface: &SurfacePoint, n_dot_v: f32) -> Vec3 {
    let (f0, _) = reflectances(surface);
    let (scale, bias) = environment_brdf(surface.roughness, n_dot_v);
    (f0 * scale + Vec3::splat(bias)).clamp(Vec3::ZERO, Vec3::ONE)
}

/// Karis' analytic approximation of the split-sum term, for the
/// perceptual roughness `roughness` and the cosine `n_dot_v` between the
/// normal and the view: the scale and bias of F0 that give the
/// reflectance of uniform light.
fn environment_brdf(roughness: f32, n_dot_v: f32) -> (f32, f32) {
    let c0 = Vec4::new(-1.0, -0.0275, -0.572, 0.022);
    let c1 = Vec4::new(1.0, 0.0425, 1.04, -0.04);
    let r = roughness.clamp(MIN_ROUGHNESS, 1.0) * c0 + c1;
    let a004 = (r.x * r.x).min((-9.28 * n_dot_v).exp2()) * r.x + r.y;
    (-1.04 * a004 + r.z, 1.04 * a004 + r.w)
}

/// The light a punctual light gives: the unit direction to it from
/// `position`, and its illuminance there on a surface facing it, by
/// colour, with `KHR_lights_punctual`'s range window and cone
/// attenuation.
pub(crate) fn incident(light: &Light, position: Vec3) -> (Vec3, Vec3) {
    let axis = (-light.transform.z_axis.truncate()).normalize();
    let window = |distance: f32, range: Option<f32>| {
        range.map_or(1.0, |range| {
            (1.0 - (distance / range).powi(4)).clamp(0.0, 1.0).powi(2)
        })
    };
    let from = light.transform.w_axis.truncate();
    let (to_light, distance) = ((from - position).normalize(), from.distance(position));
    let squared = (distance * distance).max(MIN_SQUARED_DISTANCE);
    match light.kind {
        LightKind::Directional { illuminance } => (-axis, light.colour * illuminance),
        LightKind::Point { intensity, range } => (
            to_light,
            light.colour * (intensity / squared * window(distance, range)),
        ),
        LightKind::Spot {
            intensity,
            range,
            inner_cone_angle,
            outer_cone_angle,
        } => {
            let (inner, outer) = (inner_cone_angle.cos(), outer_cone_angle.cos());
            let cone = ((axis.dot(-to_light) - outer) / (inner - outer).max(0.001))
                .clamp(0.0, 1.0)
                .powi(2);
            (
                to_light,
                light.colour * (intensity / squared * window(distance, range) * cone),
            )
        }
    }
}

/// The radiance `surface` reflects and emits towards the viewer, in
/// nits, lit by `lights` and `ambient`, as the forward pass computes it
/// before exposure.
pub(crate) fn radiance(
    surface: &SurfacePoint,
    view: &View,
    lights: &[Light],
    ambient: &AmbientLight,
) -> Vec3 {
    let direct: Vec3 = lights
        .iter()
        .map(|light| {
            let (to_light, illuminance) = incident(light, view.position);
            brdf_cosine(surface, view.normal, to_light, view.to_viewer) * illuminance
        })
        .sum();
    let n_dot_v = view.normal.dot(view.to_viewer).max(1e-4);
    let (_, diffuse) = reflectances(surface);
    let specular = specular_albedo(surface, n_dot_v);
    // A uniform sky above the horizon and ground below give a normal
    // tilted up by θ an irradiance of π times their mix by (1 + cos θ) / 2.
    let irradiance_mix = ambient.ground.lerp(ambient.sky, 0.5 + 0.5 * view.normal.y);
    let reflected = (2.0 * n_dot_v * view.normal - view.to_viewer).normalize();
    let reflected_radiance = if reflected.y >= 0.0 {
        ambient.sky
    } else {
        ambient.ground
    };
    let ambient = (diffuse * irradiance_mix * (Vec3::ONE - specular)
        + specular * reflected_radiance)
        * surface.occlusion;
    direct + ambient + surface.emissive
}

/// `radiance`, scaled by the exposure's `scale` and clamped to [0, 65504],
/// the largest finite half float, as the forward pass writes it.
pub(crate) fn exposed(radiance: Vec3, scale: f32) -> Vec3 {
    (radiance * scale).clamp(Vec3::ZERO, Vec3::splat(65504.0))
}

#[cfg(test)]
mod tests {
    use std::f32::consts::FRAC_PI_4;

    use clockwork_types::UvTransform;
    use glam::{Mat4, Quat};

    use super::*;
    use crate::{SamplerId, TextureId};

    /// No ambient light.
    const DARK: AmbientLight = AmbientLight {
        sky: Vec3::ZERO,
        ground: Vec3::ZERO,
    };

    /// A white matte surface that reflects nothing specularly at normal
    /// incidence: an index of refraction of 1.
    fn matte() -> SurfacePoint {
        SurfacePoint {
            diffuse: Vec3::ONE,
            ior: 1.0,
            roughness: 1.0,
            ..SurfacePoint::default()
        }
    }

    /// Seen from above, at the origin, facing up.
    const FROM_ABOVE: View = View {
        position: Vec3::ZERO,
        normal: Vec3::Y,
        to_viewer: Vec3::Y,
    };

    /// A white light of `kind`, at `position`, pointing down.
    fn light(kind: LightKind, position: Vec3) -> Light {
        Light {
            kind,
            colour: Vec3::ONE,
            transform: Mat4::from_rotation_translation(
                Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2),
                position,
            ),
        }
    }

    /// The surface's directional-hemispherical reflectance seen from
    /// `to_viewer`: the BRDF times the cosine, integrated over the
    /// hemisphere above the normal +Y, by the midpoint rule.
    fn albedo(surface: &SurfacePoint, to_viewer: Vec3) -> Vec3 {
        const STEPS: u32 = 256;
        let mut total = Vec3::ZERO;
        for i in 0..STEPS {
            let theta = (i as f32 + 0.5) / STEPS as f32 * PI / 2.0;
            for j in 0..STEPS {
                let phi = (j as f32 + 0.5) / STEPS as f32 * 2.0 * PI;
                let to_light = Vec3::new(
                    theta.sin() * phi.cos(),
                    theta.cos(),
                    theta.sin() * phi.sin(),
                );
                let solid_angle =
                    theta.sin() * (PI / 2.0 / STEPS as f32) * (2.0 * PI / STEPS as f32);
                total += brdf_cosine(surface, Vec3::Y, to_light, to_viewer) * solid_angle;
            }
        }
        total
    }

    /// A white Lambertian surface lit by π lux along its normal reflects 1
    /// nit: Lambert's 1/π.
    #[test]
    fn lambert_reflects_one_over_pi() {
        let sun = light(LightKind::Directional { illuminance: PI }, Vec3::ZERO);
        let reflected = radiance(&matte(), &FROM_ABOVE, &[sun], &DARK);
        assert!(reflected.abs_diff_eq(Vec3::ONE, 1e-5), "{reflected}");
    }

    /// A point light's illuminance falls with the square of its distance.
    #[test]
    fn point_lights_follow_the_inverse_square_law() {
        let lit = |height: f32| {
            let lamp = light(
                LightKind::Point {
                    intensity: 100.0,
                    range: None,
                },
                Vec3::new(0.0, height, 0.0),
            );
            radiance(&matte(), &FROM_ABOVE, &[lamp], &DARK).x
        };
        assert!((lit(1.0) - 100.0 / PI).abs() < 1e-3, "{}", lit(1.0));
        assert!((lit(1.0) / lit(2.0) - 4.0).abs() < 1e-4);
    }

    /// A point light's range window reaches 0 at its range.
    #[test]
    fn point_lights_end_at_their_range() {
        let lamp = |range| {
            light(
                LightKind::Point {
                    intensity: 100.0,
                    range: Some(range),
                },
                Vec3::new(0.0, 2.0, 0.0),
            )
        };
        let (_, beyond) = incident(&lamp(2.0), Vec3::ZERO);
        assert_eq!(beyond, Vec3::ZERO);
        let (_, within) = incident(&lamp(4.0), Vec3::ZERO);
        let window = (1.0f32 - 0.5f32.powi(4)).powi(2);
        assert!((within.x - 25.0 * window).abs() < 1e-4, "{within}");
    }

    /// A spot light is full inside its inner cone and dark outside its
    /// outer cone.
    #[test]
    fn spot_lights_fall_off_between_their_cones() {
        let spot = light(
            LightKind::Spot {
                intensity: 1.0,
                range: None,
                inner_cone_angle: FRAC_PI_4 / 2.0,
                outer_cone_angle: FRAC_PI_4,
            },
            Vec3::new(0.0, 1.0, 0.0),
        );
        let at = |x: f32| incident(&spot, Vec3::new(x, 0.0, 0.0)).1.x * (1.0 + x * x);
        assert!((at(0.0) - 1.0).abs() < 1e-5);
        assert!((at(0.3) - 1.0).abs() < 1e-5, "inside the inner cone");
        assert_eq!(at(1.1), 0.0, "outside the outer cone");
        assert!(at(0.6) > 0.0 && at(0.6) < 1.0);
    }

    /// No surface reflects more light than it receives: under a uniform
    /// white sky, every surface's albedo is at most 1, at every roughness
    /// and view angle, metals included. Within 3%, since diffuse is weighted
    /// by Karis' approximation of what specular reflects, which
    /// underestimates it by that much for rough dielectrics seen at 80°.
    /// Smoother surfaces' lobes are too narrow for the integral's steps.
    #[test]
    fn the_white_furnace_bounds_energy() {
        for roughness in [0.3, 0.6, 1.0] {
            for metallic in [0.0, 1.0] {
                for angle in [0.0f32, 0.8, 1.4] {
                    let surface = SurfacePoint {
                        diffuse: Vec3::ONE,
                        roughness,
                        metallic,
                        ..SurfacePoint::default()
                    };
                    let to_viewer = Vec3::new(angle.sin(), angle.cos(), 0.0);
                    let reflected = albedo(&surface, to_viewer);
                    assert!(
                        reflected.max_element() <= 1.03,
                        "roughness {roughness}, metallic {metallic}, angle {angle}: {reflected}"
                    );
                    // Single scattering loses light from rough surfaces at
                    // grazing angles, but none turns black.
                    assert!(reflected.min_element() > 0.25, "{reflected}");
                }
            }
        }
    }

    /// A metal has no diffuse reflection, and its specular reflection is
    /// tinted by its diffuse colour, its base colour.
    #[test]
    fn metals_reflect_their_colour_specularly() {
        let gold = SurfacePoint {
            diffuse: Vec3::new(1.0, 0.8, 0.3),
            metallic: 1.0,
            roughness: 0.3,
            ..SurfacePoint::default()
        };
        let (f0, diffuse) = reflectances(&gold);
        assert_eq!((f0, diffuse), (gold.diffuse, Vec3::ZERO));
        let sun = light(LightKind::Directional { illuminance: 1.0 }, Vec3::ZERO);
        let reflected = radiance(&gold, &FROM_ABOVE, &[sun], &DARK);
        assert!(
            reflected.x > reflected.y && reflected.y > reflected.z,
            "{reflected}"
        );
    }

    /// The specular workflow takes F0 from the specular colour, and keeps
    /// the whole diffuse colour.
    #[test]
    fn the_specular_workflow_reads_its_colour() {
        let surface = SurfacePoint {
            specular_workflow: true,
            specular: Vec3::splat(0.5),
            metallic: 1.0,
            ..SurfacePoint::default()
        };
        assert_eq!(reflectances(&surface), (Vec3::splat(0.5), surface.diffuse));
    }

    /// Ambient light comes from the sky above and the ground below, is
    /// scaled by occlusion, and emission is added unoccluded.
    #[test]
    fn ambient_light_is_the_sky_above_and_the_ground_below() {
        let sky = AmbientLight {
            sky: Vec3::ONE,
            ground: Vec3::ZERO,
        };
        let facing = |normal: Vec3, surface: &SurfacePoint| {
            let view = View {
                position: Vec3::ZERO,
                normal,
                to_viewer: normal,
            };
            radiance(surface, &view, &[], &sky)
        };
        let up = facing(Vec3::Y, &matte());
        assert!(up.x > 0.5, "{up}");
        assert_eq!(facing(Vec3::NEG_Y, &matte()), Vec3::ZERO);
        let half = SurfacePoint {
            occlusion: 0.5,
            emissive: Vec3::splat(2.0),
            ..matte()
        };
        let occluded = facing(Vec3::Y, &half);
        assert!(occluded.abs_diff_eq(up * 0.5 + 2.0, 1e-5), "{occluded}");
    }

    /// Exposure scales radiance, and clamps it to the largest half float.
    #[test]
    fn exposure_scales_and_clamps() {
        assert_eq!(
            exposed(Vec3::new(1.0, 2.0, -1.0), 0.5),
            Vec3::new(0.5, 1.0, 0.0)
        );
        assert_eq!(exposed(Vec3::splat(1e9), 1.0), Vec3::splat(65504.0));
    }

    /// An input's UVs are scaled, rotated and offset, and what it reads
    /// is scaled and biased, then its channel selected.
    #[test]
    fn inputs_transform_uvs_and_select_channels() {
        let mut input = TextureInput {
            texture: TextureId(0),
            sampler: SamplerId(0),
            channel: Channel::G,
            scale: Vec4::splat(2.0),
            bias: Vec4::splat(-1.0),
            uv_set: 0,
            transform: Some(UvTransform {
                offset: Vec2::new(0.5, 0.0),
                rotation: std::f32::consts::FRAC_PI_2,
                scale: Vec2::new(2.0, 1.0),
            }),
        };
        let uv = transformed_uv(&input, Vec2::new(1.0, 0.0));
        assert!(uv.abs_diff_eq(Vec2::new(0.5, 2.0), 1e-6), "{uv}");
        let texel = Vec4::new(0.1, 0.75, 0.5, 1.0);
        assert_eq!(read(&input, texel), Vec4::new(0.5, 0.0, 0.0, 0.0));
        input.channel = Channel::Rgb;
        assert!(read(&input, texel).abs_diff_eq(Vec4::new(-0.8, 0.5, 0.0, 0.0), 1e-6));
    }
}
