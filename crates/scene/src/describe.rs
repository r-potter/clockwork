//! A stable text summary of a scene, for snapshot tests (design 0004,
//! "Data structures and layout"): the hierarchy, and each mesh, material,
//! image, camera and light, without vertex or pixel data.

use std::fmt::{self, Write};

use glam::{Quat, Vec3, Vec4};

use crate::{
    Camera, Channel, ColorSpace, Filter, ImageFormat, Light, LightKind, Material, MipmapMode,
    NodeId, Projection, Sampler, Scene, TextureInput, Transform, Wrap,
};

impl Scene {
    /// A summary for snapshots, one section each for the nodes, meshes,
    /// materials, images, cameras and lights, then the scene's bounds:
    /// - each node is indented under its parent, with its name, its
    ///   transform if it isn't the identity, and what it places;
    /// - each mesh has its submeshes' material, vertex and triangle counts,
    ///   attributes and bounds;
    /// - each material has the inputs that differ from `UsdPreviewSurface`'s
    ///   defaults, with the textures they read, by image index;
    /// - each image has its name, size and format.
    ///
    /// Numbers are rounded to four decimals, with no negative zero, so
    /// noise smaller than that rarely changes the summary, and rotations
    /// are written in one of their two quaternions' forms, so `q` and `-q`
    /// read the same. Vertex and pixel data are left out.
    ///
    /// A scene that fails [`Scene::check`] is still summarised: nodes not
    /// reached from the roots, and IDs out of range, are left out of the
    /// hierarchy, and its bounds are written as unknown, since they can't
    /// be derived from it.
    pub fn describe(&self) -> String {
        let mut text = String::new();
        self.write_summary(&mut text)
            .expect("writing to a string doesn't fail");
        text
    }

    /// Writes [`Scene::describe`]'s summary to `out`.
    fn write_summary(&self, out: &mut String) -> fmt::Result {
        writeln!(out, "nodes:")?;
        let mut pending: Vec<(NodeId, usize)> =
            self.roots.iter().rev().map(|&root| (root, 1)).collect();
        let mut is_written = vec![false; self.nodes.len()];
        while let Some((id, depth)) = pending.pop() {
            let Some(node) = self.nodes.get(id.index()) else {
                continue;
            };
            if std::mem::replace(&mut is_written[id.index()], true) {
                continue;
            }
            write!(
                out,
                "{:indent$}{}{}",
                "",
                id.0,
                name(&node.name),
                indent = depth * 2
            )?;
            let transform = Transform {
                rotation: canonical(node.transform.rotation),
                ..node.transform
            };
            if transform != Transform::IDENTITY {
                write_transform(out, &transform)?;
            }
            for (kind, placed) in [
                ("mesh", node.mesh.map(|id| id.0)),
                ("camera", node.camera.map(|id| id.0)),
                ("light", node.light.map(|id| id.0)),
            ] {
                if let Some(placed) = placed {
                    write!(out, " {kind} {placed}")?;
                }
            }
            writeln!(out)?;
            pending.extend(node.children.iter().rev().map(|&child| (child, depth + 1)));
        }

        writeln!(out, "meshes:")?;
        for (index, mesh) in self.meshes.iter().enumerate() {
            writeln!(out, "  {index}{}", name(&mesh.name))?;
            for (submesh_index, submesh) in mesh.submeshes.iter().enumerate() {
                let vertices = &submesh.vertices;
                write!(
                    out,
                    "    submesh {submesh_index}: material {}, {}, {}, {}",
                    submesh.material.0,
                    count(vertices.positions.len(), "vertex", "vertices"),
                    count(submesh.indices.len() / 3, "triangle", "triangles"),
                    count(vertices.uvs.len(), "UV set", "UV sets"),
                )?;
                if vertices.tangents.is_some() {
                    write!(out, ", tangents")?;
                }
                if vertices.colors.is_some() {
                    write!(out, ", colours")?;
                }
                if submesh.double_sided {
                    write!(out, ", double-sided")?;
                }
                writeln!(
                    out,
                    ", bounds {}..{}",
                    vec3(submesh.bounds.min),
                    vec3(submesh.bounds.max)
                )?;
            }
        }

        writeln!(out, "materials:")?;
        for (index, material) in self.materials.iter().enumerate() {
            write!(out, "  {index}{}", name(&material.name))?;
            write_material(out, material)?;
            writeln!(out)?;
        }

        writeln!(out, "images:")?;
        for (index, image) in self.images.iter().enumerate() {
            writeln!(
                out,
                "  {index}{} {}x{} {}",
                name(&image.name),
                image.width,
                image.height,
                match image.format {
                    ImageFormat::Rgba8 => "rgba8",
                    ImageFormat::Rgba16 => "rgba16",
                }
            )?;
        }

        writeln!(out, "cameras:")?;
        for (index, camera) in self.cameras.iter().enumerate() {
            write!(out, "  {index}{}", name(&camera.name))?;
            write_camera(out, camera)?;
            writeln!(out)?;
        }

        writeln!(out, "lights:")?;
        for (index, light) in self.lights.iter().enumerate() {
            write!(out, "  {index}{}", name(&light.name))?;
            write_light(out, light)?;
            writeln!(out)?;
        }

        // `bounds` expects a scene that passes `check`, and panics on an ID
        // out of range.
        if self.check().is_err() {
            return writeln!(out, "bounds: unknown, since the scene isn't valid");
        }
        match self.bounds() {
            Some(bounds) => writeln!(out, "bounds: {}..{}", vec3(bounds.min), vec3(bounds.max)),
            None => writeln!(out, "bounds: none"),
        }
    }
}

/// Writes `transform`'s translation, rotation and scale.
fn write_transform(out: &mut String, transform: &Transform) -> fmt::Result {
    write!(
        out,
        " at {} rotated {} scaled {}",
        vec3(transform.translation),
        quat(transform.rotation),
        vec3(transform.scale)
    )
}

/// Writes each of `material`'s inputs that differs from
/// `UsdPreviewSurface`'s defaults, after a colon, separated by commas.
///
/// A constant differs if it's written differently, to four decimals, so
/// noise smaller than that doesn't add or remove an input. An input that
/// reads a texture is written whatever its constant.
fn write_material(out: &mut String, material: &Material) -> fmt::Result {
    let default = Material::default();
    let mut inputs: Vec<String> = Vec::new();
    let mut add = |name: &str, value: Option<String>, texture: Option<&TextureInput>| {
        let mut input = name.to_owned();
        for part in value.into_iter().chain(texture.map(texture_input)) {
            input.push(' ');
            input.push_str(&part);
        }
        inputs.push(input);
    };
    /// Adds the input `$field` if its constant, written by `$value`, is
    /// written differently from the default's, or it reads a texture.
    macro_rules! input {
        ($field:ident, $value:expr) => {
            let value = $value(material.$field.value);
            let texture = material.$field.texture.as_ref();
            if value != $value(default.$field.value) || texture != default.$field.texture.as_ref() {
                add(stringify!($field), Some(value), texture);
            }
        };
    }
    /// Adds the constant `$field`, which has no texture, if it's written
    /// differently from the default's.
    macro_rules! constant {
        ($field:ident) => {
            let value = number(material.$field);
            if value != number(default.$field) {
                add(stringify!($field), Some(value), None);
            }
        };
    }
    input!(diffuse_color, vec3);
    input!(emissive_color, vec3);
    if material.use_specular_workflow {
        add("use_specular_workflow", Some("1".to_owned()), None);
    }
    input!(specular_color, vec3);
    input!(metallic, number);
    input!(roughness, number);
    input!(clearcoat, number);
    input!(clearcoat_roughness, number);
    input!(opacity, number);
    constant!(opacity_threshold);
    constant!(ior);
    if let Some(normal) = &material.normal {
        add("normal", None, Some(normal));
    }
    input!(occlusion, number);
    if !inputs.is_empty() {
        write!(out, ": {}", inputs.join(", "))?;
    }
    Ok(())
}

/// The sampler [`texture_input`] leaves out: glTF's default, with repeat
/// wrapping and filtering left to the renderer. It's only what's usual in
/// a description, and the model gives a texture no default sampler.
const USUAL_SAMPLER: Sampler = Sampler {
    mag_filter: None,
    min_filter: None,
    mipmap_mode: None,
    wrap_u: Wrap::Repeat,
    wrap_v: Wrap::Repeat,
};

/// The texture `texture`: its image and channel, then how it's read, where
/// that isn't the usual way. The usual way, which an importer gives a
/// glTF texture unless the file says otherwise, is a linear colour space,
/// a scale of one and a bias of zero, the first UV set, no UV transform,
/// and glTF's default sampler, [`USUAL_SAMPLER`]. These aren't all
/// `UsdUVTexture`'s defaults, whose colour space is `auto` and whose wrap
/// modes are `useMetadata`. Scale and bias are compared as they're
/// written, to four decimals.
fn texture_input(texture: &TextureInput) -> String {
    let channel = match texture.channel {
        Channel::R => "r",
        Channel::G => "g",
        Channel::B => "b",
        Channel::A => "a",
        Channel::Rgb => "rgb",
    };
    let mut text = format!("image {} {channel}", texture.image.0);
    if texture.color_space == ColorSpace::Srgb {
        text.push_str(" srgb");
    }
    if vec4(texture.scale) != vec4(Vec4::ONE) {
        text.push_str(&format!(" scale {}", vec4(texture.scale)));
    }
    if vec4(texture.bias) != vec4(Vec4::ZERO) {
        text.push_str(&format!(" bias {}", vec4(texture.bias)));
    }
    if texture.uv_set != 0 {
        text.push_str(&format!(" uv {}", texture.uv_set));
    }
    if let Some(transform) = &texture.transform {
        text.push_str(&format!(
            " uv transform offset ({}, {}) rotation {} scale ({}, {})",
            number(transform.offset.x),
            number(transform.offset.y),
            number(transform.rotation),
            number(transform.scale.x),
            number(transform.scale.y)
        ));
    }
    if texture.sampler != USUAL_SAMPLER {
        text.push_str(&format!(" {}", sampler(&texture.sampler)));
    }
    text
}

/// The sampler `sampler`'s filters and wrap modes, with `-` for a filter
/// left to the renderer.
fn sampler(sampler: &Sampler) -> String {
    let filter = |filter: Option<Filter>| match filter {
        None => "-",
        Some(Filter::Nearest) => "nearest",
        Some(Filter::Linear) => "linear",
    };
    let mipmap = match sampler.mipmap_mode {
        None => "-",
        Some(MipmapMode::Disabled) => "none",
        Some(MipmapMode::Nearest) => "nearest",
        Some(MipmapMode::Linear) => "linear",
    };
    let wrap = |wrap: Wrap| match wrap {
        Wrap::Repeat => "repeat",
        Wrap::MirroredRepeat => "mirrored-repeat",
        Wrap::ClampToEdge => "clamp",
    };
    format!(
        "sampler mag {} min {} mip {mipmap} wrap {} {}",
        filter(sampler.mag_filter),
        filter(sampler.min_filter),
        wrap(sampler.wrap_u),
        wrap(sampler.wrap_v)
    )
}

/// Writes `camera`'s projection, lens, aperture, clipping range and aspect.
fn write_camera(out: &mut String, camera: &Camera) -> fmt::Result {
    let lens = &camera.lens;
    let projection = match lens.projection {
        Projection::Perspective => "perspective",
        Projection::Orthographic => "orthographic",
    };
    write!(
        out,
        ": {projection}, focal length {}, aperture {}x{}, clipping {}..{}",
        number(lens.focal_length),
        number(lens.horizontal_aperture),
        number(lens.vertical_aperture),
        number(lens.clipping_range.0),
        number(lens.clipping_range.1)
    )?;
    match lens.aspect {
        Some(aspect) => write!(out, ", aspect {}", number(aspect)),
        None => write!(out, ", aspect from the viewport"),
    }
}

/// Writes `light`'s kind, intensity and colour.
fn write_light(out: &mut String, light: &Light) -> fmt::Result {
    let range = |range: Option<f32>| range.map_or_else(|| "unlimited".to_owned(), number);
    match light.kind {
        LightKind::Directional { illuminance } => {
            write!(out, ": directional {} lx", number(illuminance))?;
        }
        LightKind::Point {
            intensity,
            range: reach,
        } => {
            write!(
                out,
                ": point {} cd, range {}",
                number(intensity),
                range(reach)
            )?;
        }
        LightKind::Spot {
            intensity,
            range: reach,
            inner_cone_angle,
            outer_cone_angle,
        } => {
            write!(
                out,
                ": spot {} cd, range {}, cone {}..{}",
                number(intensity),
                range(reach),
                number(inner_cone_angle),
                number(outer_cone_angle)
            )?;
        }
    }
    write!(out, ", colour {}", vec3(light.color))
}

/// `n` and the noun, `singular` if `n` is one and `plural` if not.
fn count(n: usize, singular: &str, plural: &str) -> String {
    format!("{n} {}", if n == 1 { singular } else { plural })
}

/// ` "name"`, quoted, if there is one, or nothing.
fn name(name: &Option<String>) -> String {
    name.as_ref()
        .map_or_else(String::new, |name| format!(" {name:?}"))
}

/// `value` to four decimals, with no negative zero.
fn number(value: f32) -> String {
    // Rounding first turns a value just below zero into -0, and adding zero
    // turns that into 0, which `{:.4}` would otherwise write as "-0.0000".
    // It's done in `f64` so that large values don't overflow.
    let rounded = (f64::from(value) * 1.0e4).round() / 1.0e4;
    format!("{:.4}", rounded + 0.0)
}

/// `value`'s components, to four decimals, in parentheses.
fn vec3(value: Vec3) -> String {
    format!(
        "({}, {}, {})",
        number(value.x),
        number(value.y),
        number(value.z)
    )
}

/// `value`'s components, to four decimals, in parentheses.
fn vec4(value: Vec4) -> String {
    format!(
        "({}, {}, {}, {})",
        number(value.x),
        number(value.y),
        number(value.z),
        number(value.w)
    )
}

/// `value`'s components, x, y, z then w, to four decimals, in parentheses.
fn quat(value: Quat) -> String {
    vec4(Vec4::from(value))
}

/// Whichever of `value` and `-value`, the same rotation, has its first
/// nonzero component of w, x, y and z positive.
fn canonical(value: Quat) -> Quat {
    let first = [value.w, value.x, value.y, value.z]
        .into_iter()
        .find(|&component| component != 0.0);
    if first.is_some_and(|component| component < 0.0) {
        -value
    } else {
        value
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::{FRAC_PI_2, FRAC_PI_4};

    use glam::Vec2;

    use super::*;
    use crate::{
        Aabb, CameraId, Image, ImageId, Lens, LightId, MaterialId, Mesh, MeshId, Node, Submesh,
        UvTransform, Vertices,
    };

    /// A scene with a little of everything: a hierarchy with a transform,
    /// a mesh of two submeshes, a material that reads two images, an
    /// unnamed default material, a camera and a light.
    fn scene() -> Scene {
        let texture = |image: u32, channel: Channel| TextureInput {
            image: ImageId(image),
            channel,
            color_space: ColorSpace::Linear,
            scale: Vec4::ONE,
            bias: Vec4::ZERO,
            uv_set: 0,
            transform: None,
            sampler: USUAL_SAMPLER,
        };
        let mut material = Material {
            name: Some("Wood".to_owned()),
            ..Material::default()
        };
        material.diffuse_color.value = Vec3::new(0.8, 0.6, 0.4);
        material.diffuse_color.texture = Some(TextureInput {
            color_space: ColorSpace::Srgb,
            transform: Some(UvTransform {
                offset: Vec2::new(0.5, 0.25),
                rotation: 0.125,
                scale: Vec2::new(2.0, 3.0),
            }),
            uv_set: 1,
            ..texture(0, Channel::Rgb)
        });
        material.roughness.value = 1.0;
        material.roughness.texture = Some(TextureInput {
            sampler: Sampler {
                mag_filter: Some(Filter::Linear),
                min_filter: Some(Filter::Linear),
                mipmap_mode: Some(MipmapMode::Linear),
                wrap_u: Wrap::ClampToEdge,
                wrap_v: Wrap::MirroredRepeat,
            },
            ..texture(1, Channel::G)
        });
        material.normal = Some(TextureInput {
            scale: Vec4::new(2.0, 2.0, 2.0, 1.0),
            bias: Vec4::new(-1.0, -1.0, -1.0, 0.0),
            uv_set: 1,
            ..texture(1, Channel::Rgb)
        });
        let submesh = |material: u32, count: usize| Submesh {
            vertices: Vertices {
                positions: vec![Vec3::ZERO; count],
                normals: vec![Vec3::Y; count],
                uvs: vec![vec![Vec2::ZERO; count]],
                ..Vertices::default()
            },
            indices: vec![0; count * 2],
            material: MaterialId(material),
            double_sided: false,
            bounds: Aabb {
                min: Vec3::new(-1.0, -0.0, -1.0),
                max: Vec3::new(1.0, 2.0, 1.0),
            },
        };
        let mut second = submesh(1, 6);
        second.vertices.tangents = Some(vec![Vec4::new(1.0, 0.0, 0.0, 1.0); 6]);
        second.vertices.colors = Some(vec![Vec4::ONE; 6]);
        second.double_sided = true;
        Scene {
            nodes: vec![
                Node {
                    name: Some("Root".to_owned()),
                    children: vec![NodeId(1), NodeId(2)],
                    ..Node::default()
                },
                Node {
                    name: Some("Table".to_owned()),
                    transform: Transform {
                        translation: Vec3::new(0.0, 0.0, -3.0),
                        rotation: Quat::from_rotation_y(FRAC_PI_4),
                        scale: Vec3::ONE,
                    },
                    mesh: Some(MeshId(0)),
                    ..Node::default()
                },
                Node {
                    camera: Some(CameraId(0)),
                    light: Some(LightId(0)),
                    ..Node::default()
                },
            ],
            roots: vec![NodeId(0)],
            meshes: vec![Mesh {
                name: Some("Table".to_owned()),
                submeshes: vec![submesh(0, 3), second],
            }],
            materials: vec![material, Material::default()],
            images: vec![
                Image {
                    name: Some("wood.png".to_owned()),
                    width: 2,
                    height: 1,
                    format: ImageFormat::Rgba8,
                    pixels: vec![0; 8],
                },
                Image {
                    name: None,
                    width: 1,
                    height: 1,
                    format: ImageFormat::Rgba16,
                    pixels: vec![0; 8],
                },
            ],
            cameras: vec![Camera {
                name: Some("Eye".to_owned()),
                // A fixed aspect is the apertures' ratio.
                lens: Lens {
                    horizontal_aperture: 24.0,
                    vertical_aperture: 16.0,
                    aspect: Some(1.5),
                    ..Lens::default()
                },
            }],
            lights: vec![Light {
                name: None,
                color: Vec3::new(1.0, 0.9, 0.8),
                kind: LightKind::Spot {
                    intensity: 100.0,
                    range: None,
                    inner_cone_angle: 0.0,
                    outer_cone_angle: FRAC_PI_4,
                },
            }],
        }
    }

    /// The summary lists the hierarchy and every element, with numbers to
    /// four decimals and no negative zero.
    #[test]
    fn scenes_are_summarised() {
        let scene = scene();
        assert_eq!(scene.check(), Ok(()));
        assert_eq!(
            scene.describe(),
            "\
nodes:
  0 \"Root\"
    1 \"Table\" at (0.0000, 0.0000, -3.0000) rotated (0.0000, 0.3827, 0.0000, 0.9239) scaled (1.0000, 1.0000, 1.0000) mesh 0
    2 camera 0 light 0
meshes:
  0 \"Table\"
    submesh 0: material 0, 3 vertices, 2 triangles, 1 UV set, bounds (-1.0000, 0.0000, -1.0000)..(1.0000, 2.0000, 1.0000)
    submesh 1: material 1, 6 vertices, 4 triangles, 1 UV set, tangents, colours, double-sided, bounds (-1.0000, 0.0000, -1.0000)..(1.0000, 2.0000, 1.0000)
materials:
  0 \"Wood\": diffuse_color (0.8000, 0.6000, 0.4000) image 0 rgb srgb uv 1 uv transform offset (0.5000, 0.2500) rotation 0.1250 scale (2.0000, 3.0000), roughness 1.0000 image 1 g sampler mag linear min linear mip linear wrap clamp mirrored-repeat, normal image 1 rgb scale (2.0000, 2.0000, 2.0000, 1.0000) bias (-1.0000, -1.0000, -1.0000, 0.0000) uv 1
  1
images:
  0 \"wood.png\" 2x1 rgba8
  1 1x1 rgba16
cameras:
  0 \"Eye\": perspective, focal length 50.0000, aperture 24.0000x16.0000, clipping 1.0000..1000000.0000, aspect 1.5000
lights:
  0: spot 100.0000 cd, range unlimited, cone 0.0000..0.7854, colour (1.0000, 0.9000, 0.8000)
bounds: (-1.4142, 0.0000, -4.4142)..(1.4142, 2.0000, -1.5858)
"
        );
    }

    /// An empty scene has empty sections and no bounds.
    #[test]
    fn empty_scenes_are_summarised() {
        assert_eq!(
            Scene::default().describe(),
            "nodes:\nmeshes:\nmaterials:\nimages:\ncameras:\nlights:\nbounds: none\n"
        );
    }

    /// A scene that fails `check` is still summarised: an unreached node, a
    /// child listed twice and a child out of range are left out of the
    /// hierarchy, and the bounds are unknown. It also covers what `scene`
    /// doesn't: several roots, counts of one and other than one, an
    /// orthographic camera with no fixed aspect, directional and point
    /// lights, and rotations given as either of their quaternions.
    #[test]
    fn invalid_scenes_are_summarised() {
        let submesh = |uv_sets: usize| Submesh {
            vertices: Vertices {
                positions: vec![Vec3::ZERO; 3],
                normals: vec![Vec3::Y; 3],
                uvs: vec![vec![Vec2::ZERO; 3]; uv_sets],
                ..Vertices::default()
            },
            indices: vec![0, 1, 2],
            material: MaterialId(0),
            double_sided: false,
            bounds: Aabb {
                min: Vec3::ZERO,
                max: Vec3::ZERO,
            },
        };
        let scene = Scene {
            nodes: vec![
                Node {
                    children: vec![NodeId(1), NodeId(1), NodeId(7)],
                    ..Node::default()
                },
                Node {
                    // Noise just below zero, and the negated quaternion of
                    // a quarter turn about Y.
                    transform: Transform {
                        translation: Vec3::new(-1.0e-7, 0.0, 0.0),
                        rotation: -Quat::from_rotation_y(FRAC_PI_2),
                        scale: Vec3::ONE,
                    },
                    mesh: Some(MeshId(0)),
                    ..Node::default()
                },
                Node {
                    name: Some("Unreached".to_owned()),
                    ..Node::default()
                },
                Node {
                    // The identity, negated.
                    transform: Transform {
                        rotation: -Quat::IDENTITY,
                        ..Transform::IDENTITY
                    },
                    camera: Some(CameraId(0)),
                    light: Some(LightId(1)),
                    ..Node::default()
                },
            ],
            roots: vec![NodeId(0), NodeId(3)],
            meshes: vec![Mesh {
                name: None,
                submeshes: vec![submesh(0), submesh(2)],
            }],
            materials: vec![Material::default()],
            images: Vec::new(),
            cameras: vec![Camera {
                lens: Lens {
                    projection: Projection::Orthographic,
                    aspect: None,
                    ..Lens::default()
                },
                ..Camera::default()
            }],
            lights: vec![
                Light {
                    name: Some("Sun".to_owned()),
                    color: Vec3::ONE,
                    kind: LightKind::Directional { illuminance: 2.0 },
                },
                Light {
                    name: None,
                    color: Vec3::ONE,
                    kind: LightKind::Point {
                        intensity: 5.0,
                        range: Some(10.0),
                    },
                },
            ],
        };
        assert!(scene.check().is_err());
        assert_eq!(
            scene.describe(),
            "\
nodes:
  0
    1 at (0.0000, 0.0000, 0.0000) rotated (0.0000, 0.7071, 0.0000, 0.7071) scaled (1.0000, 1.0000, 1.0000) mesh 0
  3 camera 0 light 1
meshes:
  0
    submesh 0: material 0, 3 vertices, 1 triangle, 0 UV sets, bounds (0.0000, 0.0000, 0.0000)..(0.0000, 0.0000, 0.0000)
    submesh 1: material 0, 3 vertices, 1 triangle, 2 UV sets, bounds (0.0000, 0.0000, 0.0000)..(0.0000, 0.0000, 0.0000)
materials:
  0
images:
cameras:
  0: orthographic, focal length 50.0000, aperture 20.9550x15.2908, clipping 1.0000..1000000.0000, aspect from the viewport
lights:
  0 \"Sun\": directional 2.0000 lx, colour (1.0000, 1.0000, 1.0000)
  1: point 5.0000 cd, range 10.0000, colour (1.0000, 1.0000, 1.0000)
bounds: unknown, since the scene isn't valid
"
        );
    }

    /// Numbers are rounded before they're written, so noise either side of
    /// zero reads as zero, and large and non-finite values are written in
    /// full.
    #[test]
    fn numbers_are_rounded() {
        assert_eq!(number(-0.0), "0.0000");
        assert_eq!(number(-4.0e-5), "0.0000");
        assert_eq!(number(4.0e-5), "0.0000");
        assert_eq!(number(-6.0e-5), "-0.0001");
        assert_eq!(number(1.0e30), format!("{:.4}", f64::from(1.0e30_f32)));
        assert_eq!(number(f32::INFINITY), "inf");
    }

    /// A rotation is written the same whichever of its quaternions it's
    /// given as.
    #[test]
    fn rotations_are_canonical() {
        let rotation = Quat::from_rotation_x(FRAC_PI_2);
        assert_eq!(canonical(-rotation), rotation);
        assert_eq!(canonical(rotation), rotation);
        // With w zero, the next nonzero component decides.
        let half_turn = Quat::from_xyzw(0.0, -1.0, 0.0, 0.0);
        assert_eq!(canonical(half_turn), -half_turn);
    }

    /// Every input that `scene`'s material leaves at its default is written
    /// when it isn't, and so are the channels and sampler modes that
    /// `scene` doesn't use. An input whose constant is the default is still
    /// written when it reads a texture.
    #[test]
    fn material_inputs_are_summarised() {
        let texture = |image: u32, channel: Channel, sampler: Sampler| TextureInput {
            image: ImageId(image),
            channel,
            color_space: ColorSpace::Linear,
            scale: Vec4::ONE,
            bias: Vec4::ZERO,
            uv_set: 0,
            transform: None,
            sampler,
        };
        let mut material = Material {
            use_specular_workflow: true,
            opacity_threshold: 0.5,
            ior: 1.33,
            ..Material::default()
        };
        material.emissive_color.value = Vec3::new(1.0, 0.5, 0.0);
        material.specular_color.value = Vec3::splat(0.04);
        material.metallic.value = 1.0;
        material.metallic.texture = Some(texture(
            0,
            Channel::B,
            Sampler {
                mag_filter: Some(Filter::Nearest),
                mipmap_mode: Some(MipmapMode::Disabled),
                wrap_v: Wrap::ClampToEdge,
                ..USUAL_SAMPLER
            },
        ));
        material.clearcoat.value = 0.5;
        material.clearcoat_roughness.value = 0.1;
        material.opacity.value = 0.5;
        material.opacity.texture = Some(texture(0, Channel::A, USUAL_SAMPLER));
        material.occlusion.texture = Some(texture(
            1,
            Channel::R,
            Sampler {
                min_filter: Some(Filter::Nearest),
                mipmap_mode: Some(MipmapMode::Nearest),
                ..USUAL_SAMPLER
            },
        ));
        let mut text = String::new();
        write_material(&mut text, &material).expect("writing to a string doesn't fail");
        assert_eq!(
            text,
            ": emissive_color (1.0000, 0.5000, 0.0000), use_specular_workflow 1, \
             specular_color (0.0400, 0.0400, 0.0400), \
             metallic 1.0000 image 0 b sampler mag nearest min - mip none wrap repeat clamp, \
             clearcoat 0.5000, clearcoat_roughness 0.1000, opacity 0.5000 image 0 a, \
             opacity_threshold 0.5000, ior 1.3300, \
             occlusion 1.0000 image 1 r sampler mag - min nearest mip nearest wrap repeat repeat"
        );
    }

    /// Noise smaller than four decimals doesn't add an input, a texture's
    /// scale or its bias.
    #[test]
    fn material_noise_is_ignored() {
        let mut material = Material::default();
        material.roughness.value += 1.0e-7;
        material.ior += 1.0e-7;
        material.diffuse_color.value += Vec3::splat(1.0e-7);
        let mut text = String::new();
        write_material(&mut text, &material).expect("writing to a string doesn't fail");
        assert_eq!(text, "");

        material.normal = Some(TextureInput {
            image: ImageId(0),
            channel: Channel::Rgb,
            color_space: ColorSpace::Linear,
            scale: Vec4::splat(1.0 + 1.0e-7),
            bias: Vec4::splat(-1.0e-7),
            uv_set: 0,
            transform: None,
            sampler: USUAL_SAMPLER,
        });
        write_material(&mut text, &material).expect("writing to a string doesn't fail");
        assert_eq!(text, ": normal image 0 rgb");
    }
}
