//! A stable text summary of a scene, for snapshot tests (design 0004,
//! "Data structures and layout"): the hierarchy, and each mesh, material,
//! image, camera and light, without vertex or pixel data.

use std::fmt::{self, Write};

use glam::{Quat, Vec3, Vec4};

use crate::{Camera, ImageFormat, Light, LightKind, NodeId, Projection, Scene, Transform};

impl Scene {
    /// A summary for snapshots, one section each for the nodes, meshes,
    /// materials, images, cameras and lights, then the scene's bounds:
    /// - each node is indented under its parent, with its name, its
    ///   transform if it isn't the identity, and what it places;
    /// - each mesh has its submeshes' material, vertex and triangle counts,
    ///   attributes and bounds;
    /// - each material has its name;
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
            writeln!(out, "  {index}{}", name(&material.name))?;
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

/// Writes `camera`'s projection, lens, aperture, clipping range and aspect.
fn write_camera(out: &mut String, camera: &Camera) -> fmt::Result {
    let projection = match camera.projection {
        Projection::Perspective => "perspective",
        Projection::Orthographic => "orthographic",
    };
    write!(
        out,
        ": {projection}, focal length {}, aperture {}x{}, clipping {}..{}",
        number(camera.focal_length),
        number(camera.horizontal_aperture),
        number(camera.vertical_aperture),
        number(camera.clipping_range.0),
        number(camera.clipping_range.1)
    )?;
    match camera.aspect {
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
        Aabb, CameraId, Image, LightId, Material, MaterialId, Mesh, MeshId, Node, Submesh, Vertices,
    };

    /// A scene with a little of everything: a hierarchy with a transform,
    /// a mesh of two submeshes, a named and an unnamed material, two
    /// images, a camera and a light.
    fn scene() -> Scene {
        let material = Material {
            name: Some("Wood".to_owned()),
            ..Material::default()
        };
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
                aspect: Some(1.5),
                ..Camera::default()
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
  0 \"Wood\"
  1
images:
  0 \"wood.png\" 2x1 rgba8
  1 1x1 rgba16
cameras:
  0 \"Eye\": perspective, focal length 50.0000, aperture 20.9550x15.2908, clipping 1.0000..1000000.0000, aspect 1.5000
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
                projection: Projection::Orthographic,
                aspect: None,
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
}
