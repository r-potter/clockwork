//! Checking a scene against the model's invariants (design 0004, "API"):
//! that every ID is in range, and that the nodes form a forest.
//!
//! Importers check what they build in debug builds and in tests, and a
//! failure is a bug in the importer, so the problems are for its author.

use std::error::Error;
use std::fmt;

use crate::{Material, Scene, Submesh, TextureInput};

/// A scene that breaks the model's invariants, with each problem found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InvalidScene {
    /// What's wrong, one problem each, in the order they're found: each
    /// node's references and parents, then the roots, nodes with no parent
    /// that aren't roots, cycles, submeshes, and materials.
    pub problems: Vec<String>,
}

impl fmt::Display for InvalidScene {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "the scene is invalid: {}", self.problems.join("; "))
    }
}

impl Error for InvalidScene {}

impl Scene {
    /// Checks the scene against the model's invariants:
    /// - every ID refers to an element of its arena;
    /// - every node has at most one parent, the roots are the nodes with
    ///   none, each once, and every node is reached from them, so there are
    ///   no cycles.
    ///
    /// # Errors
    ///
    /// Returns every problem found, if there are any.
    pub fn check(&self) -> Result<(), InvalidScene> {
        let mut checker = Checker {
            scene: self,
            problems: Vec::new(),
        };
        checker.check_nodes();
        for (mesh, submeshes) in self.meshes.iter().enumerate() {
            for (index, submesh) in submeshes.submeshes.iter().enumerate() {
                checker.check_submesh(mesh, index, submesh);
            }
        }
        for (index, material) in self.materials.iter().enumerate() {
            checker.check_material(index, material);
        }
        if checker.problems.is_empty() {
            Ok(())
        } else {
            Err(InvalidScene {
                problems: checker.problems,
            })
        }
    }
}

/// Checks a scene, recording each problem it finds.
struct Checker<'a> {
    /// The scene checked.
    scene: &'a Scene,
    /// The problems found so far.
    problems: Vec<String>,
}

impl Checker<'_> {
    /// Records `problem`.
    fn problem(&mut self, problem: String) {
        self.problems.push(problem);
    }

    /// Checks that `id`, which `what` refers to, is an index into an arena
    /// of `len` elements, each a `kind`, and returns whether it is. `what`
    /// is formatted only for a problem, so checking IDs that are in range
    /// allocates nothing.
    fn check_id(&mut self, what: fmt::Arguments<'_>, id: u32, kind: Kind, len: usize) -> bool {
        let is_in_range = (id as usize) < len;
        if !is_in_range {
            let (singular, plural) = kind;
            let elements = if len == 1 { singular } else { plural };
            self.problem(format!(
                "{what} is {singular} {id}, but the scene has {len} {elements}"
            ));
        }
        is_in_range
    }

    /// Checks the nodes' IDs and hierarchy.
    fn check_nodes(&mut self) {
        let scene = self.scene;
        let count = scene.nodes.len();
        let mut parents: Vec<Option<usize>> = vec![None; count];
        for (index, node) in scene.nodes.iter().enumerate() {
            for child in &node.children {
                if !self.check_id(format_args!("node {index}'s child"), child.0, NODE, count) {
                    continue;
                }
                match parents[child.index()] {
                    Some(parent) if parent == index => self.problem(format!(
                        "node {index} lists node {} as a child twice",
                        child.0
                    )),
                    Some(parent) => self.problem(format!(
                        "node {} is a child of both node {parent} and node {index}",
                        child.0
                    )),
                    None => parents[child.index()] = Some(index),
                }
            }
            if let Some(mesh) = node.mesh {
                self.check_id(
                    format_args!("node {index}'s mesh"),
                    mesh.0,
                    MESH,
                    scene.meshes.len(),
                );
            }
            if let Some(camera) = node.camera {
                self.check_id(
                    format_args!("node {index}'s camera"),
                    camera.0,
                    CAMERA,
                    scene.cameras.len(),
                );
            }
            if let Some(light) = node.light {
                self.check_id(
                    format_args!("node {index}'s light"),
                    light.0,
                    LIGHT,
                    scene.lights.len(),
                );
            }
        }

        let mut is_root = vec![false; count];
        for root in &scene.roots {
            if !self.check_id(format_args!("a root"), root.0, NODE, count) {
                continue;
            }
            if is_root[root.index()] {
                self.problem(format!("node {} is a root twice", root.0));
            }
            is_root[root.index()] = true;
            if let Some(parent) = parents[root.index()] {
                self.problem(format!(
                    "node {} is a root, but a child of node {parent}",
                    root.0
                ));
            }
        }
        for (index, parent) in parents.iter().enumerate() {
            if parent.is_none() && !is_root[index] {
                self.problem(format!("node {index} has no parent, but isn't a root"));
            }
        }

        // Each node has at most one parent here, so following children from
        // the nodes without one reaches every node not in or below a cycle.
        let mut is_reached = vec![false; count];
        let mut pending: Vec<usize> = (0..count).filter(|&i| parents[i].is_none()).collect();
        while let Some(index) = pending.pop() {
            if is_reached[index] {
                continue;
            }
            is_reached[index] = true;
            for child in &scene.nodes[index].children {
                if child.index() < count && parents[child.index()] == Some(index) {
                    pending.push(child.index());
                }
            }
        }
        for (index, &reached) in is_reached.iter().enumerate() {
            if !reached {
                self.problem(format!("node {index} is in a cycle, or below one"));
            }
        }
    }

    /// Checks `submesh`, the submesh `index` of the mesh `mesh`.
    fn check_submesh(&mut self, mesh: usize, index: usize, submesh: &Submesh) {
        self.check_id(
            format_args!("mesh {mesh} submesh {index}'s material"),
            submesh.material.0,
            MATERIAL,
            self.scene.materials.len(),
        );
    }

    /// Checks the material `material`, at `index`.
    fn check_material(&mut self, index: usize, material: &Material) {
        for (input, texture) in textures(material) {
            if let Some(texture) = texture {
                self.check_id(
                    format_args!("material {index}'s {input} texture"),
                    texture.image.0,
                    IMAGE,
                    self.scene.images.len(),
                );
            }
        }
    }
}

/// The names of an element of one of a scene's arenas, singular and plural.
type Kind = (&'static str, &'static str);

/// A node, for messages.
const NODE: Kind = ("node", "nodes");
/// A mesh, for messages.
const MESH: Kind = ("mesh", "meshes");
/// A material, for messages.
const MATERIAL: Kind = ("material", "materials");
/// An image, for messages.
const IMAGE: Kind = ("image", "images");
/// A camera, for messages.
const CAMERA: Kind = ("camera", "cameras");
/// A light, for messages.
const LIGHT: Kind = ("light", "lights");

/// Each of `material`'s inputs that can read a texture, by name, with the
/// texture it reads, if any.
fn textures(material: &Material) -> [(&'static str, Option<&TextureInput>); 10] {
    // Destructured whole, with no `..`, so an input added to `Material`
    // doesn't compile here until it's listed, and its image is checked.
    let Material {
        name: _,
        diffuse_color,
        emissive_color,
        use_specular_workflow: _,
        specular_color,
        metallic,
        roughness,
        clearcoat,
        clearcoat_roughness,
        opacity,
        opacity_threshold: _,
        ior: _,
        normal,
        occlusion,
    } = material;
    [
        ("diffuse_color", diffuse_color.texture.as_ref()),
        ("emissive_color", emissive_color.texture.as_ref()),
        ("specular_color", specular_color.texture.as_ref()),
        ("metallic", metallic.texture.as_ref()),
        ("roughness", roughness.texture.as_ref()),
        ("clearcoat", clearcoat.texture.as_ref()),
        ("clearcoat_roughness", clearcoat_roughness.texture.as_ref()),
        ("opacity", opacity.texture.as_ref()),
        ("normal", normal.as_ref()),
        ("occlusion", occlusion.texture.as_ref()),
    ]
}

#[cfg(test)]
mod tests {
    use std::f32::consts::FRAC_PI_2;

    use glam::{Vec2, Vec3, Vec4};

    use super::*;
    use crate::{
        Aabb, Camera, CameraId, Channel, ColorSpace, Image, ImageFormat, ImageId, Light, LightId,
        LightKind, MaterialId, Mesh, MeshId, Node, NodeId, Sampler, Vertices,
    };

    /// A scene that uses every kind of ID: a root with a child, a mesh
    /// whose material reads an image, a camera and a spot light.
    fn valid() -> Scene {
        let texture = TextureInput {
            image: ImageId(0),
            channel: Channel::Rgb,
            color_space: ColorSpace::Srgb,
            scale: Vec4::ONE,
            bias: Vec4::ZERO,
            uv_set: 0,
            transform: None,
            sampler: Sampler::default(),
        };
        let mut material = Material::default();
        material.diffuse_color.texture = Some(texture);
        Scene {
            nodes: vec![
                Node {
                    children: vec![NodeId(1)],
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
                name: None,
                submeshes: vec![Submesh {
                    vertices: Vertices {
                        positions: vec![Vec3::ZERO, Vec3::X, Vec3::Y],
                        normals: vec![Vec3::Z; 3],
                        tangents: Some(vec![Vec4::X; 3]),
                        uvs: vec![vec![Vec2::ZERO; 3]],
                        colors: Some(vec![Vec4::ONE; 3]),
                    },
                    indices: vec![0, 1, 2],
                    material: MaterialId(0),
                    double_sided: false,
                    bounds: Aabb {
                        min: Vec3::ZERO,
                        max: Vec3::new(1.0, 1.0, 0.0),
                    },
                }],
            }],
            materials: vec![material],
            images: vec![Image {
                name: None,
                width: 2,
                height: 1,
                format: ImageFormat::Rgba16,
                pixels: vec![0; 16],
            }],
            cameras: vec![Camera::default()],
            lights: vec![Light {
                name: None,
                color: Vec3::ONE,
                kind: LightKind::Spot {
                    intensity: 10.0,
                    range: Some(5.0),
                    inner_cone_angle: 0.0,
                    outer_cone_angle: FRAC_PI_2,
                },
            }],
        }
    }

    /// The problems `check` finds in `scene`.
    fn problems(scene: &Scene) -> Vec<String> {
        scene
            .check()
            .err()
            .map_or_else(Vec::new, |error| error.problems)
    }

    /// A scene that keeps every invariant passes, as does an empty one.
    #[test]
    fn valid_scenes_pass() {
        assert_eq!(valid().check(), Ok(()));
        assert_eq!(Scene::default().check(), Ok(()));
    }

    /// Every ID out of range is found, naming what refers to it.
    #[test]
    fn ids_out_of_range_are_found() {
        let mut scene = valid();
        scene.nodes[0].children.push(NodeId(2));
        scene.nodes[0].mesh = Some(MeshId(1));
        scene.nodes[1].camera = Some(CameraId(1));
        scene.nodes[1].light = Some(LightId(4));
        scene.roots.push(NodeId(9));
        scene.meshes[0].submeshes[0].material = MaterialId(1);
        assert_eq!(
            problems(&scene),
            [
                "node 0's child is node 2, but the scene has 2 nodes",
                "node 0's mesh is mesh 1, but the scene has 1 mesh",
                "node 1's camera is camera 1, but the scene has 1 camera",
                "node 1's light is light 4, but the scene has 1 light",
                "a root is node 9, but the scene has 2 nodes",
                "mesh 0 submesh 0's material is material 1, but the scene has 1 material",
            ]
        );
    }

    /// Every input of a material that can read a texture has its image
    /// checked.
    #[test]
    fn every_textures_image_is_checked() {
        let mut scene = valid();
        let mut texture = scene.materials[0].diffuse_color.texture.clone().unwrap();
        texture.image = ImageId(1);
        let material = &mut scene.materials[0];
        for input in [
            &mut material.diffuse_color.texture,
            &mut material.emissive_color.texture,
            &mut material.specular_color.texture,
            &mut material.normal,
        ] {
            *input = Some(texture.clone());
        }
        for input in [
            &mut material.metallic,
            &mut material.roughness,
            &mut material.clearcoat,
            &mut material.clearcoat_roughness,
            &mut material.opacity,
            &mut material.occlusion,
        ] {
            input.texture = Some(texture.clone());
        }
        let expected: Vec<String> = [
            "diffuse_color",
            "emissive_color",
            "specular_color",
            "metallic",
            "roughness",
            "clearcoat",
            "clearcoat_roughness",
            "opacity",
            "normal",
            "occlusion",
        ]
        .iter()
        .map(|input| format!("material 0's {input} texture is image 1, but the scene has 1 image"))
        .collect();
        assert_eq!(problems(&scene), expected);
    }

    /// A node with two parents, a child listed twice, a root with a parent,
    /// a node with no parent that isn't a root, a root listed twice, and a
    /// cycle are found.
    #[test]
    fn hierarchies_that_arent_forests_are_found() {
        let mut scene = valid();
        scene.nodes[0].children.push(NodeId(1));
        assert_eq!(problems(&scene), ["node 0 lists node 1 as a child twice"]);

        let mut scene = valid();
        scene.nodes.push(Node::default());
        scene.nodes[2].children.push(NodeId(1));
        assert_eq!(
            problems(&scene),
            [
                "node 1 is a child of both node 0 and node 2",
                "node 2 has no parent, but isn't a root",
            ]
        );

        let mut scene = valid();
        scene.roots = vec![NodeId(0), NodeId(0), NodeId(1)];
        assert_eq!(
            problems(&scene),
            [
                "node 0 is a root twice",
                "node 1 is a root, but a child of node 0",
            ]
        );

        let mut scene = valid();
        scene.nodes.push(Node {
            children: vec![NodeId(3)],
            ..Node::default()
        });
        scene.nodes.push(Node {
            children: vec![NodeId(2)],
            ..Node::default()
        });
        assert_eq!(
            problems(&scene),
            [
                "node 2 is in a cycle, or below one",
                "node 3 is in a cycle, or below one",
            ]
        );
    }

    /// The error lists every problem.
    #[test]
    fn errors_list_their_problems() {
        let error = InvalidScene {
            problems: vec!["a".to_owned(), "b".to_owned()],
        };
        assert_eq!(error.to_string(), "the scene is invalid: a; b");
    }
}
