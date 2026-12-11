//! Checking a scene against the model's invariants (design 0004, "API"):
//! that every ID is in range, that the nodes form a forest, and that the
//! data is consistent, as [`Scene::check`] lists.
//!
//! Importers check what they build in debug builds and in tests, and a
//! failure is a bug in the importer, so the problems are for its author.

use std::error::Error;
use std::f32::consts::FRAC_PI_2;
use std::fmt;

use crate::{LightKind, Material, Scene, Submesh, TextureInput};

/// A scene that breaks the model's invariants, with each problem found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InvalidScene {
    /// What's wrong, one problem each, in the order they're found: each
    /// node's references and parents, then the roots, nodes with no parent
    /// that aren't roots, cycles, submeshes, materials, images, and lights.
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
    ///   no cycles;
    /// - a submesh has vertices and triangles, its vertex attributes are as
    ///   long as its positions, its indices make whole triangles of vertices
    ///   it has, its tangents' `w` is 1 or -1, and its bounds contain its
    ///   positions;
    /// - an image has the bytes its size and format need;
    /// - a light keeps `KHR_lights_punctual`'s bounds, with finite values.
    ///
    /// Normals' length, and whether a texture's UV set is one every submesh
    /// using its material has, aren't checked: files' normals are only
    /// nearly unit length, and a missing UV set is reported on import
    /// rather than kept out of the model.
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
        checker.check_images();
        checker.check_lights();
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
        let vertices = &submesh.vertices;
        let count = vertices.positions.len();
        if count == 0 {
            self.problem(format!("mesh {mesh} submesh {index} has no vertices"));
        }
        if submesh.indices.is_empty() {
            self.problem(format!("mesh {mesh} submesh {index} has no triangles"));
        }
        self.check_length(
            mesh,
            index,
            format_args!("normals"),
            vertices.normals.len(),
            count,
        );
        if let Some(tangents) = &vertices.tangents {
            self.check_length(mesh, index, format_args!("tangents"), tangents.len(), count);
            if let Some((vertex, tangent)) = tangents
                .iter()
                .enumerate()
                .find(|(_, tangent)| tangent.w.abs() != 1.0)
            {
                self.problem(format!(
                    "mesh {mesh} submesh {index}'s tangent {vertex} has w {}, but must have 1 or -1",
                    tangent.w
                ));
            }
        }
        for (set, uvs) in vertices.uvs.iter().enumerate() {
            self.check_length(mesh, index, format_args!("UV set {set}"), uvs.len(), count);
        }
        if let Some(colors) = &vertices.colors {
            self.check_length(mesh, index, format_args!("colours"), colors.len(), count);
        }
        if !submesh.indices.len().is_multiple_of(3) {
            self.problem(format!(
                "mesh {mesh} submesh {index} has {} indices, which isn't a whole number of triangles",
                submesh.indices.len()
            ));
        }
        if let Some((position, vertex)) = submesh
            .indices
            .iter()
            .enumerate()
            .find(|&(_, &vertex)| vertex as usize >= count)
        {
            self.problem(format!(
                "mesh {mesh} submesh {index}'s index {position} is vertex {vertex}, but it has {count} vertices"
            ));
        }
        let bounds = submesh.bounds;
        // Written so that NaN fails too.
        let is_ordered = bounds.min.cmple(bounds.max).all();
        if !is_ordered {
            self.problem(format!(
                "mesh {mesh} submesh {index}'s bounds are {} to {}, but the minimum must be no more \
                 than the maximum",
                bounds.min, bounds.max
            ));
        } else if let Some((vertex, position)) =
            vertices.positions.iter().enumerate().find(|(_, position)| {
                !(position.cmpge(bounds.min).all() && position.cmple(bounds.max).all())
            })
        {
            self.problem(format!(
                "mesh {mesh} submesh {index}'s position {vertex}, {position}, is outside its \
                 bounds, {} to {}",
                bounds.min, bounds.max
            ));
        }
    }

    /// Checks that the vertex attribute `attribute`, of `len` values, of the
    /// submesh `index` of the mesh `mesh`, is as long as its `count`
    /// positions.
    fn check_length(
        &mut self,
        mesh: usize,
        index: usize,
        attribute: fmt::Arguments<'_>,
        len: usize,
        count: usize,
    ) {
        if len != count {
            self.problem(format!(
                "mesh {mesh} submesh {index} has {count} positions, but {len} in its {attribute}"
            ));
        }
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

    /// Checks that each image has the bytes its size and format need.
    fn check_images(&mut self) {
        for (index, image) in self.scene.images.iter().enumerate() {
            // In 128 bits, which the largest sizes can't overflow.
            let needed = u128::from(image.width)
                * u128::from(image.height)
                * image.format.pixel_size() as u128;
            if image.pixels.len() as u128 != needed {
                self.problem(format!(
                    "image {index} has {} bytes, but {}x{} {:?} needs {needed}",
                    image.pixels.len(),
                    image.width,
                    image.height,
                    image.format
                ));
            }
        }
    }

    /// Checks that each light keeps `KHR_lights_punctual`'s bounds.
    fn check_lights(&mut self) {
        for (index, light) in self.scene.lights.iter().enumerate() {
            let ((quantity, intensity), range) = match light.kind {
                LightKind::Directional { illuminance } => (("illuminance", illuminance), None),
                LightKind::Point { intensity, range } => (("intensity", intensity), range),
                LightKind::Spot {
                    intensity,
                    range,
                    inner_cone_angle,
                    outer_cone_angle,
                } => {
                    // Written so that NaN fails too.
                    let are_ordered = 0.0 <= inner_cone_angle
                        && inner_cone_angle < outer_cone_angle
                        && outer_cone_angle <= FRAC_PI_2;
                    if !are_ordered {
                        self.problem(format!(
                            "light {index}'s cone angles are {inner_cone_angle} and \
                             {outer_cone_angle}, but need 0 <= inner < outer <= pi/2"
                        ));
                    }
                    (("intensity", intensity), range)
                }
            };
            if !(intensity.is_finite() && intensity >= 0.0) {
                self.problem(format!(
                    "light {index}'s {quantity} is {intensity}, but must be finite and at least 0"
                ));
            }
            if let Some(range) = range
                && !(range.is_finite() && range > 0.0)
            {
                self.problem(format!(
                    "light {index}'s range is {range}, but must be finite and above 0"
                ));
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
        LightKind, MaterialId, Mesh, MeshId, Node, NodeId, Sampler, Vertices, Wrap,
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
            sampler: Sampler {
                mag_filter: None,
                min_filter: None,
                mipmap_mode: None,
                wrap_u: Wrap::Repeat,
                wrap_v: Wrap::Repeat,
            },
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
                        tangents: Some(vec![Vec4::new(1.0, 0.0, 0.0, 1.0); 3]),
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

    /// A submesh whose attributes or indices don't match its positions is
    /// found.
    #[test]
    fn mismatched_vertices_are_found() {
        let mut scene = valid();
        let submesh = &mut scene.meshes[0].submeshes[0];
        submesh.vertices.normals.pop();
        submesh.vertices.tangents.as_mut().unwrap().push(Vec4::W);
        submesh.vertices.uvs.push(Vec::new());
        submesh.vertices.colors = Some(Vec::new());
        submesh.indices = vec![0, 1, 2, 3];
        assert_eq!(
            problems(&scene),
            [
                "mesh 0 submesh 0 has 3 positions, but 2 in its normals",
                "mesh 0 submesh 0 has 3 positions, but 4 in its tangents",
                "mesh 0 submesh 0 has 3 positions, but 0 in its UV set 1",
                "mesh 0 submesh 0 has 3 positions, but 0 in its colours",
                "mesh 0 submesh 0 has 4 indices, which isn't a whole number of triangles",
                "mesh 0 submesh 0's index 3 is vertex 3, but it has 3 vertices",
            ]
        );
    }

    /// A submesh with no vertices or triangles, a tangent whose `w` isn't a
    /// sign, and bounds that are inverted or don't contain the positions
    /// are found.
    #[test]
    fn inconsistent_submeshes_are_found() {
        let mut scene = valid();
        let submesh = &mut scene.meshes[0].submeshes[0];
        submesh.vertices = Vertices::default();
        submesh.indices.clear();
        assert_eq!(
            problems(&scene),
            [
                "mesh 0 submesh 0 has no vertices",
                "mesh 0 submesh 0 has no triangles",
            ]
        );

        let mut scene = valid();
        let submesh = &mut scene.meshes[0].submeshes[0];
        submesh.vertices.tangents.as_mut().unwrap()[1].w = 0.0;
        submesh.bounds.max.x = 0.5;
        assert_eq!(
            problems(&scene),
            [
                "mesh 0 submesh 0's tangent 1 has w 0, but must have 1 or -1",
                "mesh 0 submesh 0's position 1, [1, 0, 0], is outside its bounds, [0, 0, 0] to \
                 [0.5, 1, 0]",
            ]
        );

        let mut scene = valid();
        let submesh = &mut scene.meshes[0].submeshes[0];
        submesh.vertices.tangents.as_mut().unwrap()[2].w = -1.0;
        submesh.bounds.min.y = f32::NAN;
        assert_eq!(
            problems(&scene),
            [
                "mesh 0 submesh 0's bounds are [0, NaN, 0] to [1, 1, 0], but the minimum must be \
              no more than the maximum"
            ]
        );
    }

    /// An image whose bytes don't match its size and format is found.
    #[test]
    fn images_of_the_wrong_size_are_found() {
        let mut scene = valid();
        scene.images[0].format = ImageFormat::Rgba8;
        assert_eq!(
            problems(&scene),
            ["image 0 has 16 bytes, but 2x1 Rgba8 needs 8"]
        );

        scene.images[0].width = u32::MAX;
        scene.images[0].height = u32::MAX;
        scene.images[0].format = ImageFormat::Rgba16;
        assert_eq!(
            problems(&scene),
            ["image 0 has 16 bytes, but 4294967295x4294967295 Rgba16 needs 147573952520956936200"]
        );
    }

    /// A light outside `KHR_lights_punctual`'s bounds, or with values that
    /// aren't finite, is found, including cone angles that are equal, and a
    /// NaN illuminance. Values at the bounds pass.
    #[test]
    fn lights_out_of_bounds_are_found() {
        let mut scene = valid();
        scene.lights[0].kind = LightKind::Spot {
            intensity: 0.0,
            range: None,
            inner_cone_angle: 0.0,
            outer_cone_angle: FRAC_PI_2,
        };
        scene.lights.push(Light {
            name: None,
            color: Vec3::ONE,
            kind: LightKind::Point {
                intensity: 0.0,
                range: Some(f32::MIN_POSITIVE),
            },
        });
        assert_eq!(scene.check(), Ok(()));

        scene.lights[1].kind = LightKind::Point {
            intensity: f32::INFINITY,
            range: Some(0.0),
        };
        assert_eq!(
            problems(&scene),
            [
                "light 1's intensity is inf, but must be finite and at least 0",
                "light 1's range is 0, but must be finite and above 0",
            ]
        );

        let mut scene = valid();
        scene.lights[0].kind = LightKind::Spot {
            intensity: -1.0,
            range: Some(0.0),
            inner_cone_angle: 0.5,
            outer_cone_angle: 0.5,
        };
        scene.lights.push(Light {
            name: None,
            color: Vec3::ONE,
            kind: LightKind::Directional {
                illuminance: f32::NAN,
            },
        });
        assert_eq!(
            problems(&scene),
            [
                "light 0's cone angles are 0.5 and 0.5, but need 0 <= inner < outer <= pi/2",
                "light 0's intensity is -1, but must be finite and at least 0",
                "light 0's range is 0, but must be finite and above 0",
                "light 1's illuminance is NaN, but must be finite and at least 0",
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
