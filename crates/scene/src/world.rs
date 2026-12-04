//! What a scene derives from its hierarchy (design 0004, R11): each node's
//! transform to the world, and the world's bounding box.

use glam::Mat4;

use crate::{Aabb, Scene};

impl Scene {
    /// Each node's transform from its space to the world's, by `NodeId`:
    /// its parent's world transform times its own.
    ///
    /// The scene is expected to pass [`Scene::check`]. In one that doesn't,
    /// this still returns: a node with two parents is placed under the
    /// first reached, depth first from the roots in order, a cycle is
    /// followed once round, and a node that isn't reached is given the
    /// identity.
    ///
    /// # Panics
    ///
    /// Panics if a root or child is out of range, which `check` reports.
    pub fn world_transforms(&self) -> Vec<Mat4> {
        self.placements()
            .into_iter()
            .map(|transform| transform.unwrap_or(Mat4::IDENTITY))
            .collect()
    }

    /// The bounding box, in world space, of every submesh placed in the
    /// scene, or `None` if the scene places none. Each submesh's box is
    /// transformed by its node's world transform, so the result holds the
    /// geometry, up to rounding, and may be larger. A node that isn't
    /// reached from the roots, which [`Scene::check`] reports, places
    /// nothing.
    ///
    /// # Panics
    ///
    /// Panics if an ID is out of range, which `check` reports.
    pub fn bounds(&self) -> Option<Aabb> {
        let transforms = self.placements();
        self.nodes
            .iter()
            .zip(&transforms)
            .filter_map(|(node, transform)| Some((node.mesh?, transform.as_ref()?)))
            .flat_map(|(mesh, transform)| {
                self.meshes[mesh.index()]
                    .submeshes
                    .iter()
                    .map(move |submesh| submesh.bounds.transformed(transform))
            })
            .reduce(Aabb::union)
    }

    /// Each node's world transform, as [`Scene::world_transforms`] gives
    /// it, or `None` for a node that isn't reached from the roots.
    fn placements(&self) -> Vec<Option<Mat4>> {
        let mut transforms = vec![None; self.nodes.len()];
        // Each root and child is visited with its parent's world transform.
        let mut pending: Vec<_> = self
            .roots
            .iter()
            .rev()
            .map(|&root| (root, Mat4::IDENTITY))
            .collect();
        while let Some((id, parent)) = pending.pop() {
            if transforms[id.index()].is_some() {
                continue;
            }
            let node = &self.nodes[id.index()];
            let transform = parent * node.transform.matrix();
            transforms[id.index()] = Some(transform);
            pending.extend(node.children.iter().rev().map(|&child| (child, transform)));
        }
        transforms
    }
}

#[cfg(test)]
mod tests {
    use glam::{Quat, Vec3};
    use proptest::prelude::*;

    use super::*;
    use crate::{Material, MaterialId, Mesh, MeshId, Node, NodeId, Submesh, Transform, Vertices};

    /// A node at `transform`, with `children`, placing `mesh`.
    fn node(transform: Transform, children: &[u32], mesh: Option<u32>) -> Node {
        Node {
            transform,
            children: children.iter().map(|&child| NodeId(child)).collect(),
            mesh: mesh.map(MeshId),
            ..Node::default()
        }
    }

    /// A mesh of one submesh with the vertices `positions`, in triangles,
    /// the last repeating the first vertices to make it whole, with its
    /// bounds.
    fn mesh(positions: Vec<Vec3>) -> Mesh {
        let bounds = Aabb::from_points(positions.iter().copied()).expect("there are positions");
        let count = u32::try_from(positions.len()).unwrap();
        let corners = count.div_ceil(3) * 3;
        Mesh {
            name: None,
            submeshes: vec![Submesh {
                vertices: Vertices {
                    normals: vec![Vec3::Y; positions.len()],
                    positions,
                    ..Vertices::default()
                },
                indices: (0..corners).map(|corner| corner % count).collect(),
                material: MaterialId(0),
                double_sided: false,
                bounds,
            }],
        }
    }

    /// The transform that moves by `translation`.
    fn moving(translation: Vec3) -> Transform {
        Transform {
            translation,
            ..Transform::IDENTITY
        }
    }

    /// A child's world transform is its parent's times its own, and roots'
    /// are their own.
    #[test]
    fn children_are_placed_in_their_parents() {
        let turn = Transform {
            rotation: Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
            ..Transform::IDENTITY
        };
        let scene = Scene {
            nodes: vec![
                node(turn, &[1], None),
                node(moving(Vec3::X), &[2], None),
                node(moving(Vec3::X), &[], None),
                node(moving(Vec3::Z), &[], None),
            ],
            roots: vec![NodeId(0), NodeId(3)],
            ..Scene::default()
        };
        let transforms = scene.world_transforms();
        let origin = |node: usize| transforms[node].transform_point3(Vec3::ZERO);
        assert!(origin(0).abs_diff_eq(Vec3::ZERO, 1e-6));
        assert!(origin(1).abs_diff_eq(Vec3::Y, 1e-6), "{}", origin(1));
        assert!(
            origin(2).abs_diff_eq(Vec3::new(0.0, 2.0, 0.0), 1e-6),
            "{}",
            origin(2)
        );
        assert_eq!(origin(3), Vec3::Z);
    }

    /// In a scene that fails `check`, a cycle is followed once round, a
    /// node with two parents is placed under the first reached, and a node
    /// that isn't reached is left at the identity, with its mesh left out
    /// of the bounds.
    #[test]
    fn invalid_hierarchies_still_place_nodes() {
        let scene = Scene {
            nodes: vec![
                node(moving(Vec3::X), &[1], None),
                node(moving(Vec3::X), &[0, 3], None),
                node(moving(Vec3::new(100.0, 0.0, 0.0)), &[], Some(0)),
                node(moving(Vec3::Y), &[], Some(0)),
                node(moving(Vec3::Z), &[3], None),
            ],
            roots: vec![NodeId(0), NodeId(4)],
            meshes: vec![mesh(vec![Vec3::ZERO])],
            ..Scene::default()
        };
        let transforms = scene.world_transforms();
        let origin = |node: usize| transforms[node].transform_point3(Vec3::ZERO);
        assert_eq!(origin(1), Vec3::new(2.0, 0.0, 0.0));
        assert_eq!(origin(3), Vec3::new(2.0, 1.0, 0.0));
        assert_eq!(transforms[2], Mat4::IDENTITY);
        assert_eq!(
            scene.bounds(),
            Some(Aabb {
                min: Vec3::new(2.0, 1.0, 0.0),
                max: Vec3::new(2.0, 1.0, 0.0),
            })
        );
    }

    /// A scene's bounds hold each placed submesh's box, moved to where its
    /// node is, and a scene that places no submesh has none.
    #[test]
    fn bounds_hold_every_placed_submesh() {
        let mut scene = Scene {
            nodes: vec![
                node(moving(Vec3::new(10.0, 0.0, 0.0)), &[1], Some(0)),
                node(moving(Vec3::new(0.0, -5.0, 0.0)), &[], Some(0)),
            ],
            roots: vec![NodeId(0)],
            meshes: vec![mesh(vec![Vec3::ZERO, Vec3::ONE])],
            ..Scene::default()
        };
        assert_eq!(
            scene.bounds(),
            Some(Aabb {
                min: Vec3::new(10.0, -5.0, 0.0),
                max: Vec3::new(11.0, 1.0, 1.0),
            })
        );
        for node in &mut scene.nodes {
            node.mesh = None;
        }
        assert_eq!(scene.bounds(), None);
        assert_eq!(Scene::default().bounds(), None);
    }

    /// A transform with a translation within 100 m, any rotation, and a
    /// scale from -4 to 4 on each axis, which may mirror or flatten.
    fn transform() -> impl Strategy<Value = Transform> {
        let coordinate = -100.0_f32..100.0;
        let scale = -4.0_f32..4.0;
        (
            (coordinate.clone(), coordinate.clone(), coordinate),
            (
                -1.0_f32..1.0,
                -1.0_f32..1.0,
                -1.0_f32..1.0,
                0.0_f32..std::f32::consts::TAU,
            ),
            (scale.clone(), scale.clone(), scale),
        )
            .prop_map(|((x, y, z), (ax, ay, az, angle), (sx, sy, sz))| {
                let axis = Vec3::new(ax, ay, az).try_normalize().unwrap_or(Vec3::Y);
                Transform {
                    translation: Vec3::new(x, y, z),
                    rotation: Quat::from_axis_angle(axis, angle),
                    scale: Vec3::new(sx, sy, sz),
                }
            })
    }

    proptest! {
        /// In a random hierarchy, where each node's parent is an earlier
        /// node or none, each node's world transform is the product of its
        /// ancestors' transforms and its own, and the scene's bounds hold
        /// every vertex of every placed mesh, transformed to the world
        /// (R11), within a tolerance for rounding.
        #[test]
        fn world_bounds_hold_every_transformed_vertex(
            placements in prop::collection::vec(
                (transform(), any::<prop::sample::Index>(), any::<bool>()),
                1..12,
            ),
            positions in prop::collection::vec(
                prop::array::uniform3(-10.0_f32..10.0).prop_map(Vec3::from),
                1..16,
            ),
        ) {
            let mut scene = Scene {
                meshes: vec![mesh(positions.clone())],
                materials: vec![Material::default()],
                ..Scene::default()
            };
            // Each node's world transform, worked out independently: its
            // parent's, which comes first, times its own.
            let mut expected: Vec<Mat4> = Vec::new();
            for (index, (transform, parent, is_root)) in placements.into_iter().enumerate() {
                let id = NodeId(u32::try_from(index).unwrap());
                if index == 0 || is_root {
                    scene.roots.push(id);
                    expected.push(transform.matrix());
                } else {
                    let parent = parent.index(index);
                    scene.nodes[parent].children.push(id);
                    expected.push(expected[parent] * transform.matrix());
                }
                scene.nodes.push(node(transform, &[], Some(0)));
            }
            prop_assert_eq!(scene.check(), Ok(()));
            for (actual, expected) in scene.world_transforms().iter().zip(&expected) {
                // Relative to the largest element, as scales multiply down
                // the hierarchy.
                let size = expected.to_cols_array().iter().fold(1.0_f32, |size, e| size.max(e.abs()));
                prop_assert!(actual.abs_diff_eq(*expected, 1e-5 * size), "{actual} isn't {expected}");
            }

            let bounds = scene.bounds().expect("every node places the mesh");
            let tolerance = 1e-4 * bounds.max.abs().max(bounds.min.abs()).max_element().max(1.0);
            let grown = Aabb {
                min: bounds.min - tolerance,
                max: bounds.max + tolerance,
            };
            for transform in scene.world_transforms() {
                for &position in &positions {
                    let placed = transform.transform_point3(position);
                    prop_assert!(grown.contains(placed), "{placed} isn't in {bounds:?}");
                }
            }
        }
    }
}
