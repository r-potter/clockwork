//! Nodes (design 0004, "Importing a glTF file", R4): the hierarchy of the
//! scene a glTF file imports, converted with no I/O.

use clockwork_scene::{Node, NodeId, Transform};
use glam::{Mat4, Quat, Vec3};
use gltf::Document;
use gltf::scene::Transform as GltfTransform;

use crate::read::SceneNames;
use crate::{ImportError, ImportIssue, ImportReport, IssueKind, SkippedFeature};

/// A scene's nodes, by [`NodeId`], and the IDs of its roots.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Hierarchy {
    /// The imported nodes, each node before its descendants.
    pub(crate) nodes: Vec<Node>,
    /// The nodes with no parent, in the file's order.
    pub(crate) roots: Vec<NodeId>,
    /// The index in the file of each imported node, by [`NodeId`].
    pub(crate) gltf_indices: Vec<usize>,
}

/// Converts the hierarchy of `document`'s default scene, or its first if
/// it names none, or, if it has no scenes, of every node with no parent
/// (R4). Other scenes, and nodes in no scene, are reported as skipped, and
/// a file with no scene is reported. Only the imported hierarchy is
/// checked, so a skipped part of the file can't fail the import. Nodes
/// have no meshes, cameras or lights yet: they're added as those are
/// converted.
///
/// # Errors
///
/// Returns [`ImportError::Invalid`], naming the scene with `names`, if a
/// node the scene lists as a root has a parent, which glTF doesn't allow,
/// and a cycle through a root gives, or if the imported hierarchy reaches a
/// node twice: as a child of two nodes, twice of one, or as a root the
/// scene lists twice.
pub(crate) fn convert_nodes(
    document: &Document,
    names: &SceneNames,
    report: &mut ImportReport,
) -> Result<Hierarchy, ImportError> {
    let gltf_nodes: Vec<gltf::Node<'_>> = document.nodes().collect();
    let children: Vec<Vec<usize>> = gltf_nodes
        .iter()
        .map(|node| node.children().map(|child| child.index()).collect())
        .collect();
    // Each node's first parent, if it has one.
    let mut parents: Vec<Option<usize>> = vec![None; children.len()];
    for (parent, children) in children.iter().enumerate() {
        for &child in children {
            parents[child].get_or_insert(parent);
        }
    }

    let scene = document
        .default_scene()
        .or_else(|| document.scenes().next());
    let (scene_pointer, roots): (String, Vec<usize>) = match &scene {
        Some(scene) => (
            format!("/scenes/{}", scene.index()),
            scene.nodes().map(|node| node.index()).collect(),
        ),
        None => {
            report.issues.push(ImportIssue {
                location: "/scenes".to_owned(),
                name: None,
                kind: IssueKind::NoScene,
            });
            let roots = (0..children.len())
                .filter(|&node| parents[node].is_none())
                .collect();
            ("/scenes".to_owned(), roots)
        }
    };

    if let Some(imported) = &scene {
        let reason = if document.default_scene().is_some() {
            "since only the default scene is imported"
        } else {
            "since only the first scene is imported, as the file names no default"
        };
        for other in document
            .scenes()
            .filter(|other| other.index() != imported.index())
        {
            report.issues.push(ImportIssue {
                location: format!("/scenes/{}", other.index()),
                name: other.name().map(str::to_owned),
                kind: IssueKind::Skipped {
                    feature: SkippedFeature::Scene,
                    reason: reason.to_owned(),
                },
            });
        }
    }

    if scene.is_some()
        && let Some((root, parent)) = roots
            .iter()
            .find_map(|&root| parents[root].map(|parent| (root, parent)))
    {
        return Err(ImportError::Invalid {
            asset: names.asset.clone(),
            location: format!("/nodes/{root}"),
            problem: format!("is a root of {scene_pointer} but a child of /nodes/{parent}"),
        });
    }

    // Each node the roots reach, each before its descendants. A node is
    // marked as it's found, so one found twice, by any route, is an error,
    // and each node is visited once.
    let mut reached: Vec<Option<Reach>> = vec![None; children.len()];
    let mut order = Vec::new();
    for &root in &roots {
        let twice = |earlier: Reach, now: Reach, node: usize| ImportError::Invalid {
            asset: names.asset.clone(),
            location: format!("/nodes/{node}"),
            problem: reached_twice(earlier, now, &scene_pointer),
        };
        if let Some(earlier) = reached[root] {
            return Err(twice(earlier, Reach::Root, root));
        }
        reached[root] = Some(Reach::Root);
        let mut stack = vec![root];
        while let Some(node) = stack.pop() {
            order.push(node);
            for &child in children[node].iter().rev() {
                if let Some(earlier) = reached[child] {
                    return Err(twice(earlier, Reach::Child(node), child));
                }
                reached[child] = Some(Reach::Child(node));
                stack.push(child);
            }
        }
    }
    let mut ids: Vec<Option<NodeId>> = vec![None; children.len()];
    for (id, &node) in order.iter().enumerate() {
        ids[node] = Some(NodeId(u32::try_from(id).expect("a node's index is a u32")));
    }
    let id = |node: usize| ids[node].expect("the node was reached");

    // Nodes in another scene are reported with it. Each other node that
    // wasn't imported is reported once, at the top of its subtree, or, in
    // a cycle no root reaches, at the cycle's first node.
    let mut is_covered: Vec<bool> = reached.iter().map(Option::is_some).collect();
    for root in document.scenes().flat_map(|scene| scene.nodes()) {
        cover(&children, &mut is_covered, root.index());
    }
    let parentless = (0..children.len()).filter(|&node| parents[node].is_none());
    for node in parentless.chain(0..children.len()) {
        if !is_covered[node] {
            report.issues.push(ImportIssue {
                location: format!("/nodes/{node}"),
                name: gltf_nodes[node].name().map(str::to_owned),
                kind: IssueKind::Skipped {
                    feature: SkippedFeature::Node,
                    reason: "since they're in no scene".to_owned(),
                },
            });
            cover(&children, &mut is_covered, node);
        }
    }

    let nodes = order
        .iter()
        .map(|&index| {
            let node = &gltf_nodes[index];
            let transform = transform(node.transform()).unwrap_or_else(|| {
                report.issues.push(ImportIssue {
                    location: format!("/nodes/{index}"),
                    name: node.name().map(str::to_owned),
                    kind: IssueKind::Skipped {
                        feature: SkippedFeature::Transform,
                        reason: "since a value in it isn't finite".to_owned(),
                    },
                });
                Transform::IDENTITY
            });
            Node {
                name: node.name().map(str::to_owned),
                transform,
                children: children[index].iter().map(|&child| id(child)).collect(),
                mesh: None,
                camera: None,
                light: None,
            }
        })
        .collect();
    Ok(Hierarchy {
        nodes,
        roots: roots.into_iter().map(id).collect(),
        gltf_indices: order,
    })
}

/// How the imported hierarchy reached a node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Reach {
    /// As a root.
    Root,
    /// As a child of the node with this index.
    Child(usize),
}

/// What's wrong with a node reached both `earlier` and `now`, written to
/// follow its location, where the roots are `scene`'s. A root has no
/// parent, so it's never also reached as a child.
fn reached_twice(earlier: Reach, now: Reach, scene: &str) -> String {
    match (earlier, now) {
        (Reach::Root, Reach::Root) => format!("is a root of {scene} twice"),
        (Reach::Root, Reach::Child(_)) | (Reach::Child(_), Reach::Root) => {
            unreachable!("a root has no parent, so it's never reached as a child")
        }
        (Reach::Child(first), Reach::Child(second)) if first == second => {
            format!("is listed twice as a child of /nodes/{first}")
        }
        (Reach::Child(first), Reach::Child(second)) => {
            format!("is a child of both /nodes/{first} and /nodes/{second}")
        }
    }
}

/// Marks `start` and its descendants as covered, stopping at nodes already
/// covered, so a cycle ends.
fn cover(children: &[Vec<usize>], is_covered: &mut [bool], start: usize) {
    let mut stack = vec![start];
    while let Some(node) = stack.pop() {
        if !is_covered[node] {
            is_covered[node] = true;
            stack.extend(&children[node]);
        }
    }
}

/// A glTF node's transform as a [`Transform`], or `None` if a value in it
/// isn't finite, such as one too large for an `f32`, which the `gltf` crate
/// reads as infinite. A matrix is decomposed into translation, rotation
/// and scale (R4), with a negative determinant mirroring along X. A
/// rotation is normalised, and one that can't be, such as all zeros, is
/// the identity.
fn transform(transform: GltfTransform) -> Option<Transform> {
    let is_finite = match &transform {
        GltfTransform::Matrix { matrix } => {
            matrix.as_flattened().iter().all(|value| value.is_finite())
        }
        GltfTransform::Decomposed {
            translation,
            rotation,
            scale,
        } => translation
            .iter()
            .chain(rotation)
            .chain(scale)
            .all(|value| value.is_finite()),
    };
    let transform = match transform {
        GltfTransform::Matrix { matrix } => {
            let (scale, rotation, translation) =
                Mat4::from_cols_array_2d(&matrix).to_scale_rotation_translation();
            Transform {
                translation,
                rotation: normalised(rotation),
                scale,
            }
        }
        GltfTransform::Decomposed {
            translation,
            rotation,
            scale,
        } => Transform {
            translation: Vec3::from(translation),
            rotation: normalised(Quat::from_array(rotation)),
            scale: Vec3::from(scale),
        },
    };
    // A finite matrix's columns can still be too long for an `f32`. A
    // rotation is always finite once normalised.
    (is_finite && transform.translation.is_finite() && transform.scale.is_finite())
        .then_some(transform)
}

/// `rotation` as a unit quaternion, or the identity if it has no
/// direction.
fn normalised(rotation: Quat) -> Quat {
    glam::Vec4::from(rotation)
        .try_normalize()
        .map_or(Quat::IDENTITY, Quat::from_vec4)
}

#[cfg(test)]
mod tests {
    use clockwork_assets::{AssetPath, MemorySource};
    use serde_json::{Value, json};

    use super::*;
    use crate::gltf_builder::GltfBuilder;
    use crate::{ImportedScene, import};

    /// Imports `gltf` as `scene.gltf`.
    fn import_gltf(gltf: &GltfBuilder) -> Result<ImportedScene, ImportError> {
        let path = AssetPath::new("scene.gltf").expect("it's a valid path");
        let mut source = MemorySource::default();
        source.insert(path.clone(), gltf.gltf());
        import(&source, &path)
    }

    /// A document with `nodes` and `scenes`, and `scene` as its default if
    /// it's given.
    fn document(nodes: Value, scenes: Value, scene: Option<usize>) -> GltfBuilder {
        let mut gltf = GltfBuilder::new();
        gltf.set("nodes", nodes);
        gltf.set("scenes", scenes);
        if let Some(scene) = scene {
            gltf.set("scene", json!(scene));
        }
        gltf
    }

    /// Each issue's text.
    fn issues(imported: &ImportedScene) -> Vec<String> {
        imported
            .report
            .issues
            .iter()
            .map(ToString::to_string)
            .collect()
    }

    /// Each node's name, by ID.
    fn names(imported: &ImportedScene) -> Vec<&str> {
        imported
            .scene
            .nodes
            .iter()
            .map(|node| node.name.as_deref().unwrap_or(""))
            .collect()
    }

    /// The default scene's hierarchy is imported, each node before its
    /// descendants, with its children in the file's order. Other scenes,
    /// and nodes in no scene, are reported as skipped (R4, R12).
    #[test]
    fn the_default_scene_is_imported() {
        let gltf = document(
            json!([
                { "name": "Root", "children": [1, 2], "translation": [1.0, 2.0, 3.0] },
                { "name": "Left", "children": [3] },
                { "name": "Right" },
                { "name": "Leaf" },
                { "name": "Other" },
                { "name": "Loose", "children": [6] },
                { "name": "Child" },
            ]),
            json!([{ "name": "Spare", "nodes": [4] }, { "name": "Main", "nodes": [0] }]),
            Some(1),
        );
        let imported = import_gltf(&gltf).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(names(&imported), ["Root", "Left", "Leaf", "Right"]);
        let scene = &imported.scene;
        assert_eq!(scene.roots, [NodeId(0)]);
        assert_eq!(scene.nodes[0].children, [NodeId(1), NodeId(3)]);
        assert_eq!(scene.nodes[1].children, [NodeId(2)]);
        assert_eq!(
            scene.nodes[0].transform.translation,
            Vec3::new(1.0, 2.0, 3.0)
        );
        assert_eq!(scene.nodes[3].transform, Transform::IDENTITY);
        assert_eq!(
            issues(&imported),
            [
                "/scenes/0 \"Spare\": skipped scene, since only the default scene is imported",
                "/nodes/5 \"Loose\": skipped node and its descendants, since they're in no \
                 scene",
            ]
        );
    }

    /// A file that names no default scene imports its first.
    #[test]
    fn the_first_scene_is_imported_without_a_default() {
        let gltf = document(
            json!([{ "name": "A" }, { "name": "B" }]),
            json!([{ "nodes": [0] }, { "nodes": [1] }]),
            None,
        );
        let imported = import_gltf(&gltf).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(names(&imported), ["A"]);
        assert_eq!(
            issues(&imported),
            [
                "/scenes/1: skipped scene, since only the first scene is imported, as the file \
                 names no default"
            ]
        );
    }

    /// A file with no scenes imports every node with no parent, in the
    /// file's order, and reports that it had no scene.
    #[test]
    fn files_with_no_scene_import_every_root() {
        let mut gltf = GltfBuilder::new();
        gltf.set(
            "nodes",
            json!([{ "name": "A", "children": [2] }, { "name": "B" }, { "name": "C" }]),
        );
        let imported = import_gltf(&gltf).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(names(&imported), ["A", "C", "B"]);
        assert_eq!(imported.scene.roots, [NodeId(0), NodeId(2)]);
        assert_eq!(
            issues(&imported),
            ["/scenes: the file has no scene, so every node with no parent was imported"]
        );

        let empty = import_gltf(&GltfBuilder::new()).unwrap_or_else(|error| panic!("{error}"));
        assert!(empty.scene.nodes.is_empty());
    }

    /// A matrix is decomposed into translation, rotation and scale, which
    /// rebuild it, including a mirroring one (R4).
    #[test]
    fn matrices_are_decomposed() {
        let matrices = [
            Mat4::from_scale_rotation_translation(
                Vec3::new(2.0, 3.0, 4.0),
                Quat::from_rotation_y(0.5),
                Vec3::new(1.0, 2.0, 3.0),
            ),
            Mat4::from_scale(Vec3::new(1.0, -1.0, 1.0)),
            // A zero scale, which hides a node, leaves no rotation to
            // find, so the rotation is the identity.
            Mat4::from_translation(Vec3::X) * Mat4::from_scale(Vec3::ZERO),
        ];
        for matrix in matrices {
            let decomposed = transform(GltfTransform::Matrix {
                matrix: matrix.to_cols_array_2d(),
            })
            .expect("it's finite");
            assert!(
                decomposed.matrix().abs_diff_eq(matrix, 1e-5),
                "{decomposed:?} isn't {matrix}"
            );
            assert!(decomposed.rotation.is_normalized());
        }
    }

    /// A rotation is normalised, and one with no direction is the identity.
    #[test]
    fn rotations_are_normalised() {
        let rotation = |rotation: [f32; 4]| {
            transform(GltfTransform::Decomposed {
                translation: [0.0; 3],
                rotation,
                scale: [1.0; 3],
            })
            .expect("it's finite")
            .rotation
        };
        assert_eq!(rotation([0.0, 0.0, 0.0, 2.0]), Quat::IDENTITY);
        assert_eq!(rotation([0.0, 0.0, 0.0, 0.0]), Quat::IDENTITY);
        assert!(
            rotation([0.0, 3.0, 0.0, 4.0]).abs_diff_eq(Quat::from_xyzw(0.0, 0.6, 0.0, 0.8), 1e-6)
        );
    }

    /// A transform with a value that isn't finite, such as one too large
    /// for an `f32`, or a matrix whose scale is, is reported, and the node
    /// keeps the identity (R12).
    #[test]
    fn transforms_that_arent_finite_are_reported() {
        let gltf = document(
            json!([
                { "name": "Far", "translation": [1e39, 0.0, 0.0], "children": [1, 2] },
                { "rotation": [0.0, 1e39, 0.0, 1.0] },
                { "matrix": [3e38, 0, 0, 0, 3e38, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1] },
            ]),
            json!([{ "nodes": [0] }]),
            None,
        );
        let imported = import_gltf(&gltf).unwrap_or_else(|error| panic!("{error}"));
        for node in &imported.scene.nodes {
            assert_eq!(node.transform, Transform::IDENTITY);
        }
        assert_eq!(
            issues(&imported),
            [
                "/nodes/0 \"Far\": skipped transform, since a value in it isn't finite",
                "/nodes/1: skipped transform, since a value in it isn't finite",
                "/nodes/2: skipped transform, since a value in it isn't finite",
            ]
        );
    }

    /// A scene root with a parent, which glTF doesn't allow, and a node the
    /// imported hierarchy reaches twice, by any route, including a cycle,
    /// are errors at the node's JSON pointer (R4, R13).
    #[test]
    fn hierarchies_that_arent_trees_are_errors() {
        let cases = [
            (
                json!([{ "children": [2] }, { "children": [2] }, {}]),
                json!([{ "nodes": [0, 1] }]),
                "/nodes/2 is a child of both /nodes/0 and /nodes/1",
            ),
            (
                json!([{ "children": [1, 1] }, {}]),
                json!([{ "nodes": [0] }]),
                "/nodes/1 is listed twice as a child of /nodes/0",
            ),
            (
                json!([{ "children": [1] }, { "children": [2] }, { "children": [1] }]),
                json!([{ "nodes": [0] }]),
                "/nodes/1 is a child of both /nodes/0 and /nodes/2",
            ),
            (
                json!([{ "children": [0] }]),
                json!([{ "nodes": [0] }]),
                "/nodes/0 is a root of /scenes/0 but a child of /nodes/0",
            ),
            (
                json!([{ "children": [1] }, {}]),
                json!([{ "nodes": [0, 1] }]),
                "/nodes/1 is a root of /scenes/0 but a child of /nodes/0",
            ),
            (
                json!([{ "children": [1] }, {}]),
                json!([{ "nodes": [1] }]),
                "/nodes/1 is a root of /scenes/0 but a child of /nodes/0",
            ),
            (
                json!([{}]),
                json!([{ "nodes": [0, 0] }]),
                "/nodes/0 is a root of /scenes/0 twice",
            ),
        ];
        for (nodes, scenes, problem) in cases {
            let error = import_gltf(&document(nodes, scenes, None))
                .expect_err("the hierarchy isn't a tree");
            assert_eq!(
                error.to_string(),
                format!("can't import scene.gltf: {problem}")
            );
        }
    }

    /// A hierarchy that isn't a tree outside the imported scene doesn't
    /// fail the import: its nodes are skipped. A cycle no root reaches is
    /// reported at its first node.
    #[test]
    fn hierarchies_outside_the_scene_arent_checked() {
        let gltf = document(
            json!([
                { "name": "Imported" },
                { "children": [3] },
                { "children": [3] },
                {},
                { "name": "Cycle", "children": [5] },
                { "children": [4] },
            ]),
            json!([{ "nodes": [0] }, { "name": "Shared", "nodes": [1, 2] }]),
            Some(0),
        );
        let imported = import_gltf(&gltf).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(names(&imported), ["Imported"]);
        assert_eq!(
            issues(&imported),
            [
                "/scenes/1 \"Shared\": skipped scene, since only the default scene is imported",
                "/nodes/4 \"Cycle\": skipped node and its descendants, since they're in no scene",
            ]
        );
    }
}
