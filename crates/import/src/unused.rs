//! The parts of a glTF file that make a scene move, which the engine leaves
//! out until the ECS exists (design 0004, "Importing a glTF file", R12):
//! animations, skins, and morph targets' weights. Each is reported where
//! it is in the file. A primitive's own morph targets and unused attributes
//! are reported with it, by the meshes.

use crate::{ImportIssue, ImportReport, IssueKind, SkippedFeature};

/// Why what makes a scene move is skipped, written to follow a comma.
pub(crate) const STATIC_SCENES: &str = "since scenes are static until the ECS";

/// Reports each of `document`'s animations and skins as skipped, at its
/// JSON pointer, with its name. Every one is reported, whether or not the
/// imported nodes use it, since the scene has none of them.
pub(crate) fn report_animations_and_skins(document: &gltf::Document, report: &mut ImportReport) {
    let animations = document.animations().map(|animation| {
        skipped(
            format!("/animations/{}", animation.index()),
            animation.name(),
            SkippedFeature::Animation,
        )
    });
    let skins = document.skins().map(|skin| {
        skipped(
            format!("/skins/{}", skin.index()),
            skin.name(),
            SkippedFeature::Skin,
        )
    });
    report.issues.extend(animations.chain(skins));
}

/// The report that `node`'s morph target weights are skipped, so its mesh
/// keeps its base shape.
pub(crate) fn skipped_node_weights(node: &gltf::Node<'_>) -> ImportIssue {
    skipped(
        format!("/nodes/{}", node.index()),
        node.name(),
        SkippedFeature::MorphTargets,
    )
}

/// The report that `feature`, at `location` and named `name`, is skipped,
/// since scenes are static.
fn skipped(location: String, name: Option<&str>, feature: SkippedFeature) -> ImportIssue {
    ImportIssue {
        location,
        name: name.map(str::to_owned),
        kind: IssueKind::Skipped {
            feature,
            reason: STATIC_SCENES.to_owned(),
        },
    }
}

#[cfg(test)]
mod tests {
    use clockwork_assets::{AssetPath, MemorySource};
    use serde_json::json;

    use crate::gltf_builder::GltfBuilder;
    use crate::import;

    /// glTF's `componentType` for `FLOAT`.
    const FLOAT: u32 = 5126;

    /// Every animation and skin is reported, whether or not an imported
    /// node uses it, and so are an imported node's morph target weights,
    /// each with its name (R12).
    #[test]
    fn animations_skins_and_weights_are_reported() {
        let mut gltf = GltfBuilder::new();
        let times = gltf.accessor(&[0.0_f32, 1.0], FLOAT, "SCALAR");
        gltf.set_in("accessors", times, "min", json!([0.0]));
        gltf.set_in("accessors", times, "max", json!([1.0]));
        let rotations = gltf.accessor(&[[0.0_f32, 0.0, 0.0, 1.0]; 2], FLOAT, "VEC4");
        let animation = json!({
            "channels": [{ "sampler": 0, "target": { "node": 0, "path": "rotation" } }],
            "samplers": [{ "input": times, "output": rotations }],
        });
        let mut walk = animation.clone();
        walk["name"] = json!("Walk");
        gltf.push("animations", walk);
        gltf.push("animations", animation);
        gltf.push("skins", json!({ "name": "Rig", "joints": [0] }));
        let triangle = [[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let position = gltf.positions(&triangle);
        let normal = gltf.accessor(&[[0.0_f32, 0.0, 1.0]; 3], FLOAT, "VEC3");
        let primitive = json!({
            "attributes": { "POSITION": position, "NORMAL": normal },
            "targets": [{ "POSITION": position }],
        });
        gltf.push("meshes", json!({ "primitives": [primitive] }));
        gltf.set(
            "nodes",
            json!([
                { "name": "Face", "mesh": 0, "weights": [0.5] },
                { "mesh": 0, "weights": [1.0] },
            ]),
        );
        gltf.set("scenes", json!([{ "nodes": [0] }]));
        let path = AssetPath::new("moving.gltf").expect("it's a valid path");
        let mut source = MemorySource::default();
        source.insert(path.clone(), gltf.gltf());
        let imported = import(&source, &path).unwrap_or_else(|error| panic!("{error}"));
        let issues: Vec<String> = imported
            .report
            .issues
            .iter()
            .map(ToString::to_string)
            .collect();
        assert_eq!(
            issues,
            [
                "/nodes/1: skipped node and its descendants, since they're in no scene",
                "/nodes/0 \"Face\": skipped morph targets, since scenes are static until the ECS",
                "/meshes/0/primitives/0: skipped morph targets, since scenes are static until the ECS",
                "/animations/0 \"Walk\": skipped animation, since scenes are static until the ECS",
                "/animations/1: skipped animation, since scenes are static until the ECS",
                "/skins/0 \"Rig\": skipped skin, since scenes are static until the ECS",
            ]
        );
    }
}
