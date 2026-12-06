//! What an import left out or made up (design 0004, "Error handling"): the
//! report, which is data, and which the caller logs.

use std::fmt;

use clockwork_assets::AssetPath;
use tracing::{Level, debug, info};

/// Everything an import skipped or generated, in the order it was found.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ImportReport {
    /// Each thing skipped or generated.
    pub issues: Vec<ImportIssue>,
}

impl ImportReport {
    /// Logs each issue, after `asset`'s name: skipped parts of the file at
    /// `INFO`, since they're the engine's expected limitations rather than
    /// something to act on, and generated data at `DEBUG`.
    pub fn log(&self, asset: &AssetPath) {
        for issue in &self.issues {
            // `tracing`'s macros take their level as a constant.
            if issue.kind.level() == Level::DEBUG {
                debug!("{asset}: {issue}");
            } else {
                info!("{asset}: {issue}");
            }
        }
    }
}

/// One thing an import skipped or generated. It reads "{location}
/// {name}: {what}", such as `/animations/0 "Walk": skipped animation,
/// since scenes are static until the ECS`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportIssue {
    /// Where in the file: a JSON pointer for glTF, such as
    /// `/meshes/3/primitives/1`.
    pub location: String,
    /// The name the file gives what's at `location`, if any.
    pub name: Option<String>,
    /// What was skipped or generated.
    pub kind: IssueKind,
}

impl fmt::Display for ImportIssue {
    /// Writes the location, the name if there is one, and what happened.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.location)?;
        if let Some(name) = &self.name {
            write!(f, " {name:?}")?;
        }
        write!(f, ": {}", self.kind)
    }
}

/// What an import skipped or generated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IssueKind {
    /// The file uses an extension that isn't supported, but doesn't require
    /// it, so what it adds is left out.
    UnsupportedExtension {
        /// The extension's name.
        name: String,
    },
    /// Part of the file was left out.
    Skipped {
        /// What was left out.
        feature: SkippedFeature,
        /// Why, written to follow a comma, such as "since scenes are
        /// static until the ECS".
        reason: String,
    },
    /// Data the file leaves out was generated, as glTF asks.
    Generated {
        /// What was generated.
        data: GeneratedData,
    },
    /// The file has no scene, so every node with no parent was imported.
    NoScene,
}

impl IssueKind {
    /// The level [`ImportReport::log`] logs an issue of this kind at:
    /// `DEBUG` for generated data, and `INFO` for the rest.
    fn level(&self) -> Level {
        match self {
            Self::Generated { .. } => Level::DEBUG,
            Self::UnsupportedExtension { .. } | Self::Skipped { .. } | Self::NoScene => Level::INFO,
        }
    }
}

impl fmt::Display for IssueKind {
    /// Writes what happened, such as "skipped skin, since …".
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedExtension { name } => {
                write!(f, "{name} isn't supported, so what it adds is left out")
            }
            Self::Skipped { feature, reason } => write!(f, "skipped {feature}, {reason}"),
            Self::Generated { data } => write!(f, "generated {data}"),
            Self::NoScene => write!(
                f,
                "the file has no scene, so every node with no parent was imported"
            ),
        }
    }
}

/// A part of a file an import can leave out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SkippedFeature {
    /// An animation.
    Animation,
    /// A skin, which deforms a mesh by joints.
    Skin,
    /// A mesh's or node's morph targets, or their weights.
    MorphTargets,
    /// A vertex attribute, such as `JOINTS_0`.
    Attribute {
        /// The attribute's name.
        name: String,
    },
    /// A primitive, such as one of points or lines, or one whose data is
    /// out of range.
    Primitive,
    /// A node in no scene, with its descendants, which are reported with
    /// it rather than each on its own.
    Node,
    /// A scene other than the one imported.
    Scene,
    /// A node's transform, such as one with a value that isn't finite,
    /// so the node is placed at its parent's origin.
    Transform,
    /// An image, such as one no imported material reads, or one that can't
    /// be decoded, so textures that read it use their inputs' constants.
    Image,
    /// A texture with no source the importer can read, so the inputs that
    /// read it use their constants.
    Texture,
    /// A texture's source in an extension the importer doesn't support,
    /// such as `KHR_texture_basisu`, in place of which its core source is
    /// read.
    TextureSource {
        /// The extension's name.
        extension: String,
    },
    /// A material's texture, on one submesh, such as one read at a UV set
    /// the submesh doesn't have, so the inputs that read it use their
    /// constants on that submesh.
    MaterialTexture {
        /// The texture info's path within the material, such as
        /// `pbrMetallicRoughness/baseColorTexture`.
        path: String,
    },
    /// A texture info's `KHR_texture_transform`, such as one with a value
    /// that isn't finite, so the texture is read without it.
    TextureTransform,
    /// A material's value, such as a factor outside the range glTF gives
    /// it, so glTF's default is used in its place.
    MaterialValue {
        /// The value's name in the file, such as `metallicFactor`.
        name: String,
    },
    /// A camera, such as one with a value outside the range glTF gives
    /// it, so the nodes that place it have none.
    Camera,
    /// A `KHR_lights_punctual` light, such as one with a value outside the
    /// range the extension gives it, so the nodes that place it have none.
    Light,
}

impl fmt::Display for SkippedFeature {
    /// Writes what was left out, such as "attribute JOINTS_0".
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Animation => write!(f, "animation"),
            Self::Skin => write!(f, "skin"),
            Self::MorphTargets => write!(f, "morph targets"),
            Self::Attribute { name } => write!(f, "attribute {name}"),
            Self::Primitive => write!(f, "primitive"),
            Self::Node => write!(f, "node and its descendants"),
            Self::Scene => write!(f, "scene"),
            Self::Transform => write!(f, "transform"),
            Self::Image => write!(f, "image"),
            Self::Texture => write!(f, "texture"),
            Self::TextureSource { extension } => write!(f, "{extension} source"),
            Self::MaterialTexture { path } => write!(f, "material's {path}"),
            Self::TextureTransform => write!(f, "texture transform"),
            Self::MaterialValue { name } => write!(f, "{name}"),
            Self::Camera => write!(f, "camera"),
            Self::Light => write!(f, "light"),
        }
    }
}

/// Data an import generates where the file leaves it out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeneratedData {
    /// Flat normals, for a primitive with none, as glTF requires.
    FlatNormals,
    /// MikkTSpace tangents, for a normal-mapped primitive with none, as
    /// glTF recommends.
    Tangents,
}

impl fmt::Display for GeneratedData {
    /// Writes what was generated, such as "flat normals".
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FlatNormals => write!(f, "flat normals"),
            Self::Tangents => write!(f, "tangents"),
        }
    }
}

#[cfg(test)]
mod tests {
    use clockwork_diagnostics::capture::TestSession;

    use super::*;

    /// An issue at `location`, with `name`.
    fn issue(location: &str, name: Option<&str>, kind: IssueKind) -> ImportIssue {
        ImportIssue {
            location: location.to_owned(),
            name: name.map(str::to_owned),
            kind,
        }
    }

    /// A report with an issue of each kind.
    fn report() -> ImportReport {
        let skipped = |feature, reason: &str| IssueKind::Skipped {
            feature,
            reason: reason.to_owned(),
        };
        ImportReport {
            issues: vec![
                issue(
                    "/extensionsUsed",
                    None,
                    IssueKind::UnsupportedExtension {
                        name: "KHR_materials_sheen".to_owned(),
                    },
                ),
                issue(
                    "/animations/0",
                    Some("Walk"),
                    skipped(
                        SkippedFeature::Animation,
                        "since scenes are static until the ECS",
                    ),
                ),
                issue(
                    "/meshes/0/primitives/1",
                    None,
                    skipped(
                        SkippedFeature::Attribute {
                            name: "JOINTS_0".to_owned(),
                        },
                        "since skins aren't imported",
                    ),
                ),
                issue(
                    "/meshes/0/primitives/0",
                    None,
                    IssueKind::Generated {
                        data: GeneratedData::FlatNormals,
                    },
                ),
                issue("/scenes", None, IssueKind::NoScene),
            ],
        }
    }

    /// Each issue reads as its location, its name if it has one, and what
    /// happened (R12).
    #[test]
    fn issues_read_as_their_location_and_what_happened() {
        let lines: Vec<String> = report().issues.iter().map(ToString::to_string).collect();
        assert_eq!(
            lines,
            [
                "/extensionsUsed: KHR_materials_sheen isn't supported, so what it adds is left out",
                "/animations/0 \"Walk\": skipped animation, since scenes are static until the ECS",
                "/meshes/0/primitives/1: skipped attribute JOINTS_0, since skins aren't imported",
                "/meshes/0/primitives/0: generated flat normals",
                "/scenes: the file has no scene, so every node with no parent was imported",
            ]
        );
        let features = [
            (SkippedFeature::Skin, "skin"),
            (SkippedFeature::MorphTargets, "morph targets"),
            (SkippedFeature::Primitive, "primitive"),
            (SkippedFeature::Node, "node and its descendants"),
            (SkippedFeature::Scene, "scene"),
            (SkippedFeature::Transform, "transform"),
        ];
        for (feature, text) in features {
            assert_eq!(feature.to_string(), text);
        }
    }

    /// Logging a report raises no warning or error, which would fail tests
    /// and `--fail-on-warnings` runs, since nothing in it needs acting on.
    #[test]
    fn reports_log_below_warnings() {
        let _session = TestSession::new();
        report().log(&AssetPath::new("scenes/helmet.gltf").expect("it's a valid path"));
    }

    /// Generated data is logged at `DEBUG`, and everything else at `INFO`.
    #[test]
    fn issues_are_logged_at_their_level() {
        let levels: Vec<Level> = report()
            .issues
            .iter()
            .map(|issue| issue.kind.level())
            .collect();
        assert_eq!(
            levels,
            [
                Level::INFO,
                Level::INFO,
                Level::INFO,
                Level::DEBUG,
                Level::INFO
            ]
        );
    }
}
