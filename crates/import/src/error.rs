//! Why an import failed (design 0004, "Error handling"): each error names
//! the asset, and where it applies, the JSON pointer of the value at fault.

use std::error::Error;
use std::fmt;

use clockwork_assets::ReadError;

/// Why a scene couldn't be imported. Messages read "can't import {asset}:
/// {why}", lowercase, with no trailing punctuation (R13).
///
/// `asset` says where the scene is, as `ReadError::location` does: its
/// asset path, from `import`, or its file's full path, from `import_file`,
/// whose source is rooted at the scene's directory, so that the directory
/// is named.
#[derive(Debug)]
pub enum ImportError {
    /// The scene file, or a file it names, such as a buffer, couldn't be
    /// read.
    Read {
        /// Where the scene being imported is.
        asset: String,
        /// The error reading the file, naming where it was looked for.
        error: ReadError,
    },
    /// The file's extension isn't one an importer reads: `gltf` or `glb`.
    UnsupportedFormat {
        /// Where the scene being imported is.
        asset: String,
    },
    /// The file isn't valid JSON or GLB, or fails the `gltf` crate's
    /// validation. The importer puts the parser's message in R13's form.
    Parse {
        /// Where the scene being imported is.
        asset: String,
        /// What the parser said.
        message: String,
    },
    /// The file requires an extension that isn't supported.
    RequiredExtension {
        /// Where the scene being imported is.
        asset: String,
        /// The extension's name, such as `KHR_draco_mesh_compression`.
        name: String,
    },
    /// The file is valid glTF, but leaves no scene to import, such as a
    /// node with two parents or a URI that leaves the source's root.
    Invalid {
        /// Where the scene being imported is.
        asset: String,
        /// The JSON pointer of the value at fault, such as `/nodes/4`.
        location: String,
        /// What's wrong with it, written to follow its location, such as
        /// "is a child of both /nodes/1 and /nodes/2".
        problem: String,
    },
}

impl ImportError {
    /// A [`ImportError::Parse`] for the scene at `asset`, with the
    /// parser's `message` in R13's form: no trailing punctuation, and a
    /// lowercase first letter, unless it begins an acronym such as `JSON`.
    /// An empty message becomes "it isn't valid glTF".
    pub(crate) fn parse(asset: String, message: &str) -> Self {
        let message = as_clause(message).unwrap_or_else(|| "it isn't valid glTF".to_owned());
        Self::Parse { asset, message }
    }

    /// Where the scene being imported is.
    pub fn asset(&self) -> &str {
        match self {
            Self::Read { asset, .. }
            | Self::UnsupportedFormat { asset }
            | Self::Parse { asset, .. }
            | Self::RequiredExtension { asset, .. }
            | Self::Invalid { asset, .. } => asset,
        }
    }
}

impl fmt::Display for ImportError {
    /// Writes "can't import {asset}: {why}".
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "can't import {}: ", self.asset())?;
        match self {
            Self::Read { error, .. } => write!(f, "{error}"),
            Self::UnsupportedFormat { .. } => {
                write!(f, "only .gltf and .glb files can be imported")
            }
            Self::Parse { message, .. } => write!(f, "{message}"),
            Self::RequiredExtension { name, .. } => {
                write!(f, "it requires {name}, which isn't supported")
            }
            Self::Invalid {
                location, problem, ..
            } => write!(f, "{location} {problem}"),
        }
    }
}

impl Error for ImportError {
    /// The error reading a file, for [`ImportError::Read`].
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Read { error, .. } => Some(error),
            _ => None,
        }
    }
}

/// Checks that `value`, at `path` within the object being converted, such
/// as `perspective/yfov` within a camera, is finite and `is_in_range`,
/// which `requirement` describes. Otherwise returns why the object is
/// skipped, written to follow a comma.
pub(crate) fn require_in_range(
    path: &str,
    value: f32,
    is_in_range: bool,
    requirement: &str,
) -> Result<(), String> {
    if value.is_finite() && is_in_range {
        Ok(())
    } else {
        Err(format!(
            "since its {path} is {value}, but must be {requirement}"
        ))
    }
}

/// `reason`, followed by a colon and a library's `detail` as a clause,
/// with [`as_clause`], unless nothing's left of it.
pub(crate) fn with_detail(reason: String, detail: &str) -> String {
    match as_clause(detail) {
        Some(detail) => format!("{reason}: {detail}"),
        None => reason,
    }
}

/// A library's `message` as a clause to follow a colon in the importer's
/// own message, as R13 writes them: without its trailing punctuation, and
/// with its first letter lowercase, unless it starts an acronym, such as
/// "PNG". `None` if nothing's left.
pub(crate) fn as_clause(message: &str) -> Option<String> {
    let message = message.trim_end_matches(|c: char| c.is_whitespace() || ".;:".contains(c));
    let mut chars = message.chars();
    match (chars.next(), chars.next()) {
        (None, _) => None,
        (Some(first), Some(second)) if first.is_uppercase() && !second.is_uppercase() => Some(
            first
                .to_lowercase()
                .chain(message[first.len_utf8()..].chars())
                .collect(),
        ),
        _ => Some(message.to_owned()),
    }
}

#[cfg(test)]
mod tests {
    use std::io;

    use super::*;

    /// Where the scene being imported is.
    fn asset() -> String {
        "scenes/helmet.gltf".to_owned()
    }

    /// Each error says where the scene is, then why it couldn't be
    /// imported (R13). From `import_file`, where it is is a full path.
    #[test]
    fn errors_name_the_asset_and_the_problem() {
        let read = ImportError::Read {
            asset: asset(),
            error: ReadError {
                location: "scenes/helmet.bin".to_owned(),
                error: io::Error::from(io::ErrorKind::NotFound),
            },
        };
        assert_eq!(
            read.to_string(),
            format!(
                "can't import scenes/helmet.gltf: can't read scenes/helmet.bin: {}",
                io::Error::from(io::ErrorKind::NotFound)
            )
        );
        let source = read
            .source()
            .and_then(|source| source.downcast_ref::<ReadError>())
            .expect("its source is the ReadError");
        assert_eq!(source.location, "scenes/helmet.bin");

        let cases = [
            (
                ImportError::UnsupportedFormat { asset: asset() },
                "can't import scenes/helmet.gltf: only .gltf and .glb files can be imported",
            ),
            (
                ImportError::Parse {
                    asset: asset(),
                    message: "missing field `asset` at line 1 column 2".to_owned(),
                },
                "can't import scenes/helmet.gltf: missing field `asset` at line 1 column 2",
            ),
            (
                ImportError::RequiredExtension {
                    asset: asset(),
                    name: "KHR_draco_mesh_compression".to_owned(),
                },
                "can't import scenes/helmet.gltf: it requires KHR_draco_mesh_compression, which \
                 isn't supported",
            ),
            (
                ImportError::Invalid {
                    asset: asset(),
                    location: "/nodes/4".to_owned(),
                    problem: "is a child of both /nodes/1 and /nodes/2".to_owned(),
                },
                "can't import scenes/helmet.gltf: /nodes/4 is a child of both /nodes/1 and \
                 /nodes/2",
            ),
        ];
        for (error, message) in cases {
            assert_eq!(error.to_string(), message);
            assert_eq!(error.asset(), asset());
            assert!(error.source().is_none());
        }
    }

    /// A parser's message is put in R13's form: its trailing punctuation
    /// is dropped, and its first letter lowered unless it begins an
    /// acronym.
    #[test]
    fn parse_messages_are_lowercase_with_no_trailing_punctuation() {
        let message = |text: &str| ImportError::parse(asset(), text).to_string();
        assert_eq!(
            message("invalid glTF: /nodes/0/mesh: Index out of range; "),
            "can't import scenes/helmet.gltf: invalid glTF: /nodes/0/mesh: Index out of range"
        );
        assert_eq!(
            message("JSON chunk length exceeds that of slice"),
            "can't import scenes/helmet.gltf: JSON chunk length exceeds that of slice"
        );
        assert_eq!(
            message("Unsupported version."),
            "can't import scenes/helmet.gltf: unsupported version"
        );
        assert_eq!(
            message(" ;"),
            "can't import scenes/helmet.gltf: it isn't valid glTF"
        );
    }

    /// From `import_file`, an error names the scene's file by its full
    /// path, so its directory is in the message.
    #[test]
    fn errors_can_name_a_file() {
        let error = ImportError::Invalid {
            asset: "C:/assets/sponza/sponza.gltf".to_owned(),
            location: "/buffers/0".to_owned(),
            problem: "has a URI that leaves C:/assets/sponza".to_owned(),
        };
        assert_eq!(
            error.to_string(),
            "can't import C:/assets/sponza/sponza.gltf: /buffers/0 has a URI that leaves C:/assets/sponza"
        );
    }
}
