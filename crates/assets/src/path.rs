//! Asset paths (design 0004, "API", R1): relative, separated by `/`, and
//! normalised, so a path means the same on every platform and in every
//! source, and can't leave its source's root.

use std::error::Error;
use std::fmt;

/// A path to an asset within a source: relative, separated by `/`, and
/// normalised, so it means the same on every platform and can't leave the
/// source's root.
///
/// Paths compare as written, so two that differ only in case are different
/// assets on every platform, as they are on Linux.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AssetPath(String);

impl AssetPath {
    /// The path `path`.
    ///
    /// # Errors
    ///
    /// Returns an error if it's empty or absolute, has a `\`, a `:`, or
    /// another character Windows doesn't allow in file names, or has an
    /// empty, `.` or `..` component, or one Windows reads as another name
    /// (see [`AssetPathProblem`]).
    pub fn new(path: &str) -> Result<Self, AssetPathError> {
        let error = |problem| AssetPathError::new(path, None, problem);
        check_text(path).map_err(error)?;
        for component in path.split('/') {
            let problem = match component {
                "" => AssetPathProblem::EmptyComponent,
                "." => AssetPathProblem::CurrentDirectory,
                ".." => AssetPathProblem::ParentDirectory,
                name => {
                    check_name(name).map_err(error)?;
                    continue;
                }
            };
            return Err(error(problem));
        }
        Ok(Self(path.to_owned()))
    }

    /// The path, as written.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// The last component.
    pub fn file_name(&self) -> &str {
        self.0.rsplit_once('/').map_or(&self.0, |(_, name)| name)
    }

    /// The last component's extension, after its last `.`, if it has one.
    /// A name that starts with its only `.`, such as `.hidden`, has none.
    pub fn extension(&self) -> Option<&str> {
        let name = self.file_name();
        match name.rfind('.') {
            Some(dot) if dot > 0 => Some(&name[dot + 1..]),
            _ => None,
        }
    }

    /// The path that `reference`, relative to this asset, refers to, as a
    /// URI reference is resolved against its document: from this path's
    /// directory, with `.` and `..` applied.
    ///
    /// # Errors
    ///
    /// Returns an error if `reference` is absolute, or its `..` components
    /// leave the root, or it names a directory, by ending in `.` or `..`.
    /// It's also an error, as for [`AssetPath::new`], if it's empty, has a
    /// character or a component that an asset path can't, or an empty
    /// component.
    pub fn resolve(&self, reference: &str) -> Result<AssetPath, AssetPathError> {
        let error = |problem| AssetPathError::new(reference, Some(self.clone()), problem);
        check_text(reference).map_err(error)?;
        let mut components: Vec<&str> = self.0.split('/').collect();
        // This asset's own name: references are from its directory.
        components.pop();
        let mut names_directory = false;
        for component in reference.split('/') {
            names_directory = true;
            match component {
                "" => return Err(error(AssetPathProblem::EmptyComponent)),
                "." => {}
                ".." => {
                    if components.pop().is_none() {
                        return Err(error(AssetPathProblem::LeavesRoot));
                    }
                }
                name => {
                    check_name(name).map_err(error)?;
                    components.push(name);
                    names_directory = false;
                }
            }
        }
        if names_directory {
            return Err(error(AssetPathProblem::Directory));
        }
        Ok(Self(components.join("/")))
    }
}

impl fmt::Display for AssetPath {
    /// Writes the path, as written.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// The characters, besides control characters, that an asset path can't
/// have. `\\` separates components on Windows, and `:` starts a drive letter
/// or a URI's scheme, so both change what a path means there, and Windows
/// doesn't allow any of them in file names.
const FORBIDDEN_CHARACTERS: [char; 8] = ['\\', ':', '<', '>', '"', '|', '?', '*'];

/// The names Windows reads as devices rather than files, in any case, and
/// with or without an extension. Windows 11 allows some with an extension,
/// but Windows 10 doesn't. `¹`, `²` and `³` count as digits.
const DEVICE_NAMES: [&str; 32] = [
    "CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$", "COM0", "COM1", "COM2", "COM3", "COM4",
    "COM5", "COM6", "COM7", "COM8", "COM9", "COM¹", "COM²", "COM³", "LPT0", "LPT1", "LPT2", "LPT3",
    "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9", "LPT¹", "LPT²", "LPT³",
];

/// Checks what an asset path and a reference must both avoid, whatever their
/// components: being empty or absolute, and the characters that make a path
/// mean something else on some platform, or that some platform doesn't
/// allow in file names.
fn check_text(path: &str) -> Result<(), AssetPathProblem> {
    if path.is_empty() {
        Err(AssetPathProblem::Empty)
    } else if let Some(forbidden) = path
        .chars()
        .find(|&c| c.is_control() || FORBIDDEN_CHARACTERS.contains(&c))
    {
        Err(AssetPathProblem::ForbiddenCharacter(forbidden))
    } else if path.starts_with('/') {
        Err(AssetPathProblem::Absolute)
    } else {
        Ok(())
    }
}

/// Checks a component that names a file or directory, rather than being
/// empty, `.` or `..`, for what Windows reads as another name: a trailing
/// `.` or space, which it drops, or a device's name.
fn check_name(name: &str) -> Result<(), AssetPathProblem> {
    if name.ends_with(['.', ' ']) {
        return Err(AssetPathProblem::TrailingDotOrSpace);
    }
    // Windows ignores the extension, and spaces before it.
    let base = name.split('.').next().unwrap_or(name).trim_end_matches(' ');
    if DEVICE_NAMES
        .iter()
        .any(|device| base.eq_ignore_ascii_case(device))
    {
        return Err(AssetPathProblem::DeviceName);
    }
    Ok(())
}

/// What's wrong with a path that isn't a valid asset path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssetPathProblem {
    /// It's empty.
    Empty,
    /// It starts with `/`.
    Absolute,
    /// It has a control character, or one of `\:<>"|?*`, which Windows
    /// doesn't allow in file names. `\` separates components on Windows,
    /// and `:` starts a drive letter or a URI's scheme.
    ForbiddenCharacter(char),
    /// It has an empty component, between two `/`s or after the last.
    EmptyComponent,
    /// It has a `.` component, which an asset path's normal form leaves out.
    CurrentDirectory,
    /// It has a `..` component, which an asset path's normal form leaves
    /// out.
    ParentDirectory,
    /// It has a component that ends in `.` or a space, which Windows drops,
    /// so it would open another file there than on Linux.
    TrailingDotOrSpace,
    /// It has a component Windows reads as a device, such as `nul` or
    /// `con.png`, rather than a file.
    DeviceName,
    /// A reference's `..` components leave the source's root.
    LeavesRoot,
    /// A reference ends in `.` or `..`, so it names a directory rather than
    /// an asset.
    Directory,
}

impl fmt::Display for AssetPathProblem {
    /// Writes what's wrong, as a clause that follows "it".
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Empty => "it's empty",
            Self::Absolute => "it's absolute",
            Self::ForbiddenCharacter('\\') => {
                "it has a backslash, and asset paths are separated by /"
            }
            Self::ForbiddenCharacter(':') => {
                "it has a colon, as a drive letter or a URI's scheme does"
            }
            Self::ForbiddenCharacter(forbidden) => {
                return write!(
                    f,
                    "it has {forbidden:?}, which Windows doesn't allow in file names"
                );
            }
            Self::EmptyComponent => "it has an empty component",
            Self::CurrentDirectory => "it has a . component",
            Self::ParentDirectory => "it has a .. component",
            Self::TrailingDotOrSpace => {
                "it has a component ending in a dot or a space, which Windows drops"
            }
            Self::DeviceName => "it has a component Windows reads as a device, such as nul",
            Self::LeavesRoot => "it leaves the source's root",
            Self::Directory => "it names a directory",
        })
    }
}

/// A path that isn't a valid asset path, or a reference that doesn't resolve
/// to one: `invalid asset path "{path}": {problem}`, with the asset it's
/// relative to, for a reference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssetPathError {
    /// The path or reference, as written.
    path: String,
    /// The asset a reference is relative to, or `None` for a path.
    base: Option<AssetPath>,
    /// What's wrong with it.
    problem: AssetPathProblem,
}

impl AssetPathError {
    /// An error saying that `path`, relative to `base` if it's a reference,
    /// has `problem`.
    fn new(path: &str, base: Option<AssetPath>, problem: AssetPathProblem) -> Self {
        Self {
            path: path.to_owned(),
            base,
            problem,
        }
    }

    /// The path or reference, as written.
    pub fn path(&self) -> &str {
        &self.path
    }

    /// What's wrong with it.
    pub fn problem(&self) -> AssetPathProblem {
        self.problem
    }
}

impl fmt::Display for AssetPathError {
    /// Writes the path, the asset it's relative to if it's a reference, and
    /// what's wrong with it.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid asset path \"{}\"", self.path)?;
        if let Some(base) = &self.base {
            write!(f, " relative to {base}")?;
        }
        write!(f, ": {}", self.problem)
    }
}

impl Error for AssetPathError {}

// Paths are plain data, shared between threads (design 0004, "Threading").
const _: () = {
    /// Compiles only for types that are `Send` and `Sync`.
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<AssetPath>();
    assert_send_sync::<AssetPathError>();
};

#[cfg(test)]
mod tests {
    use super::*;

    /// The path `path`, which the test expects to be valid.
    fn path(path: &str) -> AssetPath {
        AssetPath::new(path).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Relative, `/`-separated paths are accepted as written, including
    /// names that only start with a `.`, and names with spaces, which glTF
    /// files' URIs refer to once percent-decoded.
    #[test]
    fn normal_paths_are_accepted() {
        for text in [
            "a.toml",
            "techniques/scene.toml",
            "scenes/Sponza/glTF/Sponza.gltf",
            "textures/a b.png",
            ".hidden",
            "..hidden/a",
            "a.b.c",
            "Wood Floor (1).png",
            "rock+moss & sand, 50%.jpg",
            "façade/テクスチャ.png",
            " leading space.png",
            "console.png",
            "com10.png",
            "nul_texture.png",
            "lpt.png",
        ] {
            assert_eq!(path(text).as_str(), text);
            assert_eq!(path(text).to_string(), text);
        }
    }

    /// Each kind of path that isn't relative, normalised and portable is
    /// rejected, with the problem that makes it so.
    #[test]
    fn other_paths_are_rejected() {
        for (text, problem) in [
            ("", AssetPathProblem::Empty),
            ("/a.toml", AssetPathProblem::Absolute),
            (
                "textures\\a.png",
                AssetPathProblem::ForbiddenCharacter('\\'),
            ),
            ("C:/assets/a.png", AssetPathProblem::ForbiddenCharacter(':')),
            ("C:a.png", AssetPathProblem::ForbiddenCharacter(':')),
            ("file:a.png", AssetPathProblem::ForbiddenCharacter(':')),
            ("a//b.png", AssetPathProblem::EmptyComponent),
            ("textures/", AssetPathProblem::EmptyComponent),
            ("./a.png", AssetPathProblem::CurrentDirectory),
            ("a/./b.png", AssetPathProblem::CurrentDirectory),
            ("../a.png", AssetPathProblem::ParentDirectory),
            ("a/../b.png", AssetPathProblem::ParentDirectory),
            ("a<b.png", AssetPathProblem::ForbiddenCharacter('<')),
            ("a>b.png", AssetPathProblem::ForbiddenCharacter('>')),
            ("a\"b.png", AssetPathProblem::ForbiddenCharacter('"')),
            ("a|b.png", AssetPathProblem::ForbiddenCharacter('|')),
            ("a.png?v=2", AssetPathProblem::ForbiddenCharacter('?')),
            ("tex.*.png", AssetPathProblem::ForbiddenCharacter('*')),
            ("a\0b.png", AssetPathProblem::ForbiddenCharacter('\0')),
            ("a\nb.png", AssetPathProblem::ForbiddenCharacter('\n')),
            (
                "a\u{7f}.png",
                AssetPathProblem::ForbiddenCharacter('\u{7f}'),
            ),
            ("wood.png.", AssetPathProblem::TrailingDotOrSpace),
            ("wood.png ", AssetPathProblem::TrailingDotOrSpace),
            ("textures./wood.png", AssetPathProblem::TrailingDotOrSpace),
            ("a.", AssetPathProblem::TrailingDotOrSpace),
            ("nul", AssetPathProblem::DeviceName),
            ("CON", AssetPathProblem::DeviceName),
            ("con.png", AssetPathProblem::DeviceName),
            ("Aux.tar.gz", AssetPathProblem::DeviceName),
            ("prn .txt", AssetPathProblem::DeviceName),
            ("textures/com1/wood.png", AssetPathProblem::DeviceName),
            ("lpt9.png", AssetPathProblem::DeviceName),
            ("COM\u{b9}", AssetPathProblem::DeviceName),
            ("lpt\u{b3}.png", AssetPathProblem::DeviceName),
            ("conin$", AssetPathProblem::DeviceName),
        ] {
            let error = AssetPath::new(text).expect_err(text);
            assert_eq!(error.problem(), problem, "{text}");
            assert_eq!(error.path(), text);
        }
    }

    /// Paths that differ only in case are different assets, as on Linux.
    #[test]
    fn paths_compare_as_written() {
        assert_ne!(path("Wood.png"), path("wood.png"));
    }

    /// The file name is the last component, and its extension follows its
    /// last `.`, unless that's its first character.
    #[test]
    fn file_names_and_extensions() {
        assert_eq!(path("a.gltf").file_name(), "a.gltf");
        assert_eq!(path("scenes/box/a.gltf").file_name(), "a.gltf");
        assert_eq!(path("scenes/box/a.gltf").extension(), Some("gltf"));
        assert_eq!(path("a.tar.gz").extension(), Some("gz"));
        assert_eq!(path("README").extension(), None);
        assert_eq!(path("dir.d/README").extension(), None);
        assert_eq!(path(".hidden").extension(), None);
        assert_eq!(path("..hidden").extension(), Some("hidden"));
    }

    /// References resolve from the referring asset's directory, as a URI
    /// reference does, with `.` and `..` applied, and `..` may go up as far
    /// as the root.
    #[test]
    fn references_resolve_from_the_assets_directory() {
        let gltf = path("scenes/box/box.gltf");
        for (reference, resolved) in [
            ("box.bin", "scenes/box/box.bin"),
            ("textures/wood.png", "scenes/box/textures/wood.png"),
            ("./box.bin", "scenes/box/box.bin"),
            ("../shared/wood.png", "scenes/shared/wood.png"),
            ("../../wood.png", "wood.png"),
            ("textures/../box.bin", "scenes/box/box.bin"),
            ("a b.png", "scenes/box/a b.png"),
        ] {
            assert_eq!(gltf.resolve(reference), Ok(path(resolved)), "{reference}");
        }
        assert_eq!(path("box.gltf").resolve("box.bin"), Ok(path("box.bin")));
    }

    /// A reference that leaves the root, or isn't a path to an asset, is
    /// rejected, naming the asset it was relative to.
    #[test]
    fn references_cant_leave_the_root() {
        let gltf = path("scenes/box.gltf");
        for (reference, problem) in [
            ("../../wood.png", AssetPathProblem::LeavesRoot),
            ("../a/../../wood.png", AssetPathProblem::LeavesRoot),
            ("/wood.png", AssetPathProblem::Absolute),
            ("C:/wood.png", AssetPathProblem::ForbiddenCharacter(':')),
            (
                "textures\\wood.png",
                AssetPathProblem::ForbiddenCharacter('\\'),
            ),
            ("", AssetPathProblem::Empty),
            ("textures//wood.png", AssetPathProblem::EmptyComponent),
            ("textures/", AssetPathProblem::EmptyComponent),
            ("..", AssetPathProblem::Directory),
            ("textures/.", AssetPathProblem::Directory),
            ("wood.png?raw", AssetPathProblem::ForbiddenCharacter('?')),
            ("textures/nul", AssetPathProblem::DeviceName),
            ("textures./wood.png", AssetPathProblem::TrailingDotOrSpace),
        ] {
            let error = gltf.resolve(reference).expect_err(reference);
            assert_eq!(error.problem(), problem, "{reference}");
        }
        assert_eq!(
            path("box.gltf")
                .resolve("../box.bin")
                .map_err(|error| error.problem()),
            Err(AssetPathProblem::LeavesRoot)
        );
    }

    /// Messages name the path, and the asset a reference is relative to,
    /// and are lowercase without a full stop (design 0004, R13).
    #[test]
    fn messages_name_the_path() {
        assert_eq!(
            AssetPath::new("a\\b.png")
                .expect_err("it has a backslash")
                .to_string(),
            "invalid asset path \"a\\b.png\": it has a backslash, and asset paths are separated by /"
        );
        assert_eq!(
            path("scenes/box.gltf")
                .resolve("../../box.bin")
                .expect_err("it leaves the root")
                .to_string(),
            "invalid asset path \"../../box.bin\" relative to scenes/box.gltf: it leaves the source's root"
        );
        assert_eq!(
            AssetPath::new("a\0.png")
                .expect_err("it has a NUL")
                .to_string(),
            "invalid asset path \"a\0.png\": it has '\\0', which Windows doesn't allow in file names"
        );
    }
}
