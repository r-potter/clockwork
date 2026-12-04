//! Where a technique's files are (design 0003, "Techniques"): technique
//! files, read through a [`Source`] (design 0004, R15), and the directory of
//! Slang shaders their programs compile from.
//!
//! `slangc` reads shaders itself, from [`Assets::shaders`], so they're in a
//! directory whatever the source is. Before it does, each program's source
//! file is read through a [`DirectorySource`] over that directory, so on
//! Windows a source whose case differs from its file's fails there, as it
//! would on Linux. Modules a shader imports are found by `slangc` alone, so
//! their case isn't checked. `0006-assets` decides how shaders are shipped
//! in packages.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use clockwork_assets::{AssetPath, DirectorySource, ReadError, Source};

/// Where techniques are read from, and the directory of the Slang shaders
/// their programs compile from.
#[derive(Debug, Clone)]
pub struct Assets {
    /// What technique files are read through.
    source: Arc<dyn Source>,
    /// The directory technique files are read from, if they're read from
    /// one, so messages can give a file's full path.
    directory: Option<PathBuf>,
    /// The directory of Slang shaders, through which programs' sources are
    /// checked before `slangc` reads them.
    shaders: DirectorySource,
}

impl Assets {
    /// The assets in the directory `root`, read through a
    /// [`DirectorySource`], with Slang shaders in its `shaders/`.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        let root = root.into();
        Self {
            shaders: DirectorySource::new(root.join("shaders")),
            source: Arc::new(DirectorySource::new(&root)),
            directory: Some(root),
        }
    }

    /// Assets read through `source`, with Slang shaders in the directory
    /// `shaders`. Messages name technique files by their asset paths.
    pub fn with_source(source: Arc<dyn Source>, shaders: impl Into<PathBuf>) -> Self {
        Self {
            source,
            directory: None,
            shaders: DirectorySource::new(shaders),
        }
    }

    /// What technique files are read through.
    pub fn source(&self) -> &dyn Source {
        &*self.source
    }

    /// The directory of Slang shaders, which programs name their sources
    /// in, and which shaders import modules from.
    pub fn shaders(&self) -> &Path {
        self.shaders.root()
    }

    /// Where the asset at `path` is, for messages: its file, if assets are
    /// read from a directory, or else its path.
    pub(crate) fn location(&self, path: &AssetPath) -> String {
        match &self.directory {
            Some(directory) => {
                let mut file = directory.clone();
                file.extend(path.as_str().split('/'));
                file.display().to_string()
            }
            None => path.to_string(),
        }
    }

    /// The text of the asset at `path`.
    ///
    /// # Errors
    ///
    /// Returns the error reading it, if it can't be read, or of kind
    /// `InvalidData` if it isn't UTF-8.
    pub(crate) fn read_text(&self, path: &AssetPath) -> Result<String, ReadError> {
        String::from_utf8(self.source.read(path)?).map_err(|error| ReadError {
            location: self.location(path),
            error: io::Error::new(io::ErrorKind::InvalidData, error),
        })
    }

    /// Checks that the shader `source`, a file name in the shaders
    /// directory, can be read, and on Windows that it's spelled as the file
    /// is. A source that isn't an asset path, such as one that reaches out
    /// of the directory with `..`, is left for `slangc` to find.
    ///
    /// # Errors
    ///
    /// Returns the error reading it.
    pub(crate) fn check_shader(&self, source: &str) -> Result<(), ReadError> {
        match AssetPath::new(source) {
            Ok(path) => self.shaders.read(&path).map(drop),
            Err(_) => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use clockwork_assets::MemorySource;

    use super::*;

    /// The asset path `path`, which the test expects to be valid.
    fn path(path: &str) -> AssetPath {
        AssetPath::new(path).unwrap_or_else(|error| panic!("{error}"))
    }

    /// The source tree's `assets/`.
    fn root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets")
    }

    /// An asset's text is read from its path in the directory, shaders are
    /// in `shaders/`, and messages give a file's full path.
    #[test]
    fn assets_are_read_from_the_directory() {
        let assets = Assets::new(root());
        let text = assets
            .read_text(&path("shaders/triangle.slang"))
            .expect("it's read");
        assert!(text.contains("fragmentMain"), "{text}");
        assert_eq!(assets.shaders(), root().join("shaders"));
        assert_eq!(
            assets.location(&path("techniques/a.toml")),
            root()
                .join("techniques")
                .join("a.toml")
                .display()
                .to_string()
        );

        let missing = assets
            .read_text(&path("missing.toml"))
            .expect_err("it's missing");
        assert_eq!(missing.error.kind(), io::ErrorKind::NotFound);
        assert_eq!(missing.location, assets.location(&path("missing.toml")));
    }

    /// Assets are read through any source, and one that isn't UTF-8 is
    /// `InvalidData`, naming it by its path, as messages name every asset
    /// from a source that isn't a directory.
    #[test]
    fn assets_are_read_through_their_source() {
        let mut source = MemorySource::default();
        source.insert(path("a.toml"), *b"[programs]\n");
        source.insert(path("binary.toml"), *b"\xff\xfe");
        let assets = Assets::with_source(Arc::new(source), "shaders");
        assert_eq!(assets.read_text(&path("a.toml")).unwrap(), "[programs]\n");
        assert_eq!(assets.shaders(), Path::new("shaders"));
        assert_eq!(assets.location(&path("a.toml")), "a.toml");

        let error = assets
            .read_text(&path("binary.toml"))
            .expect_err("it isn't UTF-8");
        assert_eq!(error.error.kind(), io::ErrorKind::InvalidData);
        assert_eq!(error.location, "binary.toml");
        assert!(assets.clone().source().read(&path("a.toml")).is_ok());
    }

    /// A program's shader is checked in the shaders directory: one that's
    /// there passes, one that isn't, or whose case differs, fails on
    /// Windows and Linux, and one that isn't an asset path is left to
    /// `slangc`.
    #[test]
    fn shaders_are_checked_before_compiling() {
        let assets = Assets::new(root());
        assets.check_shader("triangle.slang").expect("it's there");
        assert!(assets.check_shader("missing.slang").is_err());
        assert!(assets.check_shader("../shaders/triangle.slang").is_ok());
        if cfg!(any(windows, target_os = "linux")) {
            let error = assets
                .check_shader("Triangle.slang")
                .expect_err("its case differs");
            assert_eq!(error.error.kind(), io::ErrorKind::NotFound);
        }
    }
}
