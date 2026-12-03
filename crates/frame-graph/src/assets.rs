//! Where a technique's files are (design 0003, "Techniques"): a directory
//! of assets, with technique files, and Slang shaders in `shaders/`.
//!
//! Techniques are read through [`Assets::read_text`], the one function the
//! asset system `0006-importers` designs will replace with reads from its
//! own sources, such as packages. `slangc` reads shaders itself, from
//! [`Assets::shaders`].

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// A directory of assets: technique files, and the Slang shaders their
/// programs compile from, in `shaders/`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Assets {
    /// The directory.
    root: PathBuf,
}

impl Assets {
    /// The assets in the directory `root`.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// The directory.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The directory of Slang shaders, which programs name their sources
    /// in, and which shaders import modules from.
    pub fn shaders(&self) -> PathBuf {
        self.root.join("shaders")
    }

    /// Where the asset at `path`, relative to the directory, is, for
    /// messages.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "loading techniques, later in `graph-techniques`, reads them"
        )
    )]
    pub(crate) fn path(&self, path: &Path) -> PathBuf {
        self.root.join(path)
    }

    /// The text of the asset at `path`, relative to the directory.
    ///
    /// # Errors
    ///
    /// Returns the error reading it, if it can't be read, or isn't UTF-8.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "loading techniques, later in `graph-techniques`, reads them"
        )
    )]
    pub(crate) fn read_text(&self, path: &Path) -> io::Result<String> {
        fs::read_to_string(self.path(path))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An asset's text is read from its path in the directory, and shaders
    /// are in `shaders/`.
    #[test]
    fn assets_are_read_from_the_directory() {
        let assets = Assets::new(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets"));
        let text = assets
            .read_text(Path::new("shaders/graph.slang"))
            .expect("it's read");
        assert!(text.contains("module graph;"), "{text}");
        assert_eq!(assets.shaders(), assets.root().join("shaders"));
        assert_eq!(
            assets
                .read_text(Path::new("missing.toml"))
                .expect_err("it's missing")
                .kind(),
            io::ErrorKind::NotFound
        );
    }
}
