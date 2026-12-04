//! Sources (design 0004, "API", R2): where assets are read from, a
//! directory or memory.
//!
//! On Windows, whose file systems ignore case, a `DirectorySource` checks
//! that each component of a path is spelled as the file system spells it, so
//! a path that would fail on Linux fails on Windows too, on the machine
//! where it was written. It keeps each directory's listing, so reading many
//! assets in one directory lists it once.

use std::collections::{BTreeMap, HashMap};
use std::error::Error;
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use crate::AssetPath;

/// Where assets are read from.
pub trait Source: Send + Sync + fmt::Debug {
    /// The bytes of the asset at `path`.
    ///
    /// # Errors
    ///
    /// Returns a `ReadError` naming where the asset was looked for, if it's
    /// missing or can't be read.
    fn read(&self, path: &AssetPath) -> Result<Vec<u8>, ReadError>;
}

/// An asset that couldn't be read: "can't read {location}: {error}".
#[derive(Debug)]
pub struct ReadError {
    /// Where the asset was looked for, such as a file's path.
    pub location: String,
    /// Why it couldn't be read.
    pub error: io::Error,
}

impl fmt::Display for ReadError {
    /// Writes where the asset was looked for, and why it couldn't be read.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "can't read {}: {}", self.location, self.error)
    }
}

impl Error for ReadError {
    /// The error reading it.
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        Some(&self.error)
    }
}

/// Assets in a directory, with paths relative to it.
#[derive(Debug, Clone)]
pub struct DirectorySource {
    /// The directory.
    root: PathBuf,
    /// The names in each directory the case check has listed, shared by
    /// clones.
    listings: Arc<Mutex<HashMap<PathBuf, Listing>>>,
}

/// The names of a directory's entries.
type Listing = Arc<[String]>;

impl DirectorySource {
    /// The assets in the directory `root`.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            listings: Arc::default(),
        }
    }

    /// The directory.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The file the asset at `path` is.
    fn file(&self, path: &AssetPath) -> PathBuf {
        let mut file = self.root.clone();
        file.extend(path.as_str().split('/'));
        file
    }

    /// The listing of `directory` kept from an earlier check, or a fresh
    /// one, which is kept.
    ///
    /// # Errors
    ///
    /// Returns the error listing the directory.
    fn kept_listing(&self, directory: &Path) -> io::Result<Listing> {
        let kept = self
            .listings
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(directory)
            .cloned();
        kept.map_or_else(|| self.fresh_listing(directory), Ok)
    }

    /// A fresh listing of `directory`, which replaces any kept. The lock
    /// isn't held while listing, so other threads' reads aren't held up.
    ///
    /// # Errors
    ///
    /// Returns the error listing the directory.
    fn fresh_listing(&self, directory: &Path) -> io::Result<Listing> {
        let listing: Listing = list_directory(directory)?.into();
        self.listings
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(directory.to_path_buf(), listing.clone());
        Ok(listing)
    }
}

impl Source for DirectorySource {
    /// Reads the asset's file. On Windows, a path whose case differs from
    /// the file's, below the root, is an error, as it would be on Linux.
    fn read(&self, path: &AssetPath) -> Result<Vec<u8>, ReadError> {
        let file = self.file(path);
        let error = |error| ReadError {
            location: file.display().to_string(),
            error,
        };
        let bytes = fs::read(&file).map_err(error)?;
        if cfg!(windows)
            && let Some(misspelling) = check_case(
                &self.root,
                path,
                |directory| self.kept_listing(directory),
                |directory| self.fresh_listing(directory),
            )
        {
            return Err(error(io::Error::new(
                io::ErrorKind::NotFound,
                misspelling.to_string(),
            )));
        }
        Ok(bytes)
    }
}

/// A component of an asset path that isn't spelled as the file system
/// spells it, which a file system that ignores case finds anyway.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Misspelling {
    /// The component, as the path spells it.
    written: String,
    /// The entry it found, as the file system spells it, or `None` if no
    /// entry's name matches it ignoring case, such as when it's a Windows
    /// short name like `PROGRA~1`.
    actual: Option<String>,
}

impl fmt::Display for Misspelling {
    /// Writes the component, and how the file system spells it.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.actual {
            Some(actual) => write!(
                f,
                "the path spells {actual} as {}, and asset paths are case-sensitive",
                self.written
            ),
            None => write!(
                f,
                "{} isn't in its directory under that name, and asset paths must name files exactly",
                self.written
            ),
        }
    }
}

/// The first component of `path`, below `root`, that isn't spelled as an
/// entry of its directory, or `None` if every component is, or the check
/// can't tell.
///
/// Each directory is listed with `kept`, which may give a listing from an
/// earlier check. A component missing from it may be a file added since, so
/// a miss is checked again with `fresh` listings. A directory that can't be
/// listed, such as a junction that can be passed through but not listed,
/// ends the check without a misspelling: the file was read, and only its
/// spelling is left unchecked.
fn check_case(
    root: &Path,
    path: &AssetPath,
    kept: impl FnMut(&Path) -> io::Result<Listing>,
    fresh: impl FnMut(&Path) -> io::Result<Listing>,
) -> Option<Misspelling> {
    misspelling(root, path, kept).ok().flatten()?;
    misspelling(root, path, fresh).ok().flatten()
}

/// The first component of `path`, below `root`, that isn't spelled as an
/// entry of its directory is, listing each directory with `list`, or `None`
/// if every component is.
///
/// # Errors
///
/// Returns the error listing a directory.
fn misspelling(
    root: &Path,
    path: &AssetPath,
    mut list: impl FnMut(&Path) -> io::Result<Listing>,
) -> io::Result<Option<Misspelling>> {
    let mut directory = root.to_path_buf();
    for component in path.as_str().split('/') {
        let names = list(&directory)?;
        if !names.iter().any(|name| name == component) {
            let lowercase = component.to_lowercase();
            let actual = names
                .iter()
                .find(|name| name.to_lowercase() == lowercase)
                .cloned();
            return Ok(Some(Misspelling {
                written: component.to_owned(),
                actual,
            }));
        }
        directory.push(component);
    }
    Ok(None)
}

/// The names of the entries of `directory`. A name that isn't Unicode has
/// its invalid parts replaced, so it matches no asset path's component.
///
/// # Errors
///
/// Returns the error reading the directory.
fn list_directory(directory: &Path) -> io::Result<Vec<String>> {
    fs::read_dir(directory)?
        .map(|entry| Ok(entry?.file_name().to_string_lossy().into_owned()))
        .collect()
}

/// Assets in memory, for tests and for assets built in code.
#[derive(Debug, Clone, Default)]
pub struct MemorySource {
    /// Each asset's bytes, by its path.
    files: BTreeMap<AssetPath, Arc<[u8]>>,
}

impl MemorySource {
    /// Adds an asset at `path`, replacing any there.
    pub fn insert(&mut self, path: AssetPath, bytes: impl Into<Arc<[u8]>>) {
        self.files.insert(path, bytes.into());
    }
}

impl Source for MemorySource {
    /// Copies the asset's bytes. A missing asset is an error of kind
    /// `NotFound`, as a missing file is.
    fn read(&self, path: &AssetPath) -> Result<Vec<u8>, ReadError> {
        self.files
            .get(path)
            .map(|bytes| bytes.to_vec())
            .ok_or_else(|| ReadError {
                location: format!("{path} in memory"),
                error: io::ErrorKind::NotFound.into(),
            })
    }
}

// Sources are shared between threads, so an importer can be called on any
// thread with any source (design 0004, "Threading").
const _: () = {
    /// Compiles only for types that are `Send` and `Sync`.
    const fn assert_send_sync<T: Send + Sync + ?Sized>() {}
    assert_send_sync::<DirectorySource>();
    assert_send_sync::<MemorySource>();
    assert_send_sync::<ReadError>();
    assert_send_sync::<dyn Source>();
};

#[cfg(test)]
mod tests {
    use std::env;
    use std::process;
    use std::thread;

    use super::*;

    /// The path `path`, which the test expects to be valid.
    fn path(path: &str) -> AssetPath {
        AssetPath::new(path).unwrap_or_else(|error| panic!("{error}"))
    }

    /// A directory of files for a test, removed when it's dropped.
    struct TestDirectory(PathBuf);

    impl TestDirectory {
        /// An empty directory, named for the test and the process, holding
        /// `files`, each a path relative to it and its contents.
        fn new(test: &str, files: &[(&str, &str)]) -> Self {
            let root = env::temp_dir().join(format!("clockwork-assets-{test}-{}", process::id()));
            let _ = fs::remove_dir_all(&root);
            for (file, contents) in files {
                let file = root.join(file);
                fs::create_dir_all(file.parent().expect("files are in the directory"))
                    .expect("the directory is created");
                fs::write(file, contents).expect("the file is written");
            }
            Self(root)
        }
    }

    impl Drop for TestDirectory {
        /// Removes the directory.
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// A memory source reads what was inserted, with the latest insert
    /// replacing an earlier one, and a missing asset is `NotFound`, naming
    /// it.
    #[test]
    fn memory_sources_read_what_was_inserted() {
        let mut source = MemorySource::default();
        source.insert(path("a.bin"), *b"first");
        source.insert(path("dir/b.bin"), b"b".to_vec());
        source.insert(path("a.bin"), *b"second");
        assert_eq!(source.read(&path("a.bin")).unwrap(), b"second");
        assert_eq!(source.read(&path("dir/b.bin")).unwrap(), b"b");

        let missing = source
            .read(&path("A.bin"))
            .expect_err("paths are case-sensitive");
        assert_eq!(missing.error.kind(), io::ErrorKind::NotFound);
        assert_eq!(missing.location, "A.bin in memory");
        assert!(
            missing
                .to_string()
                .starts_with("can't read A.bin in memory: "),
            "{missing}"
        );
    }

    /// A directory source reads files by their path below its root, and a
    /// missing file is `NotFound`, naming the file it looked for.
    #[test]
    fn directory_sources_read_files_below_the_root() {
        let directory = TestDirectory::new(
            "reads",
            &[("a.toml", "a"), ("scenes/box/box b.gltf", "box")],
        );
        let source = DirectorySource::new(&directory.0);
        assert_eq!(source.root(), directory.0);
        assert_eq!(source.read(&path("a.toml")).unwrap(), b"a");
        assert_eq!(source.read(&path("scenes/box/box b.gltf")).unwrap(), b"box");

        let missing = source
            .read(&path("scenes/missing.gltf"))
            .expect_err("it's missing");
        assert_eq!(missing.error.kind(), io::ErrorKind::NotFound);
        assert_eq!(
            missing.location,
            directory
                .0
                .join("scenes")
                .join("missing.gltf")
                .display()
                .to_string()
        );
    }

    /// A path whose case differs from a file's, or a directory's, is an
    /// error on Windows and Linux, the supported platforms (ADR 0003): on
    /// Linux because the file system finds no such file, and on Windows
    /// because the source checks (R2). macOS's file systems ignore case too,
    /// so the check will need to cover it when it's supported.
    #[cfg(any(windows, target_os = "linux"))]
    #[test]
    fn paths_must_match_the_files_case() {
        let directory = TestDirectory::new("case", &[("Textures/Wood.png", "wood")]);
        let source = DirectorySource::new(&directory.0);
        assert_eq!(source.read(&path("Textures/Wood.png")).unwrap(), b"wood");
        for misspelt in [
            "Textures/wood.png",
            "textures/Wood.png",
            "TEXTURES/WOOD.PNG",
        ] {
            let error = source.read(&path(misspelt)).expect_err(misspelt);
            assert_eq!(error.error.kind(), io::ErrorKind::NotFound, "{misspelt}");
        }
        if cfg!(windows) {
            let error = source
                .read(&path("textures/Wood.png"))
                .expect_err("its directory is misspelt");
            assert!(
                error.to_string().ends_with(
                    ": the path spells Textures as textures, and asset paths are case-sensitive"
                ),
                "{error}"
            );
        }
    }

    /// The case check finds the first component not spelled as its
    /// directory's entry is, with the entry that matches it ignoring case,
    /// whatever platform the test runs on.
    #[test]
    fn misspellings_are_found_by_listing_directories() {
        let root = Path::new("root");
        let list = |directory: &Path| -> io::Result<Listing> {
            let names: &[&str] = if directory == root {
                &["Textures", "a.toml"]
            } else if directory == root.join("Textures") {
                &["Wood.png", "PROGRA~1.PNG"]
            } else {
                return Err(io::ErrorKind::NotFound.into());
            };
            Ok(names.iter().map(|name| (*name).to_owned()).collect())
        };
        let found = |text| misspelling(root, &path(text), list).expect("it's listed");
        assert_eq!(
            misspelling(root, &path("Textures/Wood.png/a"), list)
                .expect_err("Wood.png isn't a directory")
                .kind(),
            io::ErrorKind::NotFound
        );

        assert_eq!(found("a.toml"), None);
        assert_eq!(found("Textures/Wood.png"), None);
        assert_eq!(
            found("textures/Wood.png"),
            Some(Misspelling {
                written: "textures".to_owned(),
                actual: Some("Textures".to_owned()),
            })
        );
        assert_eq!(
            found("Textures/wood.PNG"),
            Some(Misspelling {
                written: "wood.PNG".to_owned(),
                actual: Some("Wood.png".to_owned()),
            })
        );
        assert_eq!(
            found("Textures/Woo.png"),
            Some(Misspelling {
                written: "Woo.png".to_owned(),
                actual: None,
            })
        );
        assert_eq!(
            Misspelling {
                written: "WOOD~1.PNG".to_owned(),
                actual: None,
            }
            .to_string(),
            "WOOD~1.PNG isn't in its directory under that name, and asset paths must name files exactly"
        );
    }

    /// The kept listings are trusted only when they find a path. A miss is
    /// checked again with fresh listings, so a file added since its
    /// directory was listed is found, and a directory that can't be listed
    /// leaves the path unchecked rather than failing the read.
    #[test]
    fn kept_listings_are_checked_again_on_a_miss() {
        let root = Path::new("root");
        let listing = |names: &[&str]| -> io::Result<Listing> {
            Ok(names.iter().map(|name| (*name).to_owned()).collect())
        };
        let kept = |_: &Path| listing(&["a.toml"]);
        let fresh = |_: &Path| listing(&["a.toml", "added.toml"]);
        let unlisted =
            |_: &Path| -> io::Result<Listing> { Err(io::ErrorKind::PermissionDenied.into()) };
        assert_eq!(check_case(root, &path("a.toml"), kept, unlisted), None);
        assert_eq!(check_case(root, &path("added.toml"), kept, fresh), None);
        assert_eq!(
            check_case(root, &path("Added.toml"), kept, fresh),
            Some(Misspelling {
                written: "Added.toml".to_owned(),
                actual: Some("added.toml".to_owned()),
            })
        );
        assert_eq!(check_case(root, &path("A.toml"), unlisted, fresh), None);
        assert_eq!(check_case(root, &path("A.toml"), kept, unlisted), None);
    }

    /// A directory source keeps each directory's listing, so a file added
    /// after its directory was listed is still read, and misspelling it is
    /// still an error.
    #[test]
    fn files_added_after_a_read_are_found() {
        let directory = TestDirectory::new("added", &[("textures/a.png", "a")]);
        let source = DirectorySource::new(&directory.0);
        assert_eq!(source.read(&path("textures/a.png")).unwrap(), b"a");
        fs::write(directory.0.join("textures").join("b.png"), "b").unwrap();
        assert_eq!(source.read(&path("textures/b.png")).unwrap(), b"b");
        assert!(source.clone().read(&path("textures/B.png")).is_err());
        if cfg!(windows) {
            let listings = source.listings.lock().unwrap();
            assert_eq!(listings.len(), 2, "the root and textures/ are kept");
        }
    }

    /// A source is read from several threads at once.
    #[test]
    fn sources_are_read_from_any_thread() {
        let mut memory = MemorySource::default();
        memory.insert(path("a.bin"), *b"a");
        let source: Arc<dyn Source> = Arc::new(memory);
        thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| assert_eq!(source.read(&path("a.bin")).unwrap(), b"a"));
            }
        });
    }
}
