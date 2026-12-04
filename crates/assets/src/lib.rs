//! Asset access (design 0004, "Architecture"): the paths that name assets.
//!
//! An [`AssetPath`] names an asset within a source. It's relative, separated
//! by `/` and normalised, so it means the same on every platform, compares
//! as written, case included, and can't leave its source's root. A reference
//! from one asset to another, such as a glTF file's URI for its buffer, is
//! resolved against the referring asset with [`AssetPath::resolve`], which
//! keeps it within the root too.

mod path;

pub use path::{AssetPath, AssetPathError, AssetPathProblem};
