//! Where the glTF samples are, shared by the sample tests and the `import`
//! benchmark, which include this file. `cargo xtask samples` fetches them
//! into the layout `Layout` in `xtask/src/samples.rs` describes, which this
//! must match.

use std::path::{Path, PathBuf};

/// The `.gltf` file of the sample `model`'s `glTF` form, the one fetched,
/// in `target/samples/Models/<model>/glTF/` in the workspace.
///
/// # Panics
///
/// Panics, saying how to fetch them, if the samples aren't fetched.
pub(crate) fn sample(model: &str) -> PathBuf {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("the crate is in crates/ in the workspace")
        .join("target")
        .join("samples")
        .join("Models")
        .join(model)
        .join("glTF")
        .join(format!("{model}.gltf"));
    assert!(
        path.is_file(),
        "{} is missing. Run `cargo xtask samples` to fetch the glTF samples.",
        path.display()
    );
    path
}
