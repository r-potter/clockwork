//! `cargo xtask samples`: fetches the Khronos glTF sample models the importer
//! is tested against (R14 in design 0004).
//!
//! The models have licences of their own, so they're fetched rather than
//! checked in. [`fetch`] takes them from [`COMMIT`], a pinned commit of
//! Khronos' `glTF-Sample-Assets` repository, as `cargo xtask lavapipe` takes
//! Mesa from a pinned commit:
//! 1. it fetches the commit alone, without its history, and with only the
//!    files a checkout of [`sparse_patterns`] needs: each of [`MODELS`]' `glTF`
//!    directory, the plain JSON form with separate buffers and images, and its
//!    licence
//! 2. it checks every model is there, removes Git's own files, which
//!    duplicate the models and aren't needed again, and writes a stamp file
//!    recording the commit and the models
//!
//! The models are in `target/samples/Models/<model>/glTF/`, where the
//! `sample_tests` find them. Running it again does nothing until the commit or
//! the models change, when it fetches them again from scratch. `cargo clean`
//! removes them.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use xshell::Shell;

/// The commit of `glTF-Sample-Assets` the models are fetched from: the head
/// of its `main` branch on 2026-11-20.
///
/// Changing it is a reviewed change like any other, since the snapshots of
/// any model that changed change with it: see "Samples" in `docs/testing.md`.
const COMMIT: &str = "e124e8d8d7330a5372bc2b4d00d39a4a9d7997ea";

/// [`COMMIT`]'s date, for reading the pin's age at a glance.
const DATE: &str = "2026-11-20";

/// The models fetched, by their directory names under `Models/`, as listed
/// under "Samples" in design 0004's test plan.
const MODELS: &[&str] = &[
    "Box",
    "BoxTextured",
    "BoxInterleaved",
    "BoxVertexColors",
    "TriangleWithoutIndices",
    "SimpleSparseAccessor",
    "MultiUVTest",
    "TextureCoordinateTest",
    "TextureTransformTest",
    "AlphaBlendModeTest",
    "NormalTangentTest",
    "NormalTangentMirrorTest",
    "MetalRoughSpheres",
    "OrientationTest",
    "Cameras",
    "LightsPunctualLamp",
    "DamagedHelmet",
    "Sponza",
    "FlightHelmet",
    "SciFiHelmet",
    "WaterBottle",
    "Lantern",
    "Corset",
    "AntiqueCamera",
    "BoomBox",
    "Suzanne",
    "Avocado",
    "VirtualCity",
    "CesiumMilkTruck",
    "ABeautifulGame",
    "CompareBaseColor",
    "CompareMetallic",
    "CompareRoughness",
    "CompareNormal",
    "CompareAmbientOcclusion",
    "CompareAlphaCoverage",
    "MetalRoughSpheresNoTextures",
    "EmissiveStrengthTest",
    "DirectionalLight",
    "PointLightIntensityTest",
    "PlaysetLightTest",
    "TextureSettingsTest",
    "TextureEncodingTest",
    "TextureLinearInterpolationTest",
    "BoxTexturedNonPowerOfTwo",
    "VertexColorTest",
    "TwoSidedPlane",
    "NegativeScaleTest",
];

/// The repository the models are fetched from.
const REPOSITORY: &str = "https://github.com/KhronosGroup/glTF-Sample-Assets.git";

/// Where the models live, in `target/samples/`. The sample tests and the
/// `import` benchmark find them there through
/// `crates/import/tests/samples/sample_path.rs`, which must match.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Layout {
    /// The samples' directory, the checkout's root.
    root: PathBuf,
}

impl Layout {
    /// The layout in the Cargo target directory `target_dir`.
    fn new(target_dir: &Path) -> Self {
        Self {
            root: target_dir.join("samples"),
        }
    }

    /// The directory holding `model`'s `glTF` form.
    fn model(&self, model: &str) -> PathBuf {
        self.root.join("Models").join(model).join("glTF")
    }

    /// Git's own files, removed once the models are checked out.
    fn git(&self) -> PathBuf {
        self.root.join(".git")
    }

    /// The stamp file, written once every model is checked out.
    fn stamp(&self) -> PathBuf {
        self.root.join("clockwork-samples.txt")
    }
}

/// What the stamp file records: the commit and the models, one per line.
/// Samples whose stamp doesn't match this are out of date.
fn stamp_contents() -> String {
    let mut contents = format!("{COMMIT}\n");
    for model in MODELS {
        contents.push_str(model);
        contents.push('\n');
    }
    contents
}

/// The patterns of a non-cone sparse checkout of the models: each model's
/// `glTF` directory and its licence. The models' other forms, such as
/// `glTF-Binary` and `glTF-Embedded`, are the same scenes again, and would
/// more than double the download.
fn sparse_patterns() -> Vec<String> {
    MODELS
        .iter()
        .flat_map(|model| {
            [
                format!("/Models/{model}/glTF/"),
                format!("/Models/{model}/LICENSE.md"),
            ]
        })
        .collect()
}

/// Whether the models at [`COMMIT`] are completely fetched in `layout`.
fn is_fetched(layout: &Layout) -> bool {
    fs::read_to_string(layout.stamp()).is_ok_and(|contents| contents == stamp_contents())
}

/// Checks that [`fetch`] has fetched the current models into the Cargo
/// target directory `target_dir`, for `--samples`.
///
/// # Errors
///
/// Returns an error, saying to run `cargo xtask samples`, if they aren't
/// there, or are from another commit, or another list of models.
pub(crate) fn check_fetched(target_dir: &Path) -> Result<()> {
    if !is_fetched(&Layout::new(target_dir)) {
        bail!("the glTF samples at {COMMIT} aren't fetched. Run `cargo xtask samples` first.");
    }
    Ok(())
}

/// Fetches the models at [`COMMIT`] into the workspace at `root`, unless
/// they're already fetched.
///
/// # Errors
///
/// Returns an error if Git fails, or if a model is missing from the commit.
pub(crate) fn fetch(root: &Path) -> Result<()> {
    let layout = Layout::new(&root.join("target"));
    if is_fetched(&layout) {
        eprintln!(
            "the glTF samples at {COMMIT} ({DATE}) are already fetched: {}",
            layout.root.display()
        );
        return Ok(());
    }

    eprintln!("==> fetching the glTF samples at {COMMIT} ({DATE})");
    // Start from nothing, so that a failed or outdated fetch can't leave a
    // model behind in this one.
    if layout.root.exists() {
        fs::remove_dir_all(&layout.root)
            .with_context(|| format!("failed to remove {}", layout.root.display()))?;
    }
    fs::create_dir_all(&layout.root)
        .with_context(|| format!("failed to create {}", layout.root.display()))?;

    let sh = Shell::new()?;
    sh.change_dir(&layout.root);
    sh.cmd("git").args(["init", "--quiet"]).run()?;
    // Checked out byte for byte on every platform, whatever the user's Git
    // configuration, so the models are the same on Windows as in CI.
    sh.cmd("git")
        .args(["config", "core.autocrlf", "false"])
        .run()?;
    // The patterns are set before anything is fetched, so that the checkout
    // asks for the models' files alone: `--filter=blob:none` leaves every
    // file out of the fetch itself.
    sh.cmd("git")
        .args(["sparse-checkout", "set", "--no-cone"])
        .args(sparse_patterns())
        .run()
        .context("failed to set up the sparse checkout, which needs Git 2.35 or later")?;
    sh.cmd("git")
        .args([
            "fetch",
            "--quiet",
            "--depth",
            "1",
            "--filter=blob:none",
            REPOSITORY,
            COMMIT,
        ])
        .run()
        .context("failed to fetch the glTF samples")?;
    sh.cmd("git")
        .args(["checkout", "--quiet", "--detach", "FETCH_HEAD"])
        .run()
        .context("failed to check out the glTF samples")?;

    let missing: Vec<&str> = MODELS
        .iter()
        .copied()
        .filter(|model| !layout.model(model).is_dir())
        .collect();
    if !missing.is_empty() {
        bail!(
            "glTF-Sample-Assets at {COMMIT} has no glTF form of: {}",
            missing.join(", ")
        );
    }
    fs::remove_dir_all(layout.git())
        .with_context(|| format!("failed to remove {}", layout.git().display()))?;
    fs::write(layout.stamp(), stamp_contents())
        .with_context(|| format!("failed to write {}", layout.stamp().display()))?;
    eprintln!("the glTF samples are fetched: {}", layout.root.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    //! Tests of the fetch's configuration. Fetching needs the network, so
    //! the fetch itself is covered by CI's Linux job, which runs it.

    use super::*;

    /// The pin is a full commit hash, not a branch, tag or abbreviation, so
    /// the models can't change under the snapshots.
    #[test]
    fn the_pin_is_a_full_commit_hash() {
        assert_eq!(COMMIT.len(), 40);
        assert!(
            COMMIT
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        );
    }

    /// Each model is listed once, so none is fetched or tested twice.
    #[test]
    fn models_are_listed_once() {
        for (i, model) in MODELS.iter().enumerate() {
            assert!(!MODELS[..i].contains(model), "{model} is listed twice");
        }
    }

    /// Each model's `glTF` directory and licence are checked out, and
    /// nothing else, such as its other forms: every pattern is one of those
    /// two, anchored to the repository's root.
    #[test]
    fn the_checkout_has_each_models_gltf_form_and_licence() {
        let expected: Vec<String> = MODELS
            .iter()
            .flat_map(|model| {
                [
                    ["/Models/", model, "/glTF/"].concat(),
                    ["/Models/", model, "/LICENSE.md"].concat(),
                ]
            })
            .collect();
        assert_eq!(sparse_patterns(), expected);
        assert_eq!(
            sparse_patterns()[..2],
            ["/Models/Box/glTF/", "/Models/Box/LICENSE.md"]
        );
    }

    /// The models are in `target/samples/Models/`, where the `sample_tests`
    /// look for them.
    #[test]
    fn models_are_in_target_samples() {
        let layout = Layout::new(Path::new("target"));
        assert_eq!(
            layout.model("Box"),
            Path::new("target")
                .join("samples")
                .join("Models")
                .join("Box")
                .join("glTF")
        );
    }

    /// The stamp changes when the commit or the models do, so either makes
    /// `cargo xtask samples` fetch again.
    #[test]
    fn the_stamp_records_the_commit_and_the_models() {
        let stamp = stamp_contents();
        assert!(stamp.starts_with(COMMIT), "{stamp}");
        for model in MODELS {
            assert!(stamp.lines().any(|line| line == *model), "{stamp}");
        }
    }

    /// Without a stamp, the samples aren't fetched, and `--samples` fails
    /// at once, saying how to fetch them.
    #[test]
    fn missing_samples_say_how_to_fetch_them() {
        let err = check_fetched(Path::new("no such directory")).unwrap_err();
        assert!(err.to_string().contains("cargo xtask samples"), "{err}");
    }
}
