//! T1 tests of the scene technique (design 0005, "Test plan"), loaded from
//! `assets/techniques/scene.toml`, on a headless backend.

use std::path::Path;

use clockwork_assets::AssetPath;
use clockwork_diagnostics::capture::TestSession;
use clockwork_frame_graph::{Assets, SerialPool, Technique};
use clockwork_rhi::RenderHardwareInterface;

use super::backend;

/// The technique at `path`, in the source tree's `assets/`, loaded on
/// `rhi` as the application loads it.
///
/// # Panics
///
/// Panics if it doesn't load, with the technique's errors.
fn load_technique(rhi: &dyn RenderHardwareInterface, path: &str) -> Technique {
    let assets = Assets::new(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets"));
    let path = AssetPath::new(path).expect("the technique's path is valid");
    Technique::load(&path, &assets, rhi.resources(), &SerialPool)
        .unwrap_or_else(|error| panic!("the technique doesn't load:\n{error}"))
}

/// The scene technique loads: its shaders compile, the backend creates
/// its programs without a validation message, and its passes name only
/// the programs and textures it declares (design 0005, R7).
#[test]
fn scene_technique_loads() {
    let session = TestSession::new();
    let rhi = backend(&session);
    load_technique(&*rhi, "techniques/scene.toml");
}
