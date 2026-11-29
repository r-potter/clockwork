//! Compiles the test shaders in `shaders/tests/`, and the application's
//! triangle in `assets/shaders/`, to SPIR-V with `slangc`, writing
//! `<name>.spv` files to `OUT_DIR` for the T1 tests to embed.
//!
//! This is a stop gap: `graph-techniques` compiles a technique's programs
//! at run time. Until then, the tests' programs are compiled as
//! `clockwork-rhi` compiles its test shaders, with the same lookup of
//! `slangc` and the same options. `assets/shaders/` is on the include path,
//! for the graph's module, `graph.slang`, and `clockwork-rhi`'s `shaders/`,
//! for `heap.slang`.

#[path = "../rhi/build/compile.rs"]
mod compile;
#[path = "../rhi/build/slangc.rs"]
mod slangc;

use std::env;
use std::path::{Path, PathBuf};

/// The shaders only tests use, as file names in `shaders/tests/` without
/// the `.slang` extension. The tests describe them in
/// `src/test_shaders.rs`.
const TEST_SHADERS: &[&str] = &[
    "fill_colour",
    "sample_texture",
    "buffer_colour",
    "fill_texels",
    "downsample",
];

/// The application's shaders the tests render with, as file names in
/// `assets/shaders/` without the `.slang` extension.
const ASSET_SHADERS: &[&str] = &["triangle"];

/// The modules shaders import, as paths without the `.slang` extension.
/// They're compiled as part of each shader that imports them, so they only
/// need to rebuild the shaders when they change.
const MODULES: &[&str] = &["../../assets/shaders/graph", "../rhi/shaders/heap"];

/// Finds `slangc`, then compiles each shader in [`TEST_SHADERS`] and
/// [`ASSET_SHADERS`].
///
/// # Panics
///
/// Panics, failing the build, if `slangc` can't be found or run, or if a
/// shader fails to compile.
fn main() {
    let slangc = compile::find_slangc();
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));

    for module in MODULES {
        println!("cargo::rerun-if-changed={module}.slang");
    }
    let includes = [
        Path::new("../../assets/shaders"),
        Path::new("../rhi/shaders"),
    ];
    let tests = Path::new("shaders/tests");
    for name in TEST_SHADERS {
        let source = tests.join(format!("{name}.slang"));
        let output = out_dir.join(format!("{name}.spv"));
        compile::compile(&slangc, &source, &includes, &output);
    }
    let assets = Path::new("../../assets/shaders");
    for name in ASSET_SHADERS {
        let source = assets.join(format!("{name}.slang"));
        let output = out_dir.join(format!("{name}.spv"));
        compile::compile(&slangc, &source, &includes, &output);
    }
}
