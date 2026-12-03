//! The programs T1 tests create, compiled at run time as a technique's
//! are, from the fixtures' shaders in `tests/techniques/shaders/`, and the
//! application's triangle in `assets/shaders/`. Compiled only for tests.
//!
//! Each program is compiled once per test binary, the first time a test
//! asks for it, since each run of `slangc` loads Slang's core module, and
//! tests that ask for it later get a copy.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::programs::{CompiledProgram, Slangc};
use crate::resolve::{EntryPoints, ProgramSource};

/// The fixtures' shaders.
fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/techniques/shaders")
}

/// The program `name`, compiled from `source`, in `shaders`, with the
/// entry points `entry_points`, the first time it's asked for, and kept in
/// `compiled`.
///
/// # Panics
///
/// Panics if `slangc` can't be found, or the program fails to compile.
fn compile(
    compiled: &OnceLock<CompiledProgram>,
    name: &str,
    shaders: &Path,
    source: &str,
    entry_points: fn() -> EntryPoints,
) -> CompiledProgram {
    compiled
        .get_or_init(|| {
            Slangc::find()
                .expect("slangc is a prerequisite")
                .compile(
                    shaders,
                    &ProgramSource {
                        name: name.to_owned(),
                        source: source.to_owned(),
                        entry_points: entry_points(),
                    },
                )
                .unwrap_or_else(|error| panic!("{error}"))
        })
        .clone()
}

/// A vertex and fragment program's entry points, as the fixtures and the
/// triangle name them.
fn vertex_fragment() -> EntryPoints {
    EntryPoints::Raster {
        vertex: "vertexMain".to_owned(),
        fragment: "fragmentMain".to_owned(),
    }
}

/// A compute program's entry point, as the fixtures name it.
fn compute() -> EntryPoints {
    EntryPoints::Compute {
        compute: "main".to_owned(),
    }
}

/// A fullscreen program that fills its attachment with the `float4` in its
/// push data (`fill_colour.slang`).
pub(crate) fn fill_colour() -> CompiledProgram {
    /// The program, once a test has asked for it.
    static COMPILED: OnceLock<CompiledProgram> = OnceLock::new();
    compile(
        &COMPILED,
        "fill colour",
        &fixtures(),
        "fill_colour.slang",
        vertex_fragment,
    )
}

/// A fullscreen program that fills its attachment with the colour at the
/// address in its push data, after a `float` it multiplies the colour by
/// (`buffer_colour.slang`).
pub(crate) fn buffer_colour() -> CompiledProgram {
    /// The program, once a test has asked for it.
    static COMPILED: OnceLock<CompiledProgram> = OnceLock::new();
    compile(
        &COMPILED,
        "buffer colour",
        &fixtures(),
        "buffer_colour.slang",
        vertex_fragment,
    )
}

/// A compute program that writes each texel of the storage view whose
/// heap index is in its push data with its coordinates, in workgroups of
/// 3 × 3 (`fill_texels.slang`).
pub(crate) fn fill_texels() -> CompiledProgram {
    /// The program, once a test has asked for it.
    static COMPILED: OnceLock<CompiledProgram> = OnceLock::new();
    compile(
        &COMPILED,
        "fill texels",
        &fixtures(),
        "fill_texels.slang",
        compute,
    )
}

/// A compute program that writes each texel of the current mip, the
/// storage view whose heap index is second in its push data, as the
/// average of the 2 × 2 block under it in the previous mip, the sampled
/// view whose index is first, in workgroups of 8 × 8 (`downsample.slang`).
pub(crate) fn downsample() -> CompiledProgram {
    /// The program, once a test has asked for it.
    static COMPILED: OnceLock<CompiledProgram> = OnceLock::new();
    compile(
        &COMPILED,
        "downsample",
        &fixtures(),
        "downsample.slang",
        compute,
    )
}

/// The application's triangle: three vertices read through the address in
/// its push data, each a clip-space position and a colour as `float4`s,
/// drawn with their colours blended (`assets/shaders/triangle.slang`).
pub(crate) fn triangle() -> CompiledProgram {
    /// The program, once a test has asked for it.
    static COMPILED: OnceLock<CompiledProgram> = OnceLock::new();
    let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/shaders");
    compile(
        &COMPILED,
        "triangle",
        &assets,
        "triangle.slang",
        vertex_fragment,
    )
}

/// A fullscreen program that samples the texture whose heap index is in
/// its push data, with the sampler whose index follows it
/// (`sample_texture.slang`).
pub(crate) fn sample_texture() -> CompiledProgram {
    /// The program, once a test has asked for it.
    static COMPILED: OnceLock<CompiledProgram> = OnceLock::new();
    compile(
        &COMPILED,
        "sample texture",
        &fixtures(),
        "sample_texture.slang",
        vertex_fragment,
    )
}
