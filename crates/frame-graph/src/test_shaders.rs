//! The programs T1 tests create, compiled by `build.rs` from
//! `shaders/tests/`. Compiled only for tests.
//!
//! Each is a [`TestProgram`] holding its SPIR-V as words, since
//! `include_bytes!` doesn't align the bytes for `u32`s.

use std::ffi::CStr;

use clockwork_rhi::{ProgramDesc, ShaderStage};

/// The stages of a vertex and fragment program, such as a fullscreen
/// pass's, and their entry points.
const FULLSCREEN: &[(ShaderStage, &CStr)] = &[
    (ShaderStage::Vertex, c"vertexMain"),
    (ShaderStage::Fragment, c"fragmentMain"),
];

/// The stage of a compute pass's program, and its entry point.
const COMPUTE: &[(ShaderStage, &CStr)] = &[(ShaderStage::Compute, c"main")];

/// A test program's SPIR-V and stages.
pub(crate) struct TestProgram {
    /// The program's label.
    label: &'static str,
    /// Its SPIR-V, as words.
    spirv: Vec<u32>,
    /// Its stages and their entry points.
    stages: &'static [(ShaderStage, &'static CStr)],
}

impl TestProgram {
    /// Reads `spirv`, the bytes `slangc` wrote, as words, in the host's
    /// byte order, as `slangc` writes them.
    ///
    /// # Panics
    ///
    /// Panics if `spirv` isn't whole words.
    fn new(
        label: &'static str,
        spirv: &[u8],
        stages: &'static [(ShaderStage, &'static CStr)],
    ) -> Self {
        let (words, rest) = spirv.as_chunks::<4>();
        assert!(rest.is_empty(), "{label} isn't whole words");
        let spirv = words.iter().map(|&word| u32::from_ne_bytes(word)).collect();
        Self {
            label,
            spirv,
            stages,
        }
    }

    /// The program's description, for
    /// [`GpuResources::create_program`](clockwork_rhi::GpuResources::create_program).
    pub(crate) fn desc(&self) -> ProgramDesc<'_> {
        ProgramDesc {
            label: self.label,
            spirv: &self.spirv,
            stages: self.stages,
        }
    }
}

/// A fullscreen program that fills its attachment with the `float4` in its
/// push data (`shaders/tests/fill_colour.slang`).
pub(crate) fn fill_colour() -> TestProgram {
    TestProgram::new(
        "fill colour",
        include_bytes!(concat!(env!("OUT_DIR"), "/fill_colour.spv")),
        FULLSCREEN,
    )
}

/// A fullscreen program that fills its attachment with the colour at the
/// address in its push data, after a `float` it multiplies the colour by
/// (`shaders/tests/buffer_colour.slang`).
pub(crate) fn buffer_colour() -> TestProgram {
    TestProgram::new(
        "buffer colour",
        include_bytes!(concat!(env!("OUT_DIR"), "/buffer_colour.spv")),
        FULLSCREEN,
    )
}

/// A compute program that writes each texel of the storage view whose
/// heap index is in its push data with its coordinates, in workgroups of
/// 3 × 3 (`shaders/tests/fill_texels.slang`).
pub(crate) fn fill_texels() -> TestProgram {
    TestProgram::new(
        "fill texels",
        include_bytes!(concat!(env!("OUT_DIR"), "/fill_texels.spv")),
        COMPUTE,
    )
}

/// A compute program that writes each texel of the current mip, the
/// storage view whose heap index is second in its push data, as the
/// average of the 2 × 2 block under it in the previous mip, the sampled
/// view whose index is first, in workgroups of 8 × 8
/// (`shaders/tests/downsample.slang`).
pub(crate) fn downsample() -> TestProgram {
    TestProgram::new(
        "downsample",
        include_bytes!(concat!(env!("OUT_DIR"), "/downsample.spv")),
        COMPUTE,
    )
}

/// The application's triangle: three vertices read through the address in
/// its push data, each a clip-space position and a colour as `float4`s,
/// drawn with their colours blended (`assets/shaders/triangle.slang`).
pub(crate) fn triangle() -> TestProgram {
    TestProgram::new(
        "triangle",
        include_bytes!(concat!(env!("OUT_DIR"), "/triangle.spv")),
        FULLSCREEN,
    )
}

/// A fullscreen program that samples the texture whose heap index is in
/// its push data, with the sampler whose index follows it
/// (`shaders/tests/sample_texture.slang`).
pub(crate) fn sample_texture() -> TestProgram {
    TestProgram::new(
        "sample texture",
        include_bytes!(concat!(env!("OUT_DIR"), "/sample_texture.spv")),
        FULLSCREEN,
    )
}
