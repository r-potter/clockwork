//! Compiling a technique's programs from Slang at run time (design 0003,
//! "Techniques", R15), by running `slangc`.
//!
//! `slangc` is found by the lookup the build scripts and `xtask` use,
//! included from `clockwork-rhi`'s `build/slangc.rs`, and run with the
//! options the build scripts give it, so a program compiles at run time
//! as it would in the build. A shader finds the modules it imports in the
//! technique's shader directory, the frame graph's [`SHADER_INCLUDE_DIR`],
//! which has `graph.slang`, and the RHI's, which has `heap.slang`. Each
//! program compiles in a job of its own on the [`WorkerPool`], since each
//! run of `slangc` loads Slang's core module, which takes most of its time.
//! `slangc` writes each program's reflection too, from which its entry
//! points and its push data's fields are read, in [`reflection`].

#[cfg(test)]
#[path = "../../rhi/build/compile.rs"]
mod build_compile;
mod reflection;
#[path = "../../rhi/build/slangc.rs"]
mod slangc;

use std::ffi::CString;
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::{self, Command};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};
use std::{env, fs};

use clockwork_rhi::{GpuResources, Program, ProgramDesc, RhiResult, ShaderStage};

use crate::WorkerPool;
use crate::push_data::PushField;
use crate::resolve::{EntryPoints, ProgramSource};

/// The directory of the Slang modules the frame graph gives shaders to
/// import, such as `graph.slang`, which its fullscreen passes' vertex
/// shaders share (design 0003, "Data structures and layout"). Compiling a
/// technique's programs puts it on their include path, beside the RHI's
/// [`clockwork_rhi::SHADER_INCLUDE_DIR`].
///
/// It's this crate's `shaders/` in the source tree, since shaders are
/// compiled from the source tree until assets are packaged.
pub const SHADER_INCLUDE_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/shaders");

/// A program compiled to SPIR-V, ready to create.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CompiledProgram {
    /// Its name, which passes and recorders know it by.
    pub(crate) name: String,
    /// Its SPIR-V, as words.
    pub(crate) spirv: Vec<u32>,
    /// Its stages and their entry points.
    pub(crate) stages: Vec<(ShaderStage, CString)>,
    /// The fields of its push data, in order, from its reflection.
    pub(crate) push_data: Vec<PushField>,
}

impl CompiledProgram {
    /// Creates the program through `resources`, labelled with its name.
    ///
    /// # Errors
    ///
    /// Returns the RHI's error if it can't be created.
    pub(crate) fn create(&self, resources: &dyn GpuResources) -> RhiResult<Program> {
        let stages: Vec<_> = self
            .stages
            .iter()
            .map(|(stage, entry_point)| (*stage, entry_point.as_c_str()))
            .collect();
        resources.create_program(&ProgramDesc {
            label: &self.name,
            spirv: &self.spirv,
            stages: &stages,
        })
    }
}

/// A program that couldn't be compiled, and why: `slangc`'s output, if it
/// ran.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ProgramError {
    /// The program's name.
    pub(crate) program: String,
    /// What went wrong, which can run to several lines.
    pub(crate) message: String,
}

impl fmt::Display for ProgramError {
    /// Writes `program "name": message`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "program {:?}: {}", self.program, self.message)
    }
}

/// The Slang shader compiler, found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Slangc {
    /// The path to run.
    path: PathBuf,
}

impl Slangc {
    /// Finds `slangc` as the build scripts do: from `SLANGC`, then the
    /// Vulkan SDK, then `PATH`.
    ///
    /// # Errors
    ///
    /// Returns a message naming every place searched, and how to install
    /// the compiler, if it's in none of them.
    pub(crate) fn find() -> Result<Self, String> {
        slangc::find(
            slangc::Platform::current(),
            &slangc::Environment::from_process(),
            |path| path.is_file(),
        )
        .map(|found| Self { path: found.path })
        .map_err(|not_found| not_found.to_string())
    }

    /// Compiles `programs`, whose sources are in `shaders`, each in a job of
    /// its own on `pool`, returning them in the order given.
    ///
    /// # Errors
    ///
    /// Returns an error for each program that fails, in the order given.
    pub(crate) fn compile_all(
        &self,
        pool: &dyn WorkerPool,
        shaders: &Path,
        programs: &[ProgramSource],
    ) -> Result<Vec<CompiledProgram>, Vec<ProgramError>> {
        let results: Vec<_> = programs.iter().map(|_| Mutex::new(None)).collect();
        pool.for_each(programs.len(), &|index| {
            let compiled = self.compile(shaders, &programs[index]);
            *results[index].lock().expect("no job panics holding it") = Some(compiled);
        });
        let results = results.into_iter().map(|result| {
            result
                .into_inner()
                .expect("no job panics holding it")
                .expect("every job ran")
        });
        let (compiled, errors): (Vec<_>, Vec<_>) = results.partition(Result::is_ok);
        if errors.is_empty() {
            Ok(compiled.into_iter().map(Result::unwrap).collect())
        } else {
            Err(errors.into_iter().map(Result::unwrap_err).collect())
        }
    }

    /// Compiles `program`, whose source is in `shaders`.
    ///
    /// # Errors
    ///
    /// Returns an error with `slangc`'s output if the program fails to
    /// compile, or saying why if `slangc` can't be run, writes something
    /// that isn't SPIR-V or reflection that can't be read, an entry
    /// point's name can't be passed on or isn't one of the shader's, of
    /// its stage, or its stages declare push data more than once.
    pub(crate) fn compile(
        &self,
        shaders: &Path,
        program: &ProgramSource,
    ) -> Result<CompiledProgram, ProgramError> {
        let error = |message: String| ProgramError {
            program: program.name.clone(),
            message,
        };
        let entry_points = match &program.entry_points {
            EntryPoints::Raster { vertex, fragment } => vec![
                (ShaderStage::Vertex, vertex),
                (ShaderStage::Fragment, fragment),
            ],
            EntryPoints::Compute { compute } => vec![(ShaderStage::Compute, compute)],
        };
        let stages = entry_points
            .iter()
            .map(|&(stage, name)| {
                let entry_point = CString::new(name.as_str())
                    .map_err(|_| error(format!("entry point {name:?} has a nul character")))?;
                Ok((stage, entry_point))
            })
            .collect::<Result<_, _>>()?;

        let source = shaders.join(&program.source);
        let (output, reflection) = compile_spirv(
            &self.path,
            &source,
            &[
                shaders,
                Path::new(SHADER_INCLUDE_DIR),
                Path::new(clockwork_rhi::SHADER_INCLUDE_DIR),
            ],
        )
        .map_err(error)?;
        let reflection = reflection::read(&reflection).map_err(error)?;
        // `slangc` compiles every entry point the source has, so one the
        // technique names that it doesn't have is found here, rather than
        // when the program is created.
        let found = |stage, name: &str| {
            reflection.entry_points.iter().find(|entry_point| {
                entry_point.name == name && entry_point.stage == stage_name(stage)
            })
        };
        let missing: Vec<_> = entry_points
            .iter()
            .filter(|&&(stage, name)| found(stage, name).is_none())
            .map(|&(stage, name)| format!("no {} entry point {name:?}", stage_name(stage)))
            .collect();
        if !missing.is_empty() {
            let found: Vec<_> = reflection
                .entry_points
                .iter()
                .map(|entry_point| format!("{:?} ({})", entry_point.name, entry_point.stage))
                .collect();
            let found = if found.is_empty() {
                "none".to_owned()
            } else {
                found.join(", ")
            };
            return Err(error(format!(
                "{} has {}: its entry points are {found}",
                source.display(),
                missing.join(" and ")
            )));
        }
        let used: Vec<_> = entry_points
            .iter()
            .filter_map(|&(stage, name)| found(stage, name))
            .collect();
        let push_data = reflection
            .push_data(&used)
            .map_err(|message| error(format!("{} {message}", source.display())))?;
        let spirv = spirv_words(&output).ok_or_else(|| {
            error(format!(
                "slangc wrote {} bytes, which isn't SPIR-V",
                output.len()
            ))
        })?;
        Ok(CompiledProgram {
            name: program.name.clone(),
            spirv,
            stages,
            push_data,
        })
    }
}

/// `stage` as Slang's reflection names it.
fn stage_name(stage: ShaderStage) -> &'static str {
    match stage {
        ShaderStage::Vertex => "vertex",
        ShaderStage::Fragment => "fragment",
        ShaderStage::Compute => "compute",
    }
}

/// SPIR-V's magic number, the first word of every module.
const SPIRV_MAGIC: u32 = 0x0723_0203;

/// `output` as SPIR-V words, if it's whole words starting with SPIR-V's
/// magic number in the host's byte order, as `slangc` writes them.
fn spirv_words(output: &[u8]) -> Option<Vec<u32>> {
    let (words, rest) = output.as_chunks::<4>();
    let words: Vec<_> = words.iter().map(|&word| u32::from_ne_bytes(word)).collect();
    (rest.is_empty() && words.first() == Some(&SPIRV_MAGIC)).then_some(words)
}

/// Runs `slangc` at `slangc` on `source`, finding the modules it imports in
/// `includes`, with the options the build scripts use, and returns the
/// SPIR-V it writes, and its reflection, as JSON.
///
/// # Errors
///
/// Returns `slangc`'s output if it fails, or why it couldn't be run or its
/// reflection read.
fn compile_spirv(
    slangc: &Path,
    source: &Path,
    includes: &[&Path],
) -> Result<(Vec<u8>, String), String> {
    /// How many runs of `slangc` this process has started, which names
    /// each run's reflection file.
    static RUNS: AtomicU32 = AtomicU32::new(0);
    // The SPIR-V goes to stdout, so the reflection goes to a file of its
    // own, which is removed once it's read.
    let run = RUNS.fetch_add(1, Ordering::Relaxed);
    let reflection =
        env::temp_dir().join(format!("clockwork-reflection-{}-{run}.json", process::id()));

    let mut command = Command::new(slangc);
    command.arg(source);
    for include in includes {
        command.arg("-I").arg(include);
    }
    // As `clockwork-rhi`'s `build/compile.rs` gives them, but writing the
    // SPIR-V to stdout. A test checks a program compiles as the build
    // compiles it.
    command.args([
        "-target",
        "spirv",
        "-capability",
        "spvDescriptorHeapEXT",
        "-o",
        "-",
    ]);
    command.arg("-reflection-json").arg(&reflection);
    let output = command.output();
    let json = fs::read_to_string(&reflection);
    // It's left out if `slangc` fails, so there may be nothing to remove.
    let _ = fs::remove_file(&reflection);
    let output = output.map_err(|err| format!("couldn't run {} ({err})", slangc.display()))?;
    if output.status.success() {
        let warnings = String::from_utf8_lossy(&output.stderr);
        if !warnings.trim().is_empty() {
            tracing::warn!(
                "slangc warned compiling {}:\n{}",
                source.display(),
                warnings.trim_end()
            );
        }
        let json = json.map_err(|err| {
            format!(
                "slangc compiled {} but its reflection couldn't be read ({err})",
                source.display()
            )
        })?;
        Ok((output.stdout, json))
    } else {
        let diagnostics = String::from_utf8_lossy(&output.stderr);
        Err(format!(
            "slangc failed to compile {} ({}):\n{}",
            source.display(),
            output.status,
            diagnostics.trim_end()
        ))
    }
}

#[cfg(test)]
mod tests {
    //! T0 tests of compiling programs, which run `slangc`, a prerequisite
    //! of the build.

    use std::fs;

    use super::*;
    use crate::SerialPool;

    /// The source tree's `assets/shaders/`.
    fn assets() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/shaders")
    }

    /// A raster program named `name` in `source`, with the entry points the
    /// test shaders use.
    fn raster(name: &str, source: &str) -> ProgramSource {
        ProgramSource {
            name: name.to_owned(),
            source: source.to_owned(),
            entry_points: EntryPoints::Raster {
                vertex: "vertexMain".to_owned(),
                fragment: "fragmentMain".to_owned(),
            },
        }
    }

    /// A program compiled at run time is the SPIR-V the build compiles from
    /// the same source, so the two use the same options, with its stages
    /// and entry points.
    #[test]
    fn programs_compile_as_the_build_compiles_them() {
        let slangc = Slangc::find().expect("slangc is a prerequisite");
        let compiled = slangc
            .compile(&assets(), &raster("triangle", "triangle.slang"))
            .expect("the triangle compiles");

        let built = env::temp_dir().join(format!("clockwork-built-{}.spv", process::id()));
        build_compile::compile(
            &build_compile::find_slangc(),
            &assets().join("triangle.slang"),
            &[Path::new(clockwork_rhi::SHADER_INCLUDE_DIR)],
            &built,
        );
        let spirv = fs::read(&built).expect("the build's SPIR-V is read");
        fs::remove_file(&built).unwrap();

        assert_eq!(compiled.name, "triangle");
        assert_eq!(spirv_words(&spirv).as_ref(), Some(&compiled.spirv));
        assert_eq!(
            compiled.stages,
            [
                (ShaderStage::Vertex, c"vertexMain".to_owned()),
                (ShaderStage::Fragment, c"fragmentMain".to_owned()),
            ]
        );
    }

    /// An entry point the shader doesn't have, or has in another stage, is
    /// an error naming each, and the ones it has.
    #[test]
    fn missing_entry_points_are_reported() {
        let slangc = Slangc::find().expect("slangc is a prerequisite");
        let mut program = raster("triangle", "triangle.slang");
        program.entry_points = EntryPoints::Raster {
            vertex: "fragmentMain".to_owned(),
            fragment: "fragmentMian".to_owned(),
        };
        let error = slangc
            .compile(&assets(), &program)
            .expect_err("the entry points are wrong");
        assert_eq!(error.program, "triangle");
        assert!(
            error.message.ends_with(
                "triangle.slang has no vertex entry point \"fragmentMain\" and no fragment entry \
                 point \"fragmentMian\": its entry points are \"vertexMain\" (vertex), \
                 \"fragmentMain\" (fragment)"
            ),
            "{error}"
        );
    }

    /// Output is SPIR-V only if it's whole words starting with the magic
    /// number, so text `slangc` writes isn't taken for it.
    #[test]
    fn spirv_starts_with_the_magic_number() {
        let module: Vec<u8> = [SPIRV_MAGIC, 0x0001_0600]
            .iter()
            .flat_map(|word| word.to_ne_bytes())
            .collect();
        assert_eq!(spirv_words(&module), Some(vec![SPIRV_MAGIC, 0x0001_0600]));
        assert_eq!(spirv_words(b"not SPIR-V"), None);
        assert_eq!(spirv_words(b"text"), None);
        assert_eq!(spirv_words(&module[..6]), None);
        assert_eq!(spirv_words(&[]), None);
    }

    /// A program's push data is read from its reflection, declared either
    /// way: the name, offset and size of each field, in order, past
    /// padding.
    #[test]
    fn push_data_is_read_from_reflection() {
        let shaders =
            std::env::temp_dir().join(format!("clockwork-push-data-{}", std::process::id()));
        fs::create_dir_all(&shaders).unwrap();
        fs::write(
            shaders.join("push_data.slang"),
            "import heap;\n\
             struct PushData { ResourceIndex<Texture2D<float4>> source; float4* lights; \
             SamplerIndex sampler; float strength; float4 tint; };\n\
             [[vk::push_constant]] ConstantBuffer<PushData> push;\n\
             [shader(\"compute\")] [numthreads(1, 1, 1)] void main() {\n\
             float4 light = *push.lights;\n\
             *push.lights = push.source.get().SampleLevel(push.sampler.get(), float2(0), 0) \
             * light * push.strength + push.tint; }\n",
        )
        .unwrap();
        fs::write(
            shaders.join("entry_point.slang"),
            "import heap;\n\
             struct PushData { ResourceIndex<Texture2D<float4>> source; float4* lights; \
             SamplerIndex sampler; float strength; float4 tint; };\n\
             [shader(\"compute\")] [numthreads(1, 1, 1)] void main(uniform PushData push) {\n\
             float4 light = *push.lights;\n\
             *push.lights = push.source.get().SampleLevel(push.sampler.get(), float2(0), 0) \
             * light * push.strength + push.tint; }\n",
        )
        .unwrap();
        let program = |source: &str| ProgramSource {
            name: "push data".to_owned(),
            source: source.to_owned(),
            entry_points: EntryPoints::Compute {
                compute: "main".to_owned(),
            },
        };
        let slangc = Slangc::find().expect("slangc is a prerequisite");
        let global = slangc.compile(&shaders, &program("push_data.slang"));
        let entry_point = slangc.compile(&shaders, &program("entry_point.slang"));
        fs::remove_dir_all(&shaders).unwrap();

        let field = |name: &str, offset, size| PushField {
            name: name.to_owned(),
            offset,
            size,
        };
        let expected = [
            field("source", 0, 4),
            field("lights", 8, 8),
            field("sampler", 16, 4),
            field("strength", 20, 4),
            field("tint", 32, 16),
        ];
        assert_eq!(global.expect("the program compiles").push_data, expected);
        assert_eq!(
            entry_point.expect("the program compiles").push_data,
            expected
        );
    }

    /// Programs compile in a job each, and come back in the order given, or
    /// every program that fails is reported, in that order, with
    /// `slangc`'s output.
    #[test]
    fn every_program_that_fails_is_reported() {
        let shaders =
            std::env::temp_dir().join(format!("clockwork-programs-{}", std::process::id()));
        fs::create_dir_all(&shaders).unwrap();
        fs::copy(
            assets().join("triangle.slang"),
            shaders.join("triangle.slang"),
        )
        .unwrap();
        fs::write(shaders.join("broken.slang"), "this isn't Slang\n").unwrap();
        let slangc = Slangc::find().expect("slangc is a prerequisite");

        let compiled = slangc
            .compile_all(
                &SerialPool,
                &shaders,
                &[
                    raster("first", "triangle.slang"),
                    raster("second", "triangle.slang"),
                ],
            )
            .expect("both compile");
        let names: Vec<_> = compiled
            .iter()
            .map(|program| program.name.as_str())
            .collect();
        assert_eq!(names, ["first", "second"]);

        let errors = slangc
            .compile_all(
                &SerialPool,
                &shaders,
                &[
                    raster("broken", "broken.slang"),
                    raster("triangle", "triangle.slang"),
                    raster("missing", "missing.slang"),
                ],
            )
            .expect_err("two programs fail");
        fs::remove_dir_all(&shaders).unwrap();
        let programs: Vec<_> = errors.iter().map(|error| error.program.as_str()).collect();
        assert_eq!(programs, ["broken", "missing"]);
        for (error, source) in errors.iter().zip(["broken.slang", "missing.slang"]) {
            assert!(
                error.message.starts_with("slangc failed to compile")
                    && error.message.contains(source)
                    && error.message.lines().count() > 1,
                "{error}"
            );
        }
    }
}
