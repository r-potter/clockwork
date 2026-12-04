//! Loading a technique file (design 0003, "Techniques"): reading, parsing
//! and resolving it, compiling its programs, checking the push data of the
//! passes the graph records against them, and creating them.
//!
//! Every mistake is reported at its place in the file where there is one:
//! a program that doesn't compile at its name in `[programs]`, and a pass
//! whose push data doesn't match its program's at the pass's `program`.

use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

use clockwork_assets::AssetPath;
use clockwork_rhi::{GpuResources, Program};
use toml::Spanned;
use tracing::info;

use super::Technique;
use crate::assets::Assets;
use crate::error::TechniqueError;
use crate::pass::{ComputeRecorder, PassKind};
use crate::programs::{CompiledProgram, Slangc};
use crate::resolve::{ResolvedTechnique, resolve};
use crate::technique_file::{self, FileError, TechniqueFile};
use crate::{GraphDesc, WorkerPool, push_data};

impl Technique {
    /// Loads the technique file at `path`, through `assets`' source, and
    /// compiles its programs from `assets`' shaders, each in a job on
    /// `workers`. The technique is labelled with the file's name, without
    /// its extension. Mistakes are reported at their place in the file,
    /// named by its full path if it's read from a directory, or else by its
    /// asset path. Each program's source is checked in the shaders directory
    /// before any is compiled, so on Windows one whose case differs from its
    /// file's fails, as it would on Linux.
    ///
    /// # Errors
    ///
    /// Returns every mistake in the file, or every program that fails to
    /// compile, or every pass whose push data doesn't match its program's,
    /// as a [`TechniqueError::Invalid`]. Returns
    /// [`TechniqueError::Compiler`] if `slangc` can't be found, and the RHI's
    /// error if a program or a sampler can't be created, once what was
    /// created is destroyed.
    pub fn load(
        path: &AssetPath,
        assets: &Assets,
        resources: &Arc<dyn GpuResources>,
        workers: &dyn WorkerPool,
    ) -> Result<Self, TechniqueError> {
        let start = Instant::now();
        let shown = assets.location(path);
        let text = assets
            .read_text(path)
            .map_err(|error| TechniqueError::Invalid(vec![format!("{error}")]))?;
        let located = |errors: Vec<FileError>| {
            TechniqueError::Invalid(
                errors
                    .iter()
                    .map(|error| error.located(&shown, &text))
                    .collect(),
            )
        };

        let file = technique_file::parse(&text).map_err(|error| located(vec![error]))?;
        let name = path.file_name();
        let label = path
            .extension()
            .map_or(name, |extension| &name[..name.len() - extension.len() - 1]);
        let ResolvedTechnique { desc, programs } = resolve(&file, label).map_err(located)?;
        let unread: Vec<FileError> = programs
            .iter()
            .filter_map(|program| {
                let error = assets.check_shader(&program.source).err()?;
                Some(FileError {
                    span: program_span(&file, &program.name),
                    message: format!("program {:?}: {error}", program.name),
                })
            })
            .collect();
        if !unread.is_empty() {
            return Err(located(unread));
        }

        let slangc = Slangc::find().map_err(TechniqueError::Compiler)?;
        let compiling = Instant::now();
        let compiled = slangc
            .compile_all(workers, assets.shaders(), &programs)
            .map_err(|errors| {
                located(
                    errors
                        .iter()
                        .map(|error| FileError {
                            span: program_span(&file, &error.program),
                            message: error.to_string(),
                        })
                        .collect(),
                )
            })?;
        let compiling = compiling.elapsed();
        let mismatched = check_push_data(&file, &desc, &compiled);
        if !mismatched.is_empty() {
            return Err(located(mismatched));
        }

        let technique = Self::new(desc, create(resources, &compiled)?, resources)?;
        info!(
            "loaded the technique {shown} in {:.1?}, {:.1?} of it compiling its programs",
            start.elapsed(),
            compiling
        );
        Ok(technique)
    }
}

/// Where the program `name` is declared in `file`: its name in
/// `[programs]`.
fn program_span(file: &TechniqueFile, name: &str) -> Option<Range<usize>> {
    file.programs
        .keys()
        .find(|declared| declared.as_ref() == name)
        .map(Spanned::span)
}

/// Checks the push data of each of `desc`'s passes that the graph records
/// against its program's, among `compiled`.
///
/// Returns an error for each pass whose push data doesn't match, at the
/// pass's `program` in `file`, in the order they're written. Resolving
/// gives `desc` a pass for each of `file`'s, in the same order, so each is
/// found by its position, which two passes can't share, as names can until
/// the graph is checked.
fn check_push_data(
    file: &TechniqueFile,
    desc: &GraphDesc,
    compiled: &[CompiledProgram],
) -> Vec<FileError> {
    debug_assert_eq!(
        desc.passes.len(),
        file.passes.len(),
        "resolving gives a pass for each of the file's"
    );
    desc.passes
        .iter()
        .zip(&file.passes)
        .filter_map(|(pass, entry)| {
            let program = match &pass.kind {
                PassKind::Fullscreen { program }
                | PassKind::Compute(ComputeRecorder::Dispatch(program)) => program,
                PassKind::Raster { .. }
                | PassKind::Compute(ComputeRecorder::Recorder(_))
                | PassKind::Transfer { .. } => return None,
            };
            let fields = &compiled
                .iter()
                .find(|compiled| &compiled.name == program)
                .expect("resolving checks every program a pass names is declared")
                .push_data;
            let message = push_data::check(pass, program, fields).err()?;
            let span = entry.as_ref().program.as_ref().map(Spanned::span);
            Some(FileError { span, message })
        })
        .collect()
}

/// Creates the programs `compiled`, with their names.
///
/// # Errors
///
/// Returns the RHI's error if one can't be created, once those created
/// before it are destroyed.
fn create(
    resources: &Arc<dyn GpuResources>,
    compiled: &[CompiledProgram],
) -> Result<Vec<(String, Program)>, TechniqueError> {
    let mut created = Vec::with_capacity(compiled.len());
    for program in compiled {
        match program.create(resources.as_ref()) {
            Ok(handle) => created.push((program.name.clone(), handle)),
            Err(error) => {
                for &(_, handle) in &created {
                    resources.destroy_program(handle);
                }
                return Err(error.into());
            }
        }
    }
    Ok(created)
}

#[cfg(test)]
mod tests {
    use std::ffi::CString;
    use std::path::Path;

    use clockwork_rhi::test_support::unissued_program;
    use clockwork_rhi::{RhiError, ShaderStage};

    use super::*;
    use crate::SerialPool;
    use crate::fake_resources::FakeResources;

    /// The techniques in `tests/techniques/`, with their shaders.
    fn assets() -> Assets {
        Assets::new(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests")
                .join("techniques"),
        )
    }

    /// Loads the technique `file`, from [`assets`], with fake resources.
    fn load(file: &str) -> (Arc<FakeResources>, Result<Technique, TechniqueError>) {
        load_with(file, FakeResources::new())
    }

    /// Loads the technique `file`, from [`assets`], with `fake`, which a
    /// test can set to fail.
    fn load_with(
        file: &str,
        fake: FakeResources,
    ) -> (Arc<FakeResources>, Result<Technique, TechniqueError>) {
        let fake = Arc::new(fake);
        let resources: Arc<dyn GpuResources> = fake.clone();
        let path = AssetPath::new(file).expect("the fixture's path is valid");
        let loaded = Technique::load(&path, &assets(), &resources, &SerialPool);
        (fake, loaded)
    }

    /// The errors of a technique that fails to load, as `TechniqueError`
    /// writes them, with the fixture `file`'s full path as `$file`.
    fn errors(file: &str) -> String {
        let (fake, loaded) = load(file);
        assert!(fake.programs().is_empty(), "no program is created");
        let error = loaded.expect_err("it fails to load");
        assert!(matches!(error, TechniqueError::Invalid(_)), "{error:?}");
        let shown = assets().location(&AssetPath::new(file).expect("the path is valid"));
        error.to_string().replace(&shown, "$file")
    }

    /// A technique is labelled with its file's name, and its programs are
    /// compiled and created with their names and entry points.
    #[test]
    fn a_technique_loads() {
        let (fake, loaded) = load("tint.toml");
        let technique = loaded.expect("it loads");
        assert_eq!(technique.desc().label(), "tint");
        assert_eq!(
            technique.programs(),
            [("tint".to_owned(), unissued_program(0))]
        );
        let entry_point = |name: &str| CString::new(name).unwrap();
        assert_eq!(
            fake.programs(),
            [(
                unissued_program(0),
                "tint".to_owned(),
                vec![
                    (ShaderStage::Vertex, entry_point("vertexMain")),
                    (ShaderStage::Fragment, entry_point("fragmentMain")),
                ],
            )]
        );
    }

    /// A fullscreen pass whose program's push data doesn't match its
    /// bindings fails to load, naming the field, at the pass's program, and
    /// no program is created (design 0003, R14).
    #[test]
    fn mismatched_push_data_is_reported() {
        assert_eq!(
            errors("mismatched_push_data.toml"),
            "$file:9:11: pass \"tint\"'s binding 1, a `float`, is 4 bytes at offset 0 of its \
             push data, but field \"colour\" of program \"tint\"'s is 16 bytes at offset 0"
        );
    }

    /// A pass whose push data doesn't match is found by its place in the
    /// file, not its name, so of two passes named alike, the error is at
    /// the one that doesn't match. Checking the graph rejects the names
    /// later, but loading fails first.
    #[test]
    fn mismatched_push_data_is_reported_at_its_pass() {
        assert_eq!(
            errors("same_names.toml"),
            "$file:19:11: pass \"tint\"'s binding 1, a `float`, is 4 bytes at offset 0 of its \
             push data, but field \"colour\" of program \"tint\"'s is 16 bytes at offset 0"
        );
    }

    /// Every mistake in a file is reported, each on its own line at its
    /// place.
    #[test]
    fn mistakes_in_the_file_are_reported() {
        assert_eq!(
            errors("mistakes.toml"),
            "$file:7:10: \"lineer\" isn't a filter: one of nearest, linear\n\
             $file:13:11: pass \"tint\" uses program \"tnit\", which the file doesn't declare"
        );
    }

    /// A program that doesn't compile is reported at its name in
    /// `[programs]`.
    #[test]
    fn programs_that_fail_are_reported() {
        let error = errors("misspelled_entry_point.toml");
        assert!(
            error.starts_with("$file:1:11: program \"tint\": "),
            "{error}"
        );
        assert!(
            error.ends_with(
                "fill_colour.slang has no fragment entry point \"fragmentMian\": its entry points are \
                 \"vertexMain\" (vertex), \"fragmentMain\" (fragment)"
            ),
            "{error}"
        );
    }

    /// A file that can't be read is reported with where it was looked for,
    /// and why.
    #[test]
    fn a_missing_file_is_reported() {
        let error = errors("missing.toml");
        assert!(error.starts_with("can't read $file: "), "{error}");
    }

    /// A program whose source isn't spelled as its file is, in case, is
    /// reported at its name in `[programs]` on Windows and Linux, before any
    /// program is compiled.
    #[cfg(any(windows, target_os = "linux"))]
    #[test]
    fn a_misspelt_shader_is_reported() {
        let error = errors("misspelt_shader.toml");
        assert!(
            error.starts_with("$file:4:11: program \"tint\": can't read "),
            "{error}"
        );
    }

    /// A program the RHI fails to create fails the load with the RHI's
    /// error, once the programs created before it are destroyed.
    #[test]
    fn a_program_that_isnt_created_destroys_those_before_it() {
        let fake = FakeResources::new();
        fake.fail_programs_after(1);
        let (fake, loaded) = load_with("two_programs.toml", fake);
        let error = loaded.expect_err("the second program isn't created");
        assert!(
            matches!(&error, TechniqueError::Rhi(RhiError::OutOfDeviceMemory { label }) if label == "again"),
            "{error:?}"
        );
        assert_eq!(fake.programs().len(), 1);
        assert_eq!(fake.destroyed_programs(), [unissued_program(0)]);
    }

    /// A sampler the RHI fails to create fails the load with the RHI's
    /// error, once every program is destroyed.
    #[test]
    fn a_sampler_that_isnt_created_destroys_the_programs() {
        let fake = FakeResources::new();
        fake.fail_samplers_after(0);
        let (fake, loaded) = load_with("two_programs.toml", fake);
        let error = loaded.expect_err("the sampler isn't created");
        assert!(
            matches!(&error, TechniqueError::Rhi(RhiError::DescriptorHeapFull { label, .. }) if label == "linear"),
            "{error:?}"
        );
        assert!(fake.samplers().is_empty());
        assert_eq!(
            fake.destroyed_programs(),
            [unissued_program(0), unissued_program(1)]
        );
    }
}
