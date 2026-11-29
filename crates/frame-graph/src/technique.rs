//! A technique: a frame graph's description, with the programs and samplers
//! it needs (design 0003, "Techniques").
//!
//! A technique file will be loaded into one, in `graph-techniques`. Until
//! then, and for tests after, one is built in Rust from a description and
//! programs the caller created.

use std::sync::Arc;

use clockwork_rhi::{GpuResources, Program, RhiResult, Sampler, SamplerDesc};

use crate::GraphDesc;
use crate::pass::{ComputeRecorder, PassKind};

/// A frame graph's description, with the programs its passes and recorders
/// use, and the samplers it declares.
///
/// It owns its programs and samplers, and destroys them when it's dropped,
/// through the RHI's deferred destruction, so frames in flight that use them
/// finish first.
#[derive(Debug)]
pub struct Technique {
    /// What it renders.
    desc: GraphDesc,
    /// Its programs, by name.
    programs: Vec<(String, Program)>,
    /// The description's samplers, indexed by
    /// [`SamplerId`](crate::SamplerId).
    samplers: Vec<Sampler>,
    /// What created its programs and samplers, and destroys them.
    resources: Arc<dyn GpuResources>,
}

impl Technique {
    /// A technique that renders `desc` with `programs`, which it now owns,
    /// creating the samplers `desc` declares. Its programs are the ones the
    /// graph's fullscreen and compute passes name, and any its recorders look
    /// up by name.
    ///
    /// # Errors
    ///
    /// Returns an error if a sampler can't be created. The programs, and
    /// the samplers created before it, are destroyed.
    ///
    /// # Panics
    ///
    /// Panics if two programs have the same name, or a pass the graph
    /// records names a program that isn't among them. The programs are
    /// destroyed as the panic unwinds.
    pub fn new(
        desc: GraphDesc,
        programs: Vec<(String, Program)>,
        resources: &Arc<dyn GpuResources>,
    ) -> RhiResult<Self> {
        let mut technique = Self {
            samplers: Vec::with_capacity(desc.samplers.len()),
            desc,
            programs,
            resources: Arc::clone(resources),
        };
        // Checked once `technique` owns the programs, so a panic drops it,
        // which destroys them.
        check_programs(&technique.desc, &technique.programs);
        for sampler in &technique.desc.samplers {
            // Dropping `technique` on an error destroys what it has so far.
            let created = technique.resources.create_sampler(&SamplerDesc {
                label: &sampler.name,
                mag_filter: sampler.settings.mag_filter,
                min_filter: sampler.settings.min_filter,
                mip_filter: sampler.settings.mip_filter,
                address_modes: sampler.settings.address_modes,
            })?;
            technique.samplers.push(created);
        }
        Ok(technique)
    }

    /// What it renders.
    pub fn desc(&self) -> &GraphDesc {
        &self.desc
    }

    /// Its programs, by name.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "`FrameGraph::execute`, later in `graph-execute`, gives them to passes"
        )
    )]
    pub(crate) fn programs(&self) -> &[(String, Program)] {
        &self.programs
    }

    /// Its samplers, indexed by [`SamplerId`](crate::SamplerId).
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "`FrameGraph::execute`, later in `graph-execute`, gives them to passes"
        )
    )]
    pub(crate) fn samplers(&self) -> &[Sampler] {
        &self.samplers
    }
}

impl Drop for Technique {
    fn drop(&mut self) {
        for &(_, program) in &self.programs {
            self.resources.destroy_program(program);
        }
        for &sampler in &self.samplers {
            self.resources.destroy_sampler(sampler);
        }
    }
}

/// Checks that `programs` have different names, and include every program
/// a pass in `desc` that the graph records names.
///
/// # Panics
///
/// Panics if they don't, naming the program, and the pass that names it.
fn check_programs(desc: &GraphDesc, programs: &[(String, Program)]) {
    for (index, (name, _)) in programs.iter().enumerate() {
        assert!(
            !programs[..index].iter().any(|(other, _)| other == name),
            "the technique \"{}\" has two programs named \"{name}\"",
            desc.label()
        );
    }
    for pass in &desc.passes {
        let (verb, program) = match &pass.kind {
            PassKind::Fullscreen { program } => ("draws with", program),
            PassKind::Compute(ComputeRecorder::Dispatch(program)) => ("dispatches", program),
            PassKind::Raster { .. }
            | PassKind::Compute(ComputeRecorder::Recorder(_))
            | PassKind::Transfer { .. } => continue,
        };
        assert!(
            programs.iter().any(|(name, _)| name == program),
            "pass \"{}\" {verb} the program \"{program}\", which the technique \"{}\" doesn't have",
            pass.name,
            desc.label()
        );
    }
}

#[cfg(test)]
mod tests {
    use std::panic::{self, AssertUnwindSafe};

    use clockwork_rhi::test_support::{unissued_program, unissued_sampler};
    use clockwork_rhi::{Access, AddressMode, Filter, Format, RhiError};

    use super::*;
    use crate::fake_resources::FakeResources;
    use crate::{Attachment, SamplerSettings, TextureSize, TransientTexture};

    /// A clamped, linearly filtered sampler's settings.
    const LINEAR: SamplerSettings = SamplerSettings::new(Filter::Linear, AddressMode::ClampToEdge);

    /// A repeating, nearest-filtered sampler's settings.
    const NEAREST: SamplerSettings = SamplerSettings::new(Filter::Nearest, AddressMode::Repeat);

    /// A graph with the samplers "linear" and "nearest", a compute pass that
    /// dispatches "blur", and a fullscreen pass that draws with "tone map".
    fn graph() -> GraphDesc {
        let mut graph = GraphDesc::new("bloom");
        graph.sampler("linear", LINEAR);
        graph.sampler("nearest", NEAREST);
        let scene = graph.transient_texture(
            "scene",
            TransientTexture::new(Format::Rgba16Float, TextureSize::Output { scale: 1.0 }),
        );
        graph
            .compute_pass("blur", ComputeRecorder::dispatch("blur"))
            .bind(scene, Access::ComputeShaderWrite);
        let output = graph.output();
        graph
            .fullscreen_pass("tone map", "tone map")
            .colour(output, Attachment::Discard)
            .bind(scene, Access::FragmentShaderSampledRead);
        graph
    }

    /// The programs [`graph`] names, and one more, for a recorder.
    fn programs() -> Vec<(String, Program)> {
        vec![
            ("tone map".to_owned(), unissued_program(0)),
            ("blur".to_owned(), unissued_program(1)),
            ("debug lines".to_owned(), unissued_program(2)),
        ]
    }

    /// The message `f` panics with.
    fn panic_message(f: impl FnOnce()) -> String {
        let panic = panic::catch_unwind(AssertUnwindSafe(f)).expect_err("it should panic");
        panic.downcast_ref::<String>().unwrap().clone()
    }

    /// Checks that `programs` panic as `expected` when given to a technique
    /// that renders [`graph`], and are destroyed as the panic unwinds.
    fn assert_new_panics(programs: Vec<(String, Program)>, expected: &str) {
        let (fake, resources) = fake();
        let given: Vec<Program> = programs.iter().map(|&(_, program)| program).collect();
        let message = panic_message(|| {
            let _ = Technique::new(graph(), programs, &resources);
        });
        assert_eq!(message, expected);
        assert_eq!(fake.destroyed_programs(), given);
        assert!(fake.samplers().is_empty());
    }

    /// A fake, and the same fake as the RHI's resources.
    fn fake() -> (Arc<FakeResources>, Arc<dyn GpuResources>) {
        let fake = Arc::new(FakeResources::new());
        let resources: Arc<dyn GpuResources> = fake.clone();
        (fake, resources)
    }

    /// A technique creates each sampler its description declares, in order,
    /// labelled with its name, and keeps every program it's given, including
    /// ones no pass names.
    #[test]
    fn samplers_are_created_and_programs_kept() {
        let (fake, resources) = fake();
        let technique = Technique::new(graph(), programs(), &resources).unwrap();

        assert_eq!(
            fake.samplers(),
            [
                (unissued_sampler(0), "linear".to_owned(), LINEAR),
                (unissued_sampler(1), "nearest".to_owned(), NEAREST),
            ]
        );
        assert_eq!(
            technique.samplers(),
            [unissued_sampler(0), unissued_sampler(1)]
        );
        assert_eq!(technique.programs(), programs());
        assert_eq!(technique.desc(), &graph());
    }

    /// Dropping a technique destroys each of its programs and samplers once.
    #[test]
    fn dropping_destroys_programs_and_samplers() {
        let (fake, resources) = fake();
        let technique = Technique::new(graph(), programs(), &resources).unwrap();
        assert!(fake.destroyed_programs().is_empty());
        assert!(fake.destroyed_samplers().is_empty());

        drop(technique);
        assert_eq!(
            fake.destroyed_programs(),
            [
                unissued_program(0),
                unissued_program(1),
                unissued_program(2)
            ]
        );
        assert_eq!(
            fake.destroyed_samplers(),
            [unissued_sampler(0), unissued_sampler(1)]
        );
    }

    /// When a sampler can't be created, the error is returned, and the
    /// programs, and the samplers created before it, are destroyed.
    #[test]
    fn a_failed_sampler_destroys_what_was_made() {
        let (fake, resources) = fake();
        fake.fail_samplers_after(1);

        let error = Technique::new(graph(), programs(), &resources).unwrap_err();
        assert!(
            matches!(&error, RhiError::DescriptorHeapFull { label, .. } if label == "nearest"),
            "{error:?}"
        );
        assert_eq!(
            fake.destroyed_programs(),
            [
                unissued_program(0),
                unissued_program(1),
                unissued_program(2)
            ]
        );
        assert_eq!(fake.destroyed_samplers(), [unissued_sampler(0)]);
    }

    /// A technique with no programs or samplers creates and destroys
    /// nothing.
    #[test]
    fn a_technique_can_have_nothing_to_own() {
        let (fake, resources) = fake();
        drop(Technique::new(GraphDesc::new("empty"), Vec::new(), &resources).unwrap());
        assert!(fake.samplers().is_empty());
        assert!(fake.destroyed_programs().is_empty());
        assert!(fake.destroyed_samplers().is_empty());
    }

    /// A fullscreen pass whose program isn't given panics, naming the pass,
    /// and the programs that were given are destroyed.
    #[test]
    fn a_missing_fullscreen_program_panics() {
        let mut programs = programs();
        programs.retain(|(name, _)| name != "tone map");
        assert_new_panics(
            programs,
            "pass \"tone map\" draws with the program \"tone map\", which the technique \"bloom\" \
             doesn't have",
        );
    }

    /// A compute pass the graph dispatches whose program isn't given panics,
    /// naming the pass, and the programs that were given are destroyed.
    #[test]
    fn a_missing_compute_program_panics() {
        let mut programs = programs();
        programs.retain(|(name, _)| name != "blur");
        assert_new_panics(
            programs,
            "pass \"blur\" dispatches the program \"blur\", which the technique \"bloom\" doesn't \
             have",
        );
    }

    /// Two programs with the same name panic, and every program given is
    /// destroyed.
    #[test]
    fn programs_with_one_name_panic() {
        let mut programs = programs();
        programs.push(("blur".to_owned(), unissued_program(3)));
        assert_new_panics(
            programs,
            "the technique \"bloom\" has two programs named \"blur\"",
        );
    }

    /// A technique can be sent to and shared with other threads.
    #[test]
    fn techniques_are_send_and_sync() {
        /// Compiles only if `T` is `Send` and `Sync`.
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Technique>();
    }
}
