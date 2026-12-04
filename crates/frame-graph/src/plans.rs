//! The plan `FrameGraph` runs, compiled again only when something it was
//! compiled from changes (design 0003, "Executing", R17).
//!
//! A plan depends on the technique and the [`CompileInputs`]: the output's
//! format, size and accesses, the queues, and the schedule. Each frame
//! compares them with what the current plan was compiled from, which costs
//! a comparison, and compiles only if one changed, logging why at `DEBUG`.
//! Compiling also creates the resources the new plan needs, keeping
//! persistent ones, through [`LiveResources`].
//!
//! If compiling or creating fails, the frame isn't executed, and the next
//! frame tries again, since what it's compiled from still differs. No
//! frame runs until one succeeds. The old plan's resources are kept
//! meanwhile, so persistent ones keep their contents, but the old plan
//! isn't run: after `set_technique`, the technique it was compiled from,
//! and the programs its passes use, are gone.

use std::fmt;
use std::sync::Arc;

use clockwork_rhi::GpuResources;
use tracing::debug;

use crate::live::LiveResources;
use crate::resources::created;
use crate::{CompileInputs, ExecuteError, Plan, Technique, compile};

/// The current plan, what it was compiled from, and the resources created
/// for it.
#[derive(Debug)]
pub(crate) struct Plans {
    /// The current plan, and what it was compiled from, or `None` before
    /// the first.
    current: Option<Compiled>,
    /// The resources created for the current plan.
    live: LiveResources,
    /// How many plans have been compiled, which numbers the current one.
    compiled: u64,
}

/// The plan for a frame, and the resources created for it.
#[derive(Debug)]
pub(crate) struct PreparedPlan<'a> {
    /// The plan.
    pub(crate) plan: &'a Plan,
    /// The resources created for it.
    pub(crate) live: &'a mut LiveResources,
    /// How many plans had been compiled when it was, which changes only
    /// when it's replaced.
    pub(crate) number: u64,
}

/// A plan, and what it was compiled from.
#[derive(Debug)]
struct Compiled {
    /// Which technique it was compiled from, as [`Plans::prepare`] numbers
    /// them.
    technique: u64,
    /// The inputs it was compiled for.
    inputs: CompileInputs,
    /// The plan.
    plan: Plan,
}

/// Why a plan is compiled again.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RecompileReason {
    /// There's no plan yet.
    First,
    /// The technique was replaced.
    Technique,
    /// The output's format, size, or accesses before or after the frame
    /// changed.
    Output,
    /// The queues changed.
    Queues,
    /// The schedule changed.
    Schedule,
}

impl fmt::Display for RecompileReason {
    /// Writes why, as the end of a sentence.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::First => "there was no plan",
            Self::Technique => "the technique was replaced",
            Self::Output => "the output changed",
            Self::Queues => "the queues changed",
            Self::Schedule => "the schedule changed",
        })
    }
}

impl Plans {
    /// No plan yet, with its resources created and destroyed through
    /// `resources`.
    pub(crate) fn new(resources: Arc<dyn GpuResources>) -> Self {
        Self {
            current: None,
            live: LiveResources::new(resources),
            compiled: 0,
        }
    }

    /// The plan for `technique`, numbered `generation`, and `inputs`, with
    /// its resources, compiling it and creating them if either changed
    /// since the current plan was compiled.
    ///
    /// # Errors
    ///
    /// Returns the compile errors if the technique's graph doesn't compile
    /// for `inputs`, or the RHI's error if a resource can't be created. The
    /// old plan's resources are kept, for the next attempt.
    pub(crate) fn prepare(
        &mut self,
        technique: &Technique,
        generation: u64,
        inputs: &CompileInputs,
    ) -> Result<PreparedPlan<'_>, ExecuteError> {
        let current = self
            .current
            .as_ref()
            .map(|current| (current.technique, &current.inputs));
        if let Some(reason) = recompile(current, generation, inputs) {
            let desc = technique.desc();
            debug!(
                graph = desc.label(),
                "compiling frame graph \"{}\", since {reason}",
                desc.label()
            );
            let plan = compile(desc, inputs)?;
            self.live.update(&plan, &created(desc, &plan))?;
            self.current = Some(Compiled {
                technique: generation,
                inputs: inputs.clone(),
                plan,
            });
            self.compiled += 1;
        }
        Ok(PreparedPlan {
            plan: &self.current.as_ref().expect("a plan was compiled").plan,
            live: &mut self.live,
            number: self.compiled,
        })
    }
}

/// Why a plan for the technique numbered `technique` and `inputs` must be
/// compiled, when the current plan was compiled from `current`, or `None`
/// if it needn't be.
fn recompile(
    current: Option<(u64, &CompileInputs)>,
    technique: u64,
    inputs: &CompileInputs,
) -> Option<RecompileReason> {
    let Some((current_technique, current)) = current else {
        return Some(RecompileReason::First);
    };
    // Exhaustive, so a new input can't be left out.
    let CompileInputs {
        output,
        queues,
        schedule,
    } = inputs;
    if current_technique != technique {
        Some(RecompileReason::Technique)
    } else if current.output != *output {
        Some(RecompileReason::Output)
    } else if current.queues != *queues {
        Some(RecompileReason::Queues)
    } else if current.schedule != *schedule {
        Some(RecompileReason::Schedule)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use clockwork_rhi::test_support::unissued_texture;
    use clockwork_rhi::{Access, Extent2d, Extent3d, Format, QueueId};

    use super::*;
    use crate::fake_resources::FakeResources;
    use crate::validate::test_support::inputs;
    use crate::{GraphDesc, OutputDesc, QueueLayout, TextureSize, TransientTexture};

    /// [`inputs`] with an output `width` wide.
    fn inputs_of_width(width: u32) -> CompileInputs {
        let mut inputs = inputs();
        inputs.output.extent = Extent2d {
            width,
            ..inputs.output.extent
        };
        inputs
    }

    /// The first plan is always compiled.
    #[test]
    fn the_first_plan_is_compiled() {
        assert_eq!(recompile(None, 0, &inputs()), Some(RecompileReason::First));
    }

    /// Nothing is compiled while the technique and inputs are the same.
    #[test]
    fn the_same_inputs_need_no_compile() {
        assert_eq!(recompile(Some((3, &inputs())), 3, &inputs()), None);
    }

    /// A new technique, or a change to any input, compiles again, and says
    /// which.
    #[test]
    fn each_change_compiles_again() {
        let current = inputs();
        let current = Some((0, &current));
        assert_eq!(
            recompile(current, 1, &inputs()),
            Some(RecompileReason::Technique)
        );

        let outputs = [
            inputs_of_width(1280),
            CompileInputs {
                output: OutputDesc {
                    format: Format::Rgba8Unorm,
                    ..inputs().output
                },
                ..inputs()
            },
            CompileInputs {
                output: OutputDesc {
                    after: Access::FragmentShaderSampledRead.into(),
                    ..inputs().output
                },
                ..inputs()
            },
        ];
        for changed in &outputs {
            assert_eq!(
                recompile(current, 0, changed),
                Some(RecompileReason::Output)
            );
        }

        let queues = CompileInputs {
            queues: QueueLayout {
                transfer: QueueId::new(2),
                ..inputs().queues
            },
            ..inputs()
        };
        assert_eq!(
            recompile(current, 0, &queues),
            Some(RecompileReason::Queues)
        );
    }

    /// A graph with a transient texture half the output's size, which a
    /// pass writes and another reads, so it's created for each plan.
    fn graph() -> GraphDesc {
        let mut graph = GraphDesc::new("scaled");
        let half = graph.transient_texture(
            "half",
            TransientTexture::new(Format::Rgba16Float, TextureSize::Output { scale: 0.5 }),
        );
        graph
            .transfer_pass("fill", "fill")
            .write(half, Access::CopyWrite);
        let output = graph.output();
        graph
            .transfer_pass("show", "show")
            .read(half, Access::CopyRead)
            .write(output, Access::CopyWrite);
        graph
    }

    /// A fake, a technique that renders [`graph`] over it, and plans.
    fn plans() -> (Arc<FakeResources>, Technique, Plans) {
        let fake = Arc::new(FakeResources::new());
        let resources: Arc<dyn GpuResources> = fake.clone();
        let technique = Technique::new(graph(), Vec::new(), &resources).unwrap();
        (fake, technique, Plans::new(resources))
    }

    /// A plan is compiled, and its resources created, only when something
    /// it's compiled from changes, such as the output's size.
    #[test]
    fn plans_are_compiled_when_their_inputs_change() {
        let (fake, technique, mut plans) = plans();
        let first = plans
            .prepare(&technique, 0, &inputs())
            .unwrap()
            .plan
            .clone();
        assert_eq!(fake.textures().len(), 1);

        let same = plans.prepare(&technique, 0, &inputs()).unwrap();
        assert_eq!(*same.plan, first);
        assert_eq!(same.number, 1);
        assert_eq!(fake.textures().len(), 1);

        let resized = plans
            .prepare(&technique, 0, &inputs_of_width(1280))
            .unwrap();
        assert_ne!(*resized.plan, first);
        assert_eq!(resized.number, 2);
        assert_eq!(fake.textures().len(), 2);
        assert_eq!(fake.destroyed_textures(), [unissued_texture(0)]);
    }

    /// A graph that doesn't compile returns its errors, and keeps the
    /// current plan, so the next frame tries again.
    #[test]
    fn a_failed_compile_keeps_the_current_plan() {
        let (fake, technique, mut plans) = plans();
        let first = plans
            .prepare(&technique, 0, &inputs())
            .unwrap()
            .plan
            .clone();

        let mut broken = GraphDesc::new("broken");
        let missing = broken.transient_texture(
            "missing",
            TransientTexture::new(
                Format::Rgba16Float,
                TextureSize::Fixed(Extent3d::new_2d(4, 4)),
            ),
        );
        let output = broken.output();
        broken
            .transfer_pass("show", "show")
            .read(missing, Access::CopyRead)
            .write(output, Access::CopyWrite);
        let resources: Arc<dyn GpuResources> = fake.clone();
        let broken = Technique::new(broken, Vec::new(), &resources).unwrap();

        let error = plans.prepare(&broken, 1, &inputs()).unwrap_err();
        assert!(matches!(error, ExecuteError::Compile(_)), "{error:?}");
        assert!(fake.destroyed_textures().is_empty());
        assert_eq!(
            *plans.prepare(&technique, 0, &inputs()).unwrap().plan,
            first
        );
    }

    /// When a resource can't be created, the error is returned, and the
    /// current plan is kept.
    #[test]
    fn a_failed_create_keeps_the_current_plan() {
        let (fake, technique, mut plans) = plans();
        let first = plans
            .prepare(&technique, 0, &inputs())
            .unwrap()
            .plan
            .clone();
        fake.fail_resources_after(0);

        let error = plans
            .prepare(&technique, 0, &inputs_of_width(1280))
            .unwrap_err();
        assert!(matches!(error, ExecuteError::Rhi(_)), "{error:?}");
        assert_eq!(
            *plans.prepare(&technique, 0, &inputs()).unwrap().plan,
            first
        );
    }
}
