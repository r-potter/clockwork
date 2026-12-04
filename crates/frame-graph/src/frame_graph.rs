//! `FrameGraph`: compiles plans, owns what they create, and executes them
//! (design 0003, "Executing", "Ownership and lifetimes").

mod execute;

use std::sync::Arc;

use clockwork_rhi::{GpuResources, GpuTimepoint, Queue, QueueKind};

use self::execute::Recording;
pub use self::execute::{FinalBatch, Frame, Resource};
#[cfg(test)]
use crate::ExecuteError;
use crate::plans::Plans;
#[cfg(test)]
use crate::plans::PreparedPlan;
use crate::timings::{FrameTimings, PassTimings};
use crate::units::UNIT_COMMANDS;
use crate::{CompileInputs, OutputDesc, QueueLayout, Schedule, Technique};

/// Compiles plans, owns what they create, and executes them.
///
/// It holds the running technique, and compiles a plan for it when the
/// technique, the output or the schedule changes, keeping persistent
/// resources whose description is unchanged.
#[derive(Debug)]
pub struct FrameGraph {
    /// Its name, in messages and debug tools.
    label: String,
    /// Each kind's queue, in [`QueueKind::ALL`]'s order.
    queues: [Arc<dyn Queue>; 3],
    /// The running technique, if one has been set.
    technique: Option<Technique>,
    /// How many techniques have been set, which numbers the running one, so
    /// a plan can tell whether it was compiled from it.
    generation: u64,
    /// How passes are scheduled.
    schedule: Schedule,
    /// The current plan, and the resources created for it.
    plans: Plans,
    /// What creates and destroys resources, and looks up their indices and
    /// addresses.
    resources: Arc<dyn GpuResources>,
    /// What recording each frame reuses.
    recording: Recording,
    /// Frames whose timings are yet to be collected, and the latest
    /// collected.
    timings: FrameTimings,
    /// How many commands a translation unit holds before it's closed.
    unit_commands: usize,
}

impl FrameGraph {
    /// A frame graph named `label`, with no technique, that creates its
    /// resources through `resources`, and runs passes of each kind on
    /// `queues`, in [`QueueKind::ALL`]'s order, as
    /// [`RenderHardwareInterface::queue`] gives them.
    ///
    /// [`RenderHardwareInterface::queue`]: clockwork_rhi::RenderHardwareInterface::queue
    pub fn new(resources: Arc<dyn GpuResources>, queues: [Arc<dyn Queue>; 3], label: &str) -> Self {
        Self {
            label: label.to_owned(),
            queues,
            technique: None,
            generation: 0,
            schedule: Schedule::default(),
            plans: Plans::new(Arc::clone(&resources)),
            resources,
            recording: Recording::new(label),
            timings: FrameTimings::default(),
            unit_commands: UNIT_COMMANDS,
        }
    }

    /// Its name.
    pub fn label(&self) -> &str {
        &self.label
    }

    /// Replaces the running technique. The next frame compiles a plan for
    /// it. The old technique is dropped, which destroys its programs and
    /// samplers once frames in flight have finished with them.
    pub fn set_technique(&mut self, technique: Technique) {
        self.technique = Some(technique);
        self.generation += 1;
    }

    /// Tells the graph that the last frame's final batch, the one
    /// [`execute`](Self::execute) returned, was submitted or presented,
    /// reaching `timepoint`, so its passes' timings can be collected once
    /// it's reached. A frame that isn't reported has no timings.
    pub fn submitted(&mut self, timepoint: GpuTimepoint) {
        self.timings.submitted(timepoint);
    }

    /// The GPU time of each pass in the most recent frame whose timings have
    /// been collected, or `None` before any. Each
    /// [`execute`](Self::execute) collects those of earlier frames whose
    /// submissions have completed and were reported with
    /// [`submitted`](Self::submitted).
    pub fn timings(&self) -> Option<&PassTimings> {
        self.timings.latest()
    }

    /// Sets how passes are scheduled. The next frame compiles again if it
    /// changed.
    pub fn set_schedule(&mut self, schedule: Schedule) {
        self.schedule = schedule;
    }

    /// The queue each kind of pass runs on.
    fn queue_layout(&self) -> QueueLayout {
        let [graphics, compute, transfer] = &self.queues;
        QueueLayout {
            graphics: graphics.id(),
            compute: compute.id(),
            transfer: transfer.id(),
        }
    }

    /// Sets how many commands a translation unit holds before it's closed:
    /// 1 puts each list in a unit of its own, and `usize::MAX` each batch in
    /// one, as the tests that render each way ask for.
    #[cfg(test)]
    pub(crate) fn set_unit_commands(&mut self, unit_commands: usize) {
        self.unit_commands = unit_commands;
    }

    /// What a plan for a frame rendering to `output` is compiled for.
    fn compile_inputs(&self, output: &OutputDesc) -> CompileInputs {
        CompileInputs {
            output: *output,
            queues: self.queue_layout(),
            schedule: self.schedule,
        }
    }

    /// The plan for a frame rendering to `output`, with its resources,
    /// compiled first if the technique, the output, the queues or the
    /// schedule changed, as [`execute`](Self::execute) prepares it.
    ///
    /// # Errors
    ///
    /// Returns the compile errors if the technique's graph doesn't compile,
    /// or the RHI's error if a resource can't be created.
    ///
    /// # Panics
    ///
    /// Panics if no technique has been set.
    #[cfg(test)]
    fn prepare(&mut self, output: &OutputDesc) -> Result<PreparedPlan<'_>, ExecuteError> {
        let inputs = self.compile_inputs(output);
        let technique = running(self.technique.as_ref(), &self.label);
        self.plans.prepare(technique, self.generation, &inputs)
    }
}

/// The running technique, `technique`, of the frame graph `label`.
///
/// # Panics
///
/// Panics if no technique has been set.
fn running<'a>(technique: Option<&'a Technique>, label: &str) -> &'a Technique {
    technique.unwrap_or_else(|| panic!("frame graph \"{label}\" has no technique to execute"))
}

/// [`QueueKind::ALL`]'s order is the order [`FrameGraph::new`] takes queues
/// in, and [`FrameGraph::queue_layout`] reads them in.
const _: () = assert!(matches!(
    QueueKind::ALL,
    [QueueKind::Graphics, QueueKind::Compute, QueueKind::Transfer]
));

#[cfg(test)]
mod tests {
    use clockwork_rhi::{Access, Format, QueueId};

    use super::*;
    use crate::fake_resources::{FakeQueue, FakeResources};
    use crate::validate::test_support::inputs;
    use crate::{GraphDesc, TextureSize, TransientTexture};

    /// A frame graph over a fake, with graphics, compute and transfer
    /// queues numbered 0, 1 and 2, and the fake.
    fn frame_graph() -> (Arc<FakeResources>, FrameGraph) {
        let fake = Arc::new(FakeResources::new());
        let resources: Arc<dyn GpuResources> = fake.clone();
        let queues = QueueKind::ALL.map(|kind| {
            let queue: Arc<dyn Queue> = Arc::new(FakeQueue::new(kind as u32, kind));
            queue
        });
        (fake, FrameGraph::new(resources, queues, "graph"))
    }

    /// A technique whose graph copies to a transient texture named `name`,
    /// then from it to the output.
    fn technique(fake: &Arc<FakeResources>, name: &str) -> Technique {
        let mut graph = GraphDesc::new("copies");
        let texture = graph.transient_texture(
            name,
            TransientTexture::new(Format::Rgba16Float, TextureSize::Output { scale: 1.0 }),
        );
        graph
            .transfer_pass("fill", "fill")
            .write(texture, Access::CopyWrite);
        let output = graph.output();
        graph
            .transfer_pass("show", "show")
            .read(texture, Access::CopyRead)
            .write(output, Access::CopyWrite);
        let resources: Arc<dyn GpuResources> = fake.clone();
        Technique::new(graph, Vec::new(), &resources).unwrap()
    }

    /// A plan is compiled for each kind's queue, as given.
    #[test]
    fn plans_are_compiled_for_the_queues_given() {
        let (fake, mut graph) = frame_graph();
        graph.set_technique(technique(&fake, "copy"));
        let output = inputs().output;
        let plan = graph.prepare(&output).unwrap().plan;

        assert_eq!(
            plan.batches
                .iter()
                .map(|batch| batch.queue)
                .collect::<Vec<_>>(),
            [QueueId::new(0)]
        );
        assert_eq!(
            graph.queue_layout(),
            QueueLayout {
                graphics: QueueId::new(0),
                compute: QueueId::new(1),
                transfer: QueueId::new(2),
            }
        );
    }

    /// Setting a technique compiles a plan for it in the next frame,
    /// creating its resources and destroying the old plan's, even if its
    /// description equals the old one's.
    #[test]
    fn a_new_technique_is_compiled() {
        let (fake, mut graph) = frame_graph();
        let output = inputs().output;
        graph.set_technique(technique(&fake, "first"));
        graph.prepare(&output).unwrap();
        graph.prepare(&output).unwrap();
        assert_eq!(fake.textures().len(), 1);

        graph.set_technique(technique(&fake, "first"));
        graph.prepare(&output).unwrap();
        assert_eq!(fake.textures().len(), 2);
        assert_eq!(fake.destroyed_textures().len(), 1);
    }

    /// Preparing a frame with no technique panics, naming the graph.
    #[test]
    #[should_panic(expected = "frame graph \"graph\" has no technique to execute")]
    fn a_frame_needs_a_technique() {
        let (_, mut graph) = frame_graph();
        let _ = graph.prepare(&inputs().output);
    }
}
