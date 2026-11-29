//! The GPU time of each pass (design 0003, "Executing", step 7, R11).
//!
//! Every pass is a timing scope named for it. Once a frame's submissions
//! have completed, their timings are taken from their queues, and each
//! outermost scope, which is a pass's own, becomes the pass's time. A
//! command buffer translated from several passes' lists reports each
//! pass's scope separately, so coalescing doesn't merge passes' times.
//! Recorders' own scopes nest inside their passes', so they're left out.
//!
//! The graph submits every batch of a frame but the last, which the caller
//! presents or submits, so the caller tells the graph that submission's
//! timepoint with [`FrameGraph::submitted`](crate::FrameGraph::submitted).
//! Until it does, the frame's timings aren't collected.

use std::collections::VecDeque;
use std::mem;
use std::sync::Arc;
use std::time::Duration;

use clockwork_rhi::{GpuTimepoint, Queue, RhiResult, SubmissionTimings};

/// How many submitted frames' timings are kept waiting for their
/// submissions to complete. A caller that waits for frames a few behind
/// collects each long before this, and a caller that stops reporting its
/// submissions doesn't grow the queue without bound.
const PENDING_FRAMES: usize = 8;

/// The GPU time of each pass of a frame, in the order they ran.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PassTimings {
    /// Each pass's time.
    passes: Vec<PassTiming>,
}

/// One pass's GPU time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PassTiming {
    /// The pass's name, with its mip for a repetition of a repeated pass.
    pub pass: String,
    /// The GPU time from the start of the pass to its end, or `None` if its
    /// queue can't write timestamps.
    pub duration: Option<Duration>,
}

impl PassTimings {
    /// Each pass's time, in the order the passes ran.
    pub fn passes(&self) -> &[PassTiming] {
        &self.passes
    }

    /// The GPU time of the pass named `pass`, or `None` if no pass of that
    /// name ran, or its queue can't write timestamps.
    pub fn duration(&self, pass: &str) -> Option<Duration> {
        self.passes
            .iter()
            .find(|timing| timing.pass == pass)
            .and_then(|timing| timing.duration)
    }

    /// Replaces these timings with the passes' times in `submissions`, a
    /// frame's, which it empties, in the order they were submitted: each
    /// command buffer's outermost scopes, which are the passes'. The
    /// scopes' labels are moved, and the list's memory kept.
    pub(crate) fn fill(&mut self, submissions: &mut Vec<SubmissionTimings>) {
        self.passes.clear();
        self.passes.extend(
            submissions
                .drain(..)
                .flat_map(|submission| submission.command_buffers)
                .flat_map(|command_buffer| command_buffer.scopes)
                .filter(|scope| scope.depth == 0)
                .map(|scope| PassTiming {
                    pass: scope.label,
                    duration: scope.duration,
                }),
        );
    }
}

/// The frames whose timings are yet to be collected, and the latest
/// collected.
#[derive(Debug, Default)]
pub(crate) struct FrameTimings {
    /// The timepoints of the batches the graph submitted for the latest
    /// frame, waiting for the caller to report the last batch's.
    awaiting: Option<Vec<GpuTimepoint>>,
    /// Frames whose every submission is known, oldest first, each the
    /// timepoints of its submissions.
    pending: VecDeque<Vec<GpuTimepoint>>,
    /// The most recent frame whose timings have been collected.
    latest: Option<PassTimings>,
    /// The timings `collect` fills before they replace `latest`, which
    /// then become these, so the two lists' memory is kept.
    next: PassTimings,
    /// The submissions' timings `collect` takes, kept for their memory.
    submissions: Vec<SubmissionTimings>,
}

impl FrameTimings {
    /// Notes that a frame is starting, so a frame before it whose last
    /// submission wasn't reported is forgotten, and a report can only be
    /// of the frame that starts now, once it's executed.
    pub(crate) fn starting(&mut self) {
        self.awaiting = None;
    }

    /// Notes a frame executed, whose batches but the last the graph
    /// submitted, reaching `submitted`.
    pub(crate) fn executed(&mut self, submitted: Vec<GpuTimepoint>) {
        self.awaiting = Some(submitted);
    }

    /// Notes that the last executed frame's last batch was submitted,
    /// reaching `timepoint`, so its timings can be collected once it's
    /// reached. Does nothing if that frame was reported already.
    pub(crate) fn submitted(&mut self, timepoint: GpuTimepoint) {
        if let Some(mut timepoints) = self.awaiting.take() {
            timepoints.push(timepoint);
            if self.pending.len() == PENDING_FRAMES {
                self.pending.pop_front();
            }
            self.pending.push_back(timepoints);
        }
    }

    /// Takes the timings of each pending frame, oldest first, whose
    /// submissions have all completed on `queues`, keeping the latest. A
    /// frame whose timings come back empty, because its queue discarded
    /// them, as it does when more than 64 completed submissions with
    /// timings go untaken, leaves the latest as it was.
    ///
    /// # Errors
    ///
    /// Returns an error if a queue's timeline or results can't be read.
    ///
    /// # Panics
    ///
    /// Panics if a timepoint isn't on one of `queues`.
    pub(crate) fn collect(&mut self, queues: &[Arc<dyn Queue>; 3]) -> RhiResult<()> {
        let queue = |timepoint: GpuTimepoint| {
            queues
                .iter()
                .find(|queue| queue.id() == timepoint.queue())
                .expect("every timepoint is on one of the graph's queues")
        };
        while let Some(timepoints) = self.pending.front() {
            for &timepoint in timepoints {
                if !queue(timepoint).is_complete(timepoint)? {
                    return Ok(());
                }
            }
            self.submissions.clear();
            for &timepoint in timepoints {
                if let Some(timings) = queue(timepoint).take_timings(timepoint)? {
                    self.submissions.push(timings);
                }
            }
            self.next.fill(&mut self.submissions);
            if !self.next.passes.is_empty() {
                let previous = self.latest.replace(mem::take(&mut self.next));
                self.next = previous.unwrap_or_default();
            }
            self.pending.pop_front();
        }
        Ok(())
    }

    /// The most recent frame whose timings have been collected.
    pub(crate) fn latest(&self) -> Option<&PassTimings> {
        self.latest.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use clockwork_rhi::test_support::unissued_timepoint;
    use clockwork_rhi::{CommandBufferTimings, Timing};

    use super::*;

    /// A scope's timing.
    fn timing(label: &str, depth: u32, micros: Option<u64>) -> Timing {
        Timing {
            label: label.to_owned(),
            depth,
            duration: micros.map(Duration::from_micros),
        }
    }

    /// A frame's report is of the frame just executed: one that wasn't
    /// reported is forgotten once the next starts, so a later report
    /// can't complete it, and a frame is reported once.
    #[test]
    fn reports_complete_only_the_frame_just_executed() {
        let mut timings = FrameTimings::default();
        timings.starting();
        timings.executed(Vec::new());
        timings.starting();
        timings.submitted(unissued_timepoint(1));
        assert!(
            timings.pending.is_empty(),
            "the unreported frame is forgotten"
        );

        timings.executed(Vec::new());
        timings.submitted(unissued_timepoint(2));
        timings.submitted(unissued_timepoint(3));
        assert_eq!(
            timings.pending,
            [vec![unissued_timepoint(2)]],
            "a frame is reported once"
        );
    }

    /// Each command buffer's outermost scopes are the passes', in
    /// submission order, including several passes coalesced into one
    /// command buffer, and recorders' nested scopes are left out.
    #[test]
    fn passes_are_the_outermost_scopes() {
        let mut submissions = vec![
            SubmissionTimings {
                command_buffers: vec![CommandBufferTimings {
                    label: "shadows + scene".to_owned(),
                    scopes: vec![
                        timing("shadows", 0, Some(10)),
                        timing("scene", 0, Some(30)),
                        timing("opaque", 1, Some(20)),
                    ],
                }],
            },
            SubmissionTimings {
                command_buffers: vec![CommandBufferTimings {
                    label: "tone map".to_owned(),
                    scopes: vec![timing("tone map", 0, None)],
                }],
            },
        ];

        let mut timings = PassTimings::default();
        timings.fill(&mut submissions);
        assert!(submissions.is_empty(), "the submissions are taken");
        let passes: Vec<_> = timings
            .passes()
            .iter()
            .map(|timing| (timing.pass.as_str(), timing.duration))
            .collect();
        assert_eq!(
            passes,
            [
                ("shadows", Some(Duration::from_micros(10))),
                ("scene", Some(Duration::from_micros(30))),
                ("tone map", None),
            ]
        );
        assert_eq!(timings.duration("scene"), Some(Duration::from_micros(30)));
        assert_eq!(timings.duration("opaque"), None);
        assert_eq!(timings.duration("tone map"), None);
    }
}
