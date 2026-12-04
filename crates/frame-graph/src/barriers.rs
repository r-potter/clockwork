//! Barrier derivation, the seventh step of compiling (design 0003,
//! "Deriving barriers"): the barriers the scheduled passes need, recorded
//! before each group, and at the end of the frame.
//!
//! It walks the groups in the schedule's order, keeping each subresource's
//! state: the barriers into it this frame. Reads after reads, in one
//! layout, need no barrier, and widen the latest barrier into the
//! subresource to take them in, so a texture written once and sampled by
//! three passes has one barrier, not three. Anything else, a write, a read
//! after a write, or a change of layout, needs a barrier from the accesses
//! the subresource has been used with since its latest barrier.
//!
//! Every use is ordered by the barriers alone, whatever order the schedule
//! chose, since each barrier is from the accesses before it in that order.
//! Everything runs on one queue until queues are assigned, so there are no
//! queue transfers yet.
//!
//! The first use of each subresource in a frame is ordered after the last
//! use before the frame: the accesses its import or the output gives, or
//! for a resource the graph creates, the accesses the frame ends with,
//! which the last frame, running the same plan, left it in. First reads
//! among the reads an import or the output starts in need no barrier, nor
//! do a buffer's among the reads the last frame ended with, since what was
//! written before is visible to them already. At the end of
//! the frame, the parts of imports and the output that passes used move to
//! the accesses they must be left in. Parts no pass uses are left as they
//! were, in the accesses they started in, so the graph needn't know an
//! import's shape to leave every part of it right.
//!
//! Last, the barriers recorded together are combined: those of
//! neighbouring parts of a texture with the same transition into one over
//! the parts they cover, and those of buffers into one global barrier.

use std::ops::Range;

use clockwork_rhi::{Access, AccessSet, Subresource};

use crate::desc::{BufferKind, TextureKind};
use crate::expand::ExpandedPass;
use crate::grid::Grid;
use crate::schedule::ScheduledPasses;
use crate::validate::TextureShape;
use crate::{GraphDesc, OutputDesc, ResourceUse};

/// What a planned barrier applies to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum BarrierTarget {
    /// Part of the texture at this index, as its `TextureId` gives. For an
    /// import, whose shape is the caller's, a range ending at
    /// [`Subresource::REMAINING`] may start past its last mip or layer and
    /// cover nothing, such as mips `1..` of a one-mip import used whole and
    /// as mip 0. Executing skips it.
    Texture(usize, Subresource),
    /// The buffer at this index, as its `BufferId` gives. Barriers of
    /// buffers are combined into a global barrier for their group, so a
    /// plan has none until a buffer's queue transfer needs one.
    Buffer(usize),
    /// All memory: the barriers of a group's buffers, combined. Buffers are
    /// reached by address, so one global barrier orders what a barrier per
    /// buffer would, with less to translate.
    Global,
}

/// A barrier in a plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PlannedBarrier {
    /// What it applies to.
    pub(crate) target: BarrierTarget,
    /// The accesses before it.
    pub(crate) before: AccessSet,
    /// The accesses after it.
    pub(crate) after: AccessSet,
    /// Whether it orders the first use in a frame of a resource the graph
    /// creates after the last frame's uses, from the accesses the frame
    /// ends with.
    ///
    /// The first frame after a compile has no last frame of this plan. A
    /// resource created for it has no contents, so its barrier is from
    /// [`Access::None`] instead. A persistent resource kept from the old
    /// plan, with its contents, is wherever earlier plans left each part
    /// of it, split differently from this plan's, so the executor keeps
    /// each persistent resource's latest accesses per part across plans,
    /// and before that frame moves each part from them, or from
    /// [`Access::None`] for a part no plan has used, to the accesses this
    /// plan ends with. Its barrier then stands.
    pub(crate) from_last_frame: bool,
}

/// The barriers of a schedule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Barriers {
    /// Every barrier, in the order they're recorded.
    pub(crate) barriers: Vec<PlannedBarrier>,
    /// For each of the schedule's groups, in order, the range of `barriers`
    /// recorded before its first pass.
    pub(crate) groups: Vec<Range<usize>>,
    /// The range of `barriers` recorded after the last group.
    pub(crate) end_of_frame: Range<usize>,
    /// The accesses each part of a persistent resource that a pass uses is
    /// left in at the end of the frame.
    pub(crate) ends: Vec<PartEnd>,
}

/// The accesses a part of a persistent resource is left in at the end of a
/// frame, which the executor moves a kept resource to before the first
/// frame after a compile (see [`PlannedBarrier::from_last_frame`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PartEnd {
    /// The part: a part of a texture, or a buffer.
    pub(crate) target: BarrierTarget,
    /// The accesses it's left in.
    pub(crate) accesses: AccessSet,
}

/// The barriers into a subresource this frame, by their indices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Used {
    /// The first, ordering it after the last use before the frame.
    first: usize,
    /// The latest, whose accesses after are those it's been used with
    /// since.
    latest: usize,
}

/// Where a subresource's state is kept.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Slot {
    /// A cell of the texture at this index, by the cell's index in its grid.
    Texture(usize, usize),
    /// The buffer at this index.
    Buffer(usize),
}

/// The barriers the passes `scheduled` runs need, of `passes`, the expanded
/// passes of `desc`, whose textures' shapes are `shapes`, rendering to the
/// output `output` describes.
pub(crate) fn barriers(
    desc: &GraphDesc,
    output: &OutputDesc,
    shapes: &[Option<TextureShape>],
    passes: &[ExpandedPass],
    scheduled: &ScheduledPasses,
) -> Barriers {
    let resolve = |texture: usize, subresource: &Subresource| {
        let resolve = |range: &Range<u32>, count: Option<u32>| match count {
            Some(count) if range.end == Subresource::REMAINING => range.start..count,
            _ => range.clone(),
        };
        let shape = shapes[texture];
        Subresource {
            mips: resolve(&subresource.mips, shape.map(|shape| shape.mips)),
            layers: resolve(&subresource.layers, shape.map(|shape| shape.layers)),
        }
    };

    let mut textures: Vec<Grid<Option<Used>>> =
        desc.textures.iter().map(|_| Grid::default()).collect();
    for &pass in &scheduled.passes {
        for used in &passes[pass].pass.uses {
            if let ResourceUse::Texture(part) = &used.resource {
                let index = part.texture.index();
                let part = resolve(index, &part.subresource);
                textures[index].split(&part.mips, &part.layers);
            }
        }
    }
    let mut textures: Vec<_> = textures.into_iter().map(Grid::finish).collect();
    let mut buffers = vec![None; desc.buffers.len()];

    let mut barriers = Vec::new();
    let mut groups = Vec::with_capacity(scheduled.groups.len());
    // Each subresource a pass uses, with every access its uses of it have,
    // kept from one pass to the next so it's allocated once.
    let mut covered = Vec::new();
    for group in &scheduled.groups {
        let start = barriers.len();
        for &pass in &scheduled.passes[group.clone()] {
            covered.clear();
            for used in &passes[pass].pass.uses {
                match &used.resource {
                    ResourceUse::Texture(part) => {
                        let index = part.texture.index();
                        let part = resolve(index, &part.subresource);
                        let cells = textures[index].cells(&part.mips, &part.layers);
                        covered.extend(cells.map(|cell| (Slot::Texture(index, cell), used.access)));
                    }
                    ResourceUse::Buffer(buffer) => {
                        covered.push((Slot::Buffer(buffer.index()), used.access));
                    }
                    ResourceUse::Repeated(_) => {
                        unreachable!("expanding a valid description resolves every relative mip")
                    }
                }
            }
            covered.sort_unstable_by_key(|&(slot, _)| slot);
            covered.dedup_by(|later, earlier| {
                let same = later.0 == earlier.0;
                if same {
                    earlier.1 |= later.1;
                }
                same
            });
            for &(slot, accesses) in &covered {
                let (state, target, before_frame, texture) = match slot {
                    Slot::Texture(index, cell) => {
                        let grid = &mut textures[index];
                        let (mips, layers) = grid.bounds(cell);
                        let target = BarrierTarget::Texture(index, Subresource { mips, layers });
                        let before_frame = texture_start(&desc.textures[index].kind, output);
                        (&mut grid.cells[cell], target, before_frame, true)
                    }
                    Slot::Buffer(index) => {
                        let before_frame = buffer_start(&desc.buffers[index].kind);
                        let target = BarrierTarget::Buffer(index);
                        (&mut buffers[index], target, before_frame, false)
                    }
                };
                apply(
                    &mut barriers,
                    state,
                    target,
                    before_frame,
                    accesses,
                    texture,
                );
            }
        }
        groups.push(start..barriers.len());
    }

    let start = barriers.len();
    for (index, texture) in desc.textures.iter().enumerate() {
        let grid = &textures[index];
        let after = match &texture.kind {
            TextureKind::Output => output.after,
            TextureKind::Imported(import) => import.after,
            TextureKind::Transient(_) | TextureKind::Persistent(_) => {
                carry_over(&mut barriers, &grid.cells);
                continue;
            }
        };
        for (cell, used) in grid.cells.iter().enumerate() {
            if let Some(used) = used {
                let (mips, layers) = grid.bounds(cell);
                let target = BarrierTarget::Texture(index, Subresource { mips, layers });
                leave(&mut barriers, *used, target, after);
            }
        }
    }
    for (index, buffer) in desc.buffers.iter().enumerate() {
        match &buffer.kind {
            BufferKind::Imported(import) => {
                if let Some(used) = buffers[index] {
                    leave(
                        &mut barriers,
                        used,
                        BarrierTarget::Buffer(index),
                        import.after,
                    );
                }
            }
            BufferKind::Transient { .. } | BufferKind::Persistent { .. } => {
                carry_over(&mut barriers, &buffers[index..=index]);
            }
        }
    }
    let end_of_frame = start..barriers.len();
    let ends = persistent_ends(desc, &textures, &buffers, &barriers);
    let mut combined = Vec::with_capacity(barriers.len());
    let groups = groups
        .into_iter()
        .map(|group| combine(&barriers[group], &mut combined))
        .collect();
    let end_of_frame = combine(&barriers[end_of_frame], &mut combined);
    Barriers {
        barriers: combined,
        groups,
        end_of_frame,
        ends,
    }
}

/// The accesses each part of each persistent resource of `desc` is left in
/// at the end of the frame: each used cell of its grid in `textures`, or
/// the buffer in `buffers`, by the latest of `barriers` into it.
fn persistent_ends(
    desc: &GraphDesc,
    textures: &[Grid<Option<Used>>],
    buffers: &[Option<Used>],
    barriers: &[PlannedBarrier],
) -> Vec<PartEnd> {
    let mut ends = Vec::new();
    for (index, (texture, grid)) in desc.textures.iter().zip(textures).enumerate() {
        if !matches!(texture.kind, TextureKind::Persistent(_)) {
            continue;
        }
        for (cell, used) in grid.cells.iter().enumerate() {
            if let Some(used) = used {
                let (mips, layers) = grid.bounds(cell);
                ends.push(PartEnd {
                    target: BarrierTarget::Texture(index, Subresource { mips, layers }),
                    accesses: barriers[used.latest].after,
                });
            }
        }
    }
    for (index, (buffer, used)) in desc.buffers.iter().zip(buffers).enumerate() {
        if let (BufferKind::Persistent { .. }, Some(used)) = (&buffer.kind, used) {
            ends.push(PartEnd {
                target: BarrierTarget::Buffer(index),
                accesses: barriers[used.latest].after,
            });
        }
    }
    ends
}

/// Appends to `combined` the barriers `recorded` together, those of a group
/// or of the end of the frame, combined, and returns the range of
/// `combined` they take.
///
/// Barriers of neighbouring parts of a texture with the same transition are
/// combined into one barrier over the mips and layers they cover, until no
/// two more can be. The barriers of buffers are combined into one global
/// barrier, from every access before them to every access after.
fn combine(recorded: &[PlannedBarrier], combined: &mut Vec<PlannedBarrier>) -> Range<usize> {
    let start = combined.len();
    let mut before = None;
    let mut after = None;
    for barrier in recorded {
        if orders_nothing(barrier) {
            continue;
        }
        match barrier.target {
            BarrierTarget::Texture(..) => combined.push(barrier.clone()),
            BarrierTarget::Buffer(_) | BarrierTarget::Global => {
                before = join(before, barrier.before);
                after = join(after, barrier.after);
            }
        }
    }
    // Each merge removes a barrier, so this ends. Groups have few barriers,
    // so trying every pair again after each merge is cheap enough.
    'merging: loop {
        for first in start..combined.len() {
            for second in first + 1..combined.len() {
                if let Some(merged) = merge(&combined[first], &combined[second]) {
                    combined[first] = merged;
                    combined.remove(second);
                    continue 'merging;
                }
            }
        }
        break;
    }
    if let Some(after) = after {
        // A barrier from the last frame's accesses needn't be marked, since
        // in the first frame after a compile it only orders a buffer, which
        // has no layout, after accesses that didn't happen.
        combined.push(PlannedBarrier {
            target: BarrierTarget::Global,
            before: before.unwrap_or(Access::None.into()),
            after,
            from_last_frame: false,
        });
    }
    start..combined.len()
}

/// `joined` with the accesses of `set` added, leaving out
/// [`Access::None`], which is only valid alone, and orders nothing.
fn join(joined: Option<AccessSet>, set: AccessSet) -> Option<AccessSet> {
    if set == Access::None.into() {
        return joined;
    }
    Some(joined.map_or(set, |joined| joined | set))
}

/// One barrier over the parts of a texture `first` and `second` cover, if
/// they're neighbours, with the same mips and neighbouring layers or the
/// same layers and neighbouring mips, and the same transition.
fn merge(first: &PlannedBarrier, second: &PlannedBarrier) -> Option<PlannedBarrier> {
    let (BarrierTarget::Texture(texture, a), BarrierTarget::Texture(other, b)) =
        (&first.target, &second.target)
    else {
        return None;
    };
    let same = texture == other
        && first.before == second.before
        && first.after == second.after
        && first.from_last_frame == second.from_last_frame;
    if !same {
        return None;
    }
    let beside = |a: &Range<u32>, b: &Range<u32>| a.end == b.start || b.end == a.start;
    let spanning = |a: &Range<u32>, b: &Range<u32>| a.start.min(b.start)..a.end.max(b.end);
    let part = if a.mips == b.mips && beside(&a.layers, &b.layers) {
        Subresource {
            mips: a.mips.clone(),
            layers: spanning(&a.layers, &b.layers),
        }
    } else if a.layers == b.layers && beside(&a.mips, &b.mips) {
        Subresource {
            mips: spanning(&a.mips, &b.mips),
            layers: a.layers.clone(),
        }
    } else {
        return None;
    };
    Some(PlannedBarrier {
        target: BarrierTarget::Texture(*texture, part),
        ..first.clone()
    })
}

/// The accesses a texture of `kind` is in before its first use in a
/// frame: its import's or the output's, or `None` for one the graph
/// creates, which the last frame left in the accesses the frame ends with.
fn texture_start(kind: &TextureKind, output: &OutputDesc) -> Option<AccessSet> {
    match kind {
        TextureKind::Output => Some(output.before),
        TextureKind::Imported(import) => Some(import.before),
        TextureKind::Transient(_) | TextureKind::Persistent(_) => None,
    }
}

/// The accesses a buffer of `kind` is in before its first use in a frame:
/// its import's, or `None` for one the graph creates, which the last frame
/// left in the accesses the frame ends with.
fn buffer_start(kind: &BufferKind) -> Option<AccessSet> {
    match kind {
        BufferKind::Imported(import) => Some(import.before),
        BufferKind::Transient { .. } | BufferKind::Persistent { .. } => None,
    }
}

/// Applies a pass's use of a subresource, `target`, with `accesses`, every
/// access its uses of it have, to its state, `used`, recording the barrier
/// it needs, if any, in `barriers`. `start` is the accesses it's in before
/// its first use in a frame, or `None` if they're those the frame ends
/// with, and `texture` says whether it's part of a texture, which has a
/// layout.
fn apply(
    barriers: &mut Vec<PlannedBarrier>,
    used: &mut Option<Used>,
    target: BarrierTarget,
    start: Option<AccessSet>,
    accesses: AccessSet,
    texture: bool,
) {
    let Some(state) = used else {
        // The frame's last accesses aren't known until the walk ends, so the
        // barrier from them is completed then. Reads among the reads it
        // starts in need no barrier: what was written before is visible to
        // them already. So their barrier is to those reads, and orders
        // nothing, so combining leaves it out, unless later reads widen it.
        // It keeps them for the next barrier, which is then from the
        // caller's accesses too.
        let after = match start {
            Some(before) if is_within(accesses, before, texture) => before,
            _ => accesses,
        };
        barriers.push(PlannedBarrier {
            target,
            before: start.unwrap_or(Access::None.into()),
            after,
            from_last_frame: start.is_none(),
        });
        let index = barriers.len() - 1;
        *used = Some(Used {
            first: index,
            latest: index,
        });
        return;
    };
    let latest = &mut barriers[state.latest];
    let since = latest.after;
    if takes_in(since, accesses, texture) {
        latest.after = since | accesses;
        return;
    }
    barriers.push(PlannedBarrier {
        target,
        before: since,
        after: accesses,
        from_last_frame: false,
    });
    state.latest = barriers.len() - 1;
}

/// Whether a use with `accesses`, after uses with `since`, needs no barrier
/// between them: both only read, and if they're of part of a texture, in
/// one layout. An access that's only valid alone, such as `Access::None`,
/// never takes in another.
fn takes_in(since: AccessSet, accesses: AccessSet, texture: bool) -> bool {
    let reads = !since.is_write() && !accesses.is_write();
    let alone = since.iter().any(Access::is_alone_only);
    reads && !alone && (!texture || (since | accesses).layout() == since.layout())
}

/// Whether a use with `accesses` is among `since`, all of them reads, so a
/// barrier between them would order nothing: what was written before is
/// visible to the reads already. If they're of part of a texture, the use
/// must need the layout `since` is in too, since reads that share one
/// layout together may each need another alone. An access that's only
/// valid alone, such as `Access::None`, is never among another's.
fn is_within(accesses: AccessSet, since: AccessSet, texture: bool) -> bool {
    !since.is_write()
        && !since.iter().any(Access::is_alone_only)
        && accesses.iter().all(|access| since.contains(access))
        && (!texture || accesses.layout() == since.layout())
}

/// Whether `barrier` orders nothing, so a plan needn't record it: from
/// reads to the same reads. It's either recorded while walking from the
/// reads an import or the output starts in, which took in the frame's
/// first reads, or from the last frame's reads of a buffer only read.
/// Every other barrier orders a write or a change of layout.
///
/// A texture's barrier from the last frame's reads is kept, since in the
/// first frame after a compile it's from `Access::None`, and gives the
/// texture its layout. A buffer has none, so it orders nothing then too.
fn orders_nothing(barrier: &PlannedBarrier) -> bool {
    let texture = matches!(barrier.target, BarrierTarget::Texture(..));
    !(texture && barrier.from_last_frame)
        && barrier.before == barrier.after
        && is_within(barrier.after, barrier.before, texture)
}

/// Completes the first barrier of each of `cells`, the subresources of a
/// resource the graph creates, with the accesses the frame ends with,
/// which the last frame left it in.
fn carry_over(barriers: &mut [PlannedBarrier], cells: &[Option<Used>]) {
    for used in cells.iter().flatten() {
        barriers[used.first].before = barriers[used.latest].after;
    }
}

/// Records in `barriers` the barrier that leaves the subresource `target`,
/// of an import or the output, in the accesses `after`, from those its
/// state, `used`, ends the frame with. It needs none if it's already in
/// them.
fn leave(barriers: &mut Vec<PlannedBarrier>, used: Used, target: BarrierTarget, after: AccessSet) {
    let current = barriers[used.latest].after;
    if current != after {
        barriers.push(PlannedBarrier {
            target,
            before: current,
            after,
            from_last_frame: false,
        });
    }
}

#[cfg(test)]
mod tests {
    //! T0 tests of barrier derivation.

    use clockwork_rhi::{Extent3d, Format};

    use super::*;
    use crate::cull::cull;
    use crate::dependencies::dependencies;
    use crate::schedule::schedule;
    use crate::validate::test_support::{finished, inputs};
    use crate::validate::validate;
    use crate::{
        Attachment, ComputeRecorder, DispatchSize, ImportDesc, MipCount, MipDirection, Schedule,
        TextureSize, TransientTexture,
    };

    /// `desc`, finished, its expanded passes, the schedule that runs them
    /// as written, and that schedule's barriers.
    fn derive(desc: &GraphDesc) -> (GraphDesc, Vec<ExpandedPass>, ScheduledPasses, Barriers) {
        let desc = finished(desc);
        let inputs = inputs();
        let validated = validate(&desc, &inputs).expect("the graph is valid");
        let passes = validated.passes;
        let dependencies = dependencies(&desc, &passes);
        let kept = cull(&desc, &passes, &dependencies);
        let scheduled = schedule(Schedule::AsWritten, &kept);
        let derived = barriers(
            &desc,
            &inputs.output,
            &validated.textures,
            &passes,
            &scheduled,
        );
        (desc, passes, scheduled, derived)
    }

    /// `target`, one of `desc`'s, as a line names it.
    fn target_name(desc: &GraphDesc, target: &BarrierTarget) -> String {
        let range = |range: &Range<u32>| match range.end {
            Subresource::REMAINING => format!("{}..", range.start),
            end => format!("{}..{end}", range.start),
        };
        match target {
            BarrierTarget::Texture(index, part) => format!(
                "{} mips {} layers {}",
                desc.textures[*index].name,
                range(&part.mips),
                range(&part.layers)
            ),
            BarrierTarget::Buffer(index) => desc.buffers[*index].name.clone(),
            BarrierTarget::Global => "all memory".to_owned(),
        }
    }

    /// The barriers of `desc`, finished, compiled as written, one line per
    /// pass and barrier, in the order they're recorded.
    fn derived(desc: &GraphDesc) -> Vec<String> {
        let (desc, passes, scheduled, derived) = derive(desc);
        let passes = &passes;

        let line = |barrier: &PlannedBarrier| {
            let target = target_name(&desc, &barrier.target);
            let carried = if barrier.from_last_frame {
                " (from the last frame)"
            } else {
                ""
            };
            format!(
                "  {target}: {:?} -> {:?}{carried}",
                barrier.before, barrier.after
            )
        };
        let mut lines = Vec::new();
        for (group, recorded) in scheduled.groups.iter().zip(&derived.groups) {
            lines.extend(derived.barriers[recorded.clone()].iter().map(line));
            for &pass in &scheduled.passes[group.clone()] {
                lines.push(format!("pass \"{}\"", passes[pass].pass.name));
            }
        }
        lines.push("end of frame".to_owned());
        lines.extend(
            derived.barriers[derived.end_of_frame.clone()]
                .iter()
                .map(line),
        );
        lines
    }

    /// The lines [`derived`] gives for the pass `finished` adds, which
    /// writes the output, and the end of the frame, which presents it.
    fn output_lines() -> [&'static str; 4] {
        [
            "  output mips 0..1 layers 0..1: Acquired -> CopyWrite",
            "pass \"writes the output\"",
            "end of frame",
            "  output mips 0..1 layers 0..1: CopyWrite -> Present",
        ]
    }

    /// `lines`, then [`output_lines`].
    fn then_output(lines: &[&str]) -> Vec<String> {
        lines
            .iter()
            .chain(&output_lines())
            .map(|line| (*line).to_owned())
            .collect()
    }

    /// A 256 × 256 texture of one mip and layer.
    fn texture() -> TransientTexture {
        let size = TextureSize::Fixed(Extent3d::new_2d(256, 256));
        TransientTexture::new(Format::Rgba16Float, size)
    }

    /// A write after a write, a read after a write and a write after a read
    /// each need a barrier, from the accesses before to those after, and
    /// the first use is ordered after the accesses the frame ends with.
    #[test]
    fn conflicting_uses_need_barriers() {
        let mut graph = GraphDesc::new("conflicts");
        let hdr = graph.transient_texture("hdr", texture());
        graph
            .transfer_pass("fill", "fill")
            .write(hdr, Access::CopyWrite);
        graph
            .transfer_pass("patch", "patch")
            .write(hdr, Access::CopyWrite);
        graph
            .compute_pass("measure", ComputeRecorder::recorder("measure"))
            .read(hdr, Access::ComputeShaderSampledRead)
            .side_effects();
        graph
            .transfer_pass("refill", "refill")
            .write(hdr, Access::CopyWrite)
            .side_effects();

        assert_eq!(
            derived(&graph),
            then_output(&[
                "  hdr mips 0..1 layers 0..1: CopyWrite -> CopyWrite (from the last frame)",
                "pass \"fill\"",
                "  hdr mips 0..1 layers 0..1: CopyWrite -> CopyWrite",
                "pass \"patch\"",
                "  hdr mips 0..1 layers 0..1: CopyWrite -> ComputeShaderSampledRead",
                "pass \"measure\"",
                "  hdr mips 0..1 layers 0..1: ComputeShaderSampledRead -> CopyWrite",
                "pass \"refill\"",
            ])
        );
    }

    /// Reads after a write that share a layout need one barrier, which
    /// takes in each of them, and a read in another layout needs a barrier
    /// of its own.
    #[test]
    fn reads_in_one_layout_share_a_barrier() {
        let mut graph = GraphDesc::new("reads");
        let hdr = graph.transient_texture("hdr", texture());
        let ldr = graph.transient_texture("ldr", texture());
        graph
            .transfer_pass("fill", "fill")
            .write(hdr, Access::CopyWrite);
        graph
            .compute_pass("measure", ComputeRecorder::recorder("measure"))
            .read(hdr, Access::ComputeShaderSampledRead)
            .side_effects();
        graph
            .raster_pass("tone map", "tone map")
            .read(hdr, Access::FragmentShaderSampledRead)
            .colour(ldr, Attachment::Discard)
            .side_effects();
        graph
            .transfer_pass("save", "save")
            .read(hdr, Access::CopyRead)
            .side_effects();

        assert_eq!(
            derived(&graph),
            then_output(&[
                "  hdr mips 0..1 layers 0..1: CopyRead -> CopyWrite (from the last frame)",
                "pass \"fill\"",
                "  hdr mips 0..1 layers 0..1: CopyWrite -> FragmentShaderSampledRead \
                 | ComputeShaderSampledRead",
                "pass \"measure\"",
                "  ldr mips 0..1 layers 0..1: ColorAttachmentWrite -> ColorAttachmentWrite \
                 (from the last frame)",
                "pass \"tone map\"",
                "  hdr mips 0..1 layers 0..1: FragmentShaderSampledRead \
                 | ComputeShaderSampledRead -> CopyRead",
                "pass \"save\"",
            ])
        );
    }

    /// A pass's uses of one subresource need one barrier, into every access
    /// they have.
    #[test]
    fn a_pass_uses_a_subresource_once() {
        let mut graph = GraphDesc::new("together");
        let hdr = graph.persistent_texture("hdr", texture());
        graph
            .compute_pass("adjust", ComputeRecorder::recorder("adjust"))
            .read(hdr, Access::ComputeShaderRead)
            .write(hdr, Access::ComputeShaderWrite)
            .side_effects();

        let accesses = "ComputeShaderRead | ComputeShaderWrite";
        assert_eq!(
            derived(&graph),
            then_output(&[
                &format!(
                    "  hdr mips 0..1 layers 0..1: {accesses} -> {accesses} (from the last frame)"
                ),
                "pass \"adjust\"",
            ])
        );
    }

    /// A pass repeated down a mip chain reads one mip while writing the
    /// next, each with barriers of its own, and a later read of the whole
    /// chain needs a barrier only on the mip the last repetition wrote.
    #[test]
    fn mips_have_barriers_of_their_own() {
        let mut graph = GraphDesc::new("chain");
        let chain = TransientTexture {
            mips: MipCount::Count(3),
            ..texture()
        };
        let bloom = graph.transient_texture("bloom", chain);
        graph
            .transfer_pass("fill", "fill")
            .write(bloom.mip(0), Access::CopyWrite);
        graph
            .compute_pass("downsample", ComputeRecorder::dispatch("downsample"))
            .dispatch(DispatchSize::Groups([1, 1, 1]))
            .for_each_mip(bloom, MipDirection::Down, ..)
            .bind(bloom.previous_mip(), Access::ComputeShaderSampledRead)
            .bind(bloom.current_mip(), Access::ComputeShaderWrite);
        graph
            .compute_pass("composite", ComputeRecorder::dispatch("composite"))
            .dispatch(DispatchSize::Groups([1, 1, 1]))
            .bind(bloom, Access::ComputeShaderSampledRead)
            .side_effects();

        let read = "ComputeShaderSampledRead";
        assert_eq!(
            derived(&graph),
            then_output(&[
                &format!(
                    "  bloom mips 0..1 layers 0..1: {read} -> CopyWrite (from the last frame)"
                ),
                "pass \"fill\"",
                &format!("  bloom mips 0..1 layers 0..1: CopyWrite -> {read}"),
                &format!(
                    "  bloom mips 1..2 layers 0..1: {read} -> ComputeShaderWrite \
                     (from the last frame)"
                ),
                "pass \"downsample (mip 1)\"",
                &format!("  bloom mips 1..2 layers 0..1: ComputeShaderWrite -> {read}"),
                &format!(
                    "  bloom mips 2..3 layers 0..1: {read} -> ComputeShaderWrite \
                     (from the last frame)"
                ),
                "pass \"downsample (mip 2)\"",
                &format!("  bloom mips 2..3 layers 0..1: ComputeShaderWrite -> {read}"),
                "pass \"composite\"",
            ])
        );
    }

    /// Reads of a buffer after a write share a barrier, whatever accesses
    /// they have, since a buffer has no layout.
    #[test]
    fn buffer_reads_share_a_barrier() {
        let mut graph = GraphDesc::new("buffer reads");
        let lights = graph.transient_buffer("lights", 64);
        graph
            .transfer_pass("fill", "fill")
            .write(lights, Access::CopyWrite);
        graph
            .compute_pass("cull", ComputeRecorder::recorder("cull"))
            .read(lights, Access::ComputeShaderRead)
            .side_effects();
        graph
            .transfer_pass("save", "save")
            .read(lights, Access::CopyRead)
            .side_effects();

        let reads = "ComputeShaderRead | CopyRead";
        assert_eq!(
            derived(&graph),
            then_output(&[
                &format!("  all memory: {reads} -> CopyWrite"),
                "pass \"fill\"",
                &format!("  all memory: CopyWrite -> {reads}"),
                "pass \"cull\"",
                "pass \"save\"",
            ])
        );
    }

    /// A persistent resource's first use is ordered after the accesses the
    /// frame ends with, as a transient one's is. An import's is ordered
    /// after the accesses it starts in, and the parts of it passes use are
    /// left in those it ends in. The parts no pass uses, and imports no
    /// pass uses, have no barriers, and are left as they were.
    #[test]
    fn first_uses_follow_what_came_before_the_frame() {
        let mut graph = GraphDesc::new("first uses");
        let history = graph.persistent_texture("history", texture());
        let target = graph.import_texture(
            "target",
            ImportDesc {
                before: Access::CopyRead.into(),
                after: Access::FragmentShaderSampledRead.into(),
            },
        );
        graph.import_texture(
            "spare",
            ImportDesc {
                before: Access::CopyRead.into(),
                after: Access::FragmentShaderSampledRead.into(),
            },
        );
        let counts = graph.transient_buffer("counts", 64);
        graph.import_buffer(
            "uploads",
            ImportDesc {
                before: Access::HostWrite.into(),
                after: Access::ComputeShaderRead.into(),
            },
        );
        graph
            .transfer_pass("resolve", "resolve")
            .read(history, Access::CopyRead)
            .write(target.mip(0), Access::CopyWrite)
            .write(counts, Access::CopyWrite);
        graph
            .compute_pass("count", ComputeRecorder::recorder("count"))
            .read(counts, Access::ComputeShaderRead)
            .side_effects();
        graph
            .transfer_pass("keep", "keep")
            .write(history, Access::CopyWrite);

        let lines = [
            "  history mips 0..1 layers 0..1: CopyWrite -> CopyRead (from the last frame)",
            "  target mips 0..1 layers 0..: CopyRead -> CopyWrite",
            "  all memory: ComputeShaderRead -> CopyWrite",
            "pass \"resolve\"",
            "  all memory: CopyWrite -> ComputeShaderRead",
            "pass \"count\"",
            "  history mips 0..1 layers 0..1: CopyRead -> CopyWrite",
            "pass \"keep\"",
            "  output mips 0..1 layers 0..1: Acquired -> CopyWrite",
            "pass \"writes the output\"",
            "end of frame",
            "  output mips 0..1 layers 0..1: CopyWrite -> Present",
            "  target mips 0..1 layers 0..: CopyWrite -> FragmentShaderSampledRead",
        ];
        assert_eq!(derived(&graph), lines);
    }

    /// The plan records the accesses each part of a persistent resource a
    /// pass uses ends the frame in, by the parts its grid splits it into,
    /// and nothing for transient resources, imports, or parts no pass uses.
    #[test]
    fn persistent_parts_record_where_they_end() {
        let mut graph = GraphDesc::new("ends");
        let chain = graph.persistent_texture(
            "chain",
            TransientTexture {
                mips: MipCount::Count(3),
                ..texture()
            },
        );
        let scratch = graph.transient_texture("scratch", texture());
        let counters = graph.persistent_buffer("counters", 64);
        graph.persistent_buffer("unused", 64);
        graph
            .compute_pass("fill", ComputeRecorder::recorder("fill"))
            .write(chain.mip(0), Access::ComputeShaderWrite)
            .write(scratch, Access::ComputeShaderWrite)
            .write(counters, Access::ComputeShaderWrite);
        graph
            .compute_pass("read", ComputeRecorder::recorder("read"))
            .read(chain.mip(0), Access::ComputeShaderSampledRead)
            .read(chain.mip(1), Access::ComputeShaderSampledRead)
            .read(scratch, Access::ComputeShaderSampledRead)
            .read(counters, Access::ComputeShaderRead)
            .side_effects();

        let (desc, _, _, derived) = derive(&graph);
        let ends: Vec<String> = derived
            .ends
            .iter()
            .map(|end| format!("{}: {:?}", target_name(&desc, &end.target), end.accesses))
            .collect();
        assert_eq!(
            ends,
            [
                "chain mips 0..1 layers 0..1: ComputeShaderSampledRead",
                "chain mips 1..2 layers 0..1: ComputeShaderSampledRead",
                "counters: ComputeShaderRead",
            ]
        );
    }

    /// An import whose last use leaves it in the accesses it must be left
    /// in needs no barrier at the end of the frame.
    #[test]
    fn an_import_left_as_it_ends_needs_no_last_barrier() {
        let mut graph = GraphDesc::new("left as it ends");
        let lut = graph.import_texture(
            "lut",
            ImportDesc {
                before: Access::CopyWrite.into(),
                after: Access::ComputeShaderSampledRead.into(),
            },
        );
        graph
            .compute_pass("grade", ComputeRecorder::recorder("grade"))
            .read(lut, Access::ComputeShaderSampledRead)
            .side_effects();

        assert_eq!(
            derived(&graph),
            then_output(&[
                "  lut mips 0.. layers 0..: CopyWrite -> ComputeShaderSampledRead",
                "pass \"grade\"",
            ])
        );
    }

    /// Reads among the accesses an import starts in need no barrier, and
    /// nor do a buffer's among the reads the last frame ended with, since
    /// what was written before is visible to them already. A read with
    /// another access needs one, to make it visible to it, and so does a
    /// later write, which is from the caller's reads too.
    #[test]
    fn reads_among_the_accesses_before_need_no_barrier() {
        let mut graph = GraphDesc::new("reads before");
        let lut = graph.import_texture(
            "lut",
            ImportDesc {
                before: Access::ComputeShaderSampledRead | Access::FragmentShaderSampledRead,
                after: Access::ComputeShaderSampledRead | Access::FragmentShaderSampledRead,
            },
        );
        let noise = graph.import_texture(
            "noise",
            ImportDesc {
                before: Access::FragmentShaderSampledRead.into(),
                after: Access::FragmentShaderSampledRead.into(),
            },
        );
        let counters = graph.persistent_buffer("counters", 64);
        graph
            .compute_pass("grade", ComputeRecorder::recorder("grade"))
            .read(lut, Access::ComputeShaderSampledRead)
            .read(noise, Access::ComputeShaderSampledRead)
            .read(counters, Access::ComputeShaderRead)
            .side_effects();
        graph
            .transfer_pass("refill", "refill")
            .write(lut, Access::CopyWrite);

        let mut expected = then_output(&[
            "  noise mips 0.. layers 0..: FragmentShaderSampledRead -> ComputeShaderSampledRead",
            "pass \"grade\"",
            "  lut mips 0.. layers 0..: FragmentShaderSampledRead | ComputeShaderSampledRead -> \
             CopyWrite",
            "pass \"refill\"",
        ]);
        expected.extend(
            [
                "  lut mips 0.. layers 0..: CopyWrite -> FragmentShaderSampledRead | \
                 ComputeShaderSampledRead",
                "  noise mips 0.. layers 0..: ComputeShaderSampledRead -> FragmentShaderSampledRead",
            ]
            .map(str::to_owned),
        );
        assert_eq!(derived(&graph), expected);
    }

    /// A texture's reads are among the reads before them only if they need
    /// the layout those are in: a depth test shares the attachment layout
    /// with a colour attachment read, but alone needs the read-only one. A
    /// buffer has no layout.
    #[test]
    fn reads_within_a_textures_accesses_share_their_layout() {
        let both = Access::ColorAttachmentRead | Access::DepthAttachmentRead;
        let depth = Access::DepthAttachmentRead.into();
        assert!(is_within(depth, both, false));
        assert!(!is_within(depth, both, true));
        assert!(is_within(both, both, true));
    }

    /// Barriers of neighbouring mips, or neighbouring layers, with the same
    /// transition, recorded together, are combined into one, and those
    /// with different transitions aren't.
    #[test]
    fn neighbouring_barriers_combine() {
        let mut graph = GraphDesc::new("combine");
        let chain = TransientTexture {
            mips: MipCount::Count(3),
            ..texture()
        };
        let bloom = graph.transient_texture("bloom", chain);
        let cascades = TransientTexture {
            layers: 2,
            ..texture()
        };
        let shadows = graph.transient_texture("shadows", cascades);
        graph
            .transfer_pass("fill", "fill")
            .write(bloom.mip(0), Access::CopyWrite);
        graph
            .compute_pass("downsample", ComputeRecorder::dispatch("downsample"))
            .dispatch(DispatchSize::Groups([1, 1, 1]))
            .for_each_mip(bloom, MipDirection::Down, ..)
            .bind(bloom.previous_mip(), Access::ComputeShaderSampledRead)
            .bind(bloom.current_mip(), Access::ComputeShaderWrite);
        let above = Subresource {
            mips: 0..2,
            layers: 0..Subresource::REMAINING,
        };
        graph
            .compute_pass("composite", ComputeRecorder::recorder("composite"))
            .read(bloom.subresource(above), Access::ComputeShaderSampledRead)
            .side_effects();
        graph
            .transfer_pass("save", "save")
            .read(bloom.mip(2), Access::CopyRead)
            .side_effects();
        graph
            .transfer_pass("clear", "clear")
            .write(bloom, Access::CopyWrite)
            .side_effects();
        for layer in 0..2 {
            graph
                .transfer_pass(&format!("cascade {layer}"), "cascade")
                .write(
                    shadows.subresource(Subresource::layer(layer)),
                    Access::CopyWrite,
                );
        }
        graph
            .compute_pass("shade", ComputeRecorder::recorder("shade"))
            .read(shadows, Access::ComputeShaderSampledRead)
            .side_effects();

        let lines = derived(&graph);
        let clear = lines
            .iter()
            .position(|line| line == "pass \"clear\"")
            .expect("it runs");
        let shade = lines
            .iter()
            .position(|line| line == "pass \"shade\"")
            .expect("it runs");
        let read = "ComputeShaderSampledRead";
        assert_eq!(
            lines[clear - 2..clear],
            [
                format!("  bloom mips 0..2 layers 0..1: {read} -> CopyWrite"),
                "  bloom mips 2..3 layers 0..1: CopyRead -> CopyWrite".to_owned(),
            ]
        );
        assert_eq!(
            lines[shade - 1],
            format!("  shadows mips 0..1 layers 0..2: CopyWrite -> {read}")
        );
    }

    /// The barriers of buffers recorded together are combined into one
    /// global barrier, from every access before them to every access after,
    /// leaving out an import's start in `Access::None`, which orders
    /// nothing. Those at the end of the frame are combined too.
    #[test]
    fn buffer_barriers_combine_into_a_global_barrier() {
        let mut graph = GraphDesc::new("global");
        let lights = graph.transient_buffer("lights", 64);
        let tiles = graph.transient_buffer("tiles", 64);
        let readback = graph.import_buffer(
            "readback",
            ImportDesc {
                before: Access::None.into(),
                after: Access::HostRead.into(),
            },
        );
        graph
            .transfer_pass("upload", "upload")
            .write(lights, Access::CopyWrite)
            .write(readback, Access::CopyWrite);
        graph
            .compute_pass("bin", ComputeRecorder::recorder("bin"))
            .write(tiles, Access::ComputeShaderWrite);
        graph
            .compute_pass("light", ComputeRecorder::recorder("light"))
            .read(lights, Access::ComputeShaderRead)
            .read(tiles, Access::ComputeShaderRead)
            .side_effects();

        let lines = [
            "  all memory: ComputeShaderRead -> CopyWrite",
            "pass \"upload\"",
            "  all memory: ComputeShaderRead -> ComputeShaderWrite",
            "pass \"bin\"",
            "  all memory: ComputeShaderWrite | CopyWrite -> ComputeShaderRead",
            "pass \"light\"",
            "  output mips 0..1 layers 0..1: Acquired -> CopyWrite",
            "pass \"writes the output\"",
            "end of frame",
            "  output mips 0..1 layers 0..1: CopyWrite -> Present",
            "  all memory: CopyWrite -> HostRead",
        ];
        assert_eq!(derived(&graph), lines);
    }

    /// A barrier from the last frame isn't combined with a neighbour's from
    /// earlier in the frame, though their transitions match, since in the
    /// first frame after a compile it starts from `Access::None` instead,
    /// which would discard what the frame wrote to the neighbour.
    #[test]
    fn barriers_from_the_last_frame_stay_apart() {
        let mut graph = GraphDesc::new("apart");
        let chain = TransientTexture {
            mips: MipCount::Count(2),
            ..texture()
        };
        let hdr = graph.transient_texture("hdr", chain);
        graph
            .transfer_pass("fill", "fill")
            .write(hdr.mip(0), Access::CopyWrite);
        graph
            .transfer_pass("finish", "finish")
            .write(hdr, Access::CopyWrite);
        graph
            .compute_pass("measure", ComputeRecorder::recorder("measure"))
            .read(hdr.mip(0), Access::ComputeShaderSampledRead)
            .side_effects();

        let lines = derived(&graph);
        let finish = lines
            .iter()
            .position(|line| line == "pass \"finish\"")
            .expect("it runs");
        assert_eq!(
            lines[finish - 2..finish],
            [
                "  hdr mips 0..1 layers 0..1: CopyWrite -> CopyWrite",
                "  hdr mips 1..2 layers 0..1: CopyWrite -> CopyWrite (from the last frame)",
            ]
        );
    }
}
