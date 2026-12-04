//! Executing a frame (design 0003, "Executing").
//!
//! Each frame binds the plan's resources to handles, records each pass into
//! a command list of its own, a job per pass on the worker pool, then
//! translates the lists into command buffers, a job per translation unit,
//! and submits them, batch by batch. The last graphics batch is returned,
//! for the caller to present or submit.
//!
//! A pass's list starts with its group's barriers if it's the group's
//! first, then a debug region and a timing scope named for the pass, and
//! for a pass with attachments, its render pass, with a viewport and
//! scissor covering them. The pass is recorded inside them: by its
//! recorder, or by the graph, which binds its program and fills its push
//! data from its bindings. For a fullscreen pass, it then draws three
//! vertices, a triangle covering the attachments, culling nothing, with no
//! depth test, and writing each colour attachment in full. For a compute
//! pass it dispatches, it dispatches as many workgroups as the pass's
//! dispatch size gives. The frame's
//! first list, at the start of its first graphics batch, holds the handover
//! of kept persistent resources, and its last the barriers at the end of
//! the frame.
//!
//! The lists are kept from frame to frame, and made again only when the
//! plan is.

use std::mem;
use std::ops::Range;
use std::sync::{Arc, Mutex, PoisonError};

use clockwork_rhi::{
    Barrier, Buffer, CommandBuffer, CommandList, CullMode, Extent2d, Extent3d, GpuResources,
    GpuTimepoint, Layout, Program, Queue, QueueKind, Rect2d, RenderPassDesc, RenderState,
    RhiResult, Sampler, SubmitDesc, Texture, TextureView, TransientFrame, Upload, Viewport,
};

use super::{FrameGraph, running};
use crate::commands::{self, BoundBuffer, BoundResources, BoundTexture};
use crate::desc::{BufferKind, TextureKind};
use crate::live::LiveResources;
use crate::pass::{Binding, ComputeRecorder, PassDesc, PassKind};
use crate::push_data::{self, PushValue};
use crate::recorders::PassNames;
use crate::render_passes::PlannedRenderPass;
use crate::units::partition;
use crate::validate::mip_extent;
use crate::{
    ComputeCommands, DispatchSize, ExecuteError, GraphDesc, OutputDesc, PassContext, Plan,
    RasterCommands, Recorders, ResourceUse, TargetMip, Technique, TransferCommands, WorkerPool,
};

/// One frame's inputs.
#[derive(Debug)]
pub struct Frame<'a> {
    /// The texture the frame renders to, as the output's description says.
    pub output: Texture,
    /// The caller's resources the graph imports, each by the name the
    /// description imports it as. Each must be in the accesses its import
    /// says it's in before the frame, and is left in those it says after.
    /// A name the description doesn't import is ignored, so one list can
    /// serve several techniques. A name given twice panics.
    pub imports: &'a [(&'a str, Resource)],
    /// Uploads to acquire before the first pass, and wait for. Their
    /// acquire barriers are recorded at the start of the first graphics
    /// batch, which waits for their timepoints. A frame that fails acquires
    /// none of them, so give them to the next frame again.
    pub uploads: &'a [Upload],
    /// The frame's transient memory, which the caller has begun, and passes
    /// allocate per-draw data from. Every list is translated before
    /// [`FrameGraph::execute`] returns, so the caller can end it then.
    pub transient: &'a TransientFrame,
}

/// A resource the caller gives a frame, which the graph imports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resource {
    /// A texture.
    Texture(Texture),
    /// A buffer.
    Buffer(Buffer),
}

/// The last graphics batch of a frame: its command buffers, and the
/// timepoints it waits for, for the caller to present with the surface
/// image or submit.
#[derive(Debug)]
pub struct FinalBatch {
    /// The command buffers, in the order they run.
    pub command_buffers: Vec<CommandBuffer>,
    /// The timepoints the batch waits for.
    pub wait_for: Vec<GpuTimepoint>,
}

/// A pass's command list, and the memory recording it reuses.
#[derive(Debug)]
struct PassList {
    /// The list, labelled with the pass's name.
    list: CommandList,
    /// The RHI barriers of its group, if it's the group's first pass.
    barriers: Vec<Barrier>,
    /// Its render pass, if it has attachments.
    render_pass: RenderPassDesc,
    /// The range of the plan's barriers recorded before it, if it's the
    /// first pass of its group.
    group_barriers: Option<Range<usize>>,
    /// For a pass the graph records, what each of its uses puts in its push
    /// data, by use, or `None` for one it doesn't bind.
    push_values: Vec<Option<PushValue>>,
    /// For a pass the graph records, its push data.
    push_data: Vec<u8>,
}

/// What recording each frame reuses.
#[derive(Debug)]
pub(super) struct Recording {
    /// The number of the plan the lists were made for, or `None` before
    /// the first.
    plan: Option<u64>,
    /// Each pass's list, in the order the passes run.
    lists: Vec<Mutex<PassList>>,
    /// The frame's first list, holding the handover.
    start: CommandList,
    /// The frame's last list, holding the barriers at its end.
    end: CommandList,
    /// The RHI barriers at the end of the frame.
    end_barriers: Vec<Barrier>,
    /// The handles bound for the frame.
    bound: BoundResources,
    /// The memory of each frame's lists, in the order they run, empty
    /// between frames, which `submit` reuses.
    ordered: Vec<&'static CommandList>,
    /// Each frame's translation units, with the batch of each, as ranges
    /// of its lists.
    units: Vec<(usize, Range<usize>)>,
    /// One batch's units, as `partition` gives them.
    partitioned: Vec<Range<usize>>,
    /// Each unit's command buffer once it's translated, or the error
    /// translating it returned.
    translated: Vec<Mutex<Option<RhiResult<CommandBuffer>>>>,
}

impl Recording {
    /// Nothing recorded yet, for the frame graph `label`.
    pub(super) fn new(label: &str) -> Self {
        Self {
            plan: None,
            lists: Vec::new(),
            start: CommandList::new(&format!("{label}: start of frame")),
            end: CommandList::new(&format!("{label}: end of frame")),
            end_barriers: Vec::new(),
            bound: BoundResources {
                textures: Vec::new(),
                buffers: Vec::new(),
            },
            ordered: Vec::new(),
            units: Vec::new(),
            partitioned: Vec::new(),
            translated: Vec::new(),
        }
    }

    /// Makes a list for each pass `plan` runs.
    fn make_lists(&mut self, plan: &Plan) {
        self.lists = plan
            .passes
            .iter()
            .map(|planned| {
                Mutex::new(PassList {
                    list: CommandList::new(&plan.expanded[planned.pass].pass.name),
                    barriers: Vec::new(),
                    render_pass: RenderPassDesc {
                        colour: Vec::new(),
                        depth: None,
                    },
                    group_barriers: None,
                    push_values: Vec::new(),
                    push_data: Vec::new(),
                })
            })
            .collect();
        for group in &plan.groups {
            if let Some(first) = self.lists.get_mut(group.passes.start) {
                first
                    .get_mut()
                    .unwrap_or_else(PoisonError::into_inner)
                    .group_barriers = Some(group.barriers.clone());
            }
        }
    }

    /// Binds the handles of `frame`: its output as the output of `desc`,
    /// each of its imports `desc` imports, and `live`'s resources.
    ///
    /// # Panics
    ///
    /// Panics, naming it, if a pass `plan` runs uses a resource with no
    /// handle, or sizes its dispatch by an import with none, if the frame
    /// gives a texture for a buffer `desc` imports, or a buffer for a
    /// texture, or gives a name twice, or in debug builds, if its output isn't of the format and
    /// size the plan's output is described as.
    fn bind(
        &mut self,
        desc: &GraphDesc,
        plan: &Plan,
        frame: &Frame<'_>,
        resources: &dyn GpuResources,
        live: &LiveResources,
    ) {
        let output = frame.output;
        let bound = &mut self.bound;
        bound.textures.clear();
        bound.textures.resize(desc.textures.len(), None);
        bound.buffers.clear();
        bound.buffers.resize(desc.buffers.len(), None);
        let info = resources.texture_info(output);
        let described = plan.output;
        debug_assert!(
            info.format == described.format
                && info.extent.width == described.extent.width
                && info.extent.height == described.extent.height,
            "frame graph \"{}\" renders to a {:?} texture of {} \u{d7} {}, but its output is \
             described as {:?}, {} \u{d7} {}",
            plan.label,
            info.format,
            info.extent.width,
            info.extent.height,
            described.format,
            described.extent.width,
            described.extent.height,
        );
        bound.textures[desc.output().index()] = Some(BoundTexture {
            texture: output,
            mips: info.mip_levels,
            layers: info.array_layers,
            fresh: false,
        });
        let imported_texture = |name: &str| {
            desc.textures.iter().position(|texture| {
                texture.name == name && matches!(texture.kind, TextureKind::Imported(_))
            })
        };
        let imported_buffer = |name: &str| {
            desc.buffers.iter().position(|buffer| {
                buffer.name == name && matches!(buffer.kind, BufferKind::Imported(_))
            })
        };
        for (index, &(name, resource)) in frame.imports.iter().enumerate() {
            assert!(
                !frame.imports[..index]
                    .iter()
                    .any(|&(other, _)| other == name),
                "frame gives \"{name}\" to frame graph \"{}\" twice",
                plan.label
            );
            let (given, imported) = match resource {
                Resource::Texture(texture) => {
                    if let Some(index) = imported_texture(name) {
                        let info = resources.texture_info(texture);
                        bound.textures[index] = Some(BoundTexture {
                            texture,
                            mips: info.mip_levels,
                            layers: info.array_layers,
                            fresh: false,
                        });
                        continue;
                    }
                    ("texture", imported_buffer(name).map(|_| "buffer"))
                }
                Resource::Buffer(buffer) => {
                    if let Some(index) = imported_buffer(name) {
                        bound.buffers[index] = Some(BoundBuffer {
                            buffer,
                            fresh: false,
                        });
                        continue;
                    }
                    ("buffer", imported_texture(name).map(|_| "texture"))
                }
            };
            if let Some(imported) = imported {
                panic!(
                    "frame gives \"{name}\" as a {given}, but frame graph \"{}\" imports it as a \
                     {imported}",
                    plan.label
                );
            }
        }
        live.bind(bound);
        for planned in &plan.passes {
            let pass = &plan.expanded[planned.pass].pass;
            for used in &pass.uses {
                let (has_handle, name) = match &used.resource {
                    ResourceUse::Texture(part) => {
                        let index = part.texture.index();
                        (bound.textures[index].is_some(), &plan.texture_names[index])
                    }
                    ResourceUse::Buffer(buffer) => {
                        let index = buffer.index();
                        (bound.buffers[index].is_some(), &plan.buffer_names[index])
                    }
                    ResourceUse::Repeated(_) => {
                        unreachable!("expanding a valid description resolves every relative mip")
                    }
                };
                assert!(
                    has_handle,
                    "pass \"{}\" of frame graph \"{}\" uses \"{name}\", which the frame doesn't give",
                    pass.name, plan.label
                );
            }
            // A dispatch sized by a mip of an import needs its texture for
            // the mip's size, whether or not the pass uses it. Any other
            // texture's size is its shape's.
            if let Some(DispatchSize::MipOf { texture, .. }) = pass.dispatch {
                let index = texture.index();
                assert!(
                    plan.textures[index].is_some() || bound.textures[index].is_some(),
                    "pass \"{}\" of frame graph \"{}\" sizes its dispatch by \"{}\", which the \
                     frame doesn't give",
                    pass.name,
                    plan.label,
                    plan.texture_names[index]
                );
            }
        }
    }

    /// Records the frame's first list, with the acquire barriers of
    /// `uploads` and `handover`, and its last, with the barriers at the end
    /// of `plan`.
    fn record_ends(&mut self, plan: &Plan, uploads: &[Upload], handover: &[Barrier]) {
        self.start.reset();
        for upload in uploads {
            if !upload.acquire.is_empty() {
                self.start.barrier(&upload.acquire);
            }
        }
        if !handover.is_empty() {
            self.start.barrier(handover);
        }
        self.end.reset();
        self.end_barriers.clear();
        commands::barriers(
            &plan.barriers[plan.end_of_frame.clone()],
            &self.bound,
            &mut self.end_barriers,
        );
        if !self.end_barriers.is_empty() {
            self.end.barrier(&self.end_barriers);
        }
    }

    /// Records each pass, a job per pass on `workers`.
    ///
    /// # Errors
    ///
    /// Returns the first error a recorder returns.
    fn record_passes<D: Sync>(
        &self,
        shared: &Shared<'_, D>,
        workers: &dyn WorkerPool,
    ) -> RhiResult<()> {
        let failed = Mutex::new(None);
        let record = |index: usize| {
            let mut list = self.lists[index]
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if let Err(error) = record_pass(&mut list, index, shared, &self.bound) {
                failed
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .get_or_insert(error);
            }
        };
        workers.for_each(self.lists.len(), &record);
        match failed.into_inner().unwrap_or_else(PoisonError::into_inner) {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    /// Translates the recorded lists of `plan`'s batches, a job per
    /// translation unit of at most `unit_commands` commands on `workers`,
    /// and submits each batch but the last to its queue in `queues`,
    /// returning the last. The first graphics
    /// batch, which acquires the frame's uploads, waits for `uploads`.
    ///
    /// Every list is translated before any batch is submitted, so a failure
    /// to translate leaves the frame unrun. A failure to submit a batch
    /// after an earlier one was submitted would leave it partly run, which
    /// the live resources' state doesn't model. A plan has one batch until
    /// `graph-queues`, which `TODO.md` asks to handle that.
    ///
    /// # Errors
    ///
    /// Returns the first error translating or submitting returns.
    ///
    /// # Panics
    ///
    /// Panics if the plan's last batch isn't on the graphics queue, which
    /// is a bug in the compiler.
    fn submit(
        &mut self,
        plan: &Plan,
        queues: &[Arc<dyn Queue>; 3],
        workers: &dyn WorkerPool,
        uploads: &[GpuTimepoint],
        unit_commands: usize,
    ) -> RhiResult<(FinalBatch, Vec<GpuTimepoint>)> {
        // Every batch's lists, in the order they run: each pass's, with the
        // frame's first list before the first graphics batch's and its last
        // after the last batch's. The memory is kept from frame to frame.
        let mut lists = reuse(&mut self.ordered);
        lists.extend(
            self.lists
                .iter_mut()
                .map(|list| &list.get_mut().unwrap_or_else(PoisonError::into_inner).list),
        );
        let last = plan.batches.len() - 1;
        let first_graphics = plan
            .batches
            .iter()
            .position(|batch| batch.kind == QueueKind::Graphics);
        // How many passes each batch runs: those of its groups, which may be
        // none.
        let batch_passes = |batch: &crate::compile::Batch| -> usize {
            plan.groups[batch.groups.clone()]
                .iter()
                .map(|group| group.passes.len())
                .sum()
        };
        let has_start = self.start.command_count() > 0;
        if let Some(first_graphics) = first_graphics.filter(|_| has_start) {
            // The passes run in batch order, so the first graphics batch's
            // start after every pass of the batches before it.
            let at = plan.batches[..first_graphics]
                .iter()
                .map(batch_passes)
                .sum();
            lists.insert(at, &self.start);
        }
        if self.end.command_count() > 0 {
            lists.push(&self.end);
        }

        // The translation units, with the batch of each, as ranges of the
        // lists.
        self.units.clear();
        let mut start = 0;
        for (index, batch) in plan.batches.iter().enumerate() {
            let mut end = start + batch_passes(batch);
            if Some(index) == first_graphics && has_start {
                end += 1;
            }
            if index == last && self.end.command_count() > 0 {
                end += 1;
            }
            self.partitioned.clear();
            partition(
                lists[start..end].iter().map(|list| list.command_count()),
                unit_commands,
                &mut self.partitioned,
            );
            self.units.extend(
                self.partitioned
                    .iter()
                    .map(|unit| (index, start + unit.start..start + unit.end)),
            );
            start = end;
        }

        self.translated.clear();
        self.translated
            .resize_with(self.units.len(), || Mutex::new(None));
        let (units, translated) = (&self.units, &self.translated);
        let translate = |index: usize| {
            let (batch, range) = &units[index];
            let queue = queue(queues, plan.batches[*batch].kind);
            let result = queue.translate_lists(&lists[range.clone()]);
            *translated[index]
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = Some(result);
        };
        workers.for_each(units.len(), &translate);
        restore(&mut self.ordered, lists);
        let mut translated = self.translated.iter_mut().map(|result| {
            result
                .get_mut()
                .unwrap_or_else(PoisonError::into_inner)
                .take()
                .expect("every unit is translated")
        });

        let mut unit_batches = self.units.iter().map(|&(batch, _)| batch).peekable();
        let mut submitted = Vec::with_capacity(last);
        for (index, batch) in plan.batches.iter().enumerate() {
            let mut command_buffers = Vec::new();
            while unit_batches.next_if_eq(&index).is_some() {
                command_buffers.push(translated.next().expect("one result per unit")?);
            }
            let wait_for = if Some(index) == first_graphics {
                uploads
            } else {
                &[]
            };
            if index == last {
                assert_eq!(
                    batch.kind,
                    QueueKind::Graphics,
                    "the last batch of frame graph \"{}\" isn't on the graphics queue",
                    plan.label
                );
                let final_batch = FinalBatch {
                    command_buffers,
                    wait_for: wait_for.to_vec(),
                };
                return Ok((final_batch, submitted));
            }
            submitted.push(queue(queues, batch.kind).submit(SubmitDesc {
                command_buffers,
                wait_for,
            })?);
        }
        unreachable!("a plan has a batch")
    }
}

/// The render state of a fullscreen pass's draw: the RHI's default, culling
/// nothing, since the triangle's winding needn't matter, and with no depth
/// test, since a fullscreen pass has only colour attachments.
fn fullscreen_state() -> RenderState {
    RenderState::default().cull(CullMode::None).depth(None)
}

/// `cache`'s memory, emptied, as a vector of references that live less
/// long.
///
/// The two types differ only in lifetime, so collecting the empty vector
/// through `map` reuses its allocation: the standard library collects a
/// `vec::IntoIter` in place when the element types' sizes and alignments
/// match. That's an optimization, not a documented guarantee. If a release
/// stopped making it, this would still be correct, but allocate each frame,
/// which the executing benchmark's count of `execute`'s allocations would
/// show, and nothing else would, since the check doesn't run it.
fn reuse<'a, T: ?Sized>(cache: &mut Vec<&'static T>) -> Vec<&'a T> {
    cache.clear();
    mem::take(cache)
        .into_iter()
        .map(|_| unreachable!("the cache is empty"))
        .collect()
}

/// Gives `cache` back the memory of `references`, which [`reuse`] lent,
/// emptied, by collecting in place as `reuse` does.
fn restore<T: ?Sized>(cache: &mut Vec<&'static T>, mut references: Vec<&T>) {
    references.clear();
    *cache = references
        .into_iter()
        .map(|_| unreachable!("the references were cleared"))
        .collect();
}

/// What every pass's recording job reads.
struct Shared<'a, D> {
    /// The plan.
    plan: &'a Plan,
    /// The description it was compiled from.
    desc: &'a GraphDesc,
    /// The technique's programs, by name.
    programs: &'a [(String, Program)],
    /// The description's samplers, indexed by `SamplerId`.
    samplers: &'a [Sampler],
    /// What looks up heap indices and addresses, and textures' sizes.
    resources: &'a dyn GpuResources,
    /// The frame's transient memory.
    transient: &'a TransientFrame,
    /// The output's size.
    output: Extent2d,
    /// The recorders.
    recorders: &'a Recorders<D>,
    /// The frame's data.
    data: &'a D,
}

/// Records the pass at `index` in the plan's passes into `list`, with the
/// frame's handles `bound`.
///
/// # Errors
///
/// Returns the error its recorder returns.
///
/// # Panics
///
/// Panics if no recorder of the pass's kind is registered under the name
/// it gives, or the recorder leaves a debug region or timing scope open.
fn record_pass<D>(
    pass_list: &mut PassList,
    index: usize,
    shared: &Shared<'_, D>,
    bound: &BoundResources,
) -> RhiResult<()> {
    let PassList {
        list,
        barriers,
        render_pass,
        group_barriers,
        push_values,
        push_data,
    } = pass_list;
    let planned = &shared.plan.passes[index];
    let pass = &shared.plan.expanded[planned.pass].pass;
    list.reset();
    if let Some(range) = group_barriers {
        barriers.clear();
        commands::barriers(&shared.plan.barriers[range.clone()], bound, barriers);
        if !barriers.is_empty() {
            list.barrier(barriers);
        }
    }
    list.begin_debug_region(&pass.name);
    list.begin_timing(&pass.name);
    let extent = match &planned.render_pass {
        Some(planned) => {
            commands::fill_render_pass(planned, bound, render_pass);
            list.begin_render_pass(render_pass);
            let extent = render_pass_extent(shared, planned, bound);
            list.set_viewport(&Viewport::from_extent(extent));
            list.set_scissor(Rect2d::from_extent(extent));
            extent
        }
        None => shared.output,
    };
    let context = PassContext::new(
        PassNames {
            desc: shared.desc,
            pass,
            extent,
            bound,
            programs: shared.programs,
            samplers: shared.samplers,
        },
        shared.resources,
        shared.transient,
    );
    let result = match &pass.kind {
        PassKind::Fullscreen { program } => {
            fill_push_data(pass, shared, bound, push_values, push_data).map(|()| {
                list.set_render_state(&fullscreen_state());
                list.bind_program(context.program(program));
                if !push_data.is_empty() {
                    list.push_data(0, push_data);
                }
                list.draw(3, 1);
            })
        }
        PassKind::Compute(ComputeRecorder::Dispatch(program)) => {
            fill_push_data(pass, shared, bound, push_values, push_data).map(|()| {
                list.bind_program(context.program(program));
                if !push_data.is_empty() {
                    list.push_data(0, push_data);
                }
                list.dispatch(dispatch_groups(pass, shared, bound));
            })
        }
        _ => record_with_recorder(list, pass, &context, shared),
    };
    if planned.render_pass.is_some() {
        list.end_render_pass();
    }
    list.end_timing();
    list.end_debug_region();
    result
}

/// Records `pass` into `list` with its recorder, told about it by
/// `context`.
///
/// # Errors
///
/// Returns the error the recorder returns.
///
/// # Panics
///
/// Panics if no recorder of the pass's kind is registered under the name
/// it gives, or the recorder leaves a debug region or timing scope open.
fn record_with_recorder<D>(
    list: &mut CommandList,
    pass: &PassDesc,
    context: &PassContext<'_>,
    shared: &Shared<'_, D>,
) -> RhiResult<()> {
    let missing = |kind: &str, recorder: &str| -> ! {
        panic!(
            "pass \"{}\" is recorded by the {kind} recorder \"{recorder}\", which isn't registered",
            pass.name
        )
    };
    match &pass.kind {
        PassKind::Raster { recorder } => {
            let record = shared
                .recorders
                .raster_recorder(recorder)
                .unwrap_or_else(|| missing("raster", recorder));
            let mut commands = RasterCommands::new(list);
            let result = record(context, shared.data, &mut commands);
            if result.is_ok() {
                commands.check_closed();
            }
            result
        }
        PassKind::Compute(ComputeRecorder::Recorder(recorder)) => {
            let record = shared
                .recorders
                .compute_recorder(recorder)
                .unwrap_or_else(|| missing("compute", recorder));
            let mut commands = ComputeCommands::new(list);
            let result = record(context, shared.data, &mut commands);
            if result.is_ok() {
                commands.check_closed();
            }
            result
        }
        PassKind::Transfer { recorder } => {
            let record = shared
                .recorders
                .transfer_recorder(recorder)
                .unwrap_or_else(|| missing("transfer", recorder));
            let mut commands = TransferCommands::new(list);
            let result = record(context, shared.data, &mut commands);
            if result.is_ok() {
                commands.check_closed();
            }
            result
        }
        PassKind::Fullscreen { .. } | PassKind::Compute(ComputeRecorder::Dispatch(_)) => {
            unreachable!("the graph records its own passes")
        }
    }
}

/// Fills `push_data` with the push data of `pass`, which the graph records,
/// from its bindings, with the frame's handles `bound`: each bound
/// texture's heap index, of a storage view if its accesses use the
/// `General` layout, as shaders' storage reads and writes do, and of a
/// sampled view if not, each bound buffer's address, each sampler's heap
/// index, and each constant. `push_values` holds what each
/// use puts there.
///
/// # Errors
///
/// Returns an error if a texture view's descriptor can't be written, such
/// as when the resource heap is full.
fn fill_push_data<D>(
    pass: &PassDesc,
    shared: &Shared<'_, D>,
    bound: &BoundResources,
    push_values: &mut Vec<Option<PushValue>>,
    push_data: &mut Vec<u8>,
) -> RhiResult<()> {
    push_values.clear();
    push_values.resize(pass.uses.len(), None);
    for binding in &pass.bindings {
        let Binding::Use(index) = *binding else {
            continue;
        };
        let used = &pass.uses[index];
        push_values[index] = Some(match &used.resource {
            ResourceUse::Texture(part) => {
                let texture = bound.textures[part.texture.index()]
                    .expect("every texture a pass that runs uses is bound")
                    .texture;
                let subresource = part.subresource.clone();
                let view = if used.access.layout() == Some(Layout::General) {
                    TextureView::Storage(subresource)
                } else {
                    TextureView::Sampled(subresource)
                };
                PushValue::Index(shared.resources.texture_index(texture, view)?)
            }
            ResourceUse::Buffer(buffer) => {
                let buffer = bound.buffers[buffer.index()]
                    .expect("every buffer a pass that runs uses is bound")
                    .buffer;
                PushValue::Address(shared.resources.buffer_address(buffer))
            }
            ResourceUse::Repeated(_) => {
                unreachable!("expanding a valid description resolves every relative mip")
            }
        });
    }
    push_data::fill(
        pass,
        |index| push_values[index].expect("every bound use has a value"),
        |sampler| {
            shared
                .resources
                .sampler_index(shared.samplers[sampler.index()])
        },
        push_data,
    );
    Ok(())
}

/// How many workgroups `pass`, a compute pass the graph dispatches, runs
/// along each axis: its fixed count, or enough workgroups of its group's
/// invocations to cover a mip, whose size is its shape's, or for an
/// import, its texture's, which `bound` gives.
///
/// # Panics
///
/// Panics, naming the pass, if it's sized by a mip of an import that the
/// import's texture doesn't have.
fn dispatch_groups<D>(pass: &PassDesc, shared: &Shared<'_, D>, bound: &BoundResources) -> [u32; 3] {
    let size = pass
        .dispatch
        .expect("validation gives every pass the graph dispatches a size");
    let (texture, mip, group) = match size {
        DispatchSize::Groups(groups) => return groups,
        DispatchSize::MipOf {
            texture,
            mip: TargetMip::Index(mip),
            group,
        } => (texture, mip, group),
        DispatchSize::MipOf {
            mip: TargetMip::Relative(_),
            ..
        } => unreachable!("expansion resolves the mip of each repetition's size"),
    };
    let extent = match shared.plan.textures[texture.index()] {
        Some(shape) => shape.extent,
        None => {
            let handle = bound.textures[texture.index()]
                .expect("binding checks that an import a dispatch is sized by is bound")
                .texture;
            let info = shared.resources.texture_info(handle);
            assert!(
                mip < info.mip_levels,
                "pass \"{}\" sizes its dispatch by mip {mip} of \"{}\", which has {} mips",
                pass.name,
                shared.plan.texture_names[texture.index()],
                info.mip_levels
            );
            info.extent
        }
    };
    let Extent3d {
        width,
        height,
        depth,
    } = mip_extent(extent, mip);
    let texels = [width, height, depth];
    [0, 1, 2].map(|axis| texels[axis].div_ceil(group[axis]))
}

/// The size of `planned`'s attachments: its first's mip, from its shape,
/// or for an import, from its texture, which `bound` gives.
fn render_pass_extent<D>(
    shared: &Shared<'_, D>,
    planned: &PlannedRenderPass,
    bound: &BoundResources,
) -> Extent2d {
    let (texture, mip) = planned
        .colour
        .first()
        .map(|attachment| (attachment.texture, attachment.mip))
        .or_else(|| {
            planned
                .depth
                .as_ref()
                .map(|attachment| (attachment.texture, attachment.mip))
        })
        .expect("a render pass has an attachment");
    let (width, height) = match shared.plan.textures[texture] {
        Some(shape) => shape.mip_size(mip),
        None => {
            let handle = bound.textures[texture]
                .expect("every texture a render pass names is bound")
                .texture;
            let extent = mip_extent(shared.resources.texture_info(handle).extent, mip);
            (extent.width, extent.height)
        }
    };
    Extent2d { width, height }
}

/// The queue in `queues` that passes of `kind` run on.
fn queue(queues: &[Arc<dyn Queue>; 3], kind: QueueKind) -> &dyn Queue {
    let [graphics, compute, transfer] = queues;
    match kind {
        QueueKind::Graphics => &**graphics,
        QueueKind::Compute => &**compute,
        QueueKind::Transfer => &**transfer,
    }
}

impl FrameGraph {
    /// Records, translates and submits a frame rendering to `frame`'s
    /// output, which `output` describes, compiling a plan first if the
    /// technique, the output, the queues or the schedule changed.
    /// `recorders` record the passes the technique leaves to code, reading
    /// `data`, and `workers` run the jobs that record and translate.
    ///
    /// Returns the last graphics batch, for the caller to present or
    /// submit, and then report with [`submitted`](Self::submitted), so its
    /// passes' timings are collected. Each frame collects the timings of
    /// earlier frames that have completed, for [`timings`](Self::timings).
    ///
    /// # Errors
    ///
    /// Returns the compile errors if the technique's graph doesn't compile,
    /// or the RHI's error if a resource can't be created, a recorder
    /// returns one, or translating or submitting fails. No frame is run,
    /// and the next tries again: its uploads weren't acquired, so give them
    /// to the next frame too.
    ///
    /// # Panics
    ///
    /// Panics if no technique has been set, a pass names a recorder that
    /// isn't registered, or a recorder panics or leaves a debug region or
    /// timing scope open.
    pub fn execute<D: Sync>(
        &mut self,
        frame: &Frame<'_>,
        output: &OutputDesc,
        recorders: &Recorders<D>,
        data: &D,
        workers: &dyn WorkerPool,
    ) -> Result<FinalBatch, ExecuteError> {
        let inputs = self.compile_inputs(output);
        let Self {
            label,
            queues,
            technique,
            generation,
            plans,
            resources,
            recording,
            timings,
            unit_commands,
            ..
        } = self;
        timings.starting();
        timings.collect(queues)?;
        let technique: &Technique = running(technique.as_ref(), label);
        let prepared = plans.prepare(technique, *generation, &inputs)?;
        let plan = prepared.plan;
        if recording.plan != Some(prepared.number) {
            recording.make_lists(plan);
            recording.plan = Some(prepared.number);
        }
        let desc = technique.desc();
        recording.bind(desc, plan, frame, &**resources, prepared.live);
        recording.record_ends(plan, frame.uploads, prepared.live.handover());
        let shared = Shared {
            plan,
            desc,
            programs: technique.programs(),
            samplers: technique.samplers(),
            resources: &**resources,
            transient: frame.transient,
            output: output.extent,
            recorders,
            data,
        };
        recording.record_passes(&shared, workers)?;
        let uploads: Vec<GpuTimepoint> = frame
            .uploads
            .iter()
            .map(|upload| upload.timepoint)
            .collect();
        let (final_batch, submitted) =
            recording.submit(plan, queues, workers, &uploads, *unit_commands)?;
        prepared.live.frame_submitted(plan);
        timings.executed(submitted);
        Ok(final_batch)
    }
}
