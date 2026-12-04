//! The textures and buffers the executor has created for its plan, kept
//! from one compile to the next (design 0003, "Executing", "Deriving
//! barriers").
//!
//! When a new plan is compiled, a persistent resource whose name and
//! description are unchanged is kept, with its contents. Every other
//! resource the new plan needs is created, and every resource of the old
//! plan's that isn't kept is destroyed, through the RHI's deferred
//! destruction, so frames in flight finish with it. Transient resources
//! are never kept: a new one has no last frame to be ordered after, so its
//! first barrier is from [`Access::None`], which a resource the frames in
//! flight still use mustn't be.
//!
//! A kept resource is wherever the frames before left each part of it,
//! which the new plan's barriers don't know. So each persistent resource
//! keeps the accesses each subresource was left in by the latest frame that
//! used it, and the first frame after a compile moves each part the new
//! plan uses from them, or from [`Access::None`] for a part no frame has
//! used, to the accesses the new plan ends a frame with, where its first
//! barriers expect it. Those are the handover barriers.

use std::mem;
use std::sync::Arc;

use std::ops::Range;

use clockwork_rhi::{
    Access, AccessSet, Barrier, Buffer, GpuResources, RhiResult, Subresource, Texture,
};

use crate::Plan;
use crate::barriers::BarrierTarget;
use crate::commands::{BoundBuffer, BoundResources, BoundTexture};
use crate::resources::{CreatedBuffer, CreatedResources, CreatedTexture};

/// The resources created for the current plan, which it destroys when
/// it's dropped.
#[derive(Debug)]
pub(crate) struct LiveResources {
    /// What creates and destroys them.
    resources: Arc<dyn GpuResources>,
    /// Each texture, indexed by `TextureId`, or `None` for one the plan
    /// doesn't create.
    textures: Vec<Option<LiveTexture>>,
    /// Each buffer, indexed by `BufferId`, or `None` for one the plan
    /// doesn't create.
    buffers: Vec<Option<LiveBuffer>>,
    /// The barriers the next frame records before its first pass, moving
    /// kept resources to where the plan expects them.
    handover: Vec<Barrier>,
    /// Whether no frame has been submitted since the plan was compiled, so
    /// each persistent resource's latest accesses are yet to be updated.
    unsettled: bool,
}

/// A texture created for a plan.
#[derive(Debug)]
struct LiveTexture {
    /// Its name.
    name: String,
    /// What it was created as.
    created: CreatedTexture,
    /// Its handle.
    texture: Texture,
    /// Whether no frame has run since it was created.
    fresh: bool,
    /// For a persistent texture, the accesses each subresource was left in
    /// by the latest frame that used it, by mip then layer, or `None` for
    /// one no frame has used. Empty for a transient texture.
    latest: Vec<Option<AccessSet>>,
}

/// A buffer created for a plan.
#[derive(Debug)]
struct LiveBuffer {
    /// Its name.
    name: String,
    /// What it was created as.
    created: CreatedBuffer,
    /// Its handle.
    buffer: Buffer,
    /// Whether no frame has run since it was created.
    fresh: bool,
    /// For a persistent buffer, the accesses the latest frame that used it
    /// left it in, or `None` if no frame has.
    latest: Option<AccessSet>,
}

impl LiveResources {
    /// No resources yet, created and destroyed through `resources`.
    pub(crate) fn new(resources: Arc<dyn GpuResources>) -> Self {
        Self {
            resources,
            textures: Vec::new(),
            buffers: Vec::new(),
            handover: Vec::new(),
            unsettled: false,
        }
    }

    /// Makes the resources those `created` lists for `plan`: keeps each
    /// persistent resource whose name and description are unchanged,
    /// creates the rest, and destroys what isn't kept. Records the handover
    /// barriers the next frame needs.
    ///
    /// # Errors
    ///
    /// Returns an error if a resource can't be created. Those created for
    /// `plan` are destroyed, and the resources are left as they were.
    pub(crate) fn update(&mut self, plan: &Plan, created: &CreatedResources) -> RhiResult<()> {
        let (texture_sources, buffer_sources) = self.sources(plan, created)?;
        let mut old_textures = mem::take(&mut self.textures);
        let mut old_buffers = mem::take(&mut self.buffers);
        self.handover.clear();

        for (index, source) in texture_sources.into_iter().enumerate() {
            let live = source.map(|source| match source {
                Source::Kept(old) => old_textures[old].take().expect("each is kept once"),
                Source::CreatedResources(texture) => {
                    let created = created.textures[index].expect("it's created");
                    let subresources = if created.persistent {
                        created.shape.mips as usize * created.shape.layers as usize
                    } else {
                        0
                    };
                    LiveTexture {
                        name: plan.texture_names[index].clone(),
                        created,
                        texture,
                        fresh: true,
                        latest: vec![None; subresources],
                    }
                }
            });
            self.textures.push(live);
        }
        for (index, source) in buffer_sources.into_iter().enumerate() {
            let live = source.map(|source| match source {
                Source::Kept(old) => old_buffers[old].take().expect("each is kept once"),
                Source::CreatedResources(buffer) => LiveBuffer {
                    name: plan.buffer_names[index].clone(),
                    created: created.buffers[index].expect("it's created"),
                    buffer,
                    fresh: true,
                    latest: None,
                },
            });
            self.buffers.push(live);
        }

        for texture in old_textures.into_iter().flatten() {
            self.resources.destroy_texture(texture.texture);
        }
        for buffer in old_buffers.into_iter().flatten() {
            self.resources.destroy_buffer(buffer.buffer);
        }
        self.record_handover(plan);
        self.unsettled = true;
        Ok(())
    }

    /// Where each resource `created` lists for `plan` comes from, indexed by
    /// `TextureId` and `BufferId`, or `None` for one it doesn't create:
    /// kept, or created now, in order, as textures then buffers.
    ///
    /// # Errors
    ///
    /// Returns an error if one can't be created, after destroying those
    /// created before it.
    #[expect(
        clippy::type_complexity,
        reason = "a pair of lists, one per kind, each read once"
    )]
    fn sources(
        &self,
        plan: &Plan,
        created: &CreatedResources,
    ) -> RhiResult<(Vec<Option<Source<Texture>>>, Vec<Option<Source<Buffer>>>)> {
        let mut textures = Vec::with_capacity(created.textures.len());
        let mut buffers = Vec::with_capacity(created.buffers.len());
        let result = (|| {
            for (index, created) in created.textures.iter().enumerate() {
                let source = created
                    .map(|created| {
                        let name = &plan.texture_names[index];
                        let kept = created.persistent.then(|| {
                            self.textures.iter().position(|live| {
                                live.as_ref().is_some_and(|live| {
                                    live.name == *name && live.created == created
                                })
                            })
                        });
                        match kept.flatten() {
                            Some(old) => Ok(Source::Kept(old)),
                            None => self
                                .resources
                                .create_texture(&created.desc(name))
                                .map(Source::CreatedResources),
                        }
                    })
                    .transpose()?;
                textures.push(source);
            }
            for (index, created) in created.buffers.iter().enumerate() {
                let source = created
                    .map(|created| {
                        let name = &plan.buffer_names[index];
                        let kept = created.persistent.then(|| {
                            self.buffers.iter().position(|live| {
                                live.as_ref().is_some_and(|live| {
                                    live.name == *name && live.created == created
                                })
                            })
                        });
                        match kept.flatten() {
                            Some(old) => Ok(Source::Kept(old)),
                            None => self
                                .resources
                                .create_buffer(&created.desc(name))
                                .map(Source::CreatedResources),
                        }
                    })
                    .transpose()?;
                buffers.push(source);
            }
            Ok(())
        })();
        match result {
            Ok(()) => Ok((textures, buffers)),
            Err(error) => {
                for source in textures.into_iter().flatten() {
                    if let Source::CreatedResources(texture) = source {
                        self.resources.destroy_texture(texture);
                    }
                }
                for source in buffers.into_iter().flatten() {
                    if let Source::CreatedResources(buffer) = source {
                        self.resources.destroy_buffer(buffer);
                    }
                }
                Err(error)
            }
        }
    }

    /// Records the barriers that move each part `plan` uses of each kept
    /// persistent resource from its latest accesses to those the plan ends
    /// a frame with: one for each run of a mip's layers with the same latest
    /// accesses, joined across neighbouring mips with the same runs. A
    /// resource created for the plan needs none: its first barriers are
    /// from [`Access::None`].
    fn record_handover(&mut self, plan: &Plan) {
        for end in &plan.ends {
            match &end.target {
                BarrierTarget::Texture(index, part) => {
                    let live = self.textures[*index]
                        .as_ref()
                        .expect("a persistent texture a pass uses is created");
                    if live.fresh {
                        continue;
                    }
                    for (mips, layers, latest) in texture_runs(live, part) {
                        if latest != Some(end.accesses) {
                            self.handover.push(Barrier::subresource(
                                live.texture,
                                Subresource { mips, layers },
                                latest.unwrap_or(Access::None.into()),
                                end.accesses,
                            ));
                        }
                    }
                }
                BarrierTarget::Buffer(index) => {
                    let live = self.buffers[*index]
                        .as_ref()
                        .expect("a persistent buffer a pass uses is created");
                    if !live.fresh && live.latest != Some(end.accesses) {
                        self.handover.push(Barrier::buffer(
                            live.buffer,
                            live.latest.unwrap_or(Access::None.into()),
                            end.accesses,
                        ));
                    }
                }
                BarrierTarget::Global => unreachable!("a part is of one resource"),
            }
        }
    }

    /// The barriers the next frame records before its first pass.
    pub(crate) fn handover(&self) -> &[Barrier] {
        &self.handover
    }

    /// Sets each resource's entry in `bound`, whose lists are as long as the
    /// plan's description's, leaving those it doesn't create.
    pub(crate) fn bind(&self, bound: &mut BoundResources) {
        for (index, live) in self.textures.iter().enumerate() {
            if let Some(live) = live {
                bound.textures[index] = Some(BoundTexture {
                    texture: live.texture,
                    mips: live.created.shape.mips,
                    layers: live.created.shape.layers,
                    fresh: live.fresh,
                });
            }
        }
        for (index, live) in self.buffers.iter().enumerate() {
            if let Some(live) = live {
                bound.buffers[index] = Some(BoundBuffer {
                    buffer: live.buffer,
                    fresh: live.fresh,
                });
            }
        }
    }

    /// Notes that a frame of `plan` has been submitted, or handed to the
    /// caller to submit: no resource is fresh any more, the handover is
    /// done, and each persistent resource's latest accesses are those `plan`
    /// ends a frame with, for the parts it uses. Call it only then: a frame
    /// that failed before it changed no resource, so the next frame must
    /// start as this one did. Does nothing after the first frame of a plan.
    pub(crate) fn frame_submitted(&mut self, plan: &Plan) {
        if !self.unsettled {
            return;
        }
        for end in &plan.ends {
            match &end.target {
                BarrierTarget::Texture(index, part) => {
                    let live = self.textures[*index]
                        .as_mut()
                        .expect("a persistent texture a pass uses is created");
                    let layers = live.created.shape.layers as usize;
                    for mip in part.mips.clone() {
                        let row = mip as usize * layers;
                        live.latest
                            [row + part.layers.start as usize..row + part.layers.end as usize]
                            .fill(Some(end.accesses));
                    }
                }
                BarrierTarget::Buffer(index) => {
                    let live = self.buffers[*index]
                        .as_mut()
                        .expect("a persistent buffer a pass uses is created");
                    live.latest = Some(end.accesses);
                }
                BarrierTarget::Global => unreachable!("a part is of one resource"),
            }
        }
        for live in self.textures.iter_mut().flatten() {
            live.fresh = false;
        }
        for live in self.buffers.iter_mut().flatten() {
            live.fresh = false;
        }
        self.handover.clear();
        self.unsettled = false;
    }
}

impl Drop for LiveResources {
    fn drop(&mut self) {
        for live in self.textures.iter().flatten() {
            self.resources.destroy_texture(live.texture);
        }
        for live in self.buffers.iter().flatten() {
            self.resources.destroy_buffer(live.buffer);
        }
    }
}

/// The runs of `live`'s subresources in `part` that share their latest
/// accesses: the layers of each mip, split where their latest accesses
/// change, with runs over the same layers and accesses on neighbouring mips
/// joined. Each is its mips, its layers and their latest accesses.
fn texture_runs(
    live: &LiveTexture,
    part: &Subresource,
) -> Vec<(Range<u32>, Range<u32>, Option<AccessSet>)> {
    let layers = live.created.shape.layers as usize;
    let mut runs: Vec<(Range<u32>, Range<u32>, Option<AccessSet>)> = Vec::new();
    for mip in part.mips.clone() {
        let row = &live.latest[mip as usize * layers..(mip as usize + 1) * layers];
        let mut layer = part.layers.start;
        while layer < part.layers.end {
            let latest = row[layer as usize];
            let start = layer;
            while layer < part.layers.end && row[layer as usize] == latest {
                layer += 1;
            }
            let joined = runs.iter_mut().find(|(mips, run, accesses)| {
                mips.end == mip && *run == (start..layer) && *accesses == latest
            });
            match joined {
                Some((mips, ..)) => mips.end = mip + 1,
                None => runs.push((mip..mip + 1, start..layer, latest)),
            }
        }
    }
    runs
}

/// Where a resource a plan creates comes from.
#[derive(Debug, Clone, Copy)]
enum Source<H> {
    /// Kept from the old plan: the index of its old entry.
    Kept(usize),
    /// Created for the new plan, with this handle.
    CreatedResources(H),
}

#[cfg(test)]
mod tests {
    use clockwork_rhi::test_support::{unissued_buffer, unissued_texture};
    use clockwork_rhi::{Access, Extent3d, Format, RhiError};

    use super::*;
    use crate::fake_resources::FakeResources;
    use crate::resources::created;
    use crate::validate::test_support::{finished, inputs};
    use crate::{
        ComputeRecorder, GraphDesc, ImportDesc, MipCount, TextureSize, TransientTexture, compile,
    };

    /// A 256 × 256 texture of `format`, with one mip and one layer.
    fn texture(format: Format) -> TransientTexture {
        TransientTexture::new(format, TextureSize::Fixed(Extent3d::new_2d(256, 256)))
    }

    /// The persistent texture "history": 256 × 256, with two mips.
    fn history(format: Format) -> TransientTexture {
        TransientTexture {
            mips: MipCount::Count(2),
            ..texture(format)
        }
    }

    /// A graph that writes and samples mip 0 of the persistent texture
    /// "history", of `format`, and a transient texture, and writes and reads
    /// a persistent and a transient buffer. It reads an import, and declares
    /// a persistent buffer no pass uses.
    fn first(format: Format) -> GraphDesc {
        let mut graph = GraphDesc::new("first");
        let history = graph.persistent_texture("history", history(format));
        let scratch = graph.transient_texture("scratch", texture(Format::Rgba16Float));
        let lut = graph.import_texture(
            "lut",
            ImportDesc {
                before: Access::ComputeShaderSampledRead.into(),
                after: Access::ComputeShaderSampledRead.into(),
            },
        );
        let counters = graph.persistent_buffer("counters", 64);
        let temp = graph.transient_buffer("temp", 64);
        graph.persistent_buffer("spare", 64);
        graph
            .compute_pass("accumulate", ComputeRecorder::recorder("accumulate"))
            .write(history.mip(0), Access::ComputeShaderWrite)
            .write(scratch, Access::ComputeShaderWrite)
            .write(counters, Access::ComputeShaderWrite)
            .write(temp, Access::ComputeShaderWrite);
        graph
            .compute_pass("resolve", ComputeRecorder::recorder("resolve"))
            .read(history.mip(0), Access::ComputeShaderSampledRead)
            .read(scratch, Access::ComputeShaderSampledRead)
            .read(lut, Access::ComputeShaderSampledRead)
            .read(counters, Access::ComputeShaderRead)
            .read(temp, Access::ComputeShaderRead)
            .side_effects();
        graph
    }

    /// A graph that writes both mips of "history", declared second, then
    /// samples them, so it ends the frame sampled, and writes then reads
    /// "counters".
    fn second() -> GraphDesc {
        let mut graph = GraphDesc::new("second");
        let other = graph.transient_texture("other", texture(Format::Rgba16Float));
        let history = graph.persistent_texture("history", history(Format::Rgba16Float));
        let counters = graph.persistent_buffer("counters", 64);
        graph
            .compute_pass("rebuild", ComputeRecorder::recorder("rebuild"))
            .write(history.mip(0), Access::ComputeShaderWrite)
            .write(history.mip(1), Access::ComputeShaderWrite)
            .write(other, Access::ComputeShaderWrite)
            .write(counters, Access::ComputeShaderWrite);
        graph
            .compute_pass("show", ComputeRecorder::recorder("show"))
            .read(history, Access::ComputeShaderSampledRead)
            .read(other, Access::ComputeShaderSampledRead)
            .read(counters, Access::ComputeShaderRead)
            .side_effects();
        graph
    }

    /// A graph that samples "history" and reads "counters", then writes
    /// both, so they end the frame written. The first pass has side effects,
    /// so it isn't culled, and "history" keeps its usage.
    fn third() -> GraphDesc {
        let mut graph = GraphDesc::new("third");
        let history = graph.persistent_texture("history", history(Format::Rgba16Float));
        let counters = graph.persistent_buffer("counters", 64);
        graph
            .compute_pass("look", ComputeRecorder::recorder("look"))
            .read(history, Access::ComputeShaderSampledRead)
            .read(counters, Access::ComputeShaderRead)
            .side_effects();
        graph
            .compute_pass("write", ComputeRecorder::recorder("write"))
            .write(history.mip(0), Access::ComputeShaderWrite)
            .write(history.mip(1), Access::ComputeShaderWrite)
            .write(counters, Access::ComputeShaderWrite)
            .side_effects();
        graph
    }

    /// A graph that uses `layers` of every mip of the persistent texture
    /// array "slices", with two mips and four layers: it copies to them then
    /// samples them if `copy_first`, so they end the frame sampled, and the
    /// other way round if not.
    fn slices(layers: Range<u32>, copy_first: bool) -> GraphDesc {
        let mut graph = GraphDesc::new("slices");
        let slices = graph.persistent_texture(
            "slices",
            TransientTexture {
                mips: MipCount::Count(2),
                layers: 4,
                ..texture(Format::Rgba16Float)
            },
        );
        let part = slices.subresource(Subresource {
            mips: 0..Subresource::REMAINING,
            layers,
        });
        let copy = |graph: &mut GraphDesc| {
            graph
                .transfer_pass("copy", "copy")
                .write(part.clone(), Access::CopyWrite)
                .side_effects();
        };
        let sample = |graph: &mut GraphDesc| {
            graph
                .compute_pass("sample", ComputeRecorder::recorder("sample"))
                .read(part.clone(), Access::ComputeShaderSampledRead)
                .side_effects();
        };
        if copy_first {
            copy(&mut graph);
            sample(&mut graph);
        } else {
            sample(&mut graph);
            copy(&mut graph);
        }
        graph
    }

    /// `graph`, finished and compiled, with the resources it creates.
    fn plan(graph: &GraphDesc) -> (Plan, CreatedResources) {
        let desc = finished(graph);
        let plan = compile(&desc, &inputs()).expect("the graph compiles");
        let created = created(&desc, &plan);
        (plan, created)
    }

    /// A fake, and live resources over it.
    fn live() -> (Arc<FakeResources>, LiveResources) {
        let fake = Arc::new(FakeResources::new());
        let resources: Arc<dyn GpuResources> = fake.clone();
        (fake, LiveResources::new(resources))
    }

    /// Updates `live` for `graph`, and returns its plan.
    fn update(live: &mut LiveResources, graph: &GraphDesc) -> Plan {
        let (plan, created) = plan(graph);
        live.update(&plan, &created).unwrap();
        plan
    }

    /// What `live` binds for `plan`.
    fn bound(live: &LiveResources, plan: &Plan) -> BoundResources {
        let mut bound = BoundResources {
            textures: vec![None; plan.texture_names.len()],
            buffers: vec![None; plan.buffer_names.len()],
        };
        live.bind(&mut bound);
        bound
    }

    /// A texture bound with two mips and one layer, as "history" is.
    fn history_bound(texture: Texture, fresh: bool) -> Option<BoundTexture> {
        Some(BoundTexture {
            texture,
            mips: 2,
            layers: 1,
            fresh,
        })
    }

    /// A texture bound with one mip and one layer.
    fn texture_bound(texture: Texture, fresh: bool) -> Option<BoundTexture> {
        Some(BoundTexture {
            texture,
            mips: 1,
            layers: 1,
            fresh,
        })
    }

    /// The part of "history" that is mip `mip`.
    fn mip(mip: u32) -> Subresource {
        Subresource {
            mips: mip..mip + 1,
            layers: 0..1,
        }
    }

    /// A buffer bound.
    fn buffer_bound(buffer: Buffer, fresh: bool) -> Option<BoundBuffer> {
        Some(BoundBuffer { buffer, fresh })
    }

    /// The first plan creates each transient and persistent resource its
    /// passes use, named for it, and none of the output, imports, or
    /// resources no pass uses. Each is fresh until a frame is recorded.
    #[test]
    fn the_first_plan_creates_what_its_passes_use() {
        let (fake, mut live) = live();
        let plan = update(&mut live, &first(Format::Rgba16Float));

        assert_eq!(
            fake.textures(),
            [
                (unissued_texture(0), "history".to_owned()),
                (unissued_texture(1), "scratch".to_owned()),
            ]
        );
        assert_eq!(
            fake.buffers(),
            [
                (unissued_buffer(0), "counters".to_owned()),
                (unissued_buffer(1), "temp".to_owned()),
            ]
        );
        let bound = bound(&live, &plan);
        assert_eq!(
            bound.textures,
            [
                None,
                history_bound(unissued_texture(0), true),
                texture_bound(unissued_texture(1), true),
                None,
            ]
        );
        assert_eq!(
            bound.buffers,
            [
                buffer_bound(unissued_buffer(0), true),
                buffer_bound(unissued_buffer(1), true),
                None,
            ]
        );

        live.frame_submitted(&plan);
        let bound = self::bound(&live, &plan);
        assert_eq!(bound.textures[1], history_bound(unissued_texture(0), false));
        assert_eq!(bound.buffers[1], buffer_bound(unissued_buffer(1), false));
    }

    /// Compiling the same graph again keeps its persistent resources, which
    /// are where the plan expects them, and creates its transient ones
    /// again, destroying the old.
    #[test]
    fn recompiling_keeps_persistent_and_recreates_transient_resources() {
        let (fake, mut live) = live();
        let plan = update(&mut live, &first(Format::Rgba16Float));
        live.frame_submitted(&plan);
        let plan = update(&mut live, &first(Format::Rgba16Float));

        assert_eq!(fake.destroyed_textures(), [unissued_texture(1)]);
        assert_eq!(fake.destroyed_buffers(), [unissued_buffer(1)]);
        let bound = bound(&live, &plan);
        assert_eq!(bound.textures[1], history_bound(unissued_texture(0), false));
        assert_eq!(bound.textures[2], texture_bound(unissued_texture(2), true));
        assert_eq!(bound.buffers[0], buffer_bound(unissued_buffer(0), false));
        assert_eq!(bound.buffers[1], buffer_bound(unissued_buffer(2), true));
        assert!(live.handover().is_empty());
    }

    /// A new plan finds the persistent resources it keeps by name, whatever
    /// their index, and destroys the resources it doesn't use.
    #[test]
    fn kept_resources_are_found_by_name() {
        let (fake, mut live) = live();
        let plan = update(&mut live, &first(Format::Rgba16Float));
        live.frame_submitted(&plan);
        let plan = update(&mut live, &second());

        assert_eq!(fake.destroyed_textures(), [unissued_texture(1)]);
        assert_eq!(fake.destroyed_buffers(), [unissued_buffer(1)]);
        let bound = bound(&live, &plan);
        assert_eq!(bound.textures[1], texture_bound(unissued_texture(2), true));
        assert_eq!(bound.textures[2], history_bound(unissued_texture(0), false));
        assert_eq!(bound.buffers[0], buffer_bound(unissued_buffer(0), false));
    }

    /// A kept resource is moved from where the latest frames left each part
    /// of it, or from `None` for a part no frame used, to where the new plan
    /// ends a frame. Parts and buffers already there need nothing.
    #[test]
    fn kept_resources_are_handed_over() {
        let (_, mut live) = live();
        let plan = update(&mut live, &first(Format::Rgba16Float));
        live.frame_submitted(&plan);

        let plan = update(&mut live, &second());
        let history = unissued_texture(0);
        assert_eq!(
            live.handover(),
            [Barrier::subresource(
                history,
                mip(1),
                Access::None,
                Access::ComputeShaderSampledRead
            )]
        );
        live.frame_submitted(&plan);

        update(&mut live, &third());
        assert_eq!(
            live.handover(),
            [
                Barrier::subresource(
                    history,
                    mip(0),
                    Access::ComputeShaderSampledRead,
                    Access::ComputeShaderWrite
                ),
                Barrier::subresource(
                    history,
                    mip(1),
                    Access::ComputeShaderSampledRead,
                    Access::ComputeShaderWrite
                ),
                Barrier::buffer(
                    unissued_buffer(0),
                    Access::ComputeShaderRead,
                    Access::ComputeShaderWrite
                ),
            ]
        );
    }

    /// A texture array is handed over in runs of layers that share where
    /// they were left, each across every mip that has the same runs.
    #[test]
    fn layers_are_handed_over_in_runs() {
        let (_, mut live) = live();
        let plan = update(&mut live, &slices(0..2, true));
        live.frame_submitted(&plan);
        update(&mut live, &slices(1..4, false));

        let slices = unissued_texture(0);
        assert_eq!(
            live.handover(),
            [
                Barrier::subresource(
                    slices,
                    Subresource {
                        mips: 0..2,
                        layers: 1..2,
                    },
                    Access::ComputeShaderSampledRead,
                    Access::CopyWrite
                ),
                Barrier::subresource(
                    slices,
                    Subresource {
                        mips: 0..2,
                        layers: 2..4,
                    },
                    Access::None,
                    Access::CopyWrite
                ),
            ]
        );
    }

    /// The handover is from where submitted frames left a resource, so a
    /// plan replaced before any frame of it was submitted changes nothing.
    #[test]
    fn the_handover_is_from_what_submitted_frames_left() {
        let (_, mut live) = live();
        let plan = update(&mut live, &first(Format::Rgba16Float));
        live.frame_submitted(&plan);
        update(&mut live, &third());
        update(&mut live, &second());

        assert_eq!(
            live.handover(),
            [Barrier::subresource(
                unissued_texture(0),
                mip(1),
                Access::None,
                Access::ComputeShaderSampledRead
            )]
        );
    }

    /// A persistent resource whose description changes is created again,
    /// without its contents, so it's fresh and needs no handover.
    #[test]
    fn a_changed_persistent_resource_is_created_again() {
        let (fake, mut live) = live();
        let plan = update(&mut live, &first(Format::Rgba16Float));
        live.frame_submitted(&plan);
        let plan = update(&mut live, &first(Format::Rgba32Float));

        assert_eq!(
            fake.destroyed_textures(),
            [unissued_texture(0), unissued_texture(1)]
        );
        assert_eq!(
            bound(&live, &plan).textures[1],
            history_bound(unissued_texture(2), true)
        );
        assert!(live.handover().is_empty());
    }

    /// When a resource can't be created, those created for the new plan
    /// are destroyed, and the old plan's are left as they were.
    #[test]
    fn a_failed_create_leaves_the_resources_as_they_were() {
        let (fake, mut live) = live();
        let old = update(&mut live, &first(Format::Rgba16Float));
        live.frame_submitted(&old);
        fake.fail_resources_after(1);

        let (plan, created) = plan(&first(Format::Rgba32Float));
        let error = live.update(&plan, &created).unwrap_err();
        assert!(
            matches!(&error, RhiError::OutOfDeviceMemory { label } if label == "scratch"),
            "{error:?}"
        );
        assert_eq!(fake.destroyed_textures(), [unissued_texture(2)]);
        assert!(fake.destroyed_buffers().is_empty());
        let bound = bound(&live, &old);
        assert_eq!(bound.textures[1], history_bound(unissued_texture(0), false));
        assert_eq!(bound.textures[2], texture_bound(unissued_texture(1), false));
    }

    /// Dropping the resources destroys each of them once.
    #[test]
    fn dropping_destroys_every_resource() {
        let (fake, mut live) = live();
        update(&mut live, &first(Format::Rgba16Float));
        drop(live);

        assert_eq!(
            fake.destroyed_textures(),
            [unissued_texture(0), unissued_texture(1)]
        );
        assert_eq!(
            fake.destroyed_buffers(),
            [unissued_buffer(0), unissued_buffer(1)]
        );
    }
}
