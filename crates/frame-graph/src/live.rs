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
//! first barrier is from [`Access::None`](clockwork_rhi::Access::None),
//! which a resource the frames in flight still use mustn't be.
//!
//! A kept resource is wherever the frames before left each part of it,
//! which the new plan's barriers don't know. Moving it to where they
//! expect it, the handover, follows.

use std::mem;
use std::sync::Arc;

use clockwork_rhi::{Buffer, GpuResources, RhiResult, Texture};

use crate::Plan;
use crate::commands::{Bound, BoundBuffer, BoundTexture};
use crate::resources::{Created, CreatedBuffer, CreatedTexture};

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
}

impl LiveResources {
    /// No resources yet, created and destroyed through `resources`.
    pub(crate) fn new(resources: Arc<dyn GpuResources>) -> Self {
        Self {
            resources,
            textures: Vec::new(),
            buffers: Vec::new(),
        }
    }

    /// Makes the resources those `created` lists for `plan`: keeps each
    /// persistent resource whose name and description are unchanged,
    /// creates the rest, and destroys what isn't kept.
    ///
    /// # Errors
    ///
    /// Returns an error if a resource can't be created. Those created for
    /// `plan` are destroyed, and the resources are left as they were.
    pub(crate) fn update(&mut self, plan: &Plan, created: &Created) -> RhiResult<()> {
        let (texture_sources, buffer_sources) = self.sources(plan, created)?;
        let mut old_textures = mem::take(&mut self.textures);
        let mut old_buffers = mem::take(&mut self.buffers);

        for (index, source) in texture_sources.into_iter().enumerate() {
            let live = source.map(|source| match source {
                Source::Kept(old) => old_textures[old].take().expect("each is kept once"),
                Source::Created(texture) => LiveTexture {
                    name: plan.texture_names[index].clone(),
                    created: created.textures[index].expect("it's created"),
                    texture,
                    fresh: true,
                },
            });
            self.textures.push(live);
        }
        for (index, source) in buffer_sources.into_iter().enumerate() {
            let live = source.map(|source| match source {
                Source::Kept(old) => old_buffers[old].take().expect("each is kept once"),
                Source::Created(buffer) => LiveBuffer {
                    name: plan.buffer_names[index].clone(),
                    created: created.buffers[index].expect("it's created"),
                    buffer,
                    fresh: true,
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
        created: &Created,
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
                                .map(Source::Created),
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
                                .map(Source::Created),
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
                    if let Source::Created(texture) = source {
                        self.resources.destroy_texture(texture);
                    }
                }
                for source in buffers.into_iter().flatten() {
                    if let Source::Created(buffer) = source {
                        self.resources.destroy_buffer(buffer);
                    }
                }
                Err(error)
            }
        }
    }

    /// Sets each resource's entry in `bound`, whose lists are as long as the
    /// plan's description's, leaving those it doesn't create.
    pub(crate) fn bind(&self, bound: &mut Bound) {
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

    /// Notes that a frame has been submitted, or handed to the caller to
    /// submit, so no resource is fresh any more. Call it only then: a frame
    /// that failed before it changed no resource, so the next frame must
    /// start as this one did.
    pub(crate) fn frame_submitted(&mut self) {
        for live in self.textures.iter_mut().flatten() {
            live.fresh = false;
        }
        for live in self.buffers.iter_mut().flatten() {
            live.fresh = false;
        }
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

/// Where a resource a plan creates comes from.
#[derive(Debug, Clone, Copy)]
enum Source<H> {
    /// Kept from the old plan: the index of its old entry.
    Kept(usize),
    /// Created for the new plan, with this handle.
    Created(H),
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

    /// `graph`, finished and compiled, with the resources it creates.
    fn plan(graph: &GraphDesc) -> (Plan, Created) {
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
    fn bound(live: &LiveResources, plan: &Plan) -> Bound {
        let mut bound = Bound {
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

        live.frame_submitted();
        let bound = self::bound(&live, &plan);
        assert_eq!(bound.textures[1], history_bound(unissued_texture(0), false));
        assert_eq!(bound.buffers[1], buffer_bound(unissued_buffer(1), false));
    }

    /// Compiling the same graph again keeps its persistent resources, and
    /// creates its transient ones again, destroying the old.
    #[test]
    fn recompiling_keeps_persistent_and_recreates_transient_resources() {
        let (fake, mut live) = live();
        update(&mut live, &first(Format::Rgba16Float));
        live.frame_submitted();
        let plan = update(&mut live, &first(Format::Rgba16Float));

        assert_eq!(fake.destroyed_textures(), [unissued_texture(1)]);
        assert_eq!(fake.destroyed_buffers(), [unissued_buffer(1)]);
        let bound = bound(&live, &plan);
        assert_eq!(bound.textures[1], history_bound(unissued_texture(0), false));
        assert_eq!(bound.textures[2], texture_bound(unissued_texture(2), true));
        assert_eq!(bound.buffers[0], buffer_bound(unissued_buffer(0), false));
        assert_eq!(bound.buffers[1], buffer_bound(unissued_buffer(2), true));
    }

    /// A new plan finds the persistent resources it keeps by name, whatever
    /// their index, and destroys the resources it doesn't use.
    #[test]
    fn kept_resources_are_found_by_name() {
        let (fake, mut live) = live();
        update(&mut live, &first(Format::Rgba16Float));
        live.frame_submitted();
        let plan = update(&mut live, &second());

        assert_eq!(fake.destroyed_textures(), [unissued_texture(1)]);
        assert_eq!(fake.destroyed_buffers(), [unissued_buffer(1)]);
        let bound = bound(&live, &plan);
        assert_eq!(bound.textures[1], texture_bound(unissued_texture(2), true));
        assert_eq!(bound.textures[2], history_bound(unissued_texture(0), false));
        assert_eq!(bound.buffers[0], buffer_bound(unissued_buffer(0), false));
    }

    /// A persistent resource whose description changes is created again,
    /// without its contents, so it's fresh.
    #[test]
    fn a_changed_persistent_resource_is_created_again() {
        let (fake, mut live) = live();
        update(&mut live, &first(Format::Rgba16Float));
        live.frame_submitted();
        let plan = update(&mut live, &first(Format::Rgba32Float));

        assert_eq!(
            fake.destroyed_textures(),
            [unissued_texture(0), unissued_texture(1)]
        );
        assert_eq!(
            bound(&live, &plan).textures[1],
            history_bound(unissued_texture(2), true)
        );
    }

    /// When a resource can't be created, those created for the new plan
    /// are destroyed, and the old plan's are left as they were.
    #[test]
    fn a_failed_create_leaves_the_resources_as_they_were() {
        let (fake, mut live) = live();
        let old = update(&mut live, &first(Format::Rgba16Float));
        live.frame_submitted();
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
