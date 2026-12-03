//! Fakes of [`GpuResources`] and [`Queue`] for the executor's T0 tests.
//! Compiled only for tests.
//!
//! [`FakeQueue`] only has an ID and a kind, for the queue layout a plan is
//! compiled for. Its other methods panic.
//!
//! It fakes what the executor creates and destroys so far: textures,
//! buffers, samplers and programs, which it issues as unissued handles and
//! remembers the labels of. Tests can also make programs themselves, with
//! `unissued_program`, for the fake to see destroyed. It panics on
//! destroying an object twice, or a texture, buffer or sampler it doesn't
//! know. Programs are only checked for being destroyed twice, since tests
//! make their own. The other methods panic.

use std::ffi::CString;
use std::sync::{Mutex, MutexGuard, PoisonError};

use clockwork_rhi::test_support::{
    unissued_buffer, unissued_program, unissued_sampler, unissued_texture,
};
use clockwork_rhi::{
    Buffer, BufferDesc, Capabilities, CommandBuffer, CommandList, DescriptorIndex, GpuAddress,
    GpuResources, GpuTimepoint, HeapKind, Limits, Program, ProgramDesc, Queue, QueueId, QueueKind,
    RhiError, RhiResult, Sampler, SamplerDesc, ShaderStage, SubmissionTimings, SubmitDesc, Texture,
    TextureDesc, TextureInfo, TextureView, TransferGranularity, TransientFrame,
};

use crate::SamplerSettings;

/// A program the fake created, with its label and entry points.
pub(crate) type CreatedProgram = (Program, String, Vec<(ShaderStage, CString)>);

/// What the fake holds.
#[derive(Debug, Default)]
struct State {
    /// Each texture it created, in the order it created them, with its
    /// label.
    textures: Vec<(Texture, String)>,
    /// The textures destroyed, in the order they were destroyed.
    destroyed_textures: Vec<Texture>,
    /// Each buffer it created, in the order it created them, with its
    /// label.
    buffers: Vec<(Buffer, String)>,
    /// The buffers destroyed, in the order they were destroyed.
    destroyed_buffers: Vec<Buffer>,
    /// How many more textures and buffers it creates before failing, or
    /// `None` for no limit.
    remaining_resources: Option<usize>,
    /// Each sampler it created, in the order it created them, with its
    /// label and settings.
    samplers: Vec<(Sampler, String, SamplerSettings)>,
    /// The samplers destroyed, in the order they were destroyed.
    destroyed_samplers: Vec<Sampler>,
    /// Each program it created, in the order it created them, with its
    /// label and entry points.
    programs: Vec<CreatedProgram>,
    /// The programs destroyed, in the order they were destroyed.
    destroyed_programs: Vec<Program>,
    /// How many more samplers it creates before failing, or `None` for no
    /// limit.
    remaining_samplers: Option<usize>,
    /// How many more programs it creates before failing, or `None` for no
    /// limit.
    remaining_programs: Option<usize>,
}

/// A fake of [`GpuResources`] that records what's created and destroyed.
#[derive(Debug)]
pub(crate) struct FakeResources {
    /// The device's capabilities, which nothing reads yet.
    capabilities: Capabilities,
    /// What's been created and destroyed.
    state: Mutex<State>,
}

impl FakeResources {
    /// A fake that has created nothing.
    pub(crate) fn new() -> Self {
        Self {
            capabilities: Capabilities {
                device_name: "fake".to_owned(),
                bc_compression: false,
                limits: Limits {
                    max_texture_dimension_2d: 16_384,
                    max_compute_workgroup_size: [1_024, 1_024, 64],
                    optimal_copy_offset_alignment: 64,
                },
            },
            state: Mutex::new(State::default()),
        }
    }

    /// Fails to create textures and buffers once it has created `count`
    /// more, together, as a device out of memory does.
    pub(crate) fn fail_resources_after(&self, count: usize) {
        self.state().remaining_resources = Some(count);
    }

    /// The label of each texture created, in order, with its handle.
    pub(crate) fn textures(&self) -> Vec<(Texture, String)> {
        self.state().textures.clone()
    }

    /// The textures destroyed, in order.
    pub(crate) fn destroyed_textures(&self) -> Vec<Texture> {
        self.state().destroyed_textures.clone()
    }

    /// The label of each buffer created, in order, with its handle.
    pub(crate) fn buffers(&self) -> Vec<(Buffer, String)> {
        self.state().buffers.clone()
    }

    /// The buffers destroyed, in order.
    pub(crate) fn destroyed_buffers(&self) -> Vec<Buffer> {
        self.state().destroyed_buffers.clone()
    }

    /// Fails to create samplers once it has created `count` more, as a full
    /// sampler heap does.
    pub(crate) fn fail_samplers_after(&self, count: usize) {
        self.state().remaining_samplers = Some(count);
    }

    /// Each sampler created, in order, with its label and settings.
    pub(crate) fn samplers(&self) -> Vec<(Sampler, String, SamplerSettings)> {
        self.state().samplers.clone()
    }

    /// The samplers destroyed, in order.
    pub(crate) fn destroyed_samplers(&self) -> Vec<Sampler> {
        self.state().destroyed_samplers.clone()
    }

    /// Fails to create programs once it has created `count` more, as a
    /// device out of memory does.
    pub(crate) fn fail_programs_after(&self, count: usize) {
        self.state().remaining_programs = Some(count);
    }

    /// Each program created, in order, with its label and entry points.
    pub(crate) fn programs(&self) -> Vec<CreatedProgram> {
        self.state().programs.clone()
    }

    /// The programs destroyed, in order.
    pub(crate) fn destroyed_programs(&self) -> Vec<Program> {
        self.state().destroyed_programs.clone()
    }

    /// The fake's state.
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl State {
    /// Counts a texture or buffer created, or returns the error a device
    /// out of memory does, naming `label`, if it's created its last.
    fn create_resource(&mut self, label: &str) -> RhiResult<()> {
        if let Some(remaining) = &mut self.remaining_resources {
            if *remaining == 0 {
                return Err(RhiError::OutOfDeviceMemory {
                    label: label.to_owned(),
                });
            }
            *remaining -= 1;
        }
        Ok(())
    }
}

/// The index of the next of `created`'s handles, as `unissued_*` takes it.
fn next_index<T>(created: &[T]) -> u32 {
    u32::try_from(created.len()).expect("tests create few objects")
}

/// Records `object` as destroyed in `destroyed`, after checking it's one of
/// `created`, and not already destroyed.
///
/// # Panics
///
/// Panics if it isn't, or it is.
fn destroy<T: PartialEq + std::fmt::Debug + Copy>(
    created: &[(T, String)],
    destroyed: &mut Vec<T>,
    object: T,
) {
    assert!(
        created.iter().any(|&(made, _)| made == object),
        "{object:?} wasn't created by the fake"
    );
    assert!(
        !destroyed.contains(&object),
        "{object:?} is destroyed twice"
    );
    destroyed.push(object);
}

impl GpuResources for FakeResources {
    fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }

    fn create_buffer(&self, desc: &BufferDesc<'_>) -> RhiResult<Buffer> {
        let mut state = self.state();
        state.create_resource(desc.label)?;
        let buffer = unissued_buffer(next_index(&state.buffers));
        state.buffers.push((buffer, desc.label.to_owned()));
        Ok(buffer)
    }

    fn destroy_buffer(&self, buffer: Buffer) {
        let state = &mut *self.state();
        destroy(&state.buffers, &mut state.destroyed_buffers, buffer);
    }

    fn buffer_address(&self, _: Buffer) -> GpuAddress {
        unimplemented!("the fake doesn't have buffers")
    }

    fn buffer_size(&self, _: Buffer) -> u64 {
        unimplemented!("the fake doesn't have buffers")
    }

    fn write_buffer(&self, _: Buffer, _: u64, _: &[u8]) {
        unimplemented!("the fake doesn't have buffers")
    }

    fn read_buffer(&self, _: Buffer, _: u64, _: &mut [u8]) -> RhiResult<()> {
        unimplemented!("the fake doesn't have buffers")
    }

    fn create_texture(&self, desc: &TextureDesc<'_>) -> RhiResult<Texture> {
        let mut state = self.state();
        state.create_resource(desc.label)?;
        let texture = unissued_texture(next_index(&state.textures));
        state.textures.push((texture, desc.label.to_owned()));
        Ok(texture)
    }

    fn destroy_texture(&self, texture: Texture) {
        let state = &mut *self.state();
        destroy(&state.textures, &mut state.destroyed_textures, texture);
    }

    fn texture_info(&self, _: Texture) -> TextureInfo {
        unimplemented!("the fake doesn't have textures")
    }

    fn texture_index(&self, _: Texture, _: TextureView) -> RhiResult<DescriptorIndex> {
        unimplemented!("the fake doesn't have textures")
    }

    fn create_sampler(&self, desc: &SamplerDesc<'_>) -> RhiResult<Sampler> {
        let mut state = self.state();
        if let Some(remaining) = &mut state.remaining_samplers {
            if *remaining == 0 {
                return Err(RhiError::DescriptorHeapFull {
                    heap: HeapKind::Sampler,
                    label: desc.label.to_owned(),
                });
            }
            *remaining -= 1;
        }
        let sampler = unissued_sampler(next_index(&state.samplers));
        let settings = SamplerSettings {
            mag_filter: desc.mag_filter,
            min_filter: desc.min_filter,
            mip_filter: desc.mip_filter,
            address_modes: desc.address_modes,
        };
        state
            .samplers
            .push((sampler, desc.label.to_owned(), settings));
        Ok(sampler)
    }

    fn destroy_sampler(&self, sampler: Sampler) {
        let mut state = self.state();
        assert!(
            state
                .samplers
                .iter()
                .any(|&(created, ..)| created == sampler),
            "{sampler:?} wasn't created by the fake"
        );
        assert!(
            !state.destroyed_samplers.contains(&sampler),
            "{sampler:?} is destroyed twice"
        );
        state.destroyed_samplers.push(sampler);
    }

    fn sampler_index(&self, _: Sampler) -> DescriptorIndex {
        unimplemented!("the fake doesn't index samplers")
    }

    fn create_program(&self, desc: &ProgramDesc<'_>) -> RhiResult<Program> {
        let mut state = self.state();
        if let Some(remaining) = &mut state.remaining_programs {
            if *remaining == 0 {
                return Err(RhiError::OutOfDeviceMemory {
                    label: desc.label.to_owned(),
                });
            }
            *remaining -= 1;
        }
        let program = unissued_program(next_index(&state.programs));
        let stages = desc
            .stages
            .iter()
            .map(|&(stage, entry_point)| (stage, entry_point.to_owned()))
            .collect();
        state
            .programs
            .push((program, desc.label.to_owned(), stages));
        Ok(program)
    }

    fn destroy_program(&self, program: Program) {
        let mut state = self.state();
        assert!(
            !state.destroyed_programs.contains(&program),
            "{program:?} is destroyed twice"
        );
        state.destroyed_programs.push(program);
    }

    fn collect_garbage(&self) {
        unimplemented!("the fake doesn't collect garbage")
    }

    fn begin_transient_frame(&self) -> TransientFrame {
        unimplemented!("the fake has no transient memory")
    }

    fn end_transient_frame(&self, _: TransientFrame) {
        unimplemented!("the fake has no transient memory")
    }
}

/// A fake of [`Queue`] with only an ID and a kind.
#[derive(Debug)]
pub(crate) struct FakeQueue {
    /// Its ID.
    id: QueueId,
    /// Its kind.
    kind: QueueKind,
}

impl FakeQueue {
    /// A queue of `kind`, with the ID `id`.
    pub(crate) fn new(id: u32, kind: QueueKind) -> Self {
        Self {
            id: QueueId::new(id),
            kind,
        }
    }
}

impl Queue for FakeQueue {
    fn id(&self) -> QueueId {
        self.id
    }

    fn kind(&self) -> QueueKind {
        self.kind
    }

    fn timestamp_period_ns(&self) -> Option<f32> {
        unimplemented!("the fake queue has no timestamps")
    }

    fn transfer_granularity(&self) -> TransferGranularity {
        unimplemented!("the fake queue doesn't copy")
    }

    fn translate_lists(&self, _: &[&CommandList]) -> RhiResult<CommandBuffer> {
        unimplemented!("the fake queue doesn't translate")
    }

    fn submit(&self, _: SubmitDesc<'_>) -> RhiResult<GpuTimepoint> {
        unimplemented!("the fake queue doesn't submit")
    }

    fn wait(&self, _: GpuTimepoint) -> RhiResult<()> {
        unimplemented!("the fake queue doesn't submit")
    }

    fn is_complete(&self, _: GpuTimepoint) -> RhiResult<bool> {
        unimplemented!("the fake queue doesn't submit")
    }

    fn take_timings(&self, _: GpuTimepoint) -> RhiResult<Option<SubmissionTimings>> {
        unimplemented!("the fake queue has no timestamps")
    }
}
