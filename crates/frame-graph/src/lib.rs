//! The frame graph (design 0003): a frame's passes and the resources they
//! use, compiled into an execution plan with every barrier, layout and load
//! and store operation derived, and executed through the RHI.
//!
//! It has three layers, following "pure cores, thin shells":
//! - the description, a [`GraphDesc`]: resources and passes, by name, built
//!   in Rust or loaded from a technique file, as plain data with no RHI
//!   handles
//! - the compiler, a pure function from a description to a plan
//! - the executor, which creates the plan's resources, and each frame records,
//!   translates and submits its passes
//!
//! The compiler, [`compile()`], works for one queue, with [`check()`], which
//! checks a plan against the rules independently of the compiler, after
//! every compile in debug builds.
//!
//! The executor is a [`FrameGraph`]. It holds the running [`Technique`], a
//! description with the programs and samplers it owns, and each frame,
//! [`FrameGraph::execute`] compiles a plan for it if what the plan is
//! compiled from changed, keeping persistent resources with their contents,
//! then records every pass, translates the lists, coalesced into units, and
//! submits them, returning the last graphics batch as a [`FinalBatch`] for
//! the caller to present or submit. The passes a technique leaves to code
//! are recorded by [`Recorders`], each told about its pass by a
//! [`PassContext`] and recording through [`RasterCommands`],
//! [`ComputeCommands`] or [`TransferCommands`], and the graph records its
//! own fullscreen and compute passes. Recording and translating run on a
//! [`WorkerPool`]. Each [`Frame`] gives the output, the caller's imports and
//! uploads, and the frame's transient memory, and once the caller reports
//! its submission with [`FrameGraph::submitted`], [`FrameGraph::timings`]
//! gives each pass's GPU time.
//!
//! Technique files, several queues and aliased transient memory follow, in
//! design 0003's `graph-techniques`, `graph-queues` and `graph-aliasing`
//! slices.

mod assets;
mod barriers;
mod check;
mod commands;
mod compile;
mod cull;
mod dependencies;
mod desc;
mod describe;
mod error;
mod expand;
#[cfg(test)]
mod fake_resources;
mod frame_graph;
#[cfg(test)]
mod gpu_tests;
mod grid;
mod inputs;
mod live;
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "resolving technique files, later in `graph-techniques`, looks names up"
    )
)]
mod names;
mod pass;
mod plans;
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "loading techniques, later in `graph-techniques`, compiles their programs"
    )
)]
mod programs;
mod push_data;
#[cfg(test)]
mod random_graphs;
mod recorders;
mod recording;
mod render_passes;
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "loading techniques, later in `graph-techniques`, resolves files"
    )
)]
mod resolve;
mod resources;
mod schedule;
mod technique;
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "resolving technique files, later in `graph-techniques`, reads them"
    )
)]
mod technique_file;
#[cfg(test)]
mod test_shaders;
mod timings;
mod units;
mod validate;
mod workers;

pub use assets::Assets;
pub use check::{Hazard, check};
pub use compile::{Plan, compile};
pub use desc::{
    BufferId, GraphDesc, ImportDesc, MipCount, OUTPUT, SamplerId, SamplerSettings, TextureId,
    TextureSize, TransientTexture,
};
pub use error::{CompileError, CompileErrors, ExecuteError, TechniqueError};
pub use frame_graph::{FinalBatch, Frame, FrameGraph, Resource};
pub use inputs::{CompileInputs, OutputDesc, QueueLayout, Schedule};
pub use pass::{
    Attachment, AttachmentTarget, ComputePassBuilder, ComputeRecorder, Constant, DispatchSize,
    FullscreenPassBuilder, MipDirection, PassId, RasterPassBuilder, RelativeMip, RepeatedUse,
    ResourceUse, TargetMip, TextureUse, TransferPassBuilder,
};
pub use recorders::{PassContext, Recorders};
pub use recording::{ComputeCommands, RasterCommands, TransferCommands};
pub use technique::Technique;
pub use timings::{PassTiming, PassTimings};
pub use workers::{Serial, WorkerPool};
