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
//! So far the crate has the description and the compiler, [`compile()`],
//! for one queue, with [`check()`], which checks a plan against the rules
//! independently of the compiler, after every compile in debug builds. Of
//! the executor, it has what the renderer gives it: a [`Technique`], which
//! owns a description's programs and samplers; [`Recorders`], which record
//! the passes a technique leaves to code, told about their pass by a
//! [`PassContext`] and recording through [`RasterCommands`],
//! [`ComputeCommands`] and [`TransferCommands`]; and a [`WorkerPool`] to
//! record on. A [`FrameGraph`] holds the running technique, and compiles a
//! plan for it, and creates the plan's resources, when what the plan is
//! compiled from changes. Executing it follows.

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
mod pass;
mod plans;
mod push_data;
#[cfg(test)]
mod random_graphs;
mod recorders;
mod recording;
mod render_passes;
mod resources;
mod schedule;
mod technique;
#[cfg(test)]
mod test_shaders;
mod timings;
mod units;
mod validate;
mod workers;

pub use check::{Hazard, check};
pub use compile::{Plan, compile};
pub use desc::{
    BufferId, GraphDesc, ImportDesc, MipCount, OUTPUT, SamplerId, SamplerSettings, TextureId,
    TextureSize, TransientTexture,
};
pub use error::{CompileError, CompileErrors, ExecuteError};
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
