//! The renderer (design 0005, "API"): it draws a render snapshot, the
//! cameras, instances and lights of a frame, through the frame graph.
//!
//! It knows nothing of the scene model, the importers or the ECS. Until the
//! ECS exists, the application builds the snapshot from the scene model
//! (ADR 0007). Cameras are `UsdGeomCamera`'s, as `CLAUDE.md` asks.

mod camera;

pub use camera::{Lens, Projection};
