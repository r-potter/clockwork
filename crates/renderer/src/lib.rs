//! The renderer (design 0005, "API"): it draws a render snapshot, the
//! cameras, instances and lights of a frame, through the frame graph.
//!
//! It knows nothing of the scene model, the importers or the ECS. Until the
//! ECS exists, the application builds the snapshot from the scene model
//! (ADR 0007). The value types it shares with the scene model, such as
//! cameras' lenses, are `clockwork-types`', re-exported here (ADR 0008).

mod camera;
mod descriptions;
mod framing;
pub mod mips;

pub use camera::CameraView;
pub use clockwork_types::{Aabb, ColorSpace, ImageFormat, Lens, Projection};
pub use descriptions::{AlphaContent, ImageData};
pub use framing::framing_camera;
