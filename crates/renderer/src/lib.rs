//! The renderer (design 0005, "API"): it draws a render snapshot, the
//! cameras, instances and lights of a frame, through the frame graph.
//!
//! It knows nothing of the scene model, the importers or the ECS. Until the
//! ECS exists, the application builds the snapshot from the scene model
//! (ADR 0007). The value types it shares with the scene model, such as
//! cameras' lenses, are `clockwork-types`', re-exported here (ADR 0008).

mod assets;
mod camera;
mod descriptions;
mod draws;
mod exposure;
mod framing;
mod gpu_frame;
#[cfg(test)]
mod gpu_tests;
mod material;
mod mesh;
pub mod mips;
mod recorders;
#[cfg(test)]
mod reference;
mod scene_frame;
mod snapshot;
#[cfg(feature = "test-support")]
pub mod test_support;
mod texture;

pub use assets::{MaterialId, MeshId, RenderAssets, RenderAssetsBuilder, SamplerId, TextureId};
pub use camera::CameraView;
pub use clockwork_types::{
    Aabb, Channel, ColorSpace, Filter, ImageFormat, Lens, LightKind, MipmapMode, Projection,
    Sampler, UvTransform, Wrap,
};
pub use descriptions::{AlphaContent, ImageData, MeshData};
pub use exposure::{exposure_scale, metered_ev100};
pub use framing::framing_camera;
pub use material::{Input, SurfaceMaterial, TextureInput};
pub use recorders::{AGX_TECHNIQUE, TECHNIQUE, recorders};
pub use scene_frame::SceneFrame;
pub use snapshot::{AmbientLight, Instance, Light, RenderSnapshot};
