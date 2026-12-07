//! A render snapshot's cameras.

use glam::Mat4;

use crate::Lens;

/// A camera: its world transform, and its lens as `UsdGeomCamera`
/// describes it. The camera looks down the transform's -Z, with its +Y up.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CameraView {
    /// From the camera's space to the world's. Its inverse is the view
    /// transform.
    pub transform: Mat4,
    /// The camera's lens and film.
    pub lens: Lens,
}
