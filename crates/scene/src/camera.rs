//! Cameras, as `UsdGeomCamera` describes them (`CLAUDE.md`, "Camera").

use clockwork_types::Lens;

/// A camera, as `UsdGeomCamera` describes one: a name and a [`Lens`]. It
/// looks down its node's -Z, with +Y up. `Default` gives `UsdGeomCamera`'s
/// defaults.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Camera {
    /// The camera's name in the file, if it has one.
    pub name: Option<String>,
    /// The camera's lens and film.
    pub lens: Lens,
}
