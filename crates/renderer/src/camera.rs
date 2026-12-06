//! Cameras, as `UsdGeomCamera` describes them (`CLAUDE.md`, "Camera").

/// A camera's lens and film, as `UsdGeomCamera` describes them: the
/// parameters design 0004's scene model gives a camera, which the
/// application copies in. A camera looks down its local -Z, with +Y up.
/// `Default` gives `UsdGeomCamera`'s defaults.
///
/// A perspective camera's apertures and focal length are in millimetres,
/// and only their ratio changes what's seen. An orthographic camera's
/// apertures are its extent, in tenths of a world unit, as in USD.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lens {
    /// How the camera projects.
    pub projection: Projection,
    /// The aperture's width: in millimetres, or tenths of a world unit when
    /// orthographic.
    pub horizontal_aperture: f32,
    /// The aperture's height: in millimetres, or tenths of a world unit
    /// when orthographic.
    pub vertical_aperture: f32,
    /// The aperture's horizontal offset, in the aperture's units. A
    /// positive offset moves what's seen to the right, so the image moves
    /// left.
    pub horizontal_aperture_offset: f32,
    /// The aperture's vertical offset, in the aperture's units. A positive
    /// offset moves what's seen up, so the image moves down.
    pub vertical_aperture_offset: f32,
    /// The focal length, in millimetres.
    pub focal_length: f32,
    /// Near and far, in metres. The far plane may be infinite.
    pub clipping_range: (f32, f32),
    /// The lens's f-number. 0 turns depth of field off.
    pub f_stop: f32,
    /// The distance in focus, in metres.
    pub focus_distance: f32,
    /// When the shutter opens, in frames relative to the frame's time.
    pub shutter_open: f64,
    /// When the shutter closes, in frames relative to the frame's time.
    pub shutter_close: f64,
    /// An exposure adjustment, in stops.
    pub exposure: f32,
    /// Width over height, if the file fixes it, which is then
    /// `horizontal_aperture / vertical_aperture`. `None` fits the camera to
    /// the viewport: the vertical aperture is kept, and
    /// `horizontal_aperture` is ignored, replaced by the vertical aperture
    /// times the viewport's aspect.
    pub aspect: Option<f32>,
}

impl Default for Lens {
    fn default() -> Self {
        Self {
            projection: Projection::Perspective,
            horizontal_aperture: 20.955,
            vertical_aperture: 15.2908,
            horizontal_aperture_offset: 0.0,
            vertical_aperture_offset: 0.0,
            focal_length: 50.0,
            clipping_range: (1.0, 1_000_000.0),
            f_stop: 0.0,
            focus_distance: 0.0,
            shutter_open: 0.0,
            shutter_close: 0.0,
            exposure: 0.0,
            aspect: None,
        }
    }
}

/// How a camera projects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Projection {
    /// Things further away are smaller.
    Perspective,
    /// Things are the same size at every distance.
    Orthographic,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A default lens has every one of `UsdGeomCamera`'s defaults, as the
    /// scene model's default camera does: a 50 mm lens on a 35 mm film
    /// gate, with depth of field off, and no aspect fixed.
    #[test]
    fn lenses_default_to_usd_geom_camera() {
        assert_eq!(
            Lens::default(),
            Lens {
                projection: Projection::Perspective,
                horizontal_aperture: 20.955,
                vertical_aperture: 15.2908,
                horizontal_aperture_offset: 0.0,
                vertical_aperture_offset: 0.0,
                focal_length: 50.0,
                clipping_range: (1.0, 1_000_000.0),
                f_stop: 0.0,
                focus_distance: 0.0,
                shutter_open: 0.0,
                shutter_close: 0.0,
                exposure: 0.0,
                aspect: None,
            }
        );
    }
}
