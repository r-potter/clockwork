//! Cameras (design 0004, "Cameras", R9): glTF's cameras as
//! `UsdGeomCamera`'s parameters, converted with no I/O.

use std::f32::consts::PI;

use clockwork_scene::{Camera, CameraId, Projection};
use gltf::Document;
use gltf::camera::Projection as GltfProjection;
use gltf::json::camera::Type;
use gltf::json::validation::Checked;

use crate::{ImportIssue, ImportReport, IssueKind, SkippedFeature};

/// A perspective camera's vertical aperture, in millimetres: the height of
/// a full-frame sensor. glTF gives a field of view, so one aperture is
/// fixed and the focal length is derived from it.
const VERTICAL_APERTURE: f32 = 24.0;

/// An orthographic camera's aperture for each world unit of its extent.
/// USD's orthographic apertures are in tenths of a world unit, and glTF's
/// magnifications are half-extents, so this is 2 × 10.
const ORTHOGRAPHIC_APERTURE_PER_MAG: f32 = 20.0;

/// The cameras the imported nodes place, each converted once, in the order
/// they're first placed. A camera no imported node places adds nothing to
/// the scene.
pub(crate) struct SceneCameras {
    /// Each glTF camera's conversion, by index, once it's been converted:
    /// its ID, or `None` if it was skipped.
    ids: Vec<Option<Option<CameraId>>>,
    /// The converted cameras, by [`CameraId`].
    cameras: Vec<Camera>,
}

impl SceneCameras {
    /// No cameras yet, for `document`'s.
    pub(crate) fn new(document: &Document) -> Self {
        Self {
            ids: vec![None; document.cameras().len()],
            cameras: Vec::new(),
        }
    }

    /// The ID of `camera`, converting it the first time it's placed. A
    /// camera with a value out of range is skipped and reported, once, and
    /// has no ID (R12). It's reported at the camera's JSON pointer, since
    /// the whole camera is skipped, with the value's path in the reason.
    pub(crate) fn id(
        &mut self,
        camera: &gltf::Camera<'_>,
        report: &mut ImportReport,
    ) -> Option<CameraId> {
        *self.ids[camera.index()].get_or_insert_with(|| match convert_camera(camera) {
            Ok(converted) => {
                self.cameras.push(converted);
                Some(CameraId(
                    u32::try_from(self.cameras.len() - 1).expect("a camera's index is a u32"),
                ))
            }
            Err(reason) => {
                report.issues.push(ImportIssue {
                    location: format!("/cameras/{}", camera.index()),
                    name: camera.name().map(str::to_owned),
                    kind: IssueKind::Skipped {
                        feature: SkippedFeature::Camera,
                        reason,
                    },
                });
                None
            }
        })
    }

    /// The converted cameras, by [`CameraId`].
    pub(crate) fn into_cameras(self) -> Vec<Camera> {
        self.cameras
    }
}

/// The JSON pointer of the first camera's values that its type needs but
/// it doesn't have, such as `/cameras/1/perspective`, if any. The `gltf`
/// crate's validation checks only that a camera has one of perspective and
/// orthographic values, and panics reading a camera's projection if they're
/// the other type's, so this is checked before any camera is converted.
pub(crate) fn missing_projection(document: &Document) -> Option<String> {
    document
        .as_json()
        .cameras
        .iter()
        .enumerate()
        .find_map(|(index, camera)| {
            let (name, is_missing) = match camera.type_ {
                Checked::Valid(Type::Perspective) => ("perspective", camera.perspective.is_none()),
                Checked::Valid(Type::Orthographic) => {
                    ("orthographic", camera.orthographic.is_none())
                }
                // Validation fails a type that isn't valid.
                Checked::Invalid => return None,
            };
            is_missing.then(|| format!("/cameras/{index}/{name}"))
        })
}

/// `camera` as `UsdGeomCamera`'s parameters (design 0004, "Cameras"), or,
/// if a value is out of the range glTF gives it, why it's skipped, written
/// to follow a comma. Lens and shutter keep USD's defaults, whose f-stop
/// of 0 turns depth of field off, as glTF has none.
fn convert_camera(camera: &gltf::Camera<'_>) -> Result<Camera, String> {
    let converted = match camera.projection() {
        GltfProjection::Perspective(perspective) => {
            let yfov = perspective.yfov();
            check(
                "perspective/yfov",
                yfov,
                yfov > 0.0 && yfov < PI,
                "above 0 and below π",
            )?;
            let znear = perspective.znear();
            check(
                "perspective/znear",
                znear,
                znear > 0.0,
                "finite and above 0",
            )?;
            let zfar = match perspective.zfar() {
                Some(zfar) => {
                    check(
                        "perspective/zfar",
                        zfar,
                        zfar > znear,
                        "finite and above znear",
                    )?;
                    zfar
                }
                None => f32::INFINITY,
            };
            let aspect = perspective.aspect_ratio();
            if let Some(aspect) = aspect {
                check(
                    "perspective/aspectRatio",
                    aspect,
                    aspect > 0.0,
                    "finite and above 0",
                )?;
            }
            Camera {
                name: camera.name().map(str::to_owned),
                projection: Projection::Perspective,
                // With no aspect, the horizontal aperture is fitted to the
                // viewport, so it's left square.
                horizontal_aperture: VERTICAL_APERTURE * aspect.unwrap_or(1.0),
                vertical_aperture: VERTICAL_APERTURE,
                focal_length: VERTICAL_APERTURE / (2.0 * (yfov / 2.0).tan()),
                clipping_range: (znear, zfar),
                aspect,
                ..Camera::default()
            }
        }
        GltfProjection::Orthographic(orthographic) => {
            let xmag = orthographic.xmag();
            check("orthographic/xmag", xmag, xmag > 0.0, "finite and above 0")?;
            let ymag = orthographic.ymag();
            check("orthographic/ymag", ymag, ymag > 0.0, "finite and above 0")?;
            let znear = orthographic.znear();
            check(
                "orthographic/znear",
                znear,
                znear >= 0.0,
                "finite and at least 0",
            )?;
            let zfar = orthographic.zfar();
            check(
                "orthographic/zfar",
                zfar,
                zfar > znear,
                "finite and above znear",
            )?;
            Camera {
                name: camera.name().map(str::to_owned),
                projection: Projection::Orthographic,
                horizontal_aperture: ORTHOGRAPHIC_APERTURE_PER_MAG * xmag,
                vertical_aperture: ORTHOGRAPHIC_APERTURE_PER_MAG * ymag,
                clipping_range: (znear, zfar),
                aspect: Some(xmag / ymag),
                ..Camera::default()
            }
        }
    };
    // Values in range can still be too large or small for what's derived
    // from them, such as a field of view so narrow its focal length
    // overflows.
    let derived = [
        converted.horizontal_aperture,
        converted.vertical_aperture,
        converted.focal_length,
        converted.aspect.unwrap_or(1.0),
    ];
    if derived
        .iter()
        .all(|value| value.is_finite() && *value > 0.0)
    {
        Ok(converted)
    } else {
        Err(
            "since its values are too large or small to give a finite aperture, focal length \
             and aspect"
                .to_owned(),
        )
    }
}

/// Checks that `value`, at `path` within a camera, is finite and
/// `is_in_range`, which `requirement` describes. Otherwise returns why the
/// camera is skipped.
fn check(path: &str, value: f32, is_in_range: bool, requirement: &str) -> Result<(), String> {
    if value.is_finite() && is_in_range {
        Ok(())
    } else {
        Err(format!(
            "since its {path} is {value}, but must be {requirement}"
        ))
    }
}

#[cfg(test)]
mod tests {
    use clockwork_assets::{AssetPath, MemorySource};
    use serde_json::{Value, json};

    use super::*;
    use crate::gltf_builder::GltfBuilder;
    use crate::{ImportError, ImportedScene, import};

    /// Imports a document with `cameras`, and a root node placing each
    /// index in `placed`, in order.
    fn import_cameras(cameras: Value, placed: &[usize]) -> Result<ImportedScene, ImportError> {
        let mut gltf = GltfBuilder::new();
        gltf.set("cameras", cameras);
        let nodes: Vec<Value> = placed
            .iter()
            .map(|&camera| json!({ "camera": camera }))
            .collect();
        let roots: Vec<usize> = (0..nodes.len()).collect();
        gltf.set("nodes", Value::Array(nodes));
        gltf.set("scenes", json!([{ "nodes": roots }]));
        let path = AssetPath::new("scene.gltf").expect("it's a valid path");
        let mut source = MemorySource::default();
        source.insert(path.clone(), gltf.gltf());
        import(&source, &path)
    }

    /// The camera `camera` converts to, placed on a node.
    fn converted(camera: Value) -> Camera {
        let imported =
            import_cameras(json!([camera]), &[0]).unwrap_or_else(|error| panic!("{error}"));
        assert!(imported.report.issues.is_empty(), "{:?}", imported.report);
        assert_eq!(imported.scene.nodes[0].camera, Some(CameraId(0)));
        imported.scene.cameras[0].clone()
    }

    /// Each issue's text.
    fn issues(imported: &ImportedScene) -> Vec<String> {
        imported
            .report
            .issues
            .iter()
            .map(ToString::to_string)
            .collect()
    }

    /// A perspective camera's vertical field of view and aspect are what
    /// the file says, derived back from its aperture and focal length, so
    /// the fixed 24 mm aperture can't change what's seen. Its clipping
    /// range is the file's, and depth of field is off (R9).
    #[test]
    fn perspective_cameras_keep_their_field_of_view() {
        for (yfov, aspect) in [(0.8_f32, 1.5_f32), (0.1, 0.5), (3.0, 1.0)] {
            let camera = converted(json!({
                "name": "Lens",
                "type": "perspective",
                "perspective": {
                    "yfov": yfov,
                    "aspectRatio": aspect,
                    "znear": 0.1,
                    "zfar": 100.0,
                },
            }));
            let derived_yfov =
                2.0 * (camera.vertical_aperture / (2.0 * camera.focal_length)).atan();
            assert!(
                (derived_yfov - yfov).abs() < 1e-5,
                "{derived_yfov} isn't {yfov}"
            );
            assert!((camera.horizontal_aperture / camera.vertical_aperture - aspect).abs() < 1e-6);
            assert_eq!(
                camera,
                Camera {
                    name: Some("Lens".to_owned()),
                    projection: Projection::Perspective,
                    horizontal_aperture: 24.0 * aspect,
                    vertical_aperture: 24.0,
                    focal_length: 24.0 / (2.0 * (yfov / 2.0).tan()),
                    clipping_range: (0.1, 100.0),
                    f_stop: 0.0,
                    aspect: Some(aspect),
                    ..Camera::default()
                }
            );
        }
    }

    /// A perspective camera with no aspect fits the viewport, and one with
    /// no far plane has an infinite one (R9).
    #[test]
    fn perspective_cameras_can_leave_out_aspect_and_far() {
        let camera = converted(json!({
            "type": "perspective",
            "perspective": { "yfov": 1.0, "znear": 0.01 },
        }));
        assert_eq!(camera.aspect, None);
        assert_eq!(camera.clipping_range, (0.01, f32::INFINITY));
        let derived_yfov = 2.0 * (camera.vertical_aperture / (2.0 * camera.focal_length)).atan();
        assert!((derived_yfov - 1.0).abs() < 1e-6);
    }

    /// An orthographic camera's extent is what the file says, derived back
    /// from its apertures in tenths of a world unit, and its aspect is
    /// fixed by it (R9).
    #[test]
    fn orthographic_cameras_keep_their_extent() {
        let camera = converted(json!({
            "type": "orthographic",
            "orthographic": { "xmag": 3.0, "ymag": 2.0, "znear": 0.0, "zfar": 50.0 },
        }));
        // An aperture is the full extent in tenths of a world unit, and a
        // magnification half of it, in world units.
        assert_eq!(camera.horizontal_aperture / 10.0 / 2.0, 3.0);
        assert_eq!(camera.vertical_aperture / 10.0 / 2.0, 2.0);
        assert_eq!(
            camera,
            Camera {
                projection: Projection::Orthographic,
                horizontal_aperture: 60.0,
                vertical_aperture: 40.0,
                clipping_range: (0.0, 50.0),
                f_stop: 0.0,
                aspect: Some(1.5),
                ..Camera::default()
            }
        );
    }

    /// A camera is converted once however many nodes place it, in the
    /// order nodes first place cameras, and one no node places isn't
    /// imported.
    #[test]
    fn cameras_are_converted_once_as_placed() {
        let perspective = |yfov: f32| json!({ "type": "perspective", "perspective": { "yfov": yfov, "znear": 0.1 } });
        let imported = import_cameras(
            json!([perspective(0.5), perspective(0.6), perspective(0.7)]),
            &[2, 0, 2],
        )
        .unwrap_or_else(|error| panic!("{error}"));
        let scene = &imported.scene;
        assert_eq!(scene.cameras.len(), 2);
        let placed: Vec<Option<CameraId>> = scene.nodes.iter().map(|node| node.camera).collect();
        assert_eq!(
            placed,
            [Some(CameraId(0)), Some(CameraId(1)), Some(CameraId(0))]
        );
        assert!(scene.cameras[0].focal_length < scene.cameras[1].focal_length);
    }

    /// A camera with a value out of the range glTF gives it, or values
    /// whose aperture or focal length isn't finite, is skipped and
    /// reported once, and the nodes that place it have no camera (R12).
    #[test]
    fn cameras_out_of_range_are_skipped() {
        let cameras = json!([
            { "name": "Flat", "type": "perspective", "perspective": { "yfov": 0.0, "znear": 0.1 } },
            { "type": "perspective", "perspective": { "yfov": 3.2, "znear": 0.1 } },
            { "type": "perspective", "perspective": { "yfov": 1.0, "znear": 0.0 } },
            { "type": "perspective", "perspective": { "yfov": 1.0, "znear": 1.0, "zfar": 1.0 } },
            {
                "type": "perspective",
                "perspective": { "yfov": 1.0, "znear": 0.1, "aspectRatio": -1.0 },
            },
            { "type": "perspective", "perspective": { "yfov": 1e-45, "znear": 0.1 } },
            {
                "type": "orthographic",
                "orthographic": { "xmag": 0.0, "ymag": 1.0, "znear": 0.0, "zfar": 1.0 },
            },
            {
                "type": "orthographic",
                "orthographic": { "xmag": 1.0, "ymag": -1.0, "znear": 0.0, "zfar": 1.0 },
            },
            {
                "type": "orthographic",
                "orthographic": { "xmag": 1.0, "ymag": 1.0, "znear": -1.0, "zfar": 1.0 },
            },
            {
                "type": "orthographic",
                "orthographic": { "xmag": 1.0, "ymag": 1.0, "znear": 2.0, "zfar": 1.0 },
            },
            {
                "type": "orthographic",
                "orthographic": { "xmag": 3e38, "ymag": 1.0, "znear": 0.0, "zfar": 1.0 },
            },
        ]);
        let placed: Vec<usize> = (0..11).chain([0]).collect();
        let imported = import_cameras(cameras, &placed).unwrap_or_else(|error| panic!("{error}"));
        assert!(imported.scene.cameras.is_empty());
        assert!(
            imported
                .scene
                .nodes
                .iter()
                .all(|node| node.camera.is_none())
        );
        let derived = "since its values are too large or small to give a finite aperture, \
                       focal length and aspect";
        assert_eq!(
            issues(&imported),
            [
                "/cameras/0 \"Flat\": skipped camera, since its perspective/yfov is 0, but must \
                 be above 0 and below π",
                "/cameras/1: skipped camera, since its perspective/yfov is 3.2, but must be above \
                 0 and below π",
                "/cameras/2: skipped camera, since its perspective/znear is 0, but must be finite \
                 and above 0",
                "/cameras/3: skipped camera, since its perspective/zfar is 1, but must be finite \
                 and above znear",
                "/cameras/4: skipped camera, since its perspective/aspectRatio is -1, but must be \
                 finite and above 0",
                &format!("/cameras/5: skipped camera, {derived}"),
                "/cameras/6: skipped camera, since its orthographic/xmag is 0, but must be finite \
                 and above 0",
                "/cameras/7: skipped camera, since its orthographic/ymag is -1, but must be \
                 finite and above 0",
                "/cameras/8: skipped camera, since its orthographic/znear is -1, but must be \
                 finite and at least 0",
                "/cameras/9: skipped camera, since its orthographic/zfar is 1, but must be finite \
                 and above znear",
                &format!("/cameras/10: skipped camera, {derived}"),
            ]
        );
    }

    /// A camera whose type's values are missing is invalid glTF, which
    /// fails the import, rather than the panic the `gltf` crate gives it.
    #[test]
    fn cameras_without_their_projection_are_errors() {
        let cameras = json!([
            { "type": "perspective", "perspective": { "yfov": 1.0, "znear": 0.1 } },
            {
                "type": "perspective",
                "orthographic": { "xmag": 1.0, "ymag": 1.0, "znear": 0.0, "zfar": 1.0 },
            },
        ]);
        let error = import_cameras(cameras, &[0]).expect_err("the camera is invalid");
        assert_eq!(
            error.to_string(),
            "can't import scene.gltf: invalid glTF: /cameras/1/perspective is missing"
        );
    }
}
