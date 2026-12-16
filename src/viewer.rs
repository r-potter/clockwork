//! The viewer's controls (design 0005, "The viewer's controls", R14): a
//! pure state machine, fed [`ControlEvent`]s, which `main.rs` translates
//! from the window system's, and giving the camera to view the scene
//! through. They're interim: `0007-input` replaces the translation, and its
//! camera controllers replace [`ViewerControls`].
//!
//! The free camera orbits a target: dragging with the left button orbits
//! around it, with the middle button, or Shift and the left, pans it in the
//! view plane, and the wheel dollies towards or away from it. With the right
//! button held, the mouse looks around from where it is, and W, A, S, D, Q
//! and E fly it. The file's cameras can be chosen instead, and moving while
//! one is active moves the free camera from where it was. Keys also change
//! the exposure and the tone mapping, which the controls hold for the
//! application to read.
#![cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the application feeds the controls events, later in render-viewer"
    )
)]

use std::time::Duration;

use clockwork_renderer::{AGX_TECHNIQUE, Aabb, CameraView, Lens, TECHNIQUE, framing_camera};
use glam::{EulerRot, Mat4, Quat, Vec2, Vec3};

/// How far the free camera orbits for a pixel the pointer moves, in
/// radians.
const ORBIT_PER_PIXEL: f32 = 0.005;

/// How far the free camera pans for a pixel the pointer moves, as a
/// fraction of its distance from its target.
const PAN_PER_PIXEL: f32 = 0.0015;

/// How much nearer to its target a notch of the wheel takes the free
/// camera, as a fraction of its distance.
const DOLLY_PER_NOTCH: f32 = 0.1;

/// The free camera's least distance from its target, as a fraction of the
/// scene's radius, so dollying in never reaches the target, from which no
/// direction could be found.
const MIN_DISTANCE: f32 = 0.001;

/// How far the free camera turns to look around for a pixel the pointer
/// moves, in radians.
const LOOK_PER_PIXEL: f32 = 0.003;

/// How much faster the free camera flies with Shift held.
const FAST: f32 = 4.0;

/// How much a key changes the exposure, in stops.
const EXPOSURE_STEP: f32 = 0.5;

/// The steepest the free camera looks up or down, in degrees, short of
/// straight up or down, where its yaw would be lost.
const MAX_PITCH: f32 = 89.0;

/// A mouse button the controls use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MouseButton {
    /// The left button.
    Left,
    /// The middle button, or the wheel's.
    Middle,
    /// The right button.
    Right,
}

/// A key the controls use, as a physical key, so the controls don't depend
/// on the keyboard's layout or on Shift.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Key {
    /// Either Shift key.
    Shift,
    /// W, which flies forward.
    W,
    /// A, which flies left.
    A,
    /// S, which flies back.
    S,
    /// D, which flies right.
    D,
    /// Q, which flies down.
    Q,
    /// E, which flies up.
    E,
    /// F, which frames the scene.
    F,
    /// C, which chooses the next camera.
    C,
    /// T, which switches the tone mapping.
    T,
    /// `=` or `+`, on the main keys or the numpad, which brightens the
    /// image by lowering the EV100.
    Brighter,
    /// `-`, on the main keys or the numpad, which darkens the image by
    /// raising the EV100.
    Darker,
}

/// The tone mapping the scene is drawn with (design 0005, "Shading").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum ToneMapping {
    /// Khronos PBR Neutral, the default.
    #[default]
    PbrNeutral,
    /// AgX.
    Agx,
}

impl ToneMapping {
    /// The technique that draws with it, in the assets directory.
    pub(crate) fn technique(self) -> &'static str {
        match self {
            Self::PbrNeutral => TECHNIQUE,
            Self::Agx => AGX_TECHNIQUE,
        }
    }

    /// The other tone mapping.
    fn other(self) -> Self {
        match self {
            Self::PbrNeutral => Self::Agx,
            Self::Agx => Self::PbrNeutral,
        }
    }
}

/// Something the user did that the controls respond to.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum ControlEvent {
    /// A mouse button was pressed.
    ButtonPressed(MouseButton),
    /// A mouse button was released.
    ButtonReleased(MouseButton),
    /// The pointer moved by this many pixels, right and down.
    PointerMoved(Vec2),
    /// The wheel turned by this many notches, positive away from the user.
    Scrolled(f32),
    /// A key was pressed. Its repeats, while it's held, aren't events.
    KeyPressed(Key),
    /// A key was released.
    KeyReleased(Key),
    /// The window lost the keyboard and mouse, so every button and key is
    /// released, since their releases won't be seen.
    FocusLost,
}

/// A camera orbiting a target: looking at it from `distance` away, turned
/// by `yaw` about the world's Y axis, then `pitch` about its own X.
#[derive(Debug, Clone, Copy, PartialEq)]
struct FreeCamera {
    /// The point it orbits and looks at.
    target: Vec3,
    /// How far round it's turned about the world's Y axis, in radians,
    /// counter-clockwise seen from above. At 0 it looks down -Z.
    yaw: f32,
    /// How far up it looks, in radians, within [`MAX_PITCH`] of level.
    pitch: f32,
    /// Its distance from the target, in metres.
    distance: f32,
    /// Its lens.
    lens: Lens,
}

impl FreeCamera {
    /// A free camera seeing as `view` does, orbiting the point `distance`
    /// in front of it. Any roll is dropped.
    fn seeing_as(view: CameraView, distance: f32) -> Self {
        let position = view.transform.w_axis.truncate();
        let forward = view.transform.transform_vector3(Vec3::NEG_Z).normalize();
        let max_pitch = MAX_PITCH.to_radians();
        Self {
            target: position + forward * distance,
            yaw: (-forward.x).atan2(-forward.z),
            pitch: forward
                .y
                .clamp(-1.0, 1.0)
                .asin()
                .clamp(-max_pitch, max_pitch),
            distance,
            lens: view.lens,
        }
    }

    /// The camera that frames `bounds`, orbiting their centre.
    fn framing(bounds: Option<Aabb>) -> Self {
        let view = framing_camera(bounds);
        let centre = bounds.map_or(Vec3::ZERO, |bounds| bounds.centre());
        Self::seeing_as(view, view.transform.w_axis.truncate().distance(centre))
    }

    /// Its orientation: it looks down its -Z with its +Y up.
    fn orientation(&self) -> Quat {
        Quat::from_euler(EulerRot::YXZ, self.yaw, self.pitch, 0.0)
    }

    /// The direction it looks in.
    fn forward(&self) -> Vec3 {
        self.orientation() * Vec3::NEG_Z
    }

    /// Where it is.
    fn position(&self) -> Vec3 {
        self.target - self.forward() * self.distance
    }

    /// The camera it is, to view the scene through.
    fn view(&self) -> CameraView {
        CameraView {
            transform: Mat4::from_rotation_translation(self.orientation(), self.position()),
            lens: self.lens,
        }
    }

    /// Turns it to look around from where it is, for the pointer moving by
    /// `delta`: right turns it right, and down tips it down.
    fn look(&mut self, delta: Vec2) {
        let position = self.position();
        let max_pitch = MAX_PITCH.to_radians();
        self.yaw -= delta.x * LOOK_PER_PIXEL;
        self.pitch = (self.pitch - delta.y * LOOK_PER_PIXEL).clamp(-max_pitch, max_pitch);
        self.target = position + self.forward() * self.distance;
    }

    /// Orbits it around its target for the pointer moving by `delta`, as
    /// if dragging the scene round: right turns the scene to the right,
    /// and down tips its top towards the camera.
    fn orbit(&mut self, delta: Vec2) {
        let max_pitch = MAX_PITCH.to_radians();
        self.yaw -= delta.x * ORBIT_PER_PIXEL;
        self.pitch = (self.pitch - delta.y * ORBIT_PER_PIXEL).clamp(-max_pitch, max_pitch);
    }

    /// Pans its target in the view plane for the pointer moving by `delta`,
    /// as if dragging the scene: the scene follows the pointer.
    fn pan(&mut self, delta: Vec2) {
        let orientation = self.orientation();
        let (right, up) = (orientation * Vec3::X, orientation * Vec3::Y);
        self.target += (up * delta.y - right * delta.x) * PAN_PER_PIXEL * self.distance;
    }

    /// Dollies it `notches` of the wheel towards its target, or away for a
    /// negative count, by [`DOLLY_PER_NOTCH`] of its distance a notch, no
    /// nearer than `min_distance`.
    fn dolly(&mut self, notches: f32, min_distance: f32) {
        self.distance = (self.distance * (1.0 - DOLLY_PER_NOTCH).powf(notches)).max(min_distance);
    }
}

/// Which of the keys that fly the free camera are held.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct FlightKeys {
    /// W.
    forward: bool,
    /// S.
    back: bool,
    /// A.
    left: bool,
    /// D.
    right: bool,
    /// Q.
    down: bool,
    /// E.
    up: bool,
}

impl FlightKeys {
    /// The state of `key`, or `None` if it doesn't fly the camera.
    fn get_mut(&mut self, key: Key) -> Option<&mut bool> {
        match key {
            Key::W => Some(&mut self.forward),
            Key::S => Some(&mut self.back),
            Key::A => Some(&mut self.left),
            Key::D => Some(&mut self.right),
            Key::Q => Some(&mut self.down),
            Key::E => Some(&mut self.up),
            _ => None,
        }
    }

    /// The direction the held keys fly in, in the camera's space but with
    /// the world's up for Q and E, before normalizing: zero if none are
    /// held, or they cancel out.
    fn direction(self, orientation: Quat) -> Vec3 {
        let axis = |positive: bool, negative: bool| f32::from(positive) - f32::from(negative);
        orientation * Vec3::NEG_Z * axis(self.forward, self.back)
            + orientation * Vec3::X * axis(self.right, self.left)
            + Vec3::Y * axis(self.up, self.down)
    }
}

/// Which mouse buttons are held.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Buttons {
    /// The left button.
    left: bool,
    /// The middle button.
    middle: bool,
    /// The right button.
    right: bool,
}

impl Buttons {
    /// The state of `button`.
    fn get_mut(&mut self, button: MouseButton) -> &mut bool {
        match button {
            MouseButton::Left => &mut self.left,
            MouseButton::Middle => &mut self.middle,
            MouseButton::Right => &mut self.right,
        }
    }
}

/// The viewer's controls: from the user's events to the camera the scene
/// is viewed through, its exposure and its tone mapping.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ViewerControls {
    /// The free camera.
    free: FreeCamera,
    /// The file's cameras.
    cameras: Vec<CameraView>,
    /// The index in `cameras` of the active camera, or `None` for the free
    /// camera.
    active: Option<usize>,
    /// The scene's bounds, which framing fits, or `None` if it's empty.
    bounds: Option<Aabb>,
    /// The exposure, in EV100.
    ev100: f32,
    /// The tone mapping.
    tone_mapping: ToneMapping,
    /// The mouse buttons held.
    buttons: Buttons,
    /// The keys that fly the camera held.
    flight: FlightKeys,
    /// Whether Shift is held.
    shift: bool,
}

impl Default for ViewerControls {
    /// Controls for an empty scene, as before one has loaded: the free
    /// camera framing nothing, at EV100 0, with PBR Neutral.
    fn default() -> Self {
        Self {
            free: FreeCamera::framing(None),
            cameras: Vec::new(),
            active: None,
            bounds: None,
            ev100: 0.0,
            tone_mapping: ToneMapping::default(),
            buttons: Buttons::default(),
            flight: FlightKeys::default(),
            shift: false,
        }
    }
}

impl ViewerControls {
    /// Views a newly loaded scene, with `bounds`, through the first of the
    /// file's `cameras`, or the framing camera if it has none, at the
    /// exposure `ev100`. The tone mapping, and what's held, are kept.
    pub(crate) fn set_scene(&mut self, cameras: Vec<CameraView>, bounds: Option<Aabb>, ev100: f32) {
        self.free = FreeCamera::framing(bounds);
        self.active = (!cameras.is_empty()).then_some(0);
        self.cameras = cameras;
        self.bounds = bounds;
        self.ev100 = ev100;
    }

    /// The camera to view the scene through: the active file camera, or
    /// the free camera.
    pub(crate) fn camera(&self) -> CameraView {
        self.active
            .map_or_else(|| self.free.view(), |index| self.cameras[index])
    }

    /// The exposure, in EV100, before the camera's compensation.
    pub(crate) fn ev100(&self) -> f32 {
        self.ev100
    }

    /// The tone mapping.
    pub(crate) fn tone_mapping(&self) -> ToneMapping {
        self.tone_mapping
    }

    /// Responds to `event`.
    pub(crate) fn handle(&mut self, event: ControlEvent) {
        match event {
            ControlEvent::ButtonPressed(button) => *self.buttons.get_mut(button) = true,
            ControlEvent::ButtonReleased(button) => *self.buttons.get_mut(button) = false,
            ControlEvent::PointerMoved(delta) => self.drag(delta),
            ControlEvent::Scrolled(notches) => {
                let min_distance = self.min_distance();
                self.free_mut().dolly(notches, min_distance);
            }
            ControlEvent::KeyPressed(key) => self.press(key),
            ControlEvent::KeyReleased(key) => self.release(key),
            ControlEvent::FocusLost => {
                self.buttons = Buttons::default();
                self.flight = FlightKeys::default();
                self.shift = false;
            }
        }
    }

    /// Flies the free camera for `elapsed`, the frame's duration, if the
    /// right button and any key that flies it are held: at the scene's
    /// radius a second, or [`FAST`] times that with Shift.
    pub(crate) fn update(&mut self, elapsed: Duration) {
        if !self.buttons.right {
            return;
        }
        let orientation = match self.active {
            Some(index) => {
                self.cameras[index]
                    .transform
                    .to_scale_rotation_translation()
                    .1
            }
            None => self.free.orientation(),
        };
        let direction = self.flight.direction(orientation).normalize_or_zero();
        if direction == Vec3::ZERO {
            return;
        }
        let speed = self.radius() * if self.shift { FAST } else { 1.0 };
        self.free_mut().target += direction * speed * elapsed.as_secs_f32();
    }

    /// Responds to `key` being pressed.
    fn press(&mut self, key: Key) {
        if let Some(held) = self.flight.get_mut(key) {
            *held = true;
            return;
        }
        match key {
            Key::Shift => self.shift = true,
            Key::F => {
                self.free = FreeCamera::framing(self.bounds);
                self.active = None;
            }
            Key::C => self.next_camera(),
            Key::T => self.tone_mapping = self.tone_mapping.other(),
            Key::Brighter => self.ev100 -= EXPOSURE_STEP,
            Key::Darker => self.ev100 += EXPOSURE_STEP,
            Key::W | Key::A | Key::S | Key::D | Key::Q | Key::E => {}
        }
    }

    /// Responds to `key` being released.
    fn release(&mut self, key: Key) {
        if let Some(held) = self.flight.get_mut(key) {
            *held = false;
        } else if key == Key::Shift {
            self.shift = false;
        }
    }

    /// Makes the next camera active: the file's cameras in order, then the
    /// free camera, then the file's first again.
    fn next_camera(&mut self) {
        self.active = match self.active {
            Some(index) if index + 1 < self.cameras.len() => Some(index + 1),
            Some(_) => None,
            None => (!self.cameras.is_empty()).then_some(0),
        };
    }

    /// Responds to the pointer moving by `delta`: looking around with the
    /// right button, panning with the middle button, or Shift and the left,
    /// and otherwise orbiting with the left.
    fn drag(&mut self, delta: Vec2) {
        if self.buttons.right {
            self.free_mut().look(delta);
        } else if self.buttons.middle || (self.buttons.left && self.shift) {
            self.free_mut().pan(delta);
        } else if self.buttons.left {
            self.free_mut().orbit(delta);
        }
    }

    /// The free camera, to move it. If a file's camera is active, the free
    /// camera becomes active first, seeing as the file's camera does, and
    /// orbiting the point in front of it as far away as the scene's
    /// centre.
    fn free_mut(&mut self) -> &mut FreeCamera {
        if let Some(index) = self.active.take() {
            let view = self.cameras[index];
            let centre = self.bounds.map_or(Vec3::ZERO, |bounds| bounds.centre());
            let distance = view.transform.w_axis.truncate().distance(centre);
            self.free = FreeCamera::seeing_as(view, distance.max(self.min_distance()));
        }
        &mut self.free
    }

    /// The scene's radius, or 1 metre for an empty scene.
    fn radius(&self) -> f32 {
        self.bounds.map_or(1.0, |bounds| bounds.radius())
    }

    /// The free camera's least distance from its target: [`MIN_DISTANCE`]
    /// of the scene's radius.
    fn min_distance(&self) -> f32 {
        self.radius() * MIN_DISTANCE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A unit cube's bounds, centred on (1, 2, 3).
    fn bounds() -> Option<Aabb> {
        Aabb::from_points([Vec3::new(0.5, 1.5, 2.5), Vec3::new(1.5, 2.5, 3.5)])
    }

    /// Controls for [`bounds`], with no cameras, after `events`.
    fn after(events: &[ControlEvent]) -> ViewerControls {
        let mut controls = ViewerControls::default();
        controls.set_scene(Vec::new(), bounds(), 0.0);
        for &event in events {
            controls.handle(event);
        }
        controls
    }

    /// A drag with `button` by `delta`.
    fn drag(button: MouseButton, delta: Vec2) -> [ControlEvent; 3] {
        [
            ControlEvent::ButtonPressed(button),
            ControlEvent::PointerMoved(delta),
            ControlEvent::ButtonReleased(button),
        ]
    }

    /// Where `camera` is.
    fn position(camera: CameraView) -> Vec3 {
        camera.transform.w_axis.truncate()
    }

    /// The direction `camera` looks in.
    fn forward(camera: CameraView) -> Vec3 {
        camera.transform.transform_vector3(Vec3::NEG_Z)
    }

    /// Asserts `actual` is within `1e-4` of `expected`.
    #[track_caller]
    fn assert_near(actual: Vec3, expected: Vec3) {
        assert!(
            actual.abs_diff_eq(expected, 1e-4),
            "{actual} should be {expected}"
        );
    }

    /// The controls start with the framing camera.
    #[test]
    fn the_scene_starts_framed() {
        let camera = after(&[]).camera();
        let framing = framing_camera(bounds());
        assert!(camera.transform.abs_diff_eq(framing.transform, 1e-4));
        assert_eq!(camera.lens, framing.lens);
    }

    /// Dragging with the left button orbits around the target, keeping the
    /// camera's distance from it and looking at it: right turns the scene
    /// to the right, so the camera goes left round it, at the same height.
    #[test]
    fn left_drag_orbits_around_the_target() {
        let target = bounds().unwrap().centre();
        let start = after(&[]).camera();
        let camera = after(&drag(MouseButton::Left, Vec2::new(100.0, 0.0))).camera();
        let distance = position(start).distance(target);
        assert!((position(camera).distance(target) - distance).abs() < 1e-4);
        assert_near(target - position(camera), forward(camera) * distance);
        // The camera went left, as the scene turned right.
        let right = start.transform.transform_vector3(Vec3::X);
        let moved = position(camera) - position(start);
        assert!(moved.dot(right) < 0.0, "{moved}");
        assert!((position(camera).y - position(start).y).abs() < 1e-4);
    }

    /// Dragging down tips the scene's top towards the camera, so it rises.
    #[test]
    fn dragging_down_raises_the_camera() {
        let start = after(&[]).camera();
        let camera = after(&drag(MouseButton::Left, Vec2::new(0.0, 50.0))).camera();
        assert!(position(camera).y > position(start).y);
    }

    /// Orbiting stops short of straight down, at 89°, however far it's
    /// dragged, so the camera keeps its yaw.
    #[test]
    fn orbiting_is_limited_to_89_degrees() {
        for delta in [10_000.0, -10_000.0] {
            let camera = after(&drag(MouseButton::Left, Vec2::new(0.0, delta))).camera();
            let pitch = forward(camera).y.asin().to_degrees();
            assert!((pitch.abs() - 89.0).abs() < 1e-3, "{pitch}");
        }
    }

    /// Dragging with the middle button, or with Shift and the left, pans:
    /// the camera and its target move in the view plane, and it keeps
    /// looking the same way, with the scene following the pointer.
    #[test]
    fn middle_or_shift_left_drag_pans() {
        let start = after(&[]).camera();
        let right = start.transform.transform_vector3(Vec3::X);
        let shifted = [
            &[ControlEvent::KeyPressed(Key::Shift)][..],
            &drag(MouseButton::Left, Vec2::new(40.0, 0.0)),
            &[ControlEvent::KeyReleased(Key::Shift)],
        ]
        .concat();
        for events in [
            drag(MouseButton::Middle, Vec2::new(40.0, 0.0)).to_vec(),
            shifted,
        ] {
            let camera = after(&events).camera();
            assert_near(forward(camera), forward(start));
            let moved = position(camera) - position(start);
            assert!(moved.dot(right) < 0.0, "{moved}");
            assert!(moved.dot(forward(start)).abs() < 1e-4, "{moved}");
        }
    }

    /// The pointer moving with no button held moves nothing.
    #[test]
    fn moving_without_a_button_does_nothing() {
        let moved = after(&[ControlEvent::PointerMoved(Vec2::new(30.0, -20.0))]);
        assert_eq!(moved, after(&[]));
    }

    /// Each notch of the wheel dollies 10% of the distance towards the
    /// target, or away, keeping the direction.
    #[test]
    fn the_wheel_dollies_by_a_tenth_a_notch() {
        let target = bounds().unwrap().centre();
        let distance = |camera| position(camera).distance(target);
        let start = after(&[]).camera();
        let nearer = after(&[ControlEvent::Scrolled(2.0)]).camera();
        assert!((distance(nearer) - distance(start) * 0.81).abs() < 1e-4);
        assert_near(forward(nearer), forward(start));
        let farther = after(&[ControlEvent::Scrolled(-1.0)]).camera();
        assert!((distance(farther) - distance(start) / 0.9).abs() < 1e-4);
    }

    /// Dollying in stops short of the target, so the camera can still look
    /// at it.
    #[test]
    fn dollying_stops_short_of_the_target() {
        let target = bounds().unwrap().centre();
        let camera = after(&[ControlEvent::Scrolled(1_000.0)]).camera();
        let distance = position(camera).distance(target);
        assert!(distance > 0.0 && distance.is_finite(), "{distance}");
        assert!(forward(camera).is_finite());
    }

    /// F frames the scene again, wherever the camera went.
    #[test]
    fn f_frames_the_scene() {
        let mut events = drag(MouseButton::Left, Vec2::new(70.0, 20.0)).to_vec();
        events.extend(drag(MouseButton::Middle, Vec2::new(-15.0, 35.0)));
        events.push(ControlEvent::Scrolled(3.0));
        events.push(ControlEvent::KeyPressed(Key::F));
        assert_eq!(after(&events), after(&[ControlEvent::KeyPressed(Key::F)]));
        let framed = after(&events).camera();
        assert!(
            framed
                .transform
                .abs_diff_eq(after(&[]).camera().transform, 1e-4)
        );
    }

    /// Losing focus releases every button and Shift, whose releases the
    /// window won't see, so the pointer then moves nothing.
    #[test]
    fn losing_focus_releases_everything() {
        let controls = after(&[
            ControlEvent::KeyPressed(Key::Shift),
            ControlEvent::ButtonPressed(MouseButton::Left),
            ControlEvent::ButtonPressed(MouseButton::Middle),
            ControlEvent::FocusLost,
            ControlEvent::PointerMoved(Vec2::new(25.0, 25.0)),
        ]);
        assert_eq!(controls, after(&[]));
    }

    /// An empty scene is framed as the framing camera frames one, about the
    /// origin, and still dollies.
    #[test]
    fn an_empty_scene_is_framed_about_the_origin() {
        let mut controls = ViewerControls::default();
        let framing = framing_camera(None);
        assert!(
            controls
                .camera()
                .transform
                .abs_diff_eq(framing.transform, 1e-4)
        );
        controls.handle(ControlEvent::Scrolled(1.0));
        let distance = position(controls.camera()).length();
        assert!((distance - position(framing).length() * 0.9).abs() < 1e-4);
    }

    /// Two file cameras: one at (0, 0, 10) looking down -Z, and one at
    /// (10, 0, 0) looking down -X, with a longer lens.
    fn file_cameras() -> Vec<CameraView> {
        vec![
            CameraView {
                transform: Mat4::from_translation(Vec3::new(0.0, 0.0, 10.0)),
                lens: Lens::default(),
            },
            CameraView {
                transform: Mat4::from_rotation_translation(
                    Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
                    Vec3::new(10.0, 0.0, 0.0),
                ),
                lens: Lens {
                    focal_length: 85.0,
                    ..Lens::default()
                },
            },
        ]
    }

    /// Controls for [`bounds`] with [`file_cameras`], after `events`.
    fn with_cameras(events: &[ControlEvent]) -> ViewerControls {
        let mut controls = ViewerControls::default();
        controls.set_scene(file_cameras(), bounds(), 3.0);
        for &event in events {
            controls.handle(event);
        }
        controls
    }

    /// A scene with cameras starts with its first, at the metered exposure.
    #[test]
    fn a_scene_with_cameras_starts_with_the_first() {
        let controls = with_cameras(&[]);
        assert_eq!(controls.camera(), file_cameras()[0]);
        assert_eq!(controls.ev100(), 3.0);
    }

    /// C goes through the file's cameras in order, then the free camera,
    /// then back to the first. Without cameras, it keeps the free camera.
    #[test]
    fn c_cycles_the_files_cameras_then_the_free_camera() {
        let c = ControlEvent::KeyPressed(Key::C);
        assert_eq!(with_cameras(&[c]).camera(), file_cameras()[1]);
        let free = with_cameras(&[c, c]).camera();
        assert!(
            free.transform
                .abs_diff_eq(framing_camera(bounds()).transform, 1e-4)
        );
        assert_eq!(with_cameras(&[c, c, c]).camera(), file_cameras()[0]);
        assert_eq!(after(&[c]), after(&[]));
    }

    /// Moving while a file's camera is active switches to the free camera,
    /// starting from where the file's camera was, with its lens.
    #[test]
    fn moving_from_a_files_camera_starts_from_it() {
        let c = ControlEvent::KeyPressed(Key::C);
        let mut events = vec![c];
        events.extend(drag(MouseButton::Left, Vec2::ZERO));
        let camera = with_cameras(&events).camera();
        let file = file_cameras()[1];
        assert!(
            camera.transform.abs_diff_eq(file.transform, 1e-4),
            "{camera:?}"
        );
        assert_eq!(camera.lens, file.lens);
        // And it then orbits the point in front of it, as far as the
        // scene's centre.
        let mut events = vec![c];
        events.extend(drag(MouseButton::Left, Vec2::new(100.0, 0.0)));
        let orbited = with_cameras(&events).camera();
        assert!(orbited.transform != file.transform);
        assert_eq!(with_cameras(&events).active, None);
    }

    /// Dragging with the right button looks around from where the camera
    /// is: right turns it right, and down tips it down.
    #[test]
    fn right_drag_looks_around() {
        let start = after(&[]).camera();
        let turned = after(&drag(MouseButton::Right, Vec2::new(50.0, 0.0))).camera();
        assert_near(position(turned), position(start));
        let right = start.transform.transform_vector3(Vec3::X);
        assert!(forward(turned).dot(right) > 0.0);
        let tipped = after(&drag(MouseButton::Right, Vec2::new(0.0, 50.0))).camera();
        assert_near(position(tipped), position(start));
        assert!(forward(tipped).y < forward(start).y);
    }

    /// Flight keys with the right button held fly at the scene's radius a
    /// second: W forward, S back, A left, D right, and Q and E down and up
    /// the world's Y axis.
    #[test]
    fn the_right_button_and_keys_fly() {
        let radius = bounds().unwrap().radius();
        let start = after(&[]).camera();
        let orientation = start.transform.to_scale_rotation_translation().1;
        for (key, direction) in [
            (Key::W, orientation * Vec3::NEG_Z),
            (Key::S, orientation * Vec3::Z),
            (Key::A, orientation * Vec3::NEG_X),
            (Key::D, orientation * Vec3::X),
            (Key::Q, Vec3::NEG_Y),
            (Key::E, Vec3::Y),
        ] {
            let mut controls = after(&[
                ControlEvent::ButtonPressed(MouseButton::Right),
                ControlEvent::KeyPressed(key),
            ]);
            controls.update(Duration::from_millis(500));
            let moved = position(controls.camera()) - position(start);
            assert_near(moved, direction * radius * 0.5);
            assert_near(forward(controls.camera()), forward(start));
        }
    }

    /// Shift flies four times as fast, and keys held together fly at the
    /// same speed, diagonally.
    #[test]
    fn shift_flies_faster_and_diagonals_are_no_faster() {
        let radius = bounds().unwrap().radius();
        let start = position(after(&[]).camera());
        let mut controls = after(&[
            ControlEvent::ButtonPressed(MouseButton::Right),
            ControlEvent::KeyPressed(Key::Shift),
            ControlEvent::KeyPressed(Key::W),
            ControlEvent::KeyPressed(Key::D),
        ]);
        controls.update(Duration::from_millis(250));
        let distance = position(controls.camera()).distance(start);
        assert!((distance - radius).abs() < 1e-4, "{distance}");
    }

    /// Without the right button, or with no flight key held, nothing flies.
    #[test]
    fn flying_needs_the_right_button_and_a_key() {
        for events in [
            &[ControlEvent::KeyPressed(Key::W)][..],
            &[ControlEvent::ButtonPressed(MouseButton::Right)],
            &[
                ControlEvent::ButtonPressed(MouseButton::Right),
                ControlEvent::KeyPressed(Key::W),
                ControlEvent::KeyReleased(Key::W),
            ],
            &[
                ControlEvent::ButtonPressed(MouseButton::Right),
                ControlEvent::KeyPressed(Key::W),
                ControlEvent::FocusLost,
            ],
        ] {
            let mut controls = after(events);
            controls.update(Duration::from_secs(1));
            assert_near(position(controls.camera()), position(after(&[]).camera()));
        }
    }

    /// Flying from a file's camera starts from it, in the direction it
    /// looks.
    #[test]
    fn flying_from_a_files_camera_starts_from_it() {
        let mut controls = with_cameras(&[
            ControlEvent::ButtonPressed(MouseButton::Right),
            ControlEvent::KeyPressed(Key::W),
        ]);
        controls.update(Duration::from_secs(1));
        let radius = bounds().unwrap().radius();
        assert_near(
            position(controls.camera()),
            Vec3::new(0.0, 0.0, 10.0 - radius),
        );
    }

    /// The exposure keys change the EV100 by half a stop, brighter lowering
    /// it.
    #[test]
    fn exposure_keys_change_ev100_by_half_a_stop() {
        let brighter = ControlEvent::KeyPressed(Key::Brighter);
        let darker = ControlEvent::KeyPressed(Key::Darker);
        assert_eq!(with_cameras(&[brighter]).ev100(), 2.5);
        assert_eq!(with_cameras(&[darker, darker]).ev100(), 4.0);
    }

    /// T switches between PBR Neutral, the default, and AgX, each with its
    /// technique, and a new scene keeps the choice.
    #[test]
    fn t_switches_tone_mapping() {
        let t = ControlEvent::KeyPressed(Key::T);
        assert_eq!(after(&[]).tone_mapping(), ToneMapping::PbrNeutral);
        let mut controls = after(&[t]);
        assert_eq!(controls.tone_mapping(), ToneMapping::Agx);
        assert_eq!(controls.tone_mapping().technique(), AGX_TECHNIQUE);
        controls.set_scene(Vec::new(), None, 0.0);
        assert_eq!(controls.tone_mapping(), ToneMapping::Agx);
        assert_eq!(after(&[t, t]).tone_mapping().technique(), TECHNIQUE);
    }
}
