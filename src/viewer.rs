//! The viewer's controls (design 0005, "The viewer's controls", R14): a
//! pure state machine, fed [`ControlEvent`]s, which `main.rs` translates
//! from the window system's, and giving the camera to view the scene
//! through. They're interim: `0007-input` replaces the translation, and its
//! camera controllers replace [`ViewerControls`].
//!
//! The free camera orbits a target: dragging with the left button orbits
//! around it, with the middle button, or Shift and the left, pans it in the
//! view plane, and the wheel dollies towards or away from it.
#![expect(
    dead_code,
    reason = "the application feeds the controls events, later in render-viewer"
)]

use clockwork_renderer::{Aabb, CameraView, Lens, framing_camera};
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
    /// F, which frames the scene.
    F,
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
/// is viewed through.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ViewerControls {
    /// The free camera.
    free: FreeCamera,
    /// The scene's bounds, which framing fits, or `None` if it's empty.
    bounds: Option<Aabb>,
    /// The mouse buttons held.
    buttons: Buttons,
    /// Whether Shift is held.
    shift: bool,
}

impl ViewerControls {
    /// Controls for a scene with `bounds`, viewed through the framing
    /// camera.
    pub(crate) fn new(bounds: Option<Aabb>) -> Self {
        Self {
            free: FreeCamera::framing(bounds),
            bounds,
            buttons: Buttons::default(),
            shift: false,
        }
    }

    /// The camera to view the scene through.
    pub(crate) fn camera(&self) -> CameraView {
        self.free.view()
    }

    /// Responds to `event`.
    pub(crate) fn handle(&mut self, event: ControlEvent) {
        match event {
            ControlEvent::ButtonPressed(button) => *self.buttons.get_mut(button) = true,
            ControlEvent::ButtonReleased(button) => *self.buttons.get_mut(button) = false,
            ControlEvent::PointerMoved(delta) => self.drag(delta),
            ControlEvent::Scrolled(notches) => self.free.dolly(notches, self.min_distance()),
            ControlEvent::KeyPressed(Key::Shift) => self.shift = true,
            ControlEvent::KeyReleased(Key::Shift) => self.shift = false,
            ControlEvent::KeyPressed(Key::F) => self.free = FreeCamera::framing(self.bounds),
            ControlEvent::KeyReleased(Key::F) => {}
            ControlEvent::FocusLost => {
                self.buttons = Buttons::default();
                self.shift = false;
            }
        }
    }

    /// Responds to the pointer moving by `delta`: panning with the middle
    /// button, or Shift and the left, and otherwise orbiting with the left.
    fn drag(&mut self, delta: Vec2) {
        if self.buttons.middle || (self.buttons.left && self.shift) {
            self.free.pan(delta);
        } else if self.buttons.left {
            self.free.orbit(delta);
        }
    }

    /// The free camera's least distance from its target: [`MIN_DISTANCE`]
    /// of the scene's radius, or of 1 metre for an empty scene.
    fn min_distance(&self) -> f32 {
        self.bounds.map_or(1.0, |bounds| bounds.radius()) * MIN_DISTANCE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A unit cube's bounds, centred on (1, 2, 3).
    fn bounds() -> Option<Aabb> {
        Aabb::from_points([Vec3::new(0.5, 1.5, 2.5), Vec3::new(1.5, 2.5, 3.5)])
    }

    /// Controls for [`bounds`], after `events`.
    fn after(events: &[ControlEvent]) -> ViewerControls {
        let mut controls = ViewerControls::new(bounds());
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
        let camera = ViewerControls::new(bounds()).camera();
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
        let mut controls = ViewerControls::new(None);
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
}
