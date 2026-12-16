//! Clockwork application entry point: the platform layer, above the engine's
//! crates (ADR 0006).

mod loading;
mod scene_view;
mod viewer;
mod workers;

use std::collections::VecDeque;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use clap::Parser;
use clockwork_assets::AssetPath;
use clockwork_diagnostics::{DiagnosticCounter, Session, SessionLayer, is_session_span};
use clockwork_frame_graph::{
    Assets, ExecuteError, Frame, FrameGraph, OutputDesc, PassTiming, Recorders, Technique,
    WorkerPool,
};
use clockwork_renderer::{RenderAssets, RenderAssetsBuilder, RenderSnapshot, SceneFrame};
use clockwork_rhi::{
    BackendOptions, GpuTimepoint, GraphicsApi, PresentDesc, QueueKind, RenderHardwareInterface,
    RhiError, Upload, Uploader, Validation, ValidationFeatures, WindowSize, WindowTarget,
};
use glam::Vec2;
use tracing::level_filters::LevelFilter;
use tracing::{debug, info, trace};
use tracing_subscriber::filter::{FilterExt, filter_fn};
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::{EnvFilter, Layer};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

use crate::loading::SceneLoader;
use crate::scene_view::SceneView;
use crate::viewer::{ControlEvent, Key, MouseButton, ToneMapping, ViewerControls};
use crate::workers::Rayon;

/// The scene shown without `--scene`, in the assets directory (design
/// 0005, "Loading and residency").
const DEFAULT_SCENE: &str = "scenes/BoxTextured/BoxTextured.gltf";

/// Title of the application window.
const WINDOW_TITLE: &str = "Clockwork";

/// The most frames submitted and not yet complete when a frame starts. A
/// frame waits for the one two before it, so the CPU records one frame while
/// the GPU renders the one before.
const FRAMES_IN_FLIGHT: usize = 2;

/// How often the frame graph's pass timings are logged, at `DEBUG`.
const TIMINGS_INTERVAL: Duration = Duration::from_secs(5);

/// Clockwork, a small game engine.
///
/// Logs go to stderr, at `INFO` and above by default. Set `RUST_LOG` to change
/// what's printed, for example `RUST_LOG=debug`.
// The doc comments on this struct and its fields are the `--help` text.
#[derive(Debug, PartialEq, Eq, Parser)]
#[command(name = "clockwork", version)]
struct Options {
    /// Only consider GPUs whose name contains SUBSTRING, ignoring case.
    /// [default: the best GPU]
    #[arg(long, value_name = "SUBSTRING", value_parser = parse_device)]
    device: Option<String>,
    /// Validation features: off, or a comma-separated list of core, sync,
    /// gpu and best-practices (each implies core). Used if the validation
    /// layer is available, unless --fail-on-warnings is given. [default:
    /// sync in debug builds, off in release builds]
    #[arg(long, value_name = "FEATURES")]
    validation: Option<ValidationFeatures>,
    /// Exit cleanly after rendering N frames. [default: run until the window
    /// is closed]
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u64).range(1..))]
    exit_after_frames: Option<u64>,
    /// Require validation, unless --validation is off, and exit with an error
    /// if any warning or error was logged.
    #[arg(long)]
    fail_on_warnings: bool,
    /// The directory of assets: techniques, in techniques/, their shaders,
    /// in shaders/, and the default scene, in scenes/. [default: the source
    /// tree's assets/]
    #[arg(long, value_name = "DIR")]
    assets: Option<PathBuf>,
    /// The glTF file to show, a .gltf or .glb, imported on a thread of its
    /// own. [default: BoxTextured, in the assets' scenes/]
    #[arg(long, value_name = "PATH")]
    scene: Option<PathBuf>,
}

impl Options {
    /// The validation the application asks for (design 0001, "Validation"):
    /// the `--validation` features, or by default synchronization validation
    /// in debug builds and none in release builds. They're required under
    /// `--fail-on-warnings`, and otherwise used if they're available.
    fn validation(&self) -> Validation {
        validation(
            self.validation,
            self.fail_on_warnings,
            cfg!(debug_assertions),
        )
    }

    /// The directory of assets: `--assets`, or the source tree's, since
    /// nothing is packaged yet (design 0003, "Techniques").
    fn assets(&self) -> PathBuf {
        self.assets
            .clone()
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("assets"))
    }

    /// The scene file to show: `--scene`, or the default scene in the
    /// directory of assets.
    fn scene(&self) -> PathBuf {
        self.scene
            .clone()
            .unwrap_or_else(|| self.assets().join(DEFAULT_SCENE))
    }
}

/// Parses `--device`, rejecting a value that's empty or only whitespace. An
/// empty filter would match every device, and a blank one every device with a
/// space in its name, so either is surely a mistake.
fn parse_device(value: &str) -> Result<String, &'static str> {
    if value.trim().is_empty() {
        Err("must contain something other than whitespace")
    } else {
        Ok(value.to_owned())
    }
}

/// The validation for the requested features, `None` if `--validation`
/// wasn't given, under `--fail-on-warnings` if `fail_on_warnings` is set, in
/// a debug build if `debug` is set. Pure, so that both kinds of build are
/// tested in either.
///
/// `--fail-on-warnings` requires validation, so that a run with no warnings
/// can't be one that wasn't validated, unless the features are `off`: then it
/// fails only on what the engine itself logs.
fn validation(
    requested: Option<ValidationFeatures>,
    fail_on_warnings: bool,
    debug: bool,
) -> Validation {
    let default = if debug {
        ValidationFeatures::SYNC
    } else {
        ValidationFeatures::OFF
    };
    let features = requested.unwrap_or(default);
    if features.is_off() {
        Validation::Off
    } else if fail_on_warnings {
        Validation::Required(features)
    } else {
        Validation::Preferred(features)
    }
}

/// Starts the application.
///
/// Any error that reaches this point is printed by `anyhow` and the process
/// exits with a non-zero status.
fn main() -> Result<()> {
    // An invalid command line, or `--help`, exits here, with `clap`'s message.
    let options = Options::parse();

    // Log to stderr at `INFO` and above by default. Set `RUST_LOG` to change
    // this, e.g. `RUST_LOG=debug` or `RUST_LOG=clockwork_rhi::vulkan=trace`.
    // The application has a single session, so its span is left out of the
    // output rather than prefixing every line.
    let fmt_filter = EnvFilter::builder()
        .with_default_directive(LevelFilter::INFO.into())
        .from_env_lossy()
        .and(filter_fn(|metadata| !is_session_span(metadata)));
    let fmt_layer = tracing_subscriber::fmt::layer()
        .with_writer(std::io::stderr)
        // Only colour the output when it is going to a terminal.
        .with_ansi(std::io::stderr().is_terminal())
        .with_filter(fmt_filter);
    // Counts warnings and errors whatever `RUST_LOG` says, since it has its
    // own filter.
    let counter = DiagnosticCounter::default();
    tracing_subscriber::registry()
        .with(SessionLayer::layer())
        .with(fmt_layer)
        .with(counter.layer())
        .init();

    // Every event on this thread is attributed to the application's session,
    // including those from the `log` crate.
    let session = Session::new();
    let _entered = session.span().enter();

    // The summary is logged however the run ended, so that the warnings
    // leading up to an error are counted too.
    let result = run(&options, &session);
    let (errors, warnings) = (counter.errors(), counter.warnings());
    info!("{}", summary(errors, warnings));
    result?;
    check_warnings(errors, warnings, options.fail_on_warnings)
}

/// Runs the application in `session` until its window is closed, or it has
/// run the frames `--exit-after-frames` asked for.
///
/// # Errors
///
/// Returns an error if the event loop, the window or the renderer backend
/// can't be created, or if rendering fails.
fn run(options: &Options, session: &Session) -> Result<()> {
    let event_loop = EventLoop::new().context("failed to create event loop")?;
    // Run the loop continuously rather than waiting for events, so that the
    // engine can pace frames itself.
    event_loop.set_control_flow(ControlFlow::Poll);

    let backend_options = BackendOptions {
        session: session.id(),
        device_filter: options.device.clone(),
        validation: options.validation(),
    };
    let mut app = App::new(
        backend_options,
        options.exit_after_frames,
        Assets::new(options.assets()),
        options.scene(),
        Rayon::new()?,
    );
    event_loop
        .run_app(&mut app)
        .context("failed to run event loop")?;
    app.error.map_or(Ok(()), Err)
}

/// The summary logged at exit (R15), such as `0 errors and 2 warnings were
/// logged`. Suppressed and advisory messages aren't counted.
fn summary(errors: u32, warnings: u32) -> String {
    format!(
        "{} and {} were logged",
        count(errors, "error"),
        count(warnings, "warning")
    )
}

/// `n` followed by `noun`, made plural unless `n` is 1.
fn count(n: u32, noun: &str) -> String {
    if n == 1 {
        format!("1 {noun}")
    } else {
        format!("{n} {noun}s")
    }
}

/// Checks the counts at exit, under `--fail-on-warnings` if
/// `fail_on_warnings` is set.
///
/// # Errors
///
/// Returns an error under `--fail-on-warnings` if any error or warning was
/// counted.
fn check_warnings(errors: u32, warnings: u32, fail_on_warnings: bool) -> Result<()> {
    if fail_on_warnings && errors + warnings > 0 {
        bail!(
            "failing because of --fail-on-warnings: {}",
            summary(errors, warnings)
        );
    }
    Ok(())
}

/// Application state driven by the `winit` event loop.
struct App {
    /// How to create the renderer backend.
    options: BackendOptions,
    /// Exit after this many frames, or `None` to run until the window is
    /// closed.
    exit_after_frames: Option<u64>,
    /// Where the techniques and their shaders are.
    assets: Assets,
    /// The scene file to show.
    scene_path: PathBuf,
    /// What the frame graph loads techniques, records passes and
    /// translates their lists on.
    workers: Rayon,
    /// The scene technique's recorders.
    recorders: Recorders<SceneFrame>,
    /// Each frame's draws, which the recorders read, kept from frame to
    /// frame so its lists' allocations are reused.
    scene_frame: SceneFrame,
    /// The viewer's controls.
    controls: ViewerControls,
    /// The tone mapping the running technique draws with.
    tone_mapping: ToneMapping,
    /// The scene's instances, lights and cameras: none until it arrives.
    view: SceneView,
    /// The uploads of the scene's residency, until a frame acquires them.
    uploads: Vec<Upload>,
    /// Where the pointer was when it last moved, if it's in the window.
    pointer: Option<Vec2>,
    /// Created when the application is first resumed.
    window: Option<Arc<Window>>,
    /// Loads the scene, until it arrives. Created with `rhi`, and declared
    /// before it so that it's dropped first, even if `exiting` doesn't
    /// run, and what it's building is destroyed before the backend.
    loader: Option<SceneLoader>,
    /// Renders each frame with the scene technique. Created with `rhi`,
    /// and declared before it, as `loader` is.
    frame_graph: Option<FrameGraph>,
    /// The scene's residency, empty until it arrives. Created with `rhi`,
    /// and declared before it, as `loader` is.
    scene_assets: Option<RenderAssets>,
    /// Renders to `window`. Created along with it.
    rhi: Option<Box<dyn RenderHardwareInterface>>,
    /// The timepoints of the frames submitted and maybe not yet complete,
    /// oldest first.
    in_flight: VecDeque<GpuTimepoint>,
    /// When the previous frame started. `None` before the first frame, and
    /// after suspending, so that time spent suspended is not counted.
    last_frame_start: Option<Instant>,
    /// The number of frames run so far.
    frame_count: u64,
    /// When the pass timings were last logged, or `None` before they first
    /// are.
    timings_logged: Option<Instant>,
    /// An error that stopped the event loop, returned from `main`.
    error: Option<anyhow::Error>,
}

impl App {
    /// An application that will create its backend with `options`, once the
    /// event loop first resumes it, load its techniques from `assets` on
    /// `workers`, load the scene at `scene_path`, and exit after
    /// `exit_after_frames` frames, if that's set.
    fn new(
        options: BackendOptions,
        exit_after_frames: Option<u64>,
        assets: Assets,
        scene_path: PathBuf,
        workers: Rayon,
    ) -> Self {
        Self {
            options,
            exit_after_frames,
            assets,
            scene_path,
            workers,
            recorders: clockwork_renderer::recorders(),
            scene_frame: SceneFrame::default(),
            controls: ViewerControls::default(),
            tone_mapping: ToneMapping::default(),
            view: SceneView::default(),
            uploads: Vec::new(),
            pointer: None,
            window: None,
            loader: None,
            frame_graph: None,
            scene_assets: None,
            rhi: None,
            in_flight: VecDeque::new(),
            last_frame_start: None,
            frame_count: 0,
            timings_logged: None,
            error: None,
        }
    }

    /// Creates the window, the renderer backend that renders to it, and
    /// the frame graph, running the scene technique, and starts loading
    /// the scene.
    fn init(&mut self, event_loop: &ActiveEventLoop) -> Result<()> {
        let attributes = Window::default_attributes().with_title(WINDOW_TITLE);
        let window = Arc::new(
            event_loop
                .create_window(attributes)
                .context("failed to create window")?,
        );

        // Only Vulkan is available for now.
        let rhi = clockwork_rhi::create(
            GraphicsApi::Vulkan,
            Some(window_target(&window)),
            &self.options,
        )?;
        info!("using {:?} backend", rhi.api());
        let queues = QueueKind::ALL.map(|kind| Arc::clone(rhi.queue(kind)));
        let mut frame_graph = FrameGraph::new(Arc::clone(rhi.resources()), queues, "frame");
        frame_graph.set_technique(self.load_technique(&*rhi, self.tone_mapping)?);
        // Frames draw nothing from these assets until the scene's arrive.
        let mut uploader = Uploader::new(
            Arc::clone(rhi.resources()),
            Arc::clone(rhi.queue(QueueKind::Transfer)),
            Arc::clone(rhi.queue(QueueKind::Graphics)),
            "empty scene",
        );
        let empty = RenderAssetsBuilder::new(Arc::clone(rhi.resources())).finish(&mut uploader)?;
        let loader = SceneLoader::start(self.scene_path.clone(), &*rhi)?;

        self.window = Some(window);
        self.rhi = Some(rhi);
        self.frame_graph = Some(frame_graph);
        self.scene_assets = Some(empty);
        self.loader = Some(loader);
        Ok(())
    }

    /// The scene technique that tone maps with `tone_mapping`, loaded on
    /// `rhi`.
    ///
    /// # Errors
    ///
    /// Returns an error if the technique doesn't load.
    fn load_technique(
        &self,
        rhi: &dyn RenderHardwareInterface,
        tone_mapping: ToneMapping,
    ) -> Result<Technique> {
        let path = tone_mapping.technique();
        Technique::load(
            &AssetPath::new(path)?,
            &self.assets,
            rhi.resources(),
            &self.workers,
        )
        .with_context(|| format!("failed to load the technique {path}"))
    }

    /// Runs one frame: updates the view, then renders it.
    ///
    /// # Errors
    ///
    /// Returns an error if the scene failed to load, its technique doesn't
    /// load, or rendering fails.
    fn frame(&mut self) -> Result<()> {
        let start = Instant::now();
        let delta = self
            .last_frame_start
            .map_or(Duration::ZERO, |last| start - last);
        self.last_frame_start = Some(start);
        self.frame_count += 1;
        trace!(frame = self.frame_count, ?delta, "starting frame");

        self.update(delta)?;
        self.render()?;
        self.log_timings(start);
        Ok(())
    }

    /// Logs the frame graph's latest pass timings at `DEBUG`, if
    /// [`TIMINGS_INTERVAL`] has passed since they were last logged at
    /// `now`. Nothing is logged before the first frame's timings are read
    /// back.
    fn log_timings(&mut self, now: Instant) {
        if self
            .timings_logged
            .is_some_and(|logged| now - logged < TIMINGS_INTERVAL)
        {
            return;
        }
        let Some(timings) = self.frame_graph.as_ref().and_then(FrameGraph::timings) else {
            return;
        };
        debug!("GPU time: {}", timings_summary(timings.passes()));
        self.timings_logged = Some(now);
    }

    /// Advances the view by `delta`, the time since the previous frame:
    /// takes the scene if it has arrived, flies the camera, and installs
    /// the technique for the tone mapping if it changed.
    ///
    /// # Errors
    ///
    /// Returns an error if the scene failed to load, or the technique
    /// doesn't load.
    fn update(&mut self, delta: Duration) -> Result<()> {
        if let Some(loaded) = self.loader.as_mut().and_then(SceneLoader::try_take) {
            let loaded = loaded?;
            self.loader = None;
            let view = loaded.view;
            self.controls
                .set_scene(view.cameras().to_vec(), view.bounds(), view.metered_ev100());
            info!(
                "the scene is resident, metered at EV100 {:.1}",
                self.controls.ev100()
            );
            self.view = view;
            self.uploads = loaded.assets.uploads;
            self.scene_assets = Some(loaded.assets.assets);
        }
        self.controls.update(delta);
        let tone_mapping = self.controls.tone_mapping();
        if tone_mapping != self.tone_mapping
            && let Some(rhi) = &self.rhi
        {
            let technique = self.load_technique(&**rhi, tone_mapping)?;
            if let Some(frame_graph) = &mut self.frame_graph {
                frame_graph.set_technique(technique);
            }
            self.tone_mapping = tone_mapping;
            info!("tone mapping with {tone_mapping:?}");
        }
        Ok(())
    }

    /// Renders the scene to a surface image and presents it, once the frame
    /// [`FRAMES_IN_FLIGHT`] before it is complete. Nothing is drawn if
    /// there's no image to draw to, such as while the window is minimised.
    /// If the window's surface was lost, it's recreated, and the frame is
    /// skipped.
    ///
    /// # Errors
    ///
    /// Returns an error if rendering fails, or a lost surface can't be
    /// recreated.
    fn render(&mut self) -> Result<()> {
        let (Some(rhi), Some(frame_graph), Some(scene_assets)) =
            (&mut self.rhi, &mut self.frame_graph, &self.scene_assets)
        else {
            return Ok(());
        };
        let graphics = rhi.queue(QueueKind::Graphics).clone();
        while self.in_flight.len() >= FRAMES_IN_FLIGHT {
            let oldest = self.in_flight.pop_front().expect("a frame is in flight");
            graphics.wait(oldest)?;
        }
        let snapshot = self
            .view
            .snapshot(self.controls.camera(), self.controls.ev100());
        let rendered = draw_frame(
            &mut **rhi,
            frame_graph,
            &self.recorders,
            &mut self.scene_frame,
            scene_assets,
            snapshot,
            &self.uploads,
            &self.workers,
        );
        match rendered {
            Ok(Some(timepoint)) => {
                // The frame acquired the uploads, so later ones needn't.
                self.uploads.clear();
                self.in_flight.push_back(timepoint);
            }
            Ok(None) => {}
            Err(ExecuteError::Rhi(RhiError::SurfaceLost)) => self.recreate_surface()?,
            Err(err) => return Err(err.into()),
        }
        Ok(())
    }

    /// Recreates the window's surface after it was lost, by resuming the
    /// backend with the window.
    ///
    /// # Errors
    ///
    /// Returns an error if the surface or its swapchain can't be created.
    fn recreate_surface(&mut self) -> Result<()> {
        info!("the window's surface was lost, so it's being recreated");
        if let (Some(window), Some(rhi)) = (&self.window, &mut self.rhi) {
            rhi.resume(window_target(window))?;
        }
        Ok(())
    }

    /// Whether the application has run the frames `--exit-after-frames` asked
    /// for. Always `false` without it.
    fn ran_requested_frames(&self) -> bool {
        self.exit_after_frames
            .is_some_and(|frames| self.frame_count >= frames)
    }

    /// Feeds the controls what `event` means to them, if anything.
    fn control(&mut self, event: &WindowEvent) {
        let control = match event {
            WindowEvent::MouseInput { state, button, .. } => {
                control_button(*button).map(|button| match state {
                    ElementState::Pressed => ControlEvent::ButtonPressed(button),
                    ElementState::Released => ControlEvent::ButtonReleased(button),
                })
            }
            WindowEvent::CursorMoved { position, .. } => {
                let position = Vec2::new(position.x as f32, position.y as f32);
                let last = self.pointer.replace(position);
                last.map(|last| ControlEvent::PointerMoved(position - last))
            }
            WindowEvent::CursorLeft { .. } => {
                self.pointer = None;
                None
            }
            WindowEvent::MouseWheel { delta, .. } => Some(ControlEvent::Scrolled(notches(*delta))),
            WindowEvent::KeyboardInput { event, .. } if !event.repeat => match event.physical_key {
                PhysicalKey::Code(code) => control_key(code).map(|key| match event.state {
                    ElementState::Pressed => ControlEvent::KeyPressed(key),
                    ElementState::Released => ControlEvent::KeyReleased(key),
                }),
                PhysicalKey::Unidentified(_) => None,
            },
            WindowEvent::Focused(false) => Some(ControlEvent::FocusLost),
            _ => None,
        };
        if let Some(control) = control {
            self.controls.handle(control);
        }
    }

    /// Stores `err` to be returned from `main`, and stops the event loop.
    fn fail(&mut self, event_loop: &ActiveEventLoop, err: anyhow::Error) {
        self.error = Some(err);
        event_loop.exit();
    }
}

/// The controls' button for a `winit` mouse button, or `None` for one they
/// don't use.
fn control_button(button: winit::event::MouseButton) -> Option<MouseButton> {
    match button {
        winit::event::MouseButton::Left => Some(MouseButton::Left),
        winit::event::MouseButton::Middle => Some(MouseButton::Middle),
        winit::event::MouseButton::Right => Some(MouseButton::Right),
        _ => None,
    }
}

/// The controls' key for a physical key, or `None` for one they don't use.
/// The physical key is matched, not the character it types, so `=` brightens
/// without Shift, and the controls are where they are on any layout.
fn control_key(code: KeyCode) -> Option<Key> {
    Some(match code {
        KeyCode::ShiftLeft | KeyCode::ShiftRight => Key::Shift,
        KeyCode::KeyW => Key::W,
        KeyCode::KeyA => Key::A,
        KeyCode::KeyS => Key::S,
        KeyCode::KeyD => Key::D,
        KeyCode::KeyQ => Key::Q,
        KeyCode::KeyE => Key::E,
        KeyCode::KeyF => Key::F,
        KeyCode::KeyC => Key::C,
        KeyCode::KeyT => Key::T,
        KeyCode::Equal | KeyCode::NumpadAdd => Key::Brighter,
        KeyCode::Minus | KeyCode::NumpadSubtract => Key::Darker,
        _ => return None,
    })
}

/// How many pixels of a touchpad's scrolling make a notch of a wheel.
const PIXELS_PER_NOTCH: f64 = 50.0;

/// How many notches of the wheel `delta` is, positive away from the user.
fn notches(delta: MouseScrollDelta) -> f32 {
    match delta {
        MouseScrollDelta::LineDelta(_, lines) => lines,
        MouseScrollDelta::PixelDelta(pixels) => (pixels.y / PIXELS_PER_NOTCH) as f32,
    }
}

/// Each of `passes`' GPU times in milliseconds, in the order they ran, then
/// their total. A pass whose queue can't write timestamps has none, and
/// isn't counted.
fn timings_summary(passes: &[PassTiming]) -> String {
    let milliseconds = |duration: Duration| duration.as_secs_f64() * 1000.0;
    let mut summary = String::new();
    for timing in passes {
        let time = timing.duration.map_or_else(
            || "untimed".to_owned(),
            |duration| format!("{:.3} ms", milliseconds(duration)),
        );
        summary.push_str(&format!("{} {time}, ", timing.pass));
    }
    let total = passes.iter().filter_map(|timing| timing.duration).sum();
    summary.push_str(&format!("{:.3} ms in all", milliseconds(total)));
    summary
}

/// Renders a frame of `snapshot`, drawing from `scene_assets`, with
/// `frame_graph`, recording its passes with `recorders`, which read
/// `scene_frame`, on `workers`, to a surface image from `rhi`, and presents
/// it. The frame acquires `uploads`. Returns the frame's timepoint, or
/// `None` if there was no image to render to.
///
/// # Errors
///
/// Returns an error if acquiring, preparing, compiling, executing or
/// presenting fails.
#[expect(
    clippy::too_many_arguments,
    reason = "a frame's inputs, each borrowed from a different field"
)]
fn draw_frame(
    rhi: &mut dyn RenderHardwareInterface,
    frame_graph: &mut FrameGraph,
    recorders: &Recorders<SceneFrame>,
    scene_frame: &mut SceneFrame,
    scene_assets: &RenderAssets,
    snapshot: &RenderSnapshot,
    uploads: &[Upload],
    workers: &dyn WorkerPool,
) -> Result<Option<GpuTimepoint>, ExecuteError> {
    let Some(image) = rhi.acquire_surface_image()? else {
        return Ok(None);
    };
    let resources = Arc::clone(rhi.resources());
    let transient = resources.begin_transient_frame();
    let executed = scene_frame
        .prepare(scene_assets, snapshot, &transient, image.extent)
        .map_err(ExecuteError::Rhi)
        .and_then(|()| {
            frame_graph.execute(
                &Frame {
                    output: image.texture,
                    imports: &[],
                    uploads,
                    transient: &transient,
                },
                &OutputDesc::surface(image.format, image.extent),
                recorders,
                scene_frame,
                workers,
            )
        });
    // Every list is translated, so the frame's transient memory can end.
    resources.end_transient_frame(transient);
    let batch = executed?;
    let timepoint = rhi.present(PresentDesc {
        image,
        command_buffers: batch.command_buffers,
        wait_for: &batch.wait_for,
    })?;
    frame_graph.submitted(timepoint);
    Ok(Some(timepoint))
}

/// Describes `window` and its current size for the renderer backend.
fn window_target(window: &Arc<Window>) -> WindowTarget {
    WindowTarget {
        window: window.clone(),
        size: window_size(window.inner_size()),
    }
}

/// Converts a `winit` window size to the renderer backend's representation.
fn window_size(size: PhysicalSize<u32>) -> WindowSize {
    WindowSize {
        width: size.width,
        height: size.height,
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        // The first resume creates the window and backend. Some platforms
        // (such as Android) suspend and resume again later, and the backend
        // then needs the window back.
        let result = if let (Some(window), Some(rhi)) = (&self.window, &mut self.rhi) {
            rhi.resume(window_target(window))
        } else {
            self.init(event_loop)
        };
        if let Err(err) = result {
            self.fail(event_loop, err);
        }
    }

    fn suspended(&mut self, _event_loop: &ActiveEventLoop) {
        // On some platforms (such as Android) the window's native handle is
        // destroyed while suspended, so the backend must release everything
        // that uses it.
        if let Some(rhi) = &mut self.rhi {
            rhi.suspend();
        }
        self.last_frame_start = None;
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        // Called once per event loop iteration, after pending events have
        // been handled. In `ControlFlow::Poll` mode the loop does not wait
        // for events, so this runs a frame on every iteration.
        //
        // No frames run before the backend is created, or while suspended,
        // when the game is paused and there is nothing to render to. Nor do
        // they once the loop is exiting: `winit` may call this again after
        // `exit`, which would run more frames than `--exit-after-frames`
        // asked for.
        let Some(rhi) = &self.rhi else {
            return;
        };
        if rhi.is_suspended() || event_loop.exiting() {
            return;
        }
        if let Err(err) = self.frame() {
            self.fail(event_loop, err);
        } else if self.ran_requested_frames() {
            info!("exiting after {} frames, as requested", self.frame_count);
            event_loop.exit();
        }
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        // Destroy the backend, and with it the window surface and swapchain,
        // while the event loop's connection to the window system is still
        // open. The loading thread is joined, and the frame graph's and the
        // scene's resources are destroyed, first, so none is reported as
        // leaked.
        self.loader = None;
        self.frame_graph = None;
        self.scene_assets = None;
        self.rhi = None;
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(rhi) = &mut self.rhi {
                    rhi.resize(window_size(size));
                }
            }
            event => self.control(&event),
        }
    }
}

#[cfg(test)]
mod tests {
    //! Tests of the command-line options (R14).

    use clap::CommandFactory;
    use clap::error::ErrorKind;
    use clockwork_rhi::ValidationFeature;

    use super::*;

    /// Parses the command line `args`, which leaves out the program name.
    fn parse(args: &[&str]) -> Result<Options, clap::Error> {
        Options::try_parse_from(std::iter::once("clockwork").chain(args.iter().copied()))
    }

    /// `clap`'s own consistency checks of the command definition, which
    /// otherwise only run when the matching options are used.
    #[test]
    fn command_definition_is_valid() {
        Options::command().debug_assert();
    }

    /// With no options, nothing is set, so each option's default applies.
    #[test]
    fn no_options_leaves_every_default() {
        assert_eq!(
            parse(&[]).unwrap(),
            Options {
                device: None,
                validation: None,
                exit_after_frames: None,
                fail_on_warnings: false,
                assets: None,
                scene: None,
            }
        );
    }

    /// `--help` prints the help text and exits successfully, which `clap`
    /// reports as an error of its own kind.
    #[test]
    fn help_is_available() {
        let err = parse(&["--help"]).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::DisplayHelp);
        assert_eq!(err.exit_code(), 0);
    }

    /// Every option appears in the help text.
    #[test]
    fn help_lists_every_option() {
        let help = Options::command().render_long_help().to_string();
        for option in [
            "--device",
            "--validation",
            "--exit-after-frames",
            "--fail-on-warnings",
            "--assets",
            "--scene",
        ] {
            assert!(help.contains(option), "{option} missing from:\n{help}");
        }
    }

    /// `--device` sets the device filter.
    #[test]
    fn device_sets_the_filter() {
        let options = parse(&["--device", "4090"]).unwrap();
        assert_eq!(options.device.as_deref(), Some("4090"));
    }

    /// An empty `--device` would match every device, and a blank one every
    /// device with a space in its name, so both are rejected.
    #[test]
    fn empty_or_blank_device_is_an_error() {
        for value in ["", " ", "\t", "  \t "] {
            let err = parse(&["--device", value]).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::ValueValidation, "{value:?}");
        }
    }

    /// A filter with spaces in it, as GPU names have, is kept as given.
    #[test]
    fn device_with_spaces_is_kept() {
        let options = parse(&["--device", "RTX 4090"]).unwrap();
        assert_eq!(options.device.as_deref(), Some("RTX 4090"));
    }

    /// `--validation` takes the same syntax as `CLOCKWORK_VALIDATION`,
    /// through the same parser.
    #[test]
    fn validation_parses_features() {
        let options = parse(&["--validation", "sync,gpu"]).unwrap();
        assert_eq!(
            options.validation,
            Some(ValidationFeatures::SYNC.with(ValidationFeature::Gpu))
        );
        let options = parse(&["--validation", "off"]).unwrap();
        assert_eq!(options.validation, Some(ValidationFeatures::OFF));
    }

    /// An unknown feature is an error, naming the valid ones.
    #[test]
    fn invalid_validation_is_an_error() {
        let err = parse(&["--validation", "sink"]).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::ValueValidation);
        assert!(err.to_string().contains("best-practices"), "{err}");
    }

    /// `--exit-after-frames` takes a frame count.
    #[test]
    fn exit_after_frames_parses() {
        let options = parse(&["--exit-after-frames", "300"]).unwrap();
        assert_eq!(options.exit_after_frames, Some(300));
    }

    /// Zero frames would exit before rendering anything, so it's rejected,
    /// as are values that aren't counts.
    #[test]
    fn invalid_frame_counts_are_errors() {
        for value in ["0", "-1", "many"] {
            assert!(
                parse(&["--exit-after-frames", value]).is_err(),
                "{value} was accepted"
            );
        }
    }

    /// `--assets` names the directory of assets, which is the source
    /// tree's without it.
    #[test]
    fn assets_names_the_directory() {
        let options = parse(&["--assets", "packaged/assets"]).unwrap();
        assert_eq!(options.assets(), Path::new("packaged/assets"));
        assert_eq!(
            parse(&[]).unwrap().assets(),
            Path::new(env!("CARGO_MANIFEST_DIR")).join("assets")
        );
    }

    /// `--scene` names the scene file, which is the default scene in the
    /// directory of assets without it, wherever that is.
    #[test]
    fn scene_names_the_file() {
        let options = parse(&["--scene", "scenes/Sponza.gltf"]).unwrap();
        assert_eq!(options.scene(), Path::new("scenes/Sponza.gltf"));
        assert_eq!(
            parse(&[]).unwrap().scene(),
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("assets/scenes/BoxTextured/BoxTextured.gltf")
        );
        assert_eq!(
            parse(&["--assets", "packaged"]).unwrap().scene(),
            Path::new("packaged/scenes/BoxTextured/BoxTextured.gltf")
        );
    }

    /// The default scene is in the source tree's assets, and imports.
    #[test]
    fn the_default_scene_imports() {
        let scene = parse(&[]).unwrap().scene();
        let imported =
            clockwork_import::import_file(&scene).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(imported.scene.meshes.len(), 1);
    }

    /// Options that don't exist are errors.
    #[test]
    fn unknown_options_are_errors() {
        let err = parse(&["--frames", "3"]).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::UnknownArgument);
    }

    /// Debug builds prefer synchronization validation by default, and
    /// release builds don't validate.
    #[test]
    fn default_validation_depends_on_the_build() {
        assert_eq!(
            validation(None, false, true),
            Validation::Preferred(ValidationFeatures::SYNC)
        );
        assert_eq!(validation(None, false, false), Validation::Off);
    }

    /// `--validation` is preferred in either kind of build, so release
    /// builds can be validated too.
    #[test]
    fn requested_validation_is_preferred_in_any_build() {
        let features = ValidationFeatures::SYNC.with(ValidationFeature::BestPractices);
        for debug in [true, false] {
            assert_eq!(
                validation(Some(features), false, debug),
                Validation::Preferred(features)
            );
        }
    }

    /// `--validation off` turns validation off, even in debug builds.
    #[test]
    fn validation_off_turns_it_off() {
        assert_eq!(
            validation(Some(ValidationFeatures::OFF), false, true),
            Validation::Off
        );
    }

    /// `--fail-on-warnings` is a flag.
    #[test]
    fn fail_on_warnings_parses() {
        assert!(parse(&["--fail-on-warnings"]).unwrap().fail_on_warnings);
    }

    /// `--fail-on-warnings` requires validation, with the default features
    /// or the requested ones, in either kind of build.
    #[test]
    fn fail_on_warnings_requires_validation() {
        assert_eq!(
            validation(None, true, true),
            Validation::Required(ValidationFeatures::SYNC)
        );
        let features = ValidationFeatures::SYNC.with(ValidationFeature::Gpu);
        for debug in [true, false] {
            assert_eq!(
                validation(Some(features), true, debug),
                Validation::Required(features)
            );
        }
    }

    /// `--fail-on-warnings` doesn't turn validation on where it would be off:
    /// in release builds by default, or with `--validation off`. The run then
    /// fails only on what the engine itself logs.
    #[test]
    fn fail_on_warnings_keeps_validation_off() {
        assert_eq!(validation(None, true, false), Validation::Off);
        assert_eq!(
            validation(Some(ValidationFeatures::OFF), true, true),
            Validation::Off
        );
    }

    /// The summary counts each kind, in the singular for one.
    #[test]
    fn summary_counts_errors_and_warnings() {
        assert_eq!(summary(0, 2), "0 errors and 2 warnings were logged");
        assert_eq!(summary(1, 1), "1 error and 1 warning were logged");
    }

    /// Without `--fail-on-warnings`, warnings and errors are only summarised.
    #[test]
    fn counts_pass_without_fail_on_warnings() {
        assert!(check_warnings(3, 4, false).is_ok());
    }

    /// Under `--fail-on-warnings`, a single warning or error fails the run,
    /// and the message gives the counts.
    #[test]
    fn fail_on_warnings_fails_on_any_count() {
        assert!(check_warnings(0, 0, true).is_ok());
        let err = check_warnings(0, 1, true).unwrap_err();
        assert_eq!(
            err.to_string(),
            "failing because of --fail-on-warnings: 0 errors and 1 warning were logged"
        );
        assert!(check_warnings(1, 0, true).is_err());
    }
}

#[cfg(test)]
mod control_tests {
    //! Tests of what `winit`'s input means to the viewer's controls (R14).

    use winit::dpi::PhysicalPosition;

    use super::*;

    /// The keys the controls use are found by where they are, and the
    /// exposure keys have their numeric keypad equivalents.
    #[test]
    fn keys_map_to_the_controls() {
        assert_eq!(control_key(KeyCode::KeyW), Some(Key::W));
        assert_eq!(control_key(KeyCode::KeyT), Some(Key::T));
        assert_eq!(control_key(KeyCode::ShiftLeft), Some(Key::Shift));
        assert_eq!(control_key(KeyCode::ShiftRight), Some(Key::Shift));
        assert_eq!(control_key(KeyCode::Equal), Some(Key::Brighter));
        assert_eq!(control_key(KeyCode::NumpadAdd), Some(Key::Brighter));
        assert_eq!(control_key(KeyCode::Minus), Some(Key::Darker));
        assert_eq!(control_key(KeyCode::NumpadSubtract), Some(Key::Darker));
    }

    /// Keys the controls don't use are ignored.
    #[test]
    fn other_keys_are_ignored() {
        assert_eq!(control_key(KeyCode::KeyZ), None);
        assert_eq!(control_key(KeyCode::Escape), None);
    }

    /// The three buttons the controls use map to theirs, and others are
    /// ignored.
    #[test]
    fn buttons_map_to_the_controls() {
        assert_eq!(
            control_button(winit::event::MouseButton::Left),
            Some(MouseButton::Left)
        );
        assert_eq!(
            control_button(winit::event::MouseButton::Middle),
            Some(MouseButton::Middle)
        );
        assert_eq!(
            control_button(winit::event::MouseButton::Right),
            Some(MouseButton::Right)
        );
        assert_eq!(control_button(winit::event::MouseButton::Back), None);
    }

    /// A wheel's lines are notches, and a touchpad's pixels are scaled to
    /// them, both positive away from the user.
    #[test]
    fn scrolling_is_counted_in_notches() {
        assert_eq!(notches(MouseScrollDelta::LineDelta(0.0, 2.0)), 2.0);
        assert_eq!(
            notches(MouseScrollDelta::PixelDelta(PhysicalPosition::new(
                0.0,
                -PIXELS_PER_NOTCH
            ))),
            -1.0
        );
    }
}

#[cfg(test)]
mod timings_tests {
    //! Tests of the pass timings the viewer logs (R15).

    use super::*;

    /// A pass named `pass` that took `micros` microseconds, or has no time.
    fn timing(pass: &str, micros: Option<u64>) -> PassTiming {
        PassTiming {
            pass: pass.to_owned(),
            duration: micros.map(Duration::from_micros),
        }
    }

    /// Each pass is listed in order, in milliseconds, then their total.
    #[test]
    fn the_summary_lists_each_pass_and_the_total() {
        let passes = [timing("depth", Some(120)), timing("forward", Some(1500))];
        assert_eq!(
            timings_summary(&passes),
            "depth 0.120 ms, forward 1.500 ms, 1.620 ms in all"
        );
    }

    /// A pass with no time is listed as untimed, and left out of the total.
    #[test]
    fn untimed_passes_are_listed_but_not_counted() {
        let passes = [timing("upload", None), timing("forward", Some(250))];
        assert_eq!(
            timings_summary(&passes),
            "upload untimed, forward 0.250 ms, 0.250 ms in all"
        );
    }
}
