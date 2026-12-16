//! The loading thread (design 0005, "Loading and residency", R13): it
//! imports a scene file, logs the import's report, builds the scene's
//! residency and view, and sends them to the main thread, which draws the
//! background until they arrive.
#![cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the application starts the loading thread, later in render-viewer"
    )
)]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::thread::{self, JoinHandle};

use anyhow::{Context, Result};
use clockwork_assets::AssetPath;
use clockwork_rhi::{GpuResources, Queue, QueueKind, RenderHardwareInterface, Uploader};
use tracing::info;

use crate::scene_view::{SceneAssets, SceneView, build_assets};

/// A scene, loaded and resident, ready to draw.
#[derive(Debug)]
pub(crate) struct LoadedScene {
    /// Its residency, and the uploads the next frame acquires.
    pub(crate) assets: SceneAssets,
    /// Its instances, lights and cameras.
    pub(crate) view: SceneView,
}

/// Loads a scene on a thread of its own.
#[derive(Debug)]
pub(crate) struct SceneLoader {
    /// Where the thread sends the scene, or the error that stopped it.
    /// `None` once it's been taken.
    receiver: Option<Receiver<Result<LoadedScene>>>,
    /// The thread, until it's joined.
    thread: Option<JoinHandle<()>>,
}

impl SceneLoader {
    /// Starts loading the scene file at `path` on a new thread, building
    /// its residency on `rhi`. What the thread logs is attributed to the
    /// span current here, the application's session.
    ///
    /// # Errors
    ///
    /// Returns an error if the thread can't be started.
    pub(crate) fn start(path: PathBuf, rhi: &dyn RenderHardwareInterface) -> Result<Self> {
        let resources = Arc::clone(rhi.resources());
        let transfer = Arc::clone(rhi.queue(QueueKind::Transfer));
        let graphics = Arc::clone(rhi.queue(QueueKind::Graphics));
        let (sender, receiver) = mpsc::channel();
        let span = tracing::Span::current();
        let thread = thread::Builder::new()
            .name("loading".to_owned())
            .spawn(move || {
                let _entered = span.enter();
                let loaded = load(&path, resources, transfer, graphics);
                // The receiver is gone if the application exited first:
                // what was built is dropped, which destroys it.
                drop(sender.send(loaded));
            })
            .context("failed to start the loading thread")?;
        Ok(Self {
            receiver: Some(receiver),
            thread: Some(thread),
        })
    }

    /// The scene, or the error that stopped loading it, if it has arrived
    /// since the last call. `None` while it's loading, and after it's been
    /// taken.
    pub(crate) fn try_take(&mut self) -> Option<Result<LoadedScene>> {
        let received = match self.receiver.as_ref()?.try_recv() {
            Ok(loaded) => loaded,
            Err(TryRecvError::Empty) => return None,
            Err(TryRecvError::Disconnected) => Err(anyhow::anyhow!("the loading thread panicked")),
        };
        self.receiver = None;
        Some(received)
    }

    /// Waits for the scene, or the error that stopped loading it. `None`
    /// if it's been taken.
    #[cfg(test)]
    fn wait(&mut self) -> Option<Result<LoadedScene>> {
        let received = self.receiver.take()?.recv();
        Some(received.unwrap_or_else(|_| Err(anyhow::anyhow!("the loading thread panicked"))))
    }
}

impl Drop for SceneLoader {
    /// Waits for the thread to finish, so it destroys what it built before
    /// the backend it built it on is dropped.
    fn drop(&mut self) {
        // Closing the channel first means a scene still being built is
        // dropped as soon as it's sent.
        self.receiver = None;
        if let Some(thread) = self.thread.take() {
            // A panic on the thread has been reported by the panic hook.
            drop(thread.join());
        }
    }
}

/// Imports the scene file at `path`, logs the import's report, and builds
/// its residency on `resources`, uploading on `transfer` for `graphics` to
/// acquire, and its view.
///
/// # Errors
///
/// Returns an error if the import fails, or the residency can't be built.
fn load(
    path: &Path,
    resources: Arc<dyn GpuResources>,
    transfer: Arc<dyn Queue>,
    graphics: Arc<dyn Queue>,
) -> Result<LoadedScene> {
    info!("loading the scene {}", path.display());
    let imported = clockwork_import::import_file(path)?;
    // The report names the file, which `import_file` has read, so its name
    // is an asset path.
    if let Some(asset) = path
        .file_name()
        .and_then(|name| AssetPath::new(&name.to_string_lossy()).ok())
    {
        imported.report.log(&asset);
    }
    let mut uploader = Uploader::new(Arc::clone(&resources), transfer, graphics, "scene");
    let assets = build_assets(&imported.scene, resources, &mut uploader)
        .with_context(|| format!("failed to build the residency of {}", path.display()))?;
    let view = SceneView::new(&imported.scene, &assets.meshes);
    Ok(LoadedScene { assets, view })
}

#[cfg(test)]
mod gpu_tests {
    //! T1 tests of the loading thread, on a headless backend.

    use clockwork_diagnostics::capture::TestSession;
    use clockwork_rhi::GraphicsApi;
    use clockwork_rhi::test_support::backend_options;

    use super::*;

    /// The file at `path`, relative to the source tree.
    fn source(path: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join(path)
    }

    /// The smoke runs' quad arrives from the loading thread, resident, with
    /// its camera, and then nothing more does.
    #[test]
    fn a_scene_arrives_from_the_loading_thread() {
        let session = TestSession::new();
        let rhi = clockwork_rhi::create(GraphicsApi::Vulkan, None, &backend_options(&session))
            .expect("failed to create a headless Vulkan backend");
        let _entered = session.span().enter();
        let mut loader =
            SceneLoader::start(source("crates/import/testdata/quad.gltf"), &*rhi).unwrap();
        let loaded = loader
            .wait()
            .expect("the scene arrives")
            .unwrap_or_else(|error| panic!("{error:?}"));
        assert_eq!(loaded.view.cameras().len(), 1);
        assert!(loaded.view.bounds().is_some());
        for upload in &loaded.assets.uploads {
            rhi.queue(QueueKind::Transfer)
                .wait(upload.timepoint)
                .unwrap();
        }
        assert!(loader.try_take().is_none());
    }

    /// A file that can't be imported arrives as the import's error, naming
    /// the file.
    #[test]
    fn a_failed_import_arrives_as_its_error() {
        let session = TestSession::new();
        let rhi = clockwork_rhi::create(GraphicsApi::Vulkan, None, &backend_options(&session))
            .expect("failed to create a headless Vulkan backend");
        let mut loader = SceneLoader::start(source("missing.gltf"), &*rhi).unwrap();
        let error = loader.wait().expect("the error arrives").unwrap_err();
        assert!(format!("{error:#}").contains("missing.gltf"), "{error:#}");
    }
}
