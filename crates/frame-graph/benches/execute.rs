//! Benchmarks of executing frames (design 0003, "Performance"), measured
//! through the public API, as callers pay for it: recording, translating
//! and submitting a 32-pass frame, on one thread and on eight workers of a
//! pool whose threads are already running, and the allocations a frame
//! makes in steady state.
//!
//! Every benchmark shares one headless backend, created without
//! validation, since the validation layers would time themselves rather
//! than the graph. It's created in a [`TestSession`], as the T1 tests'
//! backends are, so a warning or error it logs fails the run when the
//! session ends.
//!
//! Each frame is waited for before the next, outside the time, so every
//! frame starts from the same state.
//!
//! Run them with `cargo bench -p clockwork-frame-graph -- execute`. They
//! need a GPU.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use clockwork_diagnostics::capture::TestSession;
use clockwork_frame_graph::{
    Frame, FrameGraph, GraphDesc, OutputDesc, Recorders, SerialPool, Technique, WorkerPool,
};
use clockwork_rhi::{
    Access, BackendOptions, Barrier, CommandList, Extent2d, Extent3d, Format, GpuAddress,
    GraphicsApi, Queue, QueueKind, RenderHardwareInterface, SubmitDesc, Texture, TextureDesc,
    TextureDimension, TextureUsage, Validation, create,
};
use criterion::Criterion;

/// How many passes a benchmarked frame has.
const PASSES: usize = 32;

/// How many fill commands each pass of a heavy frame records.
const HEAVY_COMMANDS: u32 = 500;

/// How many workers the parallel benchmarks run on, as many as design
/// 0003's budget assumes.
const WORKERS: usize = 8;

/// The output's size.
const OUTPUT: Extent2d = Extent2d {
    width: 64,
    height: 64,
};

/// Counts the allocations the process makes, so a benchmark can count a
/// frame's.
struct Counting;

/// How many allocations have been made since the process started.
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Every method forwards to `System`, which upholds `GlobalAlloc`'s
// contract, after counting.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: The caller upholds `alloc`'s contract, which `System`'s
        // has too.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: As above, for `dealloc`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: As above, for `realloc`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

/// The allocator, which counts.
#[global_allocator]
static GLOBAL: Counting = Counting;

/// A worker pool over a `rayon` thread pool whose threads are already
/// running, as the application's will be (design 0003, "Threading").
struct Rayon(rayon::ThreadPool);

impl WorkerPool for Rayon {
    fn for_each(&self, count: usize, job: &(dyn Fn(usize) + Sync)) {
        let span = tracing::Span::current();
        self.0.scope(|scope| {
            for index in 0..count {
                let span = &span;
                scope.spawn(move |_| {
                    let _entered = span.enter();
                    job(index);
                });
            }
        });
    }
}

/// A graph of [`PASSES`] transfer passes in a chain, each reading the
/// transient buffer the one before it wrote and writing its own, so each
/// has a barrier, and the last writing the output too.
fn chain() -> GraphDesc {
    let mut graph = GraphDesc::new("chain");
    let output = graph.output();
    let mut previous = None;
    for index in 0..PASSES {
        let name = format!("pass {index}");
        let buffer = graph.transient_buffer(&name, u64::from(HEAVY_COMMANDS) * 4);
        let mut pass = graph.transfer_pass(&name, "fill");
        pass.write(buffer, Access::CopyWrite);
        if let Some(previous) = previous {
            pass.read(previous, Access::CopyRead);
        }
        if index + 1 == PASSES {
            pass.write(output, Access::CopyWrite);
        }
        previous = Some(buffer);
    }
    graph
}

/// Recorders for [`chain`]'s passes, each recording `commands` fills of
/// its pass's buffer, or nothing for none.
fn recorders(commands: u32) -> Recorders<()> {
    let mut recorders = Recorders::new();
    recorders.transfer("fill", move |context, (), transfer| {
        let buffer = context.buffer_address(context.name());
        for command in 0..commands {
            transfer.fill_buffer(GpuAddress(buffer.0 + u64::from(command) * 4), 4, command);
        }
        Ok(())
    });
    recorders
}

/// What every benchmark is given.
struct Context {
    /// The backend.
    rhi: Box<dyn RenderHardwareInterface>,
    /// The texture frames render to.
    output: Texture,
}

impl Context {
    /// The graphics queue.
    fn graphics(&self) -> &Arc<dyn Queue> {
        self.rhi.queue(QueueKind::Graphics)
    }

    /// A frame graph running [`chain`].
    fn frame_graph(&self) -> FrameGraph {
        let resources = Arc::clone(self.rhi.resources());
        let queues = QueueKind::ALL.map(|kind| Arc::clone(self.rhi.queue(kind)));
        let mut frame_graph = FrameGraph::new(Arc::clone(&resources), queues, "benchmark");
        frame_graph.set_technique(
            Technique::new(chain(), Vec::new(), &resources).expect("the technique is created"),
        );
        frame_graph
    }

    /// Executes one frame of `frame_graph` with `recorders` on `workers`,
    /// then submits it, reports the submission if `report`, so its timings
    /// are collected, and waits for it. Returns the time `execute` took,
    /// and how many allocations it made.
    fn frame(
        &self,
        frame_graph: &mut FrameGraph,
        recorders: &Recorders<()>,
        workers: &dyn WorkerPool,
        report: bool,
    ) -> (Duration, usize) {
        let resources = self.rhi.resources();
        let transient = resources.begin_transient_frame();
        let output = OutputDesc {
            format: Format::Rgba8Unorm,
            extent: OUTPUT,
            before: Access::CopyRead.into(),
            after: Access::CopyRead.into(),
        };
        let allocations = ALLOCATIONS.load(Ordering::Relaxed);
        let start = Instant::now();
        let batch = frame_graph
            .execute(
                &Frame {
                    output: self.output,
                    imports: &[],
                    uploads: &[],
                    transient: &transient,
                },
                &output,
                recorders,
                &(),
                workers,
            )
            .expect("the frame executes");
        let elapsed = start.elapsed();
        let allocations = ALLOCATIONS.load(Ordering::Relaxed) - allocations;
        let done = self
            .graphics()
            .submit(SubmitDesc {
                command_buffers: batch.command_buffers,
                wait_for: &batch.wait_for,
            })
            .expect("the frame is submitted");
        if report {
            frame_graph.submitted(done);
        }
        resources.end_transient_frame(transient);
        self.graphics().wait(done).expect("the frame finishes");
        (elapsed, allocations)
    }
}

/// Benchmarks executing frames of [`chain`] with `commands` per pass on
/// `workers`, as `name`.
fn bench_execute(
    criterion: &mut Criterion,
    context: &Context,
    name: &str,
    commands: u32,
    workers: &dyn WorkerPool,
) {
    let recorders = recorders(commands);
    let mut frame_graph = context.frame_graph();
    criterion.bench_function(name, |bencher| {
        bencher.iter_custom(|iters| {
            (0..iters)
                .map(|_| black_box(context.frame(&mut frame_graph, &recorders, workers, true).0))
                .sum()
        });
    });
}

/// Prints how many allocations a frame of [`chain`] makes in steady
/// state, after a few frames, on [`SerialPool`]: in `execute`, which are the
/// graph's and the RHI's translation's, with each frame's timings
/// collected and without, and in the whole frame, with the caller's
/// submission and wait too.
///
/// A single unit of [`PASSES`] lists, translated alone, gives the RHI's
/// translation's share, so what's left of `execute`'s without timings is
/// the graph's own.
fn count_allocations(context: &Context) {
    let recorders = recorders(0);
    for report in [false, true] {
        let mut frame_graph = context.frame_graph();
        for _ in 0..4 {
            context.frame(&mut frame_graph, &recorders, &SerialPool, report);
        }
        let before = ALLOCATIONS.load(Ordering::Relaxed);
        let (_, in_execute) = context.frame(&mut frame_graph, &recorders, &SerialPool, report);
        let in_frame = ALLOCATIONS.load(Ordering::Relaxed) - before;
        let timings = if report {
            "with timings collected"
        } else {
            "without timings"
        };
        println!(
            "execute: {in_execute} allocations in execute, {in_frame} in the whole frame, {timings}"
        );
    }

    // The RHI's translation of the frame's lists alone: as many lists, each
    // with a debug region and a timing scope as a pass's has.
    let lists: Vec<CommandList> = (0..=PASSES)
        .map(|index| {
            let mut list = CommandList::new(&format!("list {index}"));
            list.begin_debug_region("pass");
            list.begin_timing("pass");
            list.end_timing();
            list.end_debug_region();
            list
        })
        .collect();
    let lists: Vec<&CommandList> = lists.iter().collect();
    let graphics = context.graphics();
    for _ in 0..4 {
        drop(
            graphics
                .translate_lists(&lists)
                .expect("the lists translate"),
        );
    }
    let before = ALLOCATIONS.load(Ordering::Relaxed);
    let command_buffer = graphics
        .translate_lists(&lists)
        .expect("the lists translate");
    let translating = ALLOCATIONS.load(Ordering::Relaxed) - before;
    drop(command_buffer);
    println!(
        "execute: {translating} allocations translating {} lists alone, in the RHI",
        lists.len()
    );
}

/// Creates the backend and the output, then runs every benchmark.
fn main() {
    let session = TestSession::new();
    let options = BackendOptions {
        session: session.id(),
        device_filter: None,
        validation: Validation::Off,
    };
    let rhi = create(GraphicsApi::Vulkan, None, &options).expect("the backend is created");
    let resources = Arc::clone(rhi.resources());
    let output = resources
        .create_texture(&TextureDesc {
            label: "output",
            dimension: TextureDimension::D2,
            format: Format::Rgba8Unorm,
            extent: Extent3d::new_2d(OUTPUT.width, OUTPUT.height),
            mip_levels: 1,
            array_layers: 1,
            usage: TextureUsage::COPY_DESTINATION | TextureUsage::COPY_SOURCE,
        })
        .expect("the output is created");
    let context = Context { rhi, output };
    // Every frame finds the output where the last left it.
    let mut prepare = CommandList::new("prepare the output");
    prepare.barrier(&[Barrier::texture(output, Access::None, Access::CopyRead)]);
    let graphics = context.graphics();
    let prepared = graphics
        .submit(SubmitDesc::new(vec![
            graphics
                .translate_lists(&[&prepare])
                .expect("it translates"),
        ]))
        .expect("the output is prepared");
    graphics.wait(prepared).expect("the output is prepared");

    count_allocations(&context);
    let pool = Rayon(
        rayon::ThreadPoolBuilder::new()
            .num_threads(WORKERS)
            .build()
            .expect("the thread pool is created"),
    );
    let mut criterion = Criterion::default().configure_from_args();
    bench_execute(&mut criterion, &context, "execute/1 thread", 0, &SerialPool);
    bench_execute(&mut criterion, &context, "execute/8 workers", 0, &pool);
    bench_execute(
        &mut criterion,
        &context,
        "execute/heavy/1 thread",
        HEAVY_COMMANDS,
        &SerialPool,
    );
    bench_execute(
        &mut criterion,
        &context,
        "execute/heavy/8 workers",
        HEAVY_COMMANDS,
        &pool,
    );
    criterion.final_summary();
    resources.destroy_texture(output);
}
