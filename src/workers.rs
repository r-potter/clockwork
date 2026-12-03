//! The frame graph's worker pool, over a `rayon` thread pool (design 0003,
//! "Threading"), so recording and translating a frame's passes run in
//! parallel.

use anyhow::{Context, Result};
use clockwork_frame_graph::WorkerPool;

/// A [`WorkerPool`] over a `rayon` thread pool of its own, with a thread
/// for each of the machine's cores. Each job runs in the span that was
/// current where [`WorkerPool::for_each`] was called, so what it logs is
/// attributed to the application's session.
pub(crate) struct Rayon(rayon::ThreadPool);

impl Rayon {
    /// A pool with a thread for each core.
    ///
    /// # Errors
    ///
    /// Returns an error if its threads can't be started.
    pub(crate) fn new() -> Result<Self> {
        let pool = rayon::ThreadPoolBuilder::new()
            .thread_name(|index| format!("worker {index}"))
            .build()
            .context("failed to start the worker threads")?;
        Ok(Self(pool))
    }
}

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

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;

    /// Every job runs once, whatever thread it runs on.
    #[test]
    fn every_job_runs_once() {
        let pool = Rayon::new().unwrap();
        let ran = Mutex::new(vec![0; 64]);
        pool.for_each(64, &|index| ran.lock().unwrap()[index] += 1);
        assert_eq!(ran.into_inner().unwrap(), vec![1; 64]);
    }
}
