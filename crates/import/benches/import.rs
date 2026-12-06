//! Benchmarks of importing (design 0004, "Performance"): DamagedHelmet,
//! budgeted at under 0.5 s, and Sponza, at under 3 s, each on one thread in
//! a release build, on the Windows desktop's i9-13900K.
//!
//! Each times `import_file` whole: reading the files, parsing and
//! validating the JSON, building the meshes, generating tangents, and
//! decoding the images, which dominates. The files are read from the
//! operating system's cache after the first iteration, as they would be when
//! a scene is reloaded.
//!
//! It needs the glTF samples: run `cargo xtask samples` first. Then run it
//! with `cargo bench -p clockwork-import`. It needs no GPU.

#[path = "../tests/samples/sample_path.rs"]
mod sample_path;

use std::hint::black_box;
use std::time::Duration;

use clockwork_import::import_file;
use criterion::{Criterion, SamplingMode, criterion_group, criterion_main};

use crate::sample_path::sample;

/// Times importing each budgeted sample.
fn import(c: &mut Criterion) {
    let mut group = c.benchmark_group("import");
    // An import takes a large fraction of a second, so fewer, longer
    // samples than criterion's default hundred. Flat sampling runs each
    // the same number of times, as criterion recommends for long
    // benchmarks: its default, linear sampling, runs them 1 to 10 times,
    // which wouldn't fit Sponza in the measurement time.
    group.sample_size(10);
    group.sampling_mode(SamplingMode::Flat);
    group.measurement_time(Duration::from_secs(20));
    for model in ["DamagedHelmet", "Sponza"] {
        let path = sample(model);
        group.bench_function(model, |b| {
            b.iter(|| import_file(black_box(&path)).unwrap_or_else(|error| panic!("{error}")));
        });
    }
    group.finish();
}

criterion_group!(benches, import);
criterion_main!(benches);
