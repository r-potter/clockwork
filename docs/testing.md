# Testing

How to set up a machine, run the checks, and write tests. This guide describes only tools that exist: each slice of [design 0001](design/0001-foundations.md) adds the section for what it builds (R19).

## Prerequisites

Every machine needs:
- **Rust**, stable, with `clippy` and `rustfmt` (`rustup component add clippy rustfmt`)
- **The Vulkan SDK** from [LunarG](https://vulkan.lunarg.com/sdk/home), which provides the Slang shader compiler (`slangc`) that `clockwork-rhi`'s `build.rs` runs, and the frame graph runs to compile techniques, and the Khronos validation layer that GPU tests need. CI uses 1.4.363.0 (see `VULKAN_SDK_VERSION` in `.github/workflows/ci.yml`).

GPU tests also need a Vulkan 1.4 driver. The checks below don't.

### Minimum versions for GPU tests

The engine targets the extensions [ADR 0002](decisions/0002-vulkan-feature-baseline.md) lists, so GPU tests need a driver that has them and a validation layer that knows them:

| What | Minimum | Why |
|---|---|---|
| Vulkan SDK | 1.4.350.0 | The first SDK whose validation layer knows `VK_KHR_device_address_commands`, which arrived in the 1.4.346 headers. An older layer can't validate code that uses it. 1.4.341.1 knows `VK_EXT_descriptor_heap` and `VK_EXT_present_timing`, but not `VK_KHR_device_address_commands`. CI uses 1.4.363.0. |
| NVIDIA driver, Windows | 617.42 | Checked on the RTX 4090 on 2026-10-19 with `vulkaninfo`: it has every ADR 0002 extension, required and optional. 610.88 lacks `VK_KHR_device_address_commands`. |
| NVIDIA driver, Linux | 615.71.09 | Checked on the RTX 3090 on 2026-10-15 with `vulkaninfo` (ADR 0002). |

Device selection rejects a device without the required extensions and features, or whose limits are too small for the RHI (design 0002, R1), and logs why at `INFO`. GPU tests then fail, because no device can be selected. The application logs the optional extensions the selected device has and lacks, at `INFO`, when it starts.

The required extensions are enabled on every device the engine creates, so GPU tests need the minimum SDK above. An older validation layer reports the extensions it doesn't know, or misses errors in code that uses them.

### Linux

1. Download the Linux tarball and extract it, for example into `~/vulkan`, giving `~/vulkan/1.4.363.0/`.
2. Set up its environment in every shell that builds the engine, for example from `~/.profile`:

   ```sh
   source ~/vulkan/1.4.363.0/setup-env.sh
   ```

   This sets `VULKAN_SDK` (to `~/vulkan/1.4.363.0/x86_64`), and adds the SDK to `PATH`, `LD_LIBRARY_PATH` and the Vulkan loader's layer search path.

### Windows

1. Run the SDK installer. The defaults are enough.
2. Open a new terminal. The installer sets `VULKAN_SDK` (for example `C:\VulkanSDK\1.4.363.0`) and adds its `Bin` directory to `PATH`, and registers the validation layer in the registry, so there's nothing else to set up.

Check out the repository with Git's defaults: `.gitattributes` keeps every text file, shaders included, with LF line endings on both operating systems, so `cargo fmt --check` and diffs agree.

### How `slangc` is found

The build scripts, `cargo xtask check`, and the frame graph, which compiles techniques' programs at run time, use the same lookup (`crates/rhi/build/slangc.rs`), in this order:
1. `SLANGC`, if set: the path to `slangc`, used as given
2. the Vulkan SDK: `$VULKAN_SDK/bin/slangc` on Linux, `%VULKAN_SDK%\Bin\slangc.exe` on Windows
3. each directory on `PATH`

If none has it, the build fails with a message naming all three. Changing `SLANGC` or `VULKAN_SDK` recompiles the shaders. Changing `PATH` doesn't, so after moving `slangc` on `PATH`, run `cargo clean`, or touch `crates/rhi/build.rs` and `build.rs`.

## `cargo xtask check`

`cargo xtask check` runs every check a branch must pass, and is what CI runs. Run it before asking for review. It runs, stopping at the first failure:
1. **Prerequisites:** prints the `slangc` it found, where from, and its version, and the Vulkan SDK's version. A missing `slangc` is an error; a missing `VULKAN_SDK` is only reported, since only GPU tests need the SDK's validation layer. With `--gpu`, it also prints the layers and devices the Vulkan loader finds, and fails if the validation layer is missing or there's no device.
2. **Formatting:** `cargo fmt --all --check`. Run `cargo fmt --all` to fix it.
3. **Clippy**, in debug and release: `cargo clippy --workspace --all-targets -- -D warnings`, so every warning, including the lints below, fails the check.
4. **Rustdoc:** `cargo doc --workspace --no-deps --document-private-items`, with `RUSTDOCFLAGS=-D warnings`, so broken intra-doc links fail the check.
5. **Each crate on its own:** `cargo check --package <crate>`, then the same with `--all-targets`, for the engine's crates and the application (the workspace's default members). A workspace build turns on, for each dependency, every feature any crate asks for, so a crate can build there and fail on its own, as in `cargo test --package <crate>`. Dev-dependencies' features apply only to builds with tests, hence the build without them first. Fix a failure by asking for the feature in the crate that needs it, or on the workspace dependency.
6. **Benchmarks that need no GPU, once:** `cargo test` with each by name (`--bench allocator --bench compile`), which runs each benchmark once, untimed, in debug, so one whose setup stops working fails the check (see "Benchmarks" below).
7. **Tests that need no GPU:** `cargo test --workspace -- --skip gpu_tests`. With `--gpu`, every tier instead (see "GPU tests" below).
8. **Sample tests**, with `--samples` only: `cargo test --workspace -- --include-ignored sample_tests --skip gpu_tests`, without `--skip gpu_tests` with `--gpu` (see "Samples" below), then the `import` benchmark once, untimed, as in step 6.
9. **Smoke runs**, with `--gpu` only: the application in a window under each window system, showing the default scene and then a fixture (see "Smoke runs" below).

Options:

| Option | Effect |
|---|---|
| `--gpu` | Run the GPU (T1) tests too, with `CLOCKWORK_REQUIRED_CAPABILITIES=all`: `cargo test --workspace` in place of step 7. Then the smoke runs. Needs a Vulkan 1.4 driver, the validation layer, and a display for each window system. |
| `--no-window` | With `--gpu`: leave out the smoke runs, on purpose, for example over SSH. |
| `--virtual-displays` | Linux, with `--gpu`: run the smoke runs on virtual displays, so they work with no desktop session (see "Virtual displays" below). |
| `--lavapipe` | Linux, with `--gpu`: run the GPU tests and smoke runs on the pinned lavapipe alone, requiring only the capabilities it has (see "Lavapipe" below). This is how CI runs them. |
| `--samples` | Run the sample tests too, on the glTF samples `cargo xtask samples` fetches (see "Samples" below). If they aren't fetched, the check fails at once, saying so. |

Run `cargo xtask check --gpu` before asking for review on a machine with a GPU, in a desktop session, and say in the review which machine and window systems it passed on.

### Smoke runs

A smoke run starts the application in a window, and checks that it renders and exits cleanly, with nothing logged at `WARN` or above:

```sh
cargo run -- --exit-after-frames 300 --fail-on-warnings
```

It stops after a number of frames, not a time, so that a slow machine or a virtual display can't make it flaky. `--fail-on-warnings` requires validation, and fails the run on any counted warning or error, from any subsystem or dependency (see "The application's options" below).

Each window system has a second smoke run, which shows a fixture scene rather than the default BoxTextured: the quad from the importer's tests, which has a texture, a light and a camera, so the run imports a file from outside the assets, lights it with the file's own light, and views it through the file's camera (design 0005, R13):

```sh
cargo run -- --exit-after-frames 300 --fail-on-warnings --scene crates/import/testdata/quad.gltf
```

`--gpu` runs one for each window system the platform supports (ADR 0003), each with the variables that would let `winit` choose another window system unset:

| Platform | Window system | Needs | Unsets |
|---|---|---|---|
| Windows | Win32 | Nothing | Nothing |
| Linux | Wayland | `WAYLAND_DISPLAY` | `DISPLAY` |
| Linux | X11 | `DISPLAY` | `WAYLAND_DISPLAY` and `WAYLAND_SOCKET` |

On Linux, that means a desktop session with both: a Wayland session with Xwayland, or an X11 session running a Wayland compositor. Otherwise, use `--virtual-displays`. Under WSL, use `--virtual-displays` too: WSLg's Wayland compositor closes the connection to the smoke run after a few frames. The X11 smoke run needs `libxkbcommon-x11`, which `winit` loads when it starts: desktops usually have it, but minimal installations may not (on Ubuntu and Debian, `sudo apt install libxkbcommon-x11-0`; on Fedora, `sudo dnf install libxkbcommon-x11`). A window system with no display is an error before anything else runs, not a skip, so that a check can't pass having run fewer smoke runs than it should. Use `--no-window` to leave them all out on purpose. The choice is made by `xtask/src/window_systems.rs`.

### Virtual displays

`cargo xtask check --gpu --virtual-displays` runs the Linux smoke runs with no desktop session, as on a CI runner or over SSH. Before the other checks, it starts:
- **`Xvfb`**, a virtual X server, which chooses a free display number itself (`-displayfd`), so it can't collide with another. It listens only on Linux's abstract socket, not in `/tmp/.X11-unix`, which under WSL is WSLg's, and where other users can't create sockets.
- **Weston**, the reference Wayland compositor, headless (`weston --backend=headless`), on a socket named for the `xtask` process

Both are stopped when the check ends, whether it passes or not. The smoke runs, and nothing else, get their `DISPLAY` and `WAYLAND_DISPLAY`, an `XDG_RUNTIME_DIR` for Weston's socket: the session's if it's set, otherwise `target/virtual-displays/runtime`; and `WINIT_X11_SCALE_FACTOR=1`, since `Xvfb`'s display reports no physical size, from which `winit` would otherwise derive the scale factor, warning that it can't. Their logs are in `target/virtual-displays/`, and an error starting either names its log.

They need the `xvfb` and `weston` packages (on Ubuntu and Debian, `sudo apt install xvfb weston`; on Fedora, `sudo dnf install xorg-x11-server-Xvfb weston`). A missing program is reported when the check starts.

`--virtual-displays` is an error on Windows, which needs no display server, and with `--no-window`. The configuration is in `xtask/src/virtual_displays.rs`.

To reproduce a failing smoke run, run the same command, unsetting the same variables. On Linux, for example, `env -u WAYLAND_DISPLAY -u WAYLAND_SOCKET cargo run -- --exit-after-frames 300 --fail-on-warnings` for X11.

### Lavapipe

Lavapipe is Mesa's Vulkan driver for the CPU. CI has no GPU, so it runs the GPU tests on lavapipe. No Mesa release has every extension [ADR 0002](decisions/0002-vulkan-feature-baseline.md) requires on lavapipe yet, so it's built from a pinned commit on Mesa's `main` branch, the same way in CI and locally. Linux only.

`cargo xtask lavapipe` builds it:
1. It checks the build's prerequisites (below), and names every one that's missing.
2. It fetches the pinned commit alone, without Mesa's history, and builds lavapipe with Meson, with the X11 and Wayland presentation the smoke runs need, and nothing else Mesa can build. The first build takes several minutes.
3. It installs it in `target/lavapipe/<commit>/install/`, removes the source and build directories, and prints the path to the driver's manifest, `share/vulkan/icd.d/lvp_icd.x86_64.json`, which points the Vulkan loader at the driver.

Running it again does nothing, unless the pin or the build options have changed since, in which case it builds again from scratch. Builds for different pins coexist, and `cargo clean` removes them all. The pin and the options are in `xtask/src/lavapipe.rs`.

The build needs Git, Meson 1.4 or later, Ninja, pkg-config, C and C++ compilers, LLVM with its development files, Bison and Flex, Python 3 with the `mako`, `packaging` and `yaml` modules, and the development files of the libraries Mesa uses to present to X11 and Wayland. On Ubuntu and Debian:

```sh
sudo apt install git ninja-build pkg-config g++ llvm-dev bison flex \
  python3-mako python3-packaging python3-yaml \
  libexpat1-dev zlib1g-dev libdrm-dev libx11-dev libx11-xcb-dev libxcb1-dev \
  libxcb-dri3-dev libxcb-present-dev libxcb-randr0-dev libxcb-shm0-dev \
  libxcb-xfixes0-dev libxrandr-dev libxshmfence-dev libwayland-dev wayland-protocols
pipx install meson
```

Ubuntu 24.04's own Meson is too old, hence `pipx`. On Fedora:

```sh
sudo dnf install git meson ninja-build pkgconf-pkg-config gcc gcc-c++ llvm-devel bison flex \
  python3-mako python3-packaging python3-pyyaml \
  expat-devel zlib-ng-compat-devel libdrm-devel libX11-devel libxcb-devel \
  libXrandr-devel libxshmfence-devel wayland-devel wayland-protocols-devel
```

#### Running the checks on it

`cargo xtask check --gpu --lavapipe` runs the GPU tests and smoke runs on lavapipe, as CI does, so a lavapipe failure in CI reproduces with it on any Linux machine. Build lavapipe first: if the pinned build isn't there, the check fails at once, saying so. Add `--virtual-displays` to run the smoke runs with no desktop session, exactly as CI does.

`xtask` points the Vulkan loader at lavapipe's manifest with `VK_DRIVER_FILES`, so it's the only driver, and unsets `VK_ADD_DRIVER_FILES` and `VK_ICD_FILENAMES`, which would add drivers or be ignored. It does this in its own environment, which every command it runs inherits, so the prerequisites check lists lavapipe alone too; your shell's environment is unchanged.

`CLOCKWORK_REQUIRED_CAPABILITIES` becomes the capabilities lavapipe has, rather than `all`: `swapchain-maintenance` and `bc-compression`. Tests needing the others skip on it, since it has one queue family and no present timing, so the hardware checks before review cover those. The list is `CAPABILITIES` in `xtask/src/lavapipe.rs`. A test there fails if a capability added to `Capability` isn't listed either as one lavapipe has or as one it lacks, and the GPU test `every_required_capability_is_present` fails if lavapipe lacks one listed as one it has.

To run a single test on lavapipe, set the same variables yourself:

```sh
VK_DRIVER_FILES=$PWD/target/lavapipe/<commit>/install/share/vulkan/icd.d/lvp_icd.x86_64.json \
  CLOCKWORK_REQUIRED_CAPABILITIES=swapchain-maintenance,bc-compression \
  cargo test <test name>
```

#### Moving the pin

The pin is `PIN` in `xtask/src/lavapipe.rs`: a full commit hash, its date, and, in its documentation, why that commit was chosen. Move it like any other reviewed change, to pick up a fix, or a feature the engine starts to need:
- Choose a commit on Mesa's `main` branch. Every merge to `main` has passed Mesa's own CI.
- Once a Mesa release has `VK_EXT_descriptor_heap` and `VK_KHR_device_address_commands` on lavapipe (see lavapipe's entries in Mesa's `docs/features.txt`), pin that release's tagged commit instead, and say so in `PIN`'s documentation.
- Run `cargo xtask lavapipe`, then `cargo xtask check --gpu --lavapipe`. If the new build gains a capability, add it to `CAPABILITIES`, and remove it from the test's list of those lavapipe lacks.

`cargo xtask` is an alias (in `.cargo/config.toml`) for running the `xtask` crate, the repository's developer tooling. The repository is a Cargo workspace of the engine's crates, the `clockwork` application at its root, and `xtask` (ADR 0006). Every package but `xtask` is a default member, so plain `cargo build`, `cargo run` and `cargo test` act on the whole engine, and `cargo test -p clockwork-gpu-memory` on one crate.

### Samples

The glTF importer is tested against models from Khronos' [`glTF-Sample-Assets`](https://github.com/KhronosGroup/glTF-Sample-Assets) repository (R14 in [design 0004](design/0004-importers.md)). They have licences of their own, so they're fetched rather than checked in.

`cargo xtask samples` fetches them from a pinned commit, the same way in CI and locally:
1. It fetches the pinned commit alone, without the repository's history, and with only each listed model's `glTF` form, its plain JSON with separate buffers and images, and its licence. That's about 280 MB, most of it the showcase models, such as FlightHelmet, SciFiHelmet and ABeautifulGame. It needs Git 2.35 or later, for `git sparse-checkout set --no-cone`.
2. It checks out the files byte for byte, whatever Git's line-ending settings, so they're the same on Windows as on Linux.
3. It checks every model is there, removes Git's own files, and leaves the models in `target/samples/Models/<model>/glTF/`.

Running it again does nothing, unless the pin or the list of models has changed since, in which case it fetches them again from scratch. `cargo clean` removes them. The pin and the models are `COMMIT` and `MODELS` in `xtask/src/samples.rs`.

The models are also there to look at in the viewer. Besides those the importer's tests need, they include showcase models, such as FlightHelmet and SciFiHelmet, the `Compare*` material tests, light tests, and texture and vertex tests, all using only what the renderer draws. Show one with `--scene`:

```sh
cargo run --release -- --scene target/samples/Models/FlightHelmet/glTF/FlightHelmet.gltf
```

Use a release build: a debug build decodes images and generates their mips slowly enough that a large model takes seconds to appear (Sponza about 20 seconds, against 1 in release), and frames show the background until it does.

#### Sample tests

The tests that import the samples are in modules named `sample_tests`, so far in `crates/import/tests/samples.rs`. Each imports one model and checks a [snapshot](#snapshot-tests) of its scene, from `Scene::describe`, and of its import report. Review a changed one as you would any snapshot: it's what the importer now makes of a real file.

Each is `#[ignore = "needs cargo xtask samples"]`, so plain `cargo test`, and `cargo xtask check` without `--samples`, list them as ignored and pass on a checkout without the samples. `cargo xtask check --samples` runs them, as CI's `linux` job does on every pull request. To run them yourself:

```
cargo xtask samples
cargo test -p clockwork-import --test samples -- --include-ignored sample_tests
```

Run without the samples, they fail, saying how to fetch them, rather than passing. Add a test for a new model to the `sample_tests!` list in `samples.rs`, and the model to `MODELS` in `xtask/src/samples.rs`.

#### Moving the samples' pin

To move the pin, choose a commit on the repository's `main` branch, run `cargo xtask samples`, and review every snapshot that changes as you would a change to the importer.

### Lints

`Cargo.toml` sets these lints for the whole workspace (R13, and ADR 0006):
- `clippy::undocumented_unsafe_blocks`: every `unsafe` block has a `// SAFETY:` comment directly above it, saying why it's sound. A comment covering several blocks isn't enough: give each its own, even if it says "as above".
- `clippy::missing_docs_in_private_items`: every item is documented, including private ones, struct fields and enum variants.
- `unsafe_op_in_unsafe_fn`: unsafe operations inside an `unsafe fn` still need an `unsafe` block, with its own `// SAFETY:` comment.
- `missing_docs`: every public item is documented, as part of its crate's API.
- `unreachable_pub`: every `pub` item is reachable from its crate's root. Anything else is `pub(crate)` or private, so that each crate's API stays minimal.

Clippy doesn't apply `missing_docs_in_private_items` to test code (`#[cfg(test)]` modules and `#[test]` functions), but the rule is the same there: document test modules, tests and test helpers, saying what each test checks and why it matters. Review checks this.

See "Documentation and lints" in design 0001 for what each kind of doc comment must say.

## Test tiers

Tests are unit tests inside the crate they test, so they can reach its private items (ADR 0006). A crate may also have `tests/`, for tests of its public API, and `benches/`, for benchmarks (see "Benchmarks"). Fixtures another crate's tests need sit behind a `test-support` feature, which that crate enables in its `[dev-dependencies]`: `TestSession` is in `clockwork-diagnostics`'s, and `unissued_texture`, `unissued_buffer`, `unissued_program` and `unissued_sampler`, handles no backend issued, for T0 tests that build and compare commands naming resources with no device, and `unissued_timepoint`, for T0 tests that keep track of submissions, are in `clockwork-rhi`'s. `unissued_mesh`, `unissued_material`, `unissued_texture` and `unissued_sampler`, the renderer's asset IDs no builder issued, for T0 tests of snapshots and materials that name assets, are in `clockwork-renderer`'s.

| Tier | Kind | Needs | How to run |
|---|---|---|---|
| T0 | Unit: pure logic, such as device selection and the `slangc` lookup | Nothing beyond the prerequisites | `cargo test --workspace -- --skip gpu_tests`, or `cargo xtask check` |
| T0 | Property: invariants checked over generated inputs, with `proptest` (see "Property tests") | Nothing beyond the prerequisites | As for unit tests, which they run with |
| T1 | GPU: real Vulkan work, headless, with validation required | A Vulkan 1.4 driver and the validation layer | `cargo test`, which runs every tier, or `cargo xtask check --gpu` |
| T2 | Benchmark: hot paths, measured against their budgets with `criterion` (see "Benchmarks") | Depends on the benchmark | `cargo bench -p <crate>`, on demand |

How tests are told apart:
- **T1 tests live in modules named `gpu_tests`**, so `--skip gpu_tests` leaves them out. Don't use `gpu_tests` anywhere else in a test's path, or it will be skipped too.
- **Everything else is T0**, and must pass on a machine with no Vulkan driver, as the CI runners are.

Later designs add the other tiers design 0001 lists. Design 0002 adds property tests and benchmarks.

## Writing tests

- **Name a test for the behaviour it checks,** as a sentence about the code: `rejects_devices_without_graphics`, `linux_sdk_comes_before_path`. Not `test_select_3`.
- **One behaviour per test,** so that a failure names what broke. Several assertions are fine if they check the same behaviour.
- **Document each test**: what it checks, and why it matters, if that isn't obvious.
- **Keep logic pure where you can,** taking its inputs (the platform, environment variables, a file probe, device properties) as parameters, so that it's T0 and every platform's behaviour is tested on any machine (ADR 0003). `crates/rhi/build/slangc.rs` and `xtask/src/window_systems.rs` are examples: the Linux window systems are tested on Windows, and Win32 on Linux.
- **Build paths with `Path`,** never by joining strings, and compare `Path` values, not strings, so tests pass on both operating systems.
- **Check what a command list recorded through `CommandList::recorded`,** which resolves its arenas, rather than matching its private `Command`s, so that the recording model can change without rewriting the tests (design 0002, "Keeping the recording model reversible"). Test each recording check with `#[should_panic(expected = "...")]` and its whole message.
- **Fixture files go in `testdata/`,** next to the code that uses them.
- **Fix a bug by writing a failing test first,** then the fix.

## Property tests

A property test checks an invariant over many generated inputs, rather than a few chosen ones, using [`proptest`](https://docs.rs/proptest). It suits code with a simple specification and a large input space, such as an allocator, where the cases that break it are hard to pick by hand. The first is `allocations_match_a_simulated_model`, in `crates/gpu-memory/src/tlsf.rs`, which runs random allocations and frees against a model of the live ranges.

- **Check against a model.** The clearest property is usually that the code agrees with a simple, obviously correct version of itself, such as a list of live ranges standing in for the allocator's free lists.
- **Keep generated inputs small,** a few hundred steps of small sizes, so that a run takes well under a second, and failures shrink to cases a person can read.
- **Check concurrent code from several threads at once,** each writing a byte of its own into what it was given, so that an overlap shows in memory as well as in the ranges. `concurrent_allocations_never_overlap`, in `crates/rhi/src/transient.rs`, does this for transient allocations.
- **Make sure it can fail.** Break the code on purpose, once, and check that the test catches it, then undo the change.
- **Commit `proptest-regressions/`.** When a property fails, `proptest` shrinks the input to a minimal case and records it in a file there, named for the test's source file. Every later run replays the recorded cases first, so a fixed bug stays fixed. Review the file like any other test change.
- **Run more cases** with `PROPTEST_CASES`, for example `PROPTEST_CASES=10000 cargo test allocations_match_a_simulated_model`, when changing the code a property covers. The default is 256.

Property tests are T0: they run with the unit tests, and need no GPU.

## Snapshot tests

A snapshot test checks a value's text against a file checked in beside the test, using [`insta`](https://insta.rs), rather than against an expected value written in the test. It suits output too long to write out by hand, whose changes a reviewer should see whole: the first are the frame graph's plans, described by `Plan::describe`, in `crates/frame-graph/src/describe.rs`, with their snapshots in `src/snapshots/`.

- **Review a changed snapshot like code.** When a test's output changes, it fails, and `insta` writes the new output beside the old as a `.snap.new` file. Run `cargo insta review`, from [`cargo-insta`](https://crates.io/crates/cargo-insta) (`cargo install cargo-insta`), to see each change as a diff and accept or reject it. Without it, check the `.snap.new` file and rename it over the `.snap` file, or run the test again with `INSTA_UPDATE=always` to accept every change.
- **Read the diff before accepting it.** A snapshot only catches a mistake if someone reads what changed. In review, a changed snapshot is the plan the change makes, so check that each changed line is one the change should make.
- **Commit the `.snap` files, never the `.snap.new` ones.** CI sets `CI`, so `insta` writes nothing there, and a missing or changed snapshot fails the test.
- **Name a snapshot for what it shows,** through its test's name, as with any test.

Snapshot tests are T0 too.

## Benchmarks

Benchmarks measure hot paths against the budgets in their designs, such as design 0002's "Performance", using [`criterion`](https://docs.rs/criterion). Each is in its crate's `benches/`, a separate crate that can reach only the public API, so it measures what callers pay. There are six:

- `crates/gpu-memory/benches/allocator.rs` times the TLSF suballocator's and the pool's allocations and frees. It needs no GPU.
- `crates/frame-graph/benches/compile.rs` times compiling a frame graph of 64 passes and 128 resources (design 0003). It needs no GPU.
- `crates/frame-graph/benches/execute.rs` times executing a 32-pass frame, with empty recorders and with heavy ones, on one thread and on eight workers of a `rayon` pool, and prints how many allocations a steady-state frame makes, counted by a global allocator of its own (design 0003). Like the RHI's, it needs a GPU, and creates its backend without validation, in a `TestSession`.
- `crates/renderer/benches/record.rs` times executing a frame of the scene technique with 1000 draws, beside one with none, on one thread, and prints how many allocations each makes in steady state (design 0005). Like the frame graph's `execute`, it needs a GPU, and creates its backend without validation, in a `TestSession`.
- `crates/import/benches/import.rs` times importing DamagedHelmet and Sponza, the glTF samples design 0004 budgets. It needs no GPU, but needs the samples fetched by `cargo xtask samples` (see "Samples"), so the check runs it once only with `--samples`.
- `crates/rhi/benches/rhi/` times the RHI, with a module for each group, such as `recording.rs`. It needs a GPU: every group shares one headless backend, created without validation, since the layers would time themselves, but in a `TestSession`, so a warning still fails the run.

```
cargo bench -p clockwork-gpu-memory
cargo bench -p clockwork-gpu-memory -- tlsf/allocate
cargo bench -p clockwork-frame-graph
cargo bench -p clockwork-frame-graph -- execute
cargo bench -p clockwork-import
cargo bench -p clockwork-renderer -- record
cargo bench -p clockwork-rhi
cargo bench -p clockwork-rhi -- recording
```

A filter after `--` runs only the benchmarks whose names contain it: the second command runs the TLSF allocation benchmark, and the last the RHI's recording benchmarks. Results are printed, and kept in `target/criterion/`, so the next run reports the change from the last. To compare a branch with `main`, run the benchmarks on `main` with `-- --save-baseline main`, then on the branch with `-- --baseline main`.

- **Benchmarks are timed on demand,** not by `cargo xtask check` or CI, whose shared runners are too noisy for timings. The check builds them, through clippy's `--all-targets`, so they can't stop compiling, and runs those that need no GPU once, untimed, so their setup can't stop working. Add a new one that needs no GPU to that step, in `xtask/src/check.rs`. Run them when changing the code they cover, and give the numbers, and the machine, in the PR.
- **Budgets are for the reference machine** a design names, the RTX 3090 machine for design 0002. Elsewhere, compare against `main` on the same machine rather than against the budget.
- **Measure a steady state,** not an empty structure: the allocator's benchmarks fragment the block first, and every batch frees what it allocated, so each iteration sees the same state.
- **Make the work repeatable,** with fixed seeds for anything random, so that two runs measure the same thing.
- **Time only the operation,** with `iter_custom` where setup or the inverse operation would otherwise be counted, as the allocator's benchmarks do to time allocations and frees separately.

## Warnings and errors fail tests

Any warning or error that a test causes fails it, whichever subsystem or dependency logged it (R2, R3). This works through `tracing`: every event is *attributed* to a session, and each test has its own.

### Logging levels

Failing tests on warnings works only because the levels mean something definite. Log at:

| Level | When | Examples |
|---|---|---|
| `ERROR` | An operation failed, or a bug was detected | A validation error; a failed shader compile in hot reload |
| `WARN` | Something unexpected happened that someone should act on | A validation warning; a Lua script overrunning its budget |
| `INFO` | Normal, notable events, including expected limitations | The selected device; an optional extension the device lacks |
| `DEBUG`, `TRACE` | Detail for diagnosing problems | Per-frame timings; every barrier |

Code that logs a normal condition at `WARN` is a bug. Fix it by changing the level, not by suppressing the message.

### `TestSession`

Every test that runs engine code starts with a `TestSession` (`crates/diagnostics/src/capture.rs`):

```rust
use crate::diagnostics::capture::TestSession;

#[test]
fn resolves_paths() {
    let _session = TestSession::new();
    // ...code that should log nothing at WARN or above...
} // `_session` is dropped, which fails the test if anything was
```

`TestSession::new` installs the test subscriber, once per test process, and enters a new session's span on the test's thread. When the session is dropped, at the end of the test, it panics, failing the test, if a warning or error was attributed to it unexpectedly, listing each one (the first 64, then a count). Name it `_session`, not `_`, which would drop it at once.

Logs appear in a failing test's output, at `INFO` and above. Set `RUST_LOG` to see more, for example `RUST_LOG=debug cargo test resolves_paths`. `RUST_LOG` changes only what's printed: warnings and errors fail tests whatever it says.

### Expected warnings

A test of code that should warn declares the warning before the code that triggers it, with its level, its target (matched exactly), and a matcher for the rest:

```rust
let session = TestSession::new();
session.expect(Level::WARN, "clockwork::import", |event| event.message.contains("case"));
// ...resolve a path whose case doesn't match...
```

Each expectation is met by one event, so a warning that's expected twice is declared twice. An expected event that never arrives fails the test too, naming the line that declared it. The matcher gets a `CapturedEvent` (level, target, message ID and message). It runs on whichever thread logged the event, so it mustn't log, and a matcher that panics counts as not matching.

### Rules

- **Never install another subscriber** (`tracing::subscriber::set_default`, `with_default`, or a global one) in a test. It hides that thread's events from the capture layer, so its warnings pass silently. A test that needs to check what was logged uses `expect`. The only exceptions are `crates/diagnostics/src/lib.rs`'s own tests of the layers.
- **Threads a test starts must enter the session's span,** or their events can't be attributed:

  ```rust
  let span = session.span().clone();
  std::thread::spawn(move || {
      let _entered = span.entered();
      // ...
  });
  ```

  Code called back from C on its own threads, such as the Vulkan debug callback, tags its events with an explicit `session` field (`session = id.as_u64()`) instead.
- **Unattributed banners.** A warning or error from outside any session, or from a session whose `TestSession` has been dropped, can't fail a test. It's printed to stderr, even from passing tests, with a banner:

  ```text
  === clockwork: unattributed WARN outside any session ===
    WARN clockwork_rhi::vulkan: ...
  ```

  A banner means some test isn't in a session, or a thread didn't enter the span. Find it and fix it.
- **Suppression.** A message that's harmless and can't be fixed here, such as a false positive in the validation layer, can be suppressed: add an entry to `SUPPRESSED` in `crates/diagnostics/src/lib.rs`, with the message's target, how to recognise the message, and a reason, linking an upstream issue where there is one. Recognise it by its message ID (`MessageMatch::Id`; for validation, the VUID) whenever it has one. Messages without an ID, such as a dependency's warnings through the `log` crate or the Vulkan loader's, are recognised by the start of their text (`MessageMatch::Prefix`): make the prefix long enough to identify one message, and leave out parts that vary, such as version numbers. A message through `log` has the target it's printed with, the logging module's, even though `tracing` receives it with the target `log`. A test checks that every entry has a target, a non-empty ID or prefix, and a reason. Suppressed messages are still logged at their level. Best-practices validation messages (IDs beginning `BestPractices-`) are only logged, never counted.

### How it works

`crates/diagnostics/src/lib.rs` defines sessions and the layers. A `Session` has a process-unique `SessionId`, and a span named `session` with the ID in a `session` field. An event is attributed to its own `session` field if it has one, otherwise to the nearest enclosing session span, otherwise to nothing. The test subscriber has three layers, each with its own filter: `SessionLayer`, which records each session span's ID; a fmt layer, filtered by `RUST_LOG`; and `TestCapture`, which takes every warning and error and routes it to its session's `TestSession`. The application's subscriber is the same, except that a `DiagnosticCounter` counts warnings and errors in place of `TestCapture`.

## GPU tests

T1 tests do real Vulkan work, headless, so they need a driver but no display. They live in modules named `gpu_tests`, next to the code they test: `crates/rhi/src/gpu_tests.rs` creates backends through `clockwork_rhi::create`, and `crates/rhi/src/vulkan/gpu_tests.rs` tests the Vulkan backend itself.

### Writing one

A Vulkan T1 test creates its backend with `VulkanTestBackend::headless` (`crates/rhi/src/vulkan/test_support.rs`), in a `TestSession`:

```rust
use crate::diagnostics::capture::TestSession;
use super::test_support::VulkanTestBackend; // in crates/rhi/src/vulkan/gpu_tests.rs

#[test]
fn clears_are_validated() {
    let session = TestSession::new();
    let backend = VulkanTestBackend::headless(&session);
    // ...use backend.device, and so on...
} // `backend` is dropped, then `session`, which fails the test if anything was logged at WARN or above
```

Declare the session first, so that the backend is dropped first, and anything logged while it's destroyed still reaches the session. Tests of `rhi::create` itself pass it `test_support::backend_options(&session)`, which is how `VulkanTestBackend` is configured too.

A T1 test in another crate, such as the application's, can't use `VulkanTestBackend`, so it creates a headless backend with `clockwork_rhi::create(GraphicsApi::Vulkan, None, &backend_options(&session))`. `clockwork_rhi::test_support::backend_options` is there for crates that enable `clockwork-rhi`'s `test-support` feature in their `[dev-dependencies]`, as they do `clockwork-diagnostics`'s for `TestSession`. It reads the same variables, so the test is configured as the RHI's own are, with validation required.

Destroy every buffer, texture and sampler the test creates. Destroying one retires it, and it's freed once nothing translated before can use it (design 0002, "Deferred destruction"), at the next submission or `collect_garbage`, or when the backend is dropped. A test that checks memory statistics or heap slots after destroying calls `collect_garbage` first. Objects left when the backend is dropped are freed with it, but each kind left is reported with a `WARN` on `clockwork::leaks` (design 0002, "Handles"), which fails the test:

```text
WARN clockwork::leaks: 2 samplers were never destroyed, and were freed with the device: "second", "third"
```

The report names the first eight objects it finds. `leaked_objects_are_reported` in `crates/rhi/src/vulkan/gpu_tests.rs` is the only test that leaves objects on purpose, and it expects the reports.

### Test shaders

T1 tests that dispatch or draw use the test shaders in `crates/rhi/shaders/tests/`, which `build.rs` compiles to SPIR-V. `crates/rhi/shaders/` holds only the modules they import, since the engine draws nothing itself. To add one:

1. Write it in Slang in `shaders/tests/`, with a comment saying what it does and how it's driven. Reach texture views and samplers through `ResourceIndex` and `SamplerIndex` from `shaders/heap.slang`, which `import heap;` finds since `shaders/` is on the include path, never `ResourceDescriptorHeap` or a bare `uint`, so that changing how shaders reach the heaps changes only that file.
2. List it in `TEST_SHADERS` in `crates/rhi/build.rs`.
3. Describe it with a function in `crates/rhi/src/test_shaders.rs` returning a `TestProgram`, documenting its push data in order and how it's run (its workgroup size, or how many vertices to draw). `TestProgram::desc()` gives the `ProgramDesc` for `create_program`.

The frame graph's T1 tests use test shaders of their own, in `crates/frame-graph/tests/techniques/shaders/`, which they compile at run time as a technique's programs are, with the frame graph's `crates/frame-graph/shaders/` on the include path too, for its module, `graph.slang`. A fullscreen pass's program calls `fullscreen` from it in its vertex shader. Add one by writing it there and describing it with a function in `crates/frame-graph/src/test_shaders.rs` that compiles it, once per test binary, and gives each test a copy. A test can load a technique file instead of building its graph in Rust, by passing `loaded` to `render_frames` with the fixtures' `tests/techniques/` or the application's `assets/`, as `mip_chain_in_graph` and `graph_renders_offscreen` do. Loading compiles its programs, so it needs no function in `test_shaders.rs`. The graph lays out its passes' push data from their bindings, so declare the push data's fields in the order the test binds them. `render` in `crates/frame-graph/src/gpu_tests.rs` creates a decoy view and sampler first, as below.

`index_push_data` in `crates/rhi/src/vulkan/translate/gpu_tests.rs` lays out heap slots as the shaders declare them, each a 4-byte index.

A test that renders checks what it rendered, by copying the attachment to a readback buffer. The triangle program's helpers there, `assert_triangle_centre` and `texel`, check an 8×8 attachment's centre against the triangle's blended colours, and a corner against the clear value. Make sure the result depends on what's tested:
- **Heap slots:** a fresh backend hands out slots from 0, which is also what missing push data reads. Create a decoy view or sampler first, so the slots under test aren't 0, as `fragment_samples_heap_texture` does.
- **Samplers:** sampling at texel centres inside the texture gives the same texel whatever the filter or address mode. Sample where they differ, such as where four texels meet with a linear sampler.
- **Subresources:** fill the rest of the texture with a marker first, and check it's still there, as `render_to_mip_and_layer` does.
- **Draw arguments:** give indirect draws non-zero offsets and padding between records, so a stride, count or first index that's ignored changes what's drawn.

Break the code on purpose once, as for property tests, and check the test fails.

Fill a texture that's later copied out by rendering or a dispatch, not by copying into it: NVIDIA's 617.42 doesn't order a copy out of an image after a copy into it (design 0002, "Risks"). Shaders see `SV_VertexID` and `SV_InstanceID` from 0 in each draw, as Slang subtracts the base vertex and instance, so a test that needs a draw's first vertex or instance reads `SV_StartVertexLocation` or `SV_StartInstanceLocation`.

Core validation can't see accesses through descriptor heaps. Design 0002 asks for tests of them, such as `fragment_samples_heap_texture`, to run with `CLOCKWORK_VALIDATION=sync,gpu` too before review. That fails on GPU-assisted validation's own start-up warnings until `TODO.md`'s entry is fixed, so read the report for anything else.

### Transient memory

A test that draws with transient data, such as those in `crates/rhi/src/vulkan/transient/gpu_tests.rs`, uses frames as the engine's frame loop will:
- **Translate every list that uses a frame's allocations before ending the frame,** since its chunks may be reused once nothing translated in it is outstanding. Validation can't see a list that reads a chunk after that.
- **Call `collect_garbage` before checking the pool,** which recycles the chunks of frames whose lists have completed. `transient_counts`, on the backend's core, says how many chunks are free, in use and were ever created, so a test can check that frames reuse chunks rather than creating more.
- **Make the result depend on the frame,** writing different data in each, so a draw that reads an earlier frame's chunk renders the wrong colour.

Some paths can't be reached on a given device. The padding that aligns an allocation larger than a chunk, which has memory of its own, is needed only when the driver places that memory at an unaligned address, and the reference GPU doesn't. Cover a path like that with a T0 test of its pure part, as `padding_reaches_the_next_aligned_address` does in `crates/rhi/src/vulkan/transient.rs`, and say in the PR that the T1 test doesn't reach it.

### Streaming

The uploader's staging and recording are T0-tested with `FakeResources`, in `crates/rhi/src/upload/`, but its `flush` is T1-tested, in `crates/rhi/src/upload/gpu_tests.rs`, since a fake queue can't make a `CommandBuffer`. A T1 test of an upload:
- **Hands the upload over as rendering will:** it submits the work that uses what was uploaded on the graphics queue, waiting for the `Upload`'s timepoint, and records its acquire barriers in the list's first barrier.
- **Checks the acquire barriers both ways,** with `check_acquire`: none where the transfer queue is the graphics queue, and otherwise an acquire from the transfer queue for each buffer range and subresource. Lavapipe, with one queue family, runs the first path, and the reference machine, whose transfers share the compute family, the second.
- **Checks what an upload leaves alone,** such as the bytes of a buffer before the offset uploaded to, filled first on the graphics queue, which must keep their contents, since only the bytes uploaded move between queues.

Neither validation nor the result shows some mistakes on NVIDIA: a missing acquire passes, and its driver keeps a buffer's contents however their ownership moves, so a release of the whole buffer passes too. Read the barriers a change records, rather than trusting a pass there. On NVIDIA, transfers share the compute family, which Vulkan requires to copy any region, so the copies the graphics queue makes for regions a transfer queue with a coarser `minImageTransferGranularity` can't copy only run in T0 tests, such as `coarse_granularity_moves_partial_regions_to_graphics` in `crates/rhi/src/upload/recording/tests.rs`. Say in the PR when a change to that path isn't run on a device.

### Frame graph

The frame graph's executor is T0-tested where it's pure, with fakes in `crates/frame-graph/src/fake_resources.rs`: `FakeResources`, a `GpuResources` that issues unissued handles and records what's created and destroyed, for the plan cache, the live resources and the handover, and `FakeQueue`, which has only an ID and a kind, for `FrameGraph`'s queue layout. Executing frames is T1-tested, in `crates/frame-graph/src/gpu_tests.rs`, since only a device makes command buffers:
- **`render`, `render_with` and `render_frames`** create a headless backend in a `TestSession`, a 4 × 4 RGBA8 output, and a technique, `built` from a `GraphDesc` and test programs or `loaded` from a technique file, and run frames, reading the output back after each. `render_with`'s closure makes a test's imports and uploads on the device, as `Inputs`, which can also choose the worker pool and the translation-unit threshold. `render_frames` calls a closure before each frame, to replace the technique or read `timings`, paces frames with `Pacing`, waiting for each or keeping them in flight together, and returns each frame's final command-buffer count with its texels.
- **The output starts each frame where the last left it,** after its copy to the readback buffer, so frames in flight are ordered on it, as a surface image's acquire orders it in the application. Validation doesn't track copies by address, so a test's own copies racing would pass unseen.
- **Check what each frame rendered,** whole, with texels that depend on what's tested: halves of different colours show which way texture coordinates run, a persistent texture starts at a value new memory isn't, and a dispatch over a texture its workgroups don't divide shows a row and column left unwritten if it doesn't round up.
- **Make the work the test is about reachable:** a parallel run puts each list in a unit of its own, so translation is parallel too, and a test of coalescing checks the command-buffer counts, which only change if the threshold took effect.

Technique files are T0-tested at each step of loading:
- **Parsing and resolving** are tested on TOML written in the test, in `crates/frame-graph/src/technique_file.rs`, and in `crates/frame-graph/src/resolve.rs` and `resolve/`, whose `errors` helper gives each error as `test.toml:line:column: message`. Expect every error with its place, so a mistake reported at the wrong value, or not at all, fails the test.
- **Loading** is tested in `crates/frame-graph/src/technique/load.rs`, on fixtures in `crates/frame-graph/tests/techniques/`, with their shaders in its `shaders/`. It compiles their programs with `slangc`, so these T0 tests need the Vulkan SDK, and creates them through `FakeResources`. `errors` writes the fixture's path as `$file`, and checks that no program was created. `fail_programs_after` and `fail_samplers_after` make the fake fail to create one, to test that loading destroys what it created first.

The executing benchmark, `crates/frame-graph/benches/execute.rs`, counts allocations, which no test can, since tests share the process's allocator. Run it after changing `execute`, and give its counts in the PR.

### Validation is required

Every T1 test runs with the Khronos validation layer, and can't run without it: `VulkanTestBackend::headless` and `backend_options` always ask for `Validation::Required`, so creating the backend fails if the layer, or a requested feature, isn't available. There's no way to turn validation off for tests, because a pass without it would prove less than it claims.

Validation messages are events on the `clockwork::validation` target, attributed to the backend's session (the debug messenger passes the session's ID explicitly, since the layer can call it from any thread). So, like any other warning or error, a validation warning or error fails the test that caused it. Each event has a `message_id` field, the message's VUID or other ID, such as `VUID-VkBufferCreateInfo-size-00912` or `SYNC-HAZARD-WRITE-AFTER-WRITE`. A test that makes a mistake on purpose expects the message by its ID:

```rust
session.expect(Level::ERROR, VALIDATION_TARGET, |event| {
    event.message_id.as_deref() == Some("VUID-VkBufferCreateInfo-size-00912")
});
```

Synchronization validation doesn't see copies and fills by address (`VK_KHR_device_address_commands`), which is how the RHI copies and fills, on either the buffer side or the texture side. A missing barrier between them isn't reported. In the SDK the engine requires, nor is one between two render passes that write the same attachment. So a test that copies, fills or renders still records the barriers the RHI's users would, and checks the result, such as `buffer_round_trip` in `crates/rhi/src/vulkan/translate/gpu_tests.rs`.

A test that a driver bug breaks on one vendor's drivers skips there with `test_support::skip_for_driver_bug`, which prints a banner like a missing capability's, and names the bug, which `TODO.md` tracks. On NVIDIA's driver, which device selection keeps off its transfer-only queue family, tests that need a dedicated transfer queue skip this way, even when `CLOCKWORK_REQUIRED_CAPABILITIES` requires one.

A false positive is suppressed by its ID, with a reason and an upstream issue (see "Rules" above). Best-practices messages (IDs beginning `BestPractices-`) are only logged, never counted. The Vulkan loader's own messages come through the same messenger, so they're on `clockwork::validation` too, with the ID `Loader Message`, which identifies none of them: suppress those by prefix.

### `CLOCKWORK_VALIDATION`

Which validation features T1 tests require: `sync` (core and synchronization validation) if it's unset. It's a comma-separated list of:

| Feature | Checks | Notes |
|---|---|---|
| `core` | API usage against the specification's valid usage rules | Implied by every other feature |
| `sync` | Hazards between commands, such as two writes with no barrier between them | The default |
| `gpu` | Inside shaders, such as out-of-bounds accesses (GPU-assisted validation) | Slow |
| `best-practices` | Advice | Logged, never counted |

`off` is rejected, since T1 tests always validate. For example, to check a change with GPU-assisted validation too:

```sh
CLOCKWORK_VALIDATION=sync,gpu cargo test
```

On Windows, in PowerShell: `$env:CLOCKWORK_VALIDATION = "sync,gpu"; cargo test`.

The features are passed to the layer as settings, through `VK_EXT_layer_settings`, using the setting names in the layer's manifest, `VkLayer_khronos_validation.json` (listed in `FEATURE_SETTINGS` in `crates/rhi/src/vulkan/validation.rs`). Every feature's setting is passed, on or off, so that what's validated doesn't depend on the layer's defaults. If a newer layer renames a setting, it reports the old name with a `VALIDATION-SETTINGS` warning, which fails every T1 test: update the table from the new manifest.

### `CLOCKWORK_DEVICE`

Restricts the tests to devices whose names contain it, ignoring case, for example `CLOCKWORK_DEVICE=4090`, or `llvmpipe` for lavapipe. If no device matches, creating the backend fails, listing every device's name. Unset, the tests use the device the backend would choose anyway: the best that meets the requirements.

### Capabilities and skips

Some tests need a capability that not every device has, such as a dedicated transfer queue or `VK_EXT_present_timing`. They declare it with `require_capabilities!`, which returns from the test early if the device lacks any of them:

```rust
let session = TestSession::new();
let backend = VulkanTestBackend::headless(&session);
require_capabilities!(backend, Capability::DedicatedTransferQueue);
```

The capabilities are listed in `Capability`, in `crates/rhi/src/vulkan/test_support.rs`, with the names used below: `present-timing`, `swapchain-maintenance`, `dedicated-compute-queue`, `dedicated-transfer-queue` and `bc-compression`. Each names an optional part of the RHI's `Capabilities` or `PresentCapabilities` (design 0002), and a device has it when the object that reports it says so, so tests see the device as the RHI's users do. What device selection requires, such as descriptor heaps, isn't listed: every selected device has it.

A skipped test passes, but prints a banner to stderr, even when the test passes, so skips are visible:

```text
=== clockwork: skipped rhi::vulkan::gpu_tests::...: llvmpipe (LLVM 19.1.7, 256 bits) lacks the dedicated-transfer-queue capability ===
```

`every_required_capability_is_present`, in `crates/rhi/src/vulkan/gpu_tests.rs`, asks about every capability, so a required one the device lacks fails a test even before any test needs it.

### `CLOCKWORK_REQUIRED_CAPABILITIES`

Skips mustn't hide failures on the machines that have the capability. `CLOCKWORK_REQUIRED_CAPABILITIES` lists the capabilities whose absence fails a test rather than skipping it: `all`, or a comma-separated list of the names above. Unset, nothing is required, and every missing capability skips. An unknown name is an error, so that a typo can't turn a failure into a skip.

`cargo xtask check --gpu` sets it to `all`, so on the reference machines a test needing a capability either runs or fails. With `--lavapipe`, it's the capabilities lavapipe has instead (see "Lavapipe").

## The application's options

The application takes command-line options (R14), listed by `cargo run -- --help`:

| Option | Effect | Default |
|---|---|---|
| `--device <SUBSTRING>` | Only consider devices whose names contain it, ignoring case | The best device |
| `--validation <FEATURES>` | `off`, or a comma-separated list of the features in "`CLOCKWORK_VALIDATION`" above. Used if the validation layer is available; otherwise a warning is logged and the application runs without it. | `sync` in debug builds, `off` in release builds |
| `--exit-after-frames <N>` | Exit cleanly after rendering N frames, at least 1 | Run until the window is closed |
| `--fail-on-warnings` | Require validation, unless it's off, and exit with an error if any warning or error was logged | Off |
| `--assets <DIR>` | The directory of assets: techniques, their shaders, and the default scene | The source tree's `assets/` |
| `--scene <PATH>` | The glTF file to show, imported on a thread of its own. An import that fails ends the run with its error. | BoxTextured, in the assets' `scenes/` |

At exit, the application logs a summary of the warnings and errors it counted, from every subsystem and dependency, at `INFO`:

```text
INFO clockwork: 0 errors and 2 warnings were logged
```

They're counted as tests count them (see "Warnings and errors fail tests"): suppressed and best-practices messages don't count, and `RUST_LOG` changes only what's printed. Under `--fail-on-warnings`, any count above zero makes the application exit with an error after the summary, so a run with `--fail-on-warnings` passes only if it logged nothing at `WARN` or above. It also turns validation from preferred to required, so that a missing validation layer fails the run instead of passing it unvalidated. In a release build, validation is still off unless `--validation` asks for it.

Tests can't take options, since `cargo test` can't pass any to them, so they read environment variables instead. The engine itself never reads the environment: each variable has an option to match, parsed by the same function, so the two can't drift apart.

| Test variable | Application option | Differences |
|---|---|---|
| `CLOCKWORK_DEVICE` | `--device` | None |
| `CLOCKWORK_VALIDATION` | `--validation` | Tests reject `off`, and require validation, where the application only prefers it |
| `CLOCKWORK_REQUIRED_CAPABILITIES` | None | Only tests skip on missing capabilities |

## CI

`.github/workflows/ci.yml` runs on every pull request, whatever its base branch, and on every push to `main`. A branch with no pull request isn't checked: open a draft pull request to run CI on one. The jobs run on GitHub-hosted runners:

| Job | Runner | Runs |
|---|---|---|
| `linux` | `ubuntu-24.04` | `cargo xtask samples`, then `cargo xtask check --samples` |
| `windows` | `windows-latest` | `cargo xtask check` |
| `linux-lavapipe` | `ubuntu-24.04` | `cargo xtask lavapipe`, then `cargo xtask check --gpu --lavapipe --virtual-displays` |

Each job installs the pinned Vulkan SDK (checking the download's SHA-256), for `slangc`, and in `linux-lavapipe` for the validation layer too. The runners have no Vulkan driver, which proves that T0 tests need none. To move to a new SDK, change `VULKAN_SDK_VERSION` and both hashes at the top of the workflow; LunarG publishes the hashes at `https://sdk.lunarg.com/sdk/sha/<version>/<linux|windows>/<file>.json`.

`linux` caches the glTF samples, keyed on `xtask/src/samples.rs`, which holds their pin and the list of models, so they're fetched again only when that file changes, as it does when either of them does. They're saved as soon as they're fetched. So a pull request that breaks the import of a real file fails before it's merged.

`linux-lavapipe` installs the packages "Lavapipe" and "Virtual displays" list, `libxkbcommon-x11-0` for the X11 smoke run, and Meson from PyPI at `MESON_VERSION`, since Ubuntu's is too old. Its lavapipe build is cached, keyed on the runner's image and on `xtask/src/lavapipe.rs`, which holds the pin and the build's options, so it's rebuilt only when the image or that file changes, as the file does when the pin or an option does. It's saved as soon as it's built, so a failing check doesn't throw it away. An uncached build takes several minutes. A package added to the build's prerequisites must be added to the job too.

The Linux jobs are pinned to an Ubuntu release, rather than `ubuntu-latest`, so that GitHub's moving `ubuntu-latest` to a newer release doesn't change what `linux-lavapipe` installs and links without a review. Moving to a newer release is a change like any other: update both jobs' `runs-on`, check that `linux-lavapipe`'s packages still exist there, and whether its Meson is still too old (the comment on `MESON_VERSION` names the release). The new image changes the lavapipe cache key, so the first run rebuilds it.

`.github/workflows/fixups.yml` runs on every pull request too, as a workflow of its own. Its one job, `Fixups squashed`, fails while the pull request has a commit whose summary starts with `fixup!`, `squash!` or `amend!`, which `git commit --fixup` makes and `git rebase --autosquash` folds in. Pull requests are merged by rebase, so a fixup left in would land on `main` as a commit of its own. The `main` ruleset requires the check, so a pull request can't be merged until its fixups are squashed. It's red while review comments are being addressed, which is expected, and it's separate from `ci.yml` so the CI run's status stays about the build and the tests. `cargo xtask check` doesn't check for fixups, since they're normal on a branch in review.

A failure in CI should reproduce with the same commands on the same operating system: for `windows`, `cargo xtask check`; for `linux`, `cargo xtask samples` and then `cargo xtask check --samples`; and for `linux-lavapipe`, `cargo xtask lavapipe` and then `cargo xtask check --gpu --lavapipe --virtual-displays`.
