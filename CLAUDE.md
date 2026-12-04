# clockwork

A small game engine written in Rust, rendering with Vulkan.

## How work is done

- **Designs come first.** Every roadmap step starts as a design in [`docs/design/`](docs/design/README.md), which is reviewed and accepted before implementation starts. Cross-cutting decisions are ADRs in [`docs/decisions/`](docs/decisions/README.md). Follow the accepted designs and ADRs, and when something doesn't fit, say so and record it as a revision rather than silently diverging.
- **Implementation is in slices, reviewed as small PRs.** A slice a design lists is usually split into several small, focused pull requests rather than one large one. Each PR covers a single concern, builds and passes the checks on its own, and is a few hundred lines at most, tests included. A slice's PRs form a stack: the first branch is cut from the latest `main`, and each later one from the branch before it, so they're reviewed and merged in order.
- **History is linear.** PRs are merged by rebase, so every commit on a branch lands on `main` as written. Merge commits and squash merges are turned off, and a ruleset requires linear history on `main`. Each commit must make sense on its own, with a message that explains it:
  - Address review comments with `git commit --fixup=<commit>`, so the reviewer sees exactly what changed. Once the PR is approved, fold the fixups in with `git rebase --autosquash origin/main` (no `-i` needed since Git 2.44), and push with `--force-with-lease`. The required `Fixups squashed` check fails until they're folded in, so a PR can't be merged with them.
  - When a PR in a stack is merged, GitHub deletes its branch and points the next PR at `main`. Rebase the next branch with `git rebase origin/main`, which drops the commits that were just merged, then check it still passes and push with `--force-with-lease`.
- **Check before review.** Run `cargo xtask check`, and `cargo xtask check --gpu` for anything that touches the GPU. [`docs/testing.md`](docs/testing.md) describes the test tiers and how to write tests.
- **Every PR is reviewed by `r-potter`.** Request the review when opening one, with `gh pr create --reviewer r-potter`, and add it to an open PR that lacks it with `gh pr edit <number> --add-reviewer r-potter`.
- **Outstanding work** is tracked in [`TODO.md`](TODO.md).

## Conventions

### Coordinate system

- Y is up.
- Right-handed.
- One world unit is one metre.

### Camera

- Cameras are described by physical parameters mirroring OpenUSD's `UsdGeomCamera`: `focalLength`, `horizontalAperture`, `verticalAperture`, `horizontalApertureOffset`, `verticalApertureOffset`, `projection`, `clippingRange`, `fStop`, `focusDistance`, `shutter:open`/`shutter:close` and `exposure`. Derive projection matrices from these rather than storing a field of view.
- Focal length is in millimetres, and so are a perspective camera's apertures. An orthographic camera's apertures are its extent, in tenths of a world unit, as in USD. Clipping range and focus distance are in world units (metres).
- As in USD, a camera looks down its local -Z axis with +Y up.

### Rendering

- Shaders are written in Slang.
- Materials: support `UsdPreviewSurface` first, then move to OpenPBR via MaterialX once the pipeline works end to end.
- Use reverse depth (reverse-Z): the near plane maps to depth 1 and the far plane to 0. Clear depth to 0 and use a greater (or greater-equal) depth test.

### Code

- **Mapping to Vulkan:** the Vulkan backend converts an RHI type to the Vulkan type it stands for with a `From` impl, such as `impl From<Filter> for vk::Filter`, rather than a `vk_*` function. Write the target type at the call site (`vk::Filter::from(desc.mag_filter)`) where a bare `.into()` wouldn't say what it converts to. A mapping that needs more than the value, returns several values, or derives something rather than converting stays a named function, such as `image_type`, which returns a texture dimension's image type and its creation flags.
- **Create infos:** functions that build a `Vk*CreateInfo` structure, and variables that hold one, are named `*_create_info` (`*_create_infos` for several). Vulkan has other kinds of info structure, such as begin, submit and present infos, and those keep plain `*_info` names.
- **Types are named with nouns:** `CreatedResources` rather than `Created`. A bare adjective says something was done but not what the type holds. A type private to one module or function may be named more briefly. The rule is for structs, enums and type aliases: a trait may be named for what it lets a type do, as `Send` and `Sized` are.
- **Functions that return a `bool` read as questions:** `is_`, `has_`, or a verb such as `contains`, `allows` or `overlaps`, never a bare adjective or noun, which could as well return a value. A method that records mistakes and returns whether there were none is named `check_*`, such as `check_dimension`.
- **`SAFETY` comments:** every `unsafe` block has its own `SAFETY:` comment. It can say "as above" only when a full `SAFETY:` comment comes earlier in the same scope, never on the first block.
- **Documentation:** every item is documented, including private ones. The workspace lints enforce this, except in test code, where it's a review rule.
- **Log levels are a contract:** `WARN` means someone should act, and warnings and errors fail tests and `--fail-on-warnings` runs. Fix a normal condition logged at `WARN` by changing its level. Suppress a message only when it's harmless and can't be fixed here, as `crates/diagnostics/src/lib.rs` describes.
- **Commit messages:** an imperative sentence as the summary, then a body explaining what changed and why.
