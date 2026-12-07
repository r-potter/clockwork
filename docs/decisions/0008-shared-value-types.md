# 0008: Share plain value types between the scene model and the renderer

- **Status:** Accepted
- **Date:** 2026-12-07

## Context

[ADR 0007](0007-render-scenes-before-the-ecs.md) keeps the renderer and the scene model independent: the renderer reads only the render snapshot, and depends on no importer or scene model crate. Design 0005 follows it by having the renderer define its own descriptions of what it's given, such as `MeshData` and `SurfaceMaterial`, which mirror the scene model's `Submesh` and `Material` ("API").

Those descriptions differ from the scene model's for good reasons. They name assets by the renderer's IDs rather than the scene's, and they borrow arrays where the scene owns them. But the types inside them don't differ at all. Implementing `render-cameras` has already copied three:

| Scene model (`clockwork-scene`) | Renderer (`clockwork-renderer`) |
|---|---|
| `Aabb`: `min` and `max`, with `from_points`, `union`, `transformed` and `contains` | `Aabb`: `min` and `max`, with `centre` and `radius` |
| `Projection`: `Perspective` or `Orthographic` | The same enum |
| `Camera`: a name and 13 `UsdGeomCamera` parameters, with their defaults | `Lens`: the same 13 parameters and defaults, without the name |

Following design 0005 as written, `render-assets` and `render-technique` would copy more: `ColorSpace`, `Channel`, `UvTransform`, `ImageFormat`, the sampler description (`Sampler`, `Filter`, `MipmapMode` and `Wrap`) and `LightKind`. Each copy adds a conversion in the application's snapshot builder, and a way for the two sides to drift apart. A default, a unit or a variant could change on one side and not the other, with no compile error. `TODO.md` already has an item guarding the camera defaults for exactly that reason.

The ECS will meet the same problem. Its components describe the same cameras, lights and bounds, and extraction copies them into the snapshot.

## Decision

A new crate, `clockwork-types` (`crates/types`), holds plain value types that describe a scene's content in the engine's conventions. The scene model and the renderer depend on it, and later the ECS. It depends only on `glam`, and sits below them, as `clockwork-diagnostics` does, so neither the scene model nor the renderer knows about the other.

**A type belongs in `clockwork-types` when all of these hold:**
- It's plain data: `Copy`, or small, with no IDs, no names, and no owned or borrowed arrays.
- More than one subsystem describes the same thing with it, in the same units and conventions.
- Its meaning doesn't depend on the format it came from or the API that consumes it.

**Moved into it now:**
- **`Aabb`,** from `clockwork-scene`, with its methods and tests, gaining `centre` and `radius`.
- **`Lens` and `Projection`,** from `clockwork-renderer`, with `Lens::projection`, which is pure maths on the lens's parameters. The scene model's `Camera` becomes a name and a `Lens`.
- **`LightKind`,** from `clockwork-scene`.
- **`ColorSpace`, `Channel`, `UvTransform` and `ImageFormat`,** from `clockwork-scene`.
- **`Sampler`, `Filter`, `MipmapMode` and `Wrap`,** from `clockwork-scene`. The renderer's `add_sampler` takes a `Sampler`, in place of design 0005's `SamplerData`.

**Staying where they are:**
- **Types with IDs or arrays:** the scene model's `Scene`, `Node`, `Mesh`, `Submesh`, `Vertices`, `Material`, `Input`, `TextureInput`, `Image`, `Camera` and `Light`, and the renderer's `ImageData`, `MeshData`, `SurfaceMaterial`, `Light`, `Instance`, `CameraView` and `RenderSnapshot`. They're still mirrored, as design 0005 has them, but built from the shared types inside.
- **The RHI's `Filter` and `AddressMode`.** They're the GPU's vocabulary, below everything, and don't mean quite what a file's sampler does. glTF can ask for no mips, which the scene's `MipmapMode::Disabled` says, and the RHI expresses with a level of detail clamp. The renderer converts one to the other, as a real translation rather than a copy.
- **Anything one subsystem alone uses,** such as the scene model's node `Transform`, and the renderer's `framing_camera`. They move only if a second subsystem needs them.

**`clockwork-scene` and `clockwork-renderer` re-export** the shared types they use in their APIs, so callers name `clockwork_scene::Aabb` or `clockwork_renderer::Lens` as before, and the importers' imports don't change.

## Consequences

- **No conversions for shared types.** The snapshot builder copies a camera's `Lens`, a light's `LightKind` and a texture's sampler as they are. Defaults, units and variants are defined once, so the `TODO.md` item guarding the camera defaults is removed.
- **The ECS gets these types for free.** Its components can use them, so extraction copies them too.
- **One more crate, and a rule for what goes in it.** A shared crate risks becoming a dumping ground. The admission rule above is checked in review, and a type that stops meeting it moves back out.
- **Code that builds a scene `Camera` changes.** It sets `camera.lens.focal_length` rather than `camera.focal_length`. That's the glTF camera importer and its tests.
- **Design 0004 and design 0005 are revised** to name the shared types, and `ARCHITECTURE.md`'s source layout and dependency rules list the crate.
- **The move is a few small PRs, made before `render-assets`:** the crate with `Aabb`, `Lens` and `Projection`, which `render-cameras`' framing camera then uses; then the light, image and sampler types. Each moves types with no change in behaviour.
- **Revisit** if the crate gathers types only one subsystem uses, or if the scene model and renderer come to need different versions of a shared type. Either means the type belongs back in its subsystem.

## Alternatives considered

- **Keep mirroring every type,** as design 0005 has it. It needs no new crate, but every value type is written twice, converted field by field, and guarded against drift by tests, or not at all.
- **The renderer depends on `clockwork-scene`.** It's the fewest types, but it's what ADR 0007 and design 0005 rejected: the renderer would know the scene model, and the ECS would have to produce scene model types for it.
- **The scene model depends on the renderer for the shared types.** The dependency points the wrong way. The importers, and later the ECS, would build the renderer, and with it the RHI and `ash`.
- **A crate per domain,** such as `clockwork-math` for bounds and `clockwork-color` for colour spaces. It's tidier in name, but there are about a dozen small types today, and every crate is another manifest, another line in the dependency rules and another review boundary. Split it if it grows enough to need it.
