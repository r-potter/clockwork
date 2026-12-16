# 0005: Scene rendering

- **Status:** Accepted
- **Author:** Ralph Potter, with Claude
- **Created:** 2026-12-04
- **Accepted:** 2026-12-04
- **Depends on:** [`ARCHITECTURE.md`](../ARCHITECTURE.md), designs [0002](0002-rhi.md), [0003](0003-frame-graph.md) and [0004](0004-importers.md), and ADRs [0002](../decisions/0002-vulkan-feature-baseline.md), [0006](../decisions/0006-crates-by-subsystem.md) and [0007](../decisions/0007-render-scenes-before-the-ecs.md)

## Context

Design 0004 imports glTF files into a scene model (`clockwork-scene`). This design is ADR 0007's second half: drawing that model, so a scene can be loaded and viewed before input and the ECS exist.

What exists today:

- **The frame graph** (design 0003) runs techniques loaded from TOML files. Their passes are raster, fullscreen and compute passes, with depth attachments, transient and persistent textures, imports and uploads. Every barrier is derived. Passes the graph doesn't record itself are recorded by Rust recorders registered by name, which read per-frame data the caller gives `execute`.
- **The triangle** (`src/triangle.rs`) is the pattern a renderer follows:
  - It creates a GPU-only buffer and fills it through an `Uploader`.
  - It gives the first frame the `Upload` to acquire.
  - It reads the buffer through its address in push data.
  - It records one draw in a recorder.

  Its technique draws into an HDR texture, then copies that to the output in a fullscreen pass.
- **The RHI** (design 0002) has what drawing needs:
  - indexed draws with index buffers bound by address;
  - textures and samplers reached through descriptor heap indices (`GpuResources::texture_index` and `sampler_index`);
  - push data of up to 128 bytes;
  - per-frame transient memory that shaders read by address;
  - render state with reverse-Z's `Greater` depth test as the default;
  - the `Rgba8Srgb`, `Rgba8Unorm`, `Rgba16Float` and `Depth32Float` formats;
  - BC formats, for `0006-assets`' cache later.
- **The conventions** (`CLAUDE.md`): reverse-Z, with near at depth 1, far at 0, cleared to 0, and a greater depth test. Cameras are derived from `UsdGeomCamera`'s physical parameters. `UsdPreviewSurface` materials come first. Shaders are in Slang.

ADR 0007 has the renderer read only a **render snapshot**. Until the ECS exists, the snapshot is built straight from the scene model by the application. When `0008-ecs` adds extraction, it replaces that builder, and the renderer doesn't change.

## Goals

1. **A renderer crate** that knows meshes, materials, textures, lights and cameras, and draws them through the frame graph. It knows nothing of the scene model, the importers or the ECS.
2. **GPU residency.** Meshes, textures with full mip chains, samplers and materials are uploaded once, through `Uploader`, from any thread. Shaders reach them by address and heap index.
3. **The render snapshot.** A per-frame description of what to draw: the camera, instances of meshes with their materials and world transforms, lights, and ambient light.
4. **A scene technique,** written as a technique file: a depth prepass, a forward pass shading `UsdPreviewSurface` materials, and tone mapping to the output. The forward pass covers:
   - base colour, metallic and roughness, normal, occlusion and emissive maps;
   - opaque, masked and blended materials;
   - punctual lights;
   - ambient light from a sky and ground.
5. **Physical cameras.** Projections derived from `UsdGeomCamera`'s parameters, with reverse-Z and an infinite far plane when the camera has none.
6. **A viewer.** `clockwork --scene PATH` loads a glTF file on a worker thread, and shows it:
   - through the file's camera, or a camera that frames the scene;
   - with minimal orbit and fly controls, which are interim until `0007-input`;
   - with an exposure metered from the scene's lights, in EV100, which the user can change;
   - with Khronos PBR Neutral tone mapping, or AgX, chosen with a key.
7. **Verifiable pixels.** T1 tests render scenes built in code offscreen. They check texels against a CPU reference of the same shading, so a mistake in a shader, a struct layout or a colour space fails a test rather than looking slightly wrong.

## Non-goals

- **Shadows, image-based lighting, bloom, anti-aliasing and temporal effects.** These belong to `0009-pbr`. The forward pass's lighting is deliberately the minimum that shows materials correctly.
- **Material models beyond `UsdPreviewSurface`.** OpenPBR through MaterialX is `0009-pbr`'s. `UsdPreviewSurface`'s clearcoat is ignored for now: glTF never sets it, and the USD slice of 0004 can add it. The viewer reports a material that sets it.
- **Culling and GPU-driven rendering.** Every instance is drawn every frame, one draw each, recorded on the CPU. That's tens of microseconds for the milestone's scenes (see "Performance"). Frustum culling, draw indirect and meshlets come when a scene needs them.
- **Light culling.** The forward pass loops over every light. Clustered or tiled lighting is `0009-pbr`'s.
- **Streaming and compressed textures.** A scene is uploaded whole when it loads. BC compression and a cache of processed textures are `0006-assets`'.
- **Animation and editing.** The snapshot's instances don't change after load (ADR 0007). Only the camera and exposure change from frame to frame.
- **The engine's input system.** The viewer's controls are a small, pure controller in the application, fed from `winit` events in the platform layer. `0007-input` replaces it.
- **Several scenes or reloading.** The viewer loads one scene at start-up. Hot reload is `0006-assets`'.

## Requirements

| ID | Requirement | Acceptance criterion |
|---|---|---|
| R1 | A camera's projection is derived from its `UsdGeomCamera` parameters, with reverse-Z: <br>• the near plane maps to depth 1; <br>• the far plane, or infinity, maps to depth 0; <br>• the vertical field of view, or the orthographic height, is what the apertures and focal length give; <br>• aperture offsets shift the image; <br>• with no fixed aspect, the horizontal aperture fits the viewport; <br>• up in view space is up in the image: the projection negates Y, since Vulkan's clip space has +Y down, and the viewport is the one the frame graph sets. Triangles that are counter-clockwise from the front stay counter-clockwise as seen, so the RHI's default front face holds. | T0 tests of each property, for each projection, including a point above the view axis landing in the top half of the image |
| R2 | A framing camera looks at the scene's bounds from the front, above and to the right, with the whole bounding sphere in view for a viewport at least as wide as it's tall | T0 tests, including an empty scene |
| R3 | Meshes are uploaded once, with each vertex attribute in its own range of one GPU-only buffer, and `u32` indices in another. Shaders read vertices by address. | T0 tests of the layout. T1 tests render with them. |
| R4 | Textures are uploaded with full mip chains, made on the CPU: <br>• sRGB images are filtered in linear light, as `Rgba8Srgb`; <br>• linear images are uploaded as `Rgba8Unorm`; <br>• 16-bit images become `Rgba16Float`, in linear light, so 16-bit sRGB images are decoded on the CPU; <br>• images that masked materials read opacity from keep their coverage at the threshold in every mip. | T0 tests and property tests of mip sizes, filtering and coverage. A T1 test samples each mip. |
| R5 | Materials are packed into a GPU table that keeps every `UsdPreviewSurface` input the renderer shades: <br>• its constant; <br>• its texture's heap index; <br>• its sampler's heap index; <br>• its channel, UV set, scale, bias and UV transform. <br><br>Samplers are shared between textures that use the same one. | T0 tests of packing. T1 tests render with them. |
| R6 | Residency can be built on any thread, and its uploads are acquired by the first frame that draws it | A T1 test builds it on another thread |
| R7 | The scene technique is a technique file in `assets/techniques/scene.toml`, with programs in `assets/shaders/`. Its depth prepass draws opaque and masked instances. Its forward pass shades them with the depth test `GreaterOrEqual` and depth writes off, then blended instances back to front. Its tone mapping pass writes the output. | The technique loads, and T1 tests render with it |
| R8 | The forward pass shades `UsdPreviewSurface`: <br>• Lambertian diffuse; <br>• GGX specular with height-correlated Smith visibility and Schlick's Fresnel; <br>• F0 from `ior`, or `specularColor` in the specular workflow; <br>• metallic, emissive and occlusion; <br>• normal maps, in tangent space, on meshes with tangents; <br>• opacity, with `opacityThreshold`. | T1 tests compare texels with a CPU reference of the same shading, within 2/255 after tone mapping |
| R9 | Lights are directional, point and spot, in photometric units, with `KHR_lights_punctual`'s range falloff and cone attenuation. Ambient light is a sky colour and a ground colour, blended by the normal, and attenuated by occlusion. | T1 tests of each kind of light, against the reference |
| R10 | Double-sided materials are lit from the side that's seen. Instances whose transforms mirror are drawn with their winding flipped. | T1 tests |
| R11 | Exposure is an EV100, metered from the scene's lights when it loads and changed by the viewer's keys, with the camera's `exposure` added as compensation in stops. The forward pass scales its output by 2^`exposure` / (1.2 × 2^EV100). Tone mapping is Khronos PBR Neutral by default, or AgX, into the output's format. | T0 tests of metering, including a 100,000 lux sun metering EV100 15.3, and of both tone curves against their reference values. T1 tests through the reference, with each tone mapper. |
| R12 | The snapshot is built from a scene model by the application, with instances' world transforms, mirroring, lights' world positions and directions, and a default light when the scene has none | T0 tests of the builder |
| R13 | `--scene PATH` imports the file on a worker thread, logs its report, and shows the scene when it's resident. Until then frames show the background. An import that fails ends the run with its error. | T0 tests of the options. Smoke runs with a fixture scene. |
| R14 | The viewer's camera is the file's first camera, or the framing camera. Keys cycle cameras and frame the scene. Dragging orbits, pans and dollies. With the right button held, the mouse looks and WASD flies. | T0 tests of the controller, from events to camera transforms |
| R15 | Drawing a frame of Sponza takes under 2 ms of GPU time at 1920×1080, and recording it under 0.25 ms of CPU time, on the RTX 4090 | The frame graph's pass timings, logged by the viewer, and a recording benchmark |

## Architecture

A new crate, `clockwork-renderer` (`crates/renderer`), depends on `clockwork-rhi`, `clockwork-frame-graph`, `clockwork-types`, `glam` and `bytemuck`. The application gains:
- the interim snapshot builder;
- the loading thread;
- the viewer's controls.

These depend on `clockwork-import`, `clockwork-scene` and `clockwork-renderer`.

```mermaid
flowchart LR
    subgraph app["Application (clockwork)"]
        load["Loading thread:<br/>import, then build residency"]
        builder["Snapshot builder<br/>(interim, ADR 0007)"]
        controls["Viewer controls<br/>(interim, until 0007-input)"]
    end
    import["clockwork-import"]
    scene["clockwork-scene"]
    renderer["clockwork-renderer<br/>residency, snapshot, recorders"]
    graph["clockwork-frame-graph"]
    rhi["clockwork-rhi"]

    load --> import
    load --> renderer
    builder --> scene
    builder --> renderer
    controls --> renderer
    renderer --> graph
    renderer --> rhi
    graph --> rhi
```

The renderer's input is in two parts, which follow how often they change:

- **`RenderAssets`, the residency:** meshes, textures, samplers and materials, each uploaded once and named by a typed ID. A `RenderAssetsBuilder` builds it: assets are added to it through descriptions the renderer defines, such as `MeshData`, which borrow the caller's arrays. So the renderer doesn't depend on the scene model. The plain value types inside those descriptions, such as samplers, colour spaces, light kinds and lenses, are `clockwork-types`', which the scene model shares (ADR 0008), so the builder copies them as they are. Its `finish` uploads the material table, if any material was added, and gives the `RenderAssets`, so no material can be added to assets frames draw from.
- **`RenderSnapshot`, per frame:** the camera, the instances, the lights and the ambient light. It names assets by ID.

Each frame:

1. **The application** updates the camera from the controls, and builds the snapshot. Its instances and lights were built once at load, and are copied.
2. **`SceneFrame::prepare`** turns the snapshot into what the passes read:
   - It writes the frame's constants, the instances and the lights into the transient frame, by address.
   - It sorts opaque and masked draws by render state, then by mesh.
   - It sorts blended draws back to front by their bounds' centres.
3. **`FrameGraph::execute`** runs the scene technique, with the scene's recorders and the prepared frame as their data. On the first frame after loading, it's given the residency's `Upload`s to acquire.

### The technique

`assets/techniques/scene.toml`, in design 0003's format:

```toml
# A scene: a depth prepass, forward UsdPreviewSurface shading into an HDR
# target, and tone mapping to the output (design 0005).

[programs.depth]
source = "scene.slang"
vertex = "depthVertex"
fragment = "depthFragment"

[programs.depth-masked]
source = "scene.slang"
vertex = "depthMaskedVertex"
fragment = "depthMaskedFragment"

[programs.forward]
source = "scene.slang"
vertex = "forwardVertex"
fragment = "forwardFragment"

[programs.background]
source = "scene.slang"
vertex = "backgroundVertex"
fragment = "backgroundFragment"

[programs.tonemap]
source = "tonemap.slang"
vertex = "fullscreenVertex"
fragment = "tonemapFragment"

[samplers.nearest]
filter = "nearest"
address = "clamp-to-edge"

[textures.depth]
format = "depth32-float"
size = "output"

[textures.hdr]
format = "rgba16-float"
size = "output"

[[passes]]
name = "depth"
kind = "raster"
recorder = "depth"
depth = { texture = "depth", load = { clear = 0.0 } }

[[passes]]
name = "forward"
kind = "raster"
recorder = "forward"
colour = [{ texture = "hdr", load = { clear = [0.0, 0.0, 0.0, 1.0] } }]
depth = { texture = "depth", load = "keep" }

[[passes]]
name = "tonemap"
kind = "fullscreen"
program = "tonemap"
bindings = [
  { texture = "hdr", access = "fragment-shader-sampled-read" },
  { sampler = "nearest" },
]
colour = [{ texture = "output", load = "discard" }]
```

The forward pass's clear colour is replaced by the snapshot's background. The recorder draws a fullscreen triangle at depth 0 first, since the technique's clear value is fixed. This is equivalent, and keeps the background in the snapshot. The depth prepass is worth having because shading is the forward pass's whole cost. With the prepass, each pixel is shaded once, whatever order opaque instances are drawn in.

**Depth.** The prepass clears to 0 and tests `Greater`, as reverse-Z requires. The forward pass tests `GreaterOrEqual` with writes off, so it shades only the surface the prepass kept:
- **Opaque instances** use the `depth` program, whose fragment stage is empty.
- **Masked instances** use `depth-masked`, which samples opacity and discards below the threshold. The forward pass repeats the test, so its result matches.
- **Both passes' vertex shaders** call one function that computes the position, marked `precise`, so the prepass and the forward pass compute the same depth.

**Blended instances** are drawn last in the forward pass, back to front, testing `GreaterOrEqual` against the opaque depth without writing. They're blended as `SourceAlpha, OneMinusSourceAlpha`. They aren't in the prepass.

### Shading

`assets/shaders/scene.slang` and its modules, `surface.slang` (`UsdPreviewSurface`), `lights.slang` and `tonemap.slang`, implement R8 to R11:

- **Inputs.** Each `UsdPreviewSurface` input is its constant, or its texture sampled as described below:
  1. The UV set's coordinates are transformed by the input's `UvTransform`.
  2. The texture is sampled with the input's sampler.
  3. The input's channel is selected.
  4. The scale and bias are applied, as `UsdUVTexture` does.

  Vertex colours multiply `diffuseColor` and `opacity`, as glTF defines.
- **Normals.**
  - The normal map is read in tangent space, with the tangent frame from the vertex tangent and its sign.
  - A mesh without tangents is shaded without its material's normal map, using the interpolated vertex normal. Design 0004 imports a normal-mapped submesh without tangents when it lacks the UV set to generate them from, and reports it, so the material, which other meshes may share, keeps its normal map for them.
  - The normal is transformed by the instance's normal matrix, the inverse transpose of its world transform, which `prepare` computes.
  - For a double-sided material seen from behind, the normal is flipped.
- **The BRDF.**
  - Lambertian diffuse.
  - GGX specular, with α = roughness², height-correlated Smith visibility and Schlick's Fresnel.
  - In the metallic workflow, F0 is ((ior − 1)/(ior + 1))², mixed towards `diffuseColor` by metallic, and diffuse is scaled by 1 − metallic.
  - In the specular workflow, F0 is `specularColor`.
  - Emissive is added.
- **Lights** are in photometric units, so a surface's outgoing radiance is in nits:
  - **Directional:** illuminance in lux.
  - **Point and spot:** intensity in candela, divided by the squared distance. Range falloff follows `KHR_lights_punctual`'s recommended window.
  - **Spot:** the cone attenuation uses the smoothed interpolation between the inner and outer angles that `KHR_lights_punctual` gives.
  - **No lights:** a scene with none gets a default directional light of 3 lux, from 50° above the horizon, which the builder adds and reports.
- **Ambient light** is a uniform sky radiance above and ground radiance below. Diffuse uses the hemisphere's irradiance for the normal. Specular uses the radiance in the reflected direction, scaled by Karis' analytic approximation of the split-sum term. Both are scaled by occlusion. The default sky is 0.3 nits of pale blue and the ground 0.1 nits of grey, chosen to show materials without lights, and set in the snapshot.
- **Exposure** is an EV100, the exposure value at ISO 100 that a camera would use, as Unreal, Unity HDRP and Frostbite express it, since the lights are physical.
  - The forward pass multiplies its output by 2^`exposure` / (1.2 × 2^EV100), the standard output-saturation scale, with the camera's `exposure` as compensation in stops, as `UsdGeomCamera` defines it. So the HDR target is pre-exposed and tone mapping needs no per-frame input.
  - It then clamps its output to [0, 65504], the largest finite half-float. An exposure that doesn't suit the scene, such as the sun's specular highlight at EV100 0, would otherwise store infinities, which tone mapping turns into NaNs. Clamped, such pixels tone map to white.
  - **Metering.** When a scene arrives, the viewer meters it with `metered_ev100`, a pure function in `crates/renderer/src/exposure.rs`, as an incident-light meter would: EV100 = log₂(E × 100 / 250), where E is the illuminance the scene's lights and ambient light give. Each directional light adds its illuminance. Each point and spot light adds its intensity over the squared distance from it to the bounds' centre, or the bounds' radius if that's larger, so a light inside the scene isn't infinitely bright. Ambient light adds π times the sky's luminance. A 100,000 lux sun meters EV100 15.3, close to the "sunny 16" rule, and the default light and ambient light about EV100 0.7. Under one directional light alone, a white Lambertian surface facing it is about 0.66 before tone mapping, whatever the light's illuminance.
  - **The keys** change the EV100 by half a stop from there. Automatic exposure, from a luminance histogram computed in the frame graph, is `0009-pbr`'s, once bloom and image-based lighting make the scene's brightness vary.
- **Tone mapping** is Khronos PBR Neutral by default, or AgX, switched with a key. The output is linear, and the swapchain's sRGB format encodes it.
  - **PBR Neutral** keeps base colours close to their authored values under neutral light, which suits a viewer of materials, and matches the Khronos glTF Sample Viewer's.
  - **AgX** is Sobotka's, as Blender uses it, with its "Base" look, through the published polynomial fit of its log curve. It handles bright, saturated light, such as emissives and the sun, with a film-like path to white, but changes authored colours more.
  - Each is one function in `tonemap.slang`, with its own fragment entry point. A fullscreen pass's program is fixed in its technique file, so AgX's is `assets/techniques/scene-agx.toml`, which differs from `scene.toml` only in its tone mapping pass's program. The key loads the other technique and installs it with `set_technique`, which costs a pause as long as loading at start-up. `TODO.md` tracks letting technique files share passes, so that variants don't repeat them.

**The CPU reference** (`crates/renderer/src/reference.rs`, for tests) implements the same inputs, BRDF, lights, exposure and tone curve in Rust. The T1 tests render scenes whose pixels can be predicted. Each is a quad facing the camera, filling the frame or a known part of it, with one material and one light. The tests compare each checked texel with the reference at that texel's normal, view and light directions. The reference is tested itself against closed forms:
- white furnace energy bounds;
- Lambert's 1/π;
- both tone curves' published values.

### GPU data

Every structure shaders read is laid out the same in Rust, with `#[repr(C)]` and `bytemuck::Pod`, and in Slang. Each has a size assertion beside it, as the triangle's `Vertex` does:

- **Push data, per draw, 32 bytes:** the addresses of the frame's constants, the instance, the mesh and the material.
- **`FrameConstants`:**
  - the view and projection matrices, and their product;
  - the camera's world position;
  - the exposure's scale, 2^`exposure` / (1.2 × 2^EV100);
  - the ambient sky and ground radiance;
  - the background colour;
  - the light count, and the lights' address.
- **`GpuInstance`:**
  - the world transform;
  - the normal matrix, as three `float4` columns;
  - flags: mirrored, double-sided.
- **`GpuMesh`:** the addresses of its positions, normals, tangents, UV sets 0 and 1, and colours, with 0 for an attribute the mesh doesn't have. It's at the start of the mesh's vertex buffer, so a draw reaches the whole mesh through the buffer's address. The forward shader skips the material's normal map when the tangents' address is 0.
- **`GpuMaterial`:**
  - for each input, its constant, texture index, sampler index, channel, UV set, scale, bias and UV transform, as the two rows of its matrix;
  - then `opacityThreshold`, `ior`, the workflow and the alpha mode.

  An input with no texture has texture index `u32::MAX`, which the shader checks.
- **`GpuLight`:**
  - its kind;
  - its colour times its intensity or illuminance;
  - its world position and direction;
  - its range;
  - its cones' cosines, scale and offset, precomputed as `KHR_lights_punctual` suggests.

Vertex attributes are tightly packed arrays of `float` components: three for positions and normals, four for tangents and colours, two for UVs. Shaders read them through `float*` addresses with an index, so no vector alignment rules apply.

### Textures and mips

`RenderAssetsBuilder::add_texture` makes a full mip chain on the CPU before uploading. It's a pure function, `mips::generate`, in `crates/renderer/src/mips.rs`:

- **Sizes.** Each level halves each dimension, rounding down, to 1×1.
- **Filtering.** A 2×2 box filter, which covers the edge row or column for odd sizes. sRGB images are decoded to linear light, filtered, and encoded again, so a black and white checker becomes mid-grey (188/255) rather than dark (128/255). Each level is filtered from the level above before it's rounded to its format, so rounding doesn't build up down the chain. Where an image's alpha is opacity, colour is weighted by it, as if premultiplied, so transparent texels' colour doesn't bleed into the edges of opaque ones. Only the caller knows whether it is, since a material can read any channel of any image, so `ImageData` says, as an `AlphaContent`: `Opacity`, or `Data`, whose channels are filtered apart.
- **Memory.** The image's pixels are read as the second level is filtered, rather than decoded whole, so only the second level is held in linear values: 4 bytes for each of the image's pixels, beside the levels themselves.
- **Coverage.** For an image whose alpha a masked material compares with a threshold, each level's alpha is scaled so the fraction of texels above the threshold matches level 0's. That's Castaño's method, found by bisection on the scale. Matching level 0, rather than the level above, keeps errors from building up down the chain. Without it, masked foliage such as Sponza's thins out with distance. `ImageData`'s `AlphaContent::Mask` gives the threshold, and its alpha is filtered as opacity.
- **Samplers without mips.** glTF's `NEAREST` and `LINEAR` minification filters read only the first mip. The RHI's samplers sample every mip, so a material input whose sampler disables mips reads its texture through a sampled view of the first mip alone, rather than through a level of detail clamp.
- **16-bit images** become `Rgba16Float` before filtering. `Rgba16Float` has no sRGB variant, so a 16-bit image in sRGB is decoded to linear light first, and sampled as linear.

The CPU is chosen over compute passes for now:
- It's a pure function, tested at T0.
- It runs on the loading thread.
- sRGB formats can't be storage images, which a compute path would have to work around.

Its cost is measured in the `prepare_textures` benchmark. A compute path through the frame graph, whose repeated passes per mip were designed for exactly this, is the remedy if loading is too slow. This answers 0004's open question on mips.

### Loading and residency

`--scene PATH` starts a loading thread, which:

1. **Imports the file** with `clockwork_import::import_file`, and logs its report.
2. **Builds the residency.** The interim builder (`src/scene_view.rs`) adds every image, sampler, mesh and material the scene uses to a `RenderAssetsBuilder`, and finishes it. Each `Uploader` flush is at most 64 MiB, to bound staging memory. Two things the builder matches to how the scene's materials read their textures, which `add_material` can't check, since a texture can be shared:
   - **Each image's `AlphaContent`.** An image a masked material reads opacity from is a `Mask` at that material's threshold, the first's if several masked materials read it. One only blended materials read opacity from is `Opacity`, and any other is `Data`.
   - **UV sets.** Meshes have UV sets 0 and 1 on the GPU, and `add_material` panics on an input reading another. Such an input reads its constant instead, and is reported, as the importer reports a texture read at a UV set a submesh lacks.
3. **Builds the static instances and lights** from the scene's hierarchy, with their world transforms.
4. **Sends** the `RenderAssets`, their `Upload`s, the instances, lights and cameras, and the scene's bounds to the main thread through a channel.

The main thread renders the scene technique from the first frame. Until the scene arrives, the snapshot has no instances, so frames show the background. When it arrives:
- the next frame acquires its uploads;
- the framing camera, or the file's first camera, is set up;
- drawing begins.

An import that fails is sent as an error, and the application exits with it.

Without `--scene`, the application loads a default scene, BoxTextured from the Khronos glTF samples, which is checked in at `assets/scenes/BoxTextured/`, with the licence and attribution its sample's README gives. The application's triangle, `src/triangle.rs`, is removed. `assets/techniques/triangle.toml` and `assets/shaders/triangle.slang` stay, since the frame graph's tests use them.

### The viewer's controls

`src/viewer.rs` holds `ViewerControls`, a pure state machine. It takes `ControlEvent`s and a frame's duration, and gives the camera's world transform and the active camera. `src/main.rs` translates `winit`'s keyboard and mouse events into `ControlEvent`s, and is the only code that names `winit` (`ARCHITECTURE.md`, "Dependency rules").

| Input | Effect |
|---|---|
| Left drag | Orbit around the target, with pitch limited to ±89° |
| Middle drag, or Shift and left drag | Pan the target in the view plane |
| Wheel | Dolly towards or away from the target, by 10% of the distance a notch |
| Right button held, mouse | Look around the camera's position |
| Right button held, W A S D, Q E | Fly forward, left, back, right, down, up, at the scene's radius a second, ×4 with Shift |
| F | Frame the scene |
| C | Next camera: the file's cameras in order, then the free camera |
| `=` or `+`, and `-`, on the main keys or the numpad | Brighter or darker by half a stop, lowering or raising the EV100. The controller matches physical keys, so Shift isn't needed for `+`. |
| T | Switch tone mapping between PBR Neutral and AgX |

Moving while a file's camera is active switches to the free camera, starting from where the file's camera was. These controls are interim: `0007-input` replaces the event translation, and its camera controllers replace `ViewerControls`.

### The render snapshot

```rust
/// What to draw in one frame (ADR 0007): built by the application from a
/// scene model until the ECS exists, then by extraction.
#[derive(Debug, Clone, Default)]
pub struct RenderSnapshot {
    pub camera: CameraView,
    pub instances: Vec<Instance>,
    pub lights: Vec<Light>,
    pub ambient: AmbientLight,
    pub background: Vec3,
    /// The exposure, in EV100, before the camera's compensation.
    pub ev100: f32,
}

/// A camera: its world transform, and its lens as `UsdGeomCamera`
/// describes it.
pub struct CameraView { pub transform: Mat4, pub lens: Lens }

/// A mesh drawn with a material at a world transform.
pub struct Instance {
    pub mesh: MeshId,
    pub material: MaterialId,
    pub transform: Mat4,
    pub double_sided: bool,
}

/// A punctual light, pointing down its transform's -Z.
pub struct Light { pub kind: LightKind, pub colour: Vec3, pub transform: Mat4 }

/// Radiance from the sky above and the ground below, linear RGB, in nits.
pub struct AmbientLight { pub sky: Vec3, pub ground: Vec3 }
```

`Lens` is `clockwork_types::Lens`, the `UsdGeomCamera` parameters, which 0004's `Camera` also holds (ADR 0008). `Light` holds a `clockwork_types::LightKind`, with its intensity in photometric units, a colour and a world transform. The renderer derives `Instance`'s mirroring from the transform's determinant, and whether it's blended or masked from its material, so the builder needn't. Every type is plain data, `Send` and `Sync`, which extraction can produce later.

### Ownership and lifetimes

- **`RenderAssets` owns every buffer, texture and sampler its builder creates.** It destroys them when it's dropped, and so does a `RenderAssetsBuilder` dropped before it's finished, through the RHI's deferred destruction, so frames in flight finish with them. It holds the `GpuResources` it created them with, as `Triangle` does.
- **The snapshot borrows nothing.** It names assets by ID, and `prepare` panics on an ID that the `RenderAssets` didn't issue, since that's a bug in the builder.
- **The application owns one `SceneFrame`,** and one set of its recorders, for the whole run. It's the recorders' data. `prepare` copies into it what each draw needs from the `RenderAssets`, such as addresses and index counts, so it borrows nothing, and its `Vec`s keep their capacity from frame to frame. The transient addresses it holds are valid until that frame's transient frame ends, as design 0002's transient memory requires, and `prepare` replaces them each frame before `execute`.
- **The loading thread owns what it builds** until it sends it. If the application exits first, the thread's channel closes, it stops, and what it built is dropped, destroying its resources.

### Threading

- `RenderAssetsBuilder` and `RenderAssets` are `Send`, so the assets are built and finished on the loading thread and moved to the main thread. Building them calls `GpuResources` and `Uploader` from that thread, which design 0002 allows.
- `RenderSnapshot` and `SceneFrame` are `Send` and `Sync`. The recorders read `SceneFrame` from the frame graph's workers, as `Recorders<D>` requires.
- Mip generation runs on the loading thread, one texture after another. Parallel generation waits until it's measured to need it, as 0004's parallel decoding does.

## API

```rust
/// The GPU's copies of a scene's meshes, textures, samplers and materials,
/// built by a `RenderAssetsBuilder`.
pub struct RenderAssets { /* ... */ }

/// Builds a `RenderAssets`. It destroys what it created if it's dropped
/// before it's finished.
pub struct RenderAssetsBuilder { /* ... */ }

impl RenderAssetsBuilder {
    /// No assets, to be created on `resources`.
    pub fn new(resources: Arc<dyn GpuResources>) -> Self;

    /// Uploads an image as a texture with a full mip chain, in its colour
    /// space, preserving alpha coverage if its alpha is an `AlphaContent::Mask`.
    pub fn add_texture(&mut self, image: &ImageData<'_>, uploader: &mut Uploader) -> RhiResult<TextureId>;

    /// A sampler, shared with any earlier one with the same description.
    /// `Sampler` is `clockwork_types::Sampler` (ADR 0008).
    pub fn add_sampler(&mut self, sampler: &Sampler) -> RhiResult<SamplerId>;

    /// Uploads a mesh's vertices and indices.
    pub fn add_mesh(&mut self, mesh: &MeshData<'_>, uploader: &mut Uploader) -> RhiResult<MeshId>;

    /// Adds a material, naming textures and samplers added before.
    pub fn add_material(&mut self, material: &SurfaceMaterial) -> MaterialId;

    /// The assets, with their material table uploaded. Taking the builder
    /// means no material can be added after the table is packed.
    pub fn finish(self, uploader: &mut Uploader) -> RhiResult<RenderAssets>;
}

/// A frame of a scene, prepared for the scene technique's recorders: the
/// sorted draws, each with the addresses, index count and render state it
/// needs, and the address of the frame's constants. It borrows nothing, so
/// the application keeps one, with one set of recorders, from frame to
/// frame, and its lists' allocations are reused.
#[derive(Debug, Default)]
pub struct SceneFrame { /* ... */ }

impl SceneFrame {
    /// Writes the snapshot's constants, instances and lights into
    /// `transient`, and sorts its draws, for an output of `extent`,
    /// replacing the last frame's. The addresses it keeps are valid until
    /// `transient` ends.
    pub fn prepare(
        &mut self,
        assets: &RenderAssets,
        snapshot: &RenderSnapshot,
        transient: &TransientFrame,
        extent: Extent2d,
    ) -> RhiResult<()>;
}

/// The recorders of the scene technique's `depth` and `forward` passes.
pub fn recorders() -> Recorders<SceneFrame>;

/// The technique that draws scenes, in the assets directory.
pub const TECHNIQUE: &str = "techniques/scene.toml";

/// The technique that draws scenes tone mapped with AgX, with the same
/// passes, so the same recorders draw it.
pub const AGX_TECHNIQUE: &str = "techniques/scene-agx.toml";

// In `clockwork-types` (ADR 0008), and re-exported.
impl Lens {
    /// The projection from view space to clip space, with reverse-Z, for
    /// a viewport of `aspect`, width over height.
    pub fn projection(&self, aspect: f32) -> Mat4;
}

/// A camera that frames `bounds` from the front, above and to the right.
pub fn framing_camera(bounds: Option<Aabb>) -> CameraView;
```

`ImageData`, `MeshData` and `SurfaceMaterial` mirror 0004's `Image`, `Submesh` and `Material` with the renderer's IDs in place of the scene's. They borrow arrays rather than owning them, so building residency copies nothing but what it uploads. Inside them, they use `clockwork-types`' `ImageFormat`, `ColorSpace`, `Channel`, `UvTransform` and `Sampler`, as the scene model does. `Aabb`, `Lens`, `Projection`, `LightKind` and `Sampler` are re-exported, so callers name them from `clockwork_renderer`.

Typical use, each frame:

```rust
let snapshot = view.snapshot(&controls);
scene_frame.prepare(&assets, &snapshot, &transient, extent)?;
frame_graph.execute(&Frame { output, imports: &[], uploads: &uploads, transient: &transient },
                    &output_desc, &recorders, &scene_frame, &workers)?;
```

## Error handling

| Failure | Handling |
|---|---|
| Creating a buffer, texture or sampler, or uploading, fails | An `RhiError`, returned from the `RenderAssetsBuilder` method. The loading thread sends it, and the application exits with it. |
| The scene can't be imported | The `ImportError`, sent from the loading thread. The application exits with it. |
| The scene technique doesn't load | A `TechniqueError` at start-up, as the triangle's is |
| A snapshot names an ID the assets didn't issue | A panic in `prepare`: a bug in the builder |
| A material sets an input the renderer doesn't shade, such as `clearcoat` | Logged once per material at `INFO` by the builder, as an expected limitation |
| A transient allocation fails in `prepare` | An `RhiError`, which fails the frame as any other does |

## Performance

| What | Budget | Measured by |
|---|---|---|
| A frame of Sponza at 1920×1080, GPU | 2 ms, on the RTX 4090 | The frame graph's pass timings, which the viewer logs every few seconds at `DEBUG` |
| Recording Sponza's draws, CPU | 0.25 ms on one thread | A `record` benchmark of the forward recorder over 1000 draws with fake resources, as the frame graph's executing benchmark does |
| `prepare`, CPU | 0.1 ms for 1000 instances | The same benchmark |
| Mip generation, CPU | 1 s for Sponza's textures, on the loading thread | A `prepare_textures` benchmark on the fetched samples |
| Allocations per frame | `prepare`'s draw lists, kept from frame to frame | The recording benchmark counts them |

Render state changes cost the most to translate (`TODO.md`, "Meet design 0002's translation budgets"). So draws are sorted by state, and the recorder sets state only when it changes: about four times a frame, for opaque, masked, double-sided and mirrored, rather than once a draw.

## Alternatives considered

- **Deferred shading.** It lights each pixel once, whatever the light count, and is where many renderers end up. But it needs a G-buffer layout before the material model is final, makes blending a second path, and gains nothing with a handful of lights. Rejected for now: `0009-pbr` chooses, with shadows and many lights in view.
- **No depth prepass.** It saves a pass, but overdraw shades hidden surfaces fully, which in Sponza is several times over. Rejected. The prepass is also a pass to time and compare, which suits a showcase.
- **Mips on the GPU, with the frame graph's repeated compute passes.** It's faster for large scenes, and shows the frame graph off. But a one-off load-time graph, the sRGB storage workaround and readback for tests make it more than the milestone needs. Deferred until loading is measured as too slow (see "Textures and mips").
- **The renderer reading the scene model directly.** There'd be no description types to mirror 0004's, but the renderer would depend on `clockwork-scene`, which ADR 0007 rules out, and the ECS would later have to produce scene model types. Rejected.
- **Interleaved vertex buffers with vertex input state.** That's traditional, but the RHI draws with vertex pulling by address, as the triangle does, which needs no vertex input state and handles meshes with different attributes in one program. Rejected.
- **Exposure applied in tone mapping.** It's simpler to reason about, but the fullscreen pass's push data comes from its bindings and constants, which are fixed in the file, so per-frame exposure would need a recorder. Rejected for pre-exposure in the forward pass, which also keeps the HDR target's values in half-float range.
- **AgX as the default tone mapping.** AgX handles bright saturated light better, but changes base colours more than PBR Neutral, which was designed for viewing glTF materials, so the viewer would disagree with the reference viewers. Rejected as the default, and offered as a choice. `0009-pbr` may revisit the default once bloom and image-based lighting arrive.
- **ACES tone mapping.** It shifts hues and desaturates highlights. Rejected.
- **Exposure in stops relative to 1.** That's simpler, but physical lights then need tens of stops of adjustment, a sun about 15. EV100 is the unit photographers and other engines use, and metering it from photometric lights gives a good first view. Rejected.
- **Choosing the tone mapper per frame, in one technique.** A fullscreen pass's push data comes from its bindings and its technique's constants, so it can't carry a per-frame choice, and a raster pass with a recorder would repeat what the graph's fullscreen pass does. Rejected for two technique files, until techniques can share passes.

## Test plan

- **T0 unit:**
  - Projections: near and far depths, infinite far, field of view and orthographic height, offsets, and fitting to the viewport (R1).
  - The framing camera (R2).
  - Mesh layout (R3).
  - Mip sizes, sRGB filtering of a checker, and 16-bit conversion, including a 16-bit sRGB image decoded to linear light (R4).
  - Material packing, for each input and alpha mode (R5).
  - Both tone curves against their reference values, and at 65504, the forward pass's clamp, where each is finite and white (R11).
  - `metered_ev100`: a 100,000 lux sun meters 15.3, the default light and ambient light about 0.7, a directional light alone puts a white surface at 0.66, a point light inside the bounds is measured at the bounds' radius, and lights add (R11).
  - The snapshot builder: world transforms, mirroring, lights' directions, and the default light (R12).
  - Options: `--scene` (R13).
  - The controller: each control, from events to transforms, and switching from a file's camera (R14).
  - The CPU reference against its closed forms.
- **T0 property:**
  - Mip chains end at 1×1. Each level's colour is the box filter of the level above, and so is its alpha, unless coverage is preserved, when coverage at the threshold stays within one texel of level 0's (R4).
  - Projected depths are in [0, 1] and decrease with distance (R1).
- **T1** (in `gpu_tests`, rendering offscreen at 64×64, with validation, including synchronization validation, required):
  - **`each_mip_is_sampled`:** a texture's mips are sampled at explicit levels, against `mips::generate` (R4).
  - **`assets_built_on_another_thread_render`** (R6).
  - **`lit_quad_matches_reference`:** for each light kind, in each workflow, against the reference (R7, R8, R9, R11).
  - **`textures_are_sampled_in_their_colour_spaces`:** sRGB and linear inputs, channels, scale, bias and UV transforms (R5, R8).
  - **`normal_maps_tilt_shading`:** a flat map matches no map, a tilted map matches the reference, and a mesh without tangents ignores the tilted map (R8).
  - **`nearest_surface_wins_with_reverse_z`:** two quads, drawn far one last (R1, R7).
  - **`masked_materials_discard`** and **`blended_materials_blend_over_opaque`** (R7, R8).
  - **`double_sided_and_mirrored_instances_face_the_camera`** (R10).
- **Smoke runs:**
  - Every window system's smoke run also runs with `--scene` on a fixture from `crates/import/testdata/`: `quad.gltf`, a textured mesh with a light and a camera (R13). Normal mapping is covered by the shading tests.
  - With `--fail-on-warnings`, as now.
- **Samples:** with `--samples --gpu`, `sample_gpu_tests` renders DamagedHelmet, Sponza, NormalTangentMirrorTest, AlphaBlendModeTest and TextureTransformTest offscreen. It fails on any validation message, and writes PNGs to `target/samples/renders/` for review by eye. They aren't golden images: their pixels differ between GPUs, and the reference tests cover correctness.
- **T2 bench:** `record` and `prepare_textures` (R15).

## Implementation slices

Each slice is a stack of small PRs, as `CLAUDE.md` describes. They start once 0004's `import-scene` is merged, since the builder converts its types. The viewer needs `import-gltf-materials`.

| Branch | Contents | Requirements |
|---|---|---|
| `design/scene-rendering` | This design (this branch) | |
| `render-cameras` | `clockwork-renderer`: `Lens`, projections and the framing camera. Then `clockwork-types` (ADR 0008), with `Lens` and `Projection` moved into it from the renderer and `Aabb` from the scene model, before the framing camera uses it | R1, R2 |
| `render-assets` | First, the scene model's light, image and sampler value types moved into `clockwork-types` (ADR 0008). Then `RenderAssets`: mesh layout and upload, `mips::generate` with coverage, textures, samplers, material packing and the table; the T1 mip test | R3, R4, R5, R6 |
| `render-technique` | The snapshot types, `SceneFrame::prepare`, the GPU structures, `scene.toml` and `scene-agx.toml`, `scene.slang` and its modules, the recorders, `metered_ev100`, the CPU reference, and the T1 shading tests; the `record` benchmark | R7, R8, R9, R10, R11, R15 |
| `render-viewer` | The application: `--scene`, the loading thread, the snapshot builder, metering, `ViewerControls` and their `winit` translation, exposure and tone mapping keys, timings in the log, and smoke runs with a scene; BoxTextured as the default scene, and the triangle removed | R12, R13, R14 |
| `render-samples` | `sample_gpu_tests`, and the `prepare_textures` benchmark | R4, R15 |

## Risks

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| A Rust structure's layout differs from its Slang declaration | Medium | Garbage on screen, or a T1 failure that's hard to read | Size assertions on both sides, structures of `float4`s and scalars only, and T1 tests that check every field reaches the shader. Checking layouts against `slangc`'s reflection, as the frame graph does for graph passes, is the remedy if one slips through. |
| The prepass and forward pass disagree on depth, so `GreaterOrEqual` drops pixels | Low | Speckled surfaces | One `precise` position function for both. `nearest_surface_wins_with_reverse_z` and the samples' renders. |
| Lavapipe is too slow for the T1 tests in CI | Low | Slow CI | The tests render 64×64 frames with a few draws |
| CPU mips make loading Sponza slow | Medium | A slow start | The `prepare_textures` benchmark, then a compute path |
| Metered exposure makes some scenes too dark or too bright | Medium | A poor first view | Metering from the lights, and exposure keys. Automatic exposure is `0009-pbr`'s. |
| Draw counts grow past what CPU recording handles | Low, for the milestone | Slow frames for large scenes | The `record` benchmark. Culling and indirect draws come with the scenes that need them. |

## Open questions

None.

## Resolved in review

| Question | Resolution |
|---|---|
| Exposure: fixed, metered, or automatic | An EV100, metered from the scene's lights when it loads and changed with the keys, with the camera's `exposure` as compensation. Automatic exposure is `0009-pbr`'s (see "Shading"). |
| Tone mapping: PBR Neutral or AgX | Both. PBR Neutral is the default, since it matches the reference viewers' colours, and AgX is a second technique, switched with a key (see "Shading" and "Alternatives considered") |
| The triangle: kept, or replaced by a default scene | Replaced. BoxTextured is checked in as the default scene, and `render-viewer` removes the application's triangle (see "Loading and residency") |

## As built

Filled in at close-out.

## Revision history

| Date | Change |
|---|---|
| 2026-12-04 | Proposed |
| 2026-12-04 | Accepted, with its open questions resolved. Exposure is an EV100, metered from the scene's lights by `metered_ev100` and changed with the keys, rather than stops relative to 1, with the camera's `exposure` as compensation, and the snapshot carries it. Tone mapping is PBR Neutral by default, or AgX through a second technique, `scene-agx.toml`, switched with T. BoxTextured is checked in as the default scene, and the application's triangle is removed ("Goals", "Requirements", "Shading", "GPU data", "Loading and residency", "The viewer's controls", "The render snapshot", "Alternatives considered", "Test plan", "Implementation slices", "Risks", "Open questions", "Resolved in review") |
| 2026-12-06 | Revised during `render-cameras`, filling in what R1 left open. A camera with a fixed aspect keeps its whole aperture in view, extended in whichever direction the viewport has room to spare, rather than stretched to the viewport. An orthographic camera with an infinite far plane, which neither glTF nor USD produces, is given `UsdGeomCamera`'s default far plane, 1,000,000 m, since an orthographic projection maps distance to depth linearly. |
| 2026-12-07 | Revised during `render-cameras`, for ADR 0008: plain value types the renderer and the scene model both use are shared in `clockwork-types`, rather than mirrored. `Aabb`, `Lens` and `Projection` move there first, before `framing_camera` uses them. The scene model's light, image and sampler types follow, before `render-assets`. `add_sampler` takes `clockwork_types::Sampler` in place of `SamplerData`, and `Light` holds a `LightKind`. `ImageData`, `MeshData`, `SurfaceMaterial` and the snapshot's types stay the renderer's own, since they carry its IDs and borrow arrays ("Architecture", "The render snapshot", "API", "Implementation slices"). |
| 2026-12-07 | Revised during `render-cameras`, after review: R2's framing camera keeps the whole bounding sphere in view for a viewport at least as wide as it's tall, rather than for any viewport. `framing_camera` takes no aspect, as "API" gives it, so it fits the sphere to the vertical field of view, which is the narrower one for such a viewport. A portrait viewport clips the sphere's sides. If that matters, the viewer can pass the aspect and fit the narrower field instead. |
| 2026-12-07 | Revised during `render-assets`, filling in what "GPU data" and "Textures and mips" left open. A mesh's `GpuMesh` is at the start of its vertex buffer, rather than in a table of its own. A material input whose sampler disables mips, as glTF's `NEAREST` and `LINEAR` minification filters do, reads its texture through a view of the first mip alone, since the RHI's samplers have no level of detail clamp, which ADR 0008 expected. Each input's UV transform is packed as the two rows of its matrix. `SurfaceMaterial` leaves out `clearcoat`, which the renderer doesn't shade, and its alpha mode is masked with a threshold, blended with an opacity below 1 or from a texture, and opaque otherwise. `ImageData` carries the threshold of a masked material that reads its alpha, at which `add_texture` preserves coverage ("GPU data", "Textures and mips") |
| 2026-12-08 | Revised during `render-assets`, after review: each mip level is filtered from the level above before it's rounded, so 8-bit rounding doesn't build up down the chain, and where an image's alpha is opacity, colour is weighted by it, so transparent texels' colour doesn't bleed into opaque ones. `ImageData` says whether it is, as an `AlphaContent`, since alpha can be data such as a height map. The image's pixels are read as they're filtered, rather than decoded whole ("Textures and mips"). |
| 2026-12-15 | Revised during `render-assets`, after review: `RenderAssets` is built by a `RenderAssetsBuilder`, whose `finish` takes the builder and gives the `RenderAssets`, rather than being a method called once on `RenderAssets` itself. Adding a material after the table is packed, or packing it twice, is then a compile error rather than a panic, and `prepare` is only given assets whose material table is uploaded. A builder dropped before it's finished, such as when an upload fails, destroys what it created ("Architecture", "Ownership and lifetimes", "Threading", "API"). |
| 2026-12-16 | Revised during `render-assets`, after review: the interim builder chooses each image's `AlphaContent` from how the scene's masked and blended materials read it, and gives an input reading a UV set past 1 its constant, reported, since `add_material` panics on it and can't check either, a texture being shareable. `finish` uploads a material table only if a material was added ("Architecture", "Loading and residency") |
| 2026-12-16 | Revised during `render-technique`, filling in what "The render snapshot" and "Shading" left open. `Light` is a `LightKind`, a linear RGB colour and a world transform, pointing down its -Z, and `AmbientLight` is the sky's and the ground's radiance, linear RGB in nits. The default sky's pale blue is (0.8, 0.9, 1.0), scaled so its luminance, by Rec. 709's weights, is 0.3 nits, and the ground is 0.1 nits in every channel. A snapshot's default background is black and its default EV100 is 0 ("The render snapshot", "Shading") |
| 2026-12-16 | Revised during `render-technique`, filling in what metering left open. `metered_ev100` takes the lights, the ambient light and the scene's bounds, if any. Each light's illuminance counts by its colour's luminance, by Rec. 709's weights, so a coloured light meters as bright as it looks. A point or spot light is measured at a metre when there are no bounds, or they're a single point. A scene with no light at all meters EV100 0, rather than an infinite exposure. The exposure scale is `exposure_scale`, which `prepare` and the viewer share ("Shading") |
| 2026-12-16 | Revised during `render-technique`, after review: `metered_ev100` sums illuminance in `f64`, so lights at the centre of tiny bounds, whose squared distance underflows an `f32`, meter a high EV100 rather than overflowing to the 0 of an unlit scene. It still ignores a point or spot light's range and a spot's cone, which `TODO.md` tracks ("Shading") |
| 2026-12-16 | Revised during `render-technique`, filling in what "GPU data" left open. The push data is `DrawPushData`. `GpuInstance`'s normal matrix is the cofactor matrix of the transform's linear part, signed so mirrored instances' normals point outwards: the inverse transpose up to a positive scale, which the shaders normalize away, but with no division, so a transform that flattens a mesh keeps its plane's normals rather than becoming infinite. `GpuLight` holds the inverse of its range, 0 for none, rather than the range, and a point or directional light has cone scale 0 and offset 1, so the shaders apply the range window and cone attenuation to every light without a special case or an infinity. `FrameConstants` holds the camera as a homogeneous eye, its position with w 1 for a perspective camera, or the direction it looks from with w 0 for an orthographic one, so the shaders find the direction to the viewer for either projection. Matrices are column-major, as `glam` stores them ("GPU data") |
| 2026-12-16 | Revised during `render-technique`, filling in what "Shading" left open, with the CPU reference. Lambertian diffuse is weighted by 1 − E, where E is the specular lobe's albedo by Karis' approximation, clamped to [0, 1], for direct and ambient light alike, so diffuse and specular together stay within 3% of the white furnace's bound. Weighting by 1 − F(v·h) instead let a smooth dielectric seen at a grazing angle reflect 22% more than it received. Roughness is clamped to at least 0.045, as Filament does, and a point or spot light's squared distance to at least 10⁻⁴ m². Specular ambient light is the sky's radiance if the reflected direction points up, and the ground's otherwise ("Shading") |
| 2026-12-16 | Revised during `render-technique`, filling in what "The technique" left open. The frame graph's raster programs need a fragment stage, so the opaque prepass's `depth` program has an empty `depthFragment`, and its `depthVertex` writes only the position, since an output nothing reads is a validation warning. The masked prepass has its own vertex entry point, which writes the UVs and vertex alpha its fragment shader reads. Both, and `forwardVertex`, compute the position with one `precise` function. The background is drawn by its own program, `background`, with a fullscreen triangle at depth 0 that reads the frame's constants through a draw's push data. The shaders test a mesh's attribute addresses for null through their two 32-bit halves, since comparing a pointer with null needs the `shaderInt64` feature, which the RHI doesn't enable, and padding is in 32-bit words for the same reason ("The technique", "GPU data") |
| 2026-12-16 | Revised during `render-technique`: the API gains `AGX_TECHNIQUE`, the path of `scene-agx.toml`, beside `TECHNIQUE`, for the key that switches tone mapping. Its passes are `scene.toml`'s, so the same recorders draw it ("API") |
| 2026-12-16 | Revised during `render-technique`: the `record` benchmark executes the whole scene technique on a headless backend, without validation, rather than the forward recorder alone with fake resources, since the frame graph's fake resources and the pass contexts recorders are given are private to it, and its own `execute` benchmark runs on a backend too. It times `execute` for 1000 draws beside a frame with none, so its time, which includes the prepass's draws, tone mapping and the RHI's translation, is an upper bound on the forward recorder's ("Performance") |
| 2026-12-16 | Revised during `render-viewer`, filling in what "Loading and residency" left open. The interim builder bounds each flush by an estimate made before adding an asset: a texture's whole mip chain at 8 bytes a texel, and a mesh's attributes and indices, flushing first if what's staged would pass 64 MiB, so an asset larger than that is staged alone. Each texture is added once for each colour space materials read its image in. An image's `AlphaContent` follows only opacity read from its alpha channel, since an opacity read from another channel leaves alpha as data. `clockwork-renderer` gains a `test-support` feature, whose `unissued_mesh`, `unissued_material`, `unissued_texture` and `unissued_sampler` let the application's T0 tests name assets with no device, as the RHI's `unissued_*` handles do ("Loading and residency", "API") |
| 2026-12-16 | Revised during `render-viewer`, filling in what "Loading and residency" and "Shading" left open. The builder's static content is a `SceneView`, which keeps one snapshot from frame to frame and sets only its camera and exposure, so a frame copies no instances. The file's cameras are in the order of the nodes they're on, without their nodes' scale, so a scaled node doesn't scale the view. The default light shines from 50° above the horizon and 30° to the right of the scene's front, its +Z, so the faces the framing camera sees are lit unevenly enough to read their shape ("Loading and residency", "Shading") |
| 2026-12-16 | Revised during `render-viewer`, filling in what "The viewer's controls" left open. Dragging moves the scene with the pointer: right turns it to the right and down tips its top towards the camera, by 0.005 radians a pixel, and panning moves the target by 0.15% of the camera's distance a pixel. Dollying stops at 0.1% of the scene's radius from the target. Losing the window's focus releases every button and key, whose releases the window won't report ("The viewer's controls") |
| 2026-12-16 | Revised during `render-viewer`, filling in what "The viewer's controls" left open. Looking turns the camera by 0.003 radians a pixel, right turning it right and down tipping it down, with the same 89° limit as orbiting. Flying moves along the camera's forward and right, and the world's up for Q and E, so keys held together fly diagonally at the same speed. A file's camera that the user moves from becomes the free camera orbiting the point in front of it as far away as the scene's centre, keeping its lens. F also makes the free camera active. The controls hold the exposure and the tone mapping, as `ToneMapping`, whose technique the application installs when it changes, and a newly loaded scene resets the cameras and the exposure but keeps the tone mapping ("The viewer's controls") |
| 2026-12-16 | Revised during `render-viewer`, filling in what "Loading and residency" and "Ownership and lifetimes" left open. The loading thread is a `SceneLoader`, which the main thread polls each frame. The default scene is found in the directory of assets, so `--assets` moves it too. The thread logs in the application's session, and dropping the loader closes the channel and joins the thread, so a scene still being built is destroyed before the backend is: exiting while a large scene loads waits for it ("Loading and residency", "Ownership and lifetimes") |
| 2026-12-16 | Revised during `render-viewer`, filling in what "The viewer's controls" and "Ownership and lifetimes" left open. Until the scene arrives, frames draw the background from an empty `RenderAssets` and a default `SceneView`, and the frame after it arrives acquires its uploads. A scene that fails to load stops the application with its error. The keys are matched by where they are, not what they type, so `=` brightens without Shift on any layout, and the numeric keypad's + and − work too. A touchpad's scrolling counts 50 pixels as a wheel's notch. The application drops the loader, the frame graph and the scene's assets before the backend ("The viewer's controls", "Ownership and lifetimes") |
| 2026-12-16 | Revised during `render-viewer`, filling in what "Performance" left open. The viewer logs the latest pass timings at `DEBUG` every 5 seconds, as each pass's GPU time in milliseconds, in the order the passes ran, then their total. A pass whose queue can't write timestamps is listed as untimed and left out of the total ("Performance") |
| 2026-12-16 | Revised during `render-viewer`, changing what "Test plan" said of the smoke runs. Each window system's second smoke run shows `crates/import/testdata/quad.gltf`, the importer's textured quad with a light and a camera, rather than a normal-mapped mesh: no fixture has a normal map, and one checked in for the smoke runs alone would test little the scene technique's tests don't. Normal mapping is covered by the shading tests ("Test plan") |
