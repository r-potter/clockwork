# 0004: Scene import

- **Status:** Accepted
- **Author:** Ralph Potter, with Claude
- **Created:** 2026-12-04
- **Accepted:** 2026-12-04
- **Depends on:** [`ARCHITECTURE.md`](../ARCHITECTURE.md), design [0003](0003-frame-graph.md), and ADRs [0001](../decisions/0001-single-binary-crate.md), [0003](../decisions/0003-supported-platforms.md), [0006](../decisions/0006-crates-by-subsystem.md) and [0007](../decisions/0007-render-scenes-before-the-ecs.md)

## Context

The engine renders a triangle through the frame graph (design 0003), from a technique loaded from `assets/techniques/triangle.toml`. It has no way to load anything else. ADR 0007 makes the next milestone loading a glTF scene and viewing it, before input and the ECS exist. This design is the first half: reading scenes from files into a format-agnostic scene model. `0005-scene-rendering` is the second: drawing that model.

What exists today:

- **Reading files.** The frame graph reads technique files through one function, `Assets::read_text` (`crates/frame-graph/src/assets.rs`), from a directory given by `--assets`. Design 0003 left replacing it to this design ("Non-goals"), and left hot reload, packages and other sources to the asset system, now `0006-assets`.
- **The architecture.** Importers produce a scene model, and know nothing of the ECS or the GPU (`ARCHITECTURE.md`, "Dependency rules"). Principle 4 says importers report everything they skip.
- **The conventions.** `CLAUDE.md` fixes the engine's: Y up, right-handed, one unit a metre. Cameras use `UsdGeomCamera`'s physical parameters rather than a field of view. Materials start with `UsdPreviewSurface`.
- **No scene data, and no crate for it.** ADR 0001 planned the importers as `crates/assets`, so that `openusd`'s compile stays out of the engine's rebuilds.

glTF comes first because it's compact, fully specified and widely available, and it covers what the viewer needs. Its Y-up, right-handed, metre conventions are the engine's. USD follows as a later slice into the same model. That's why the model uses USD's terms for materials and cameras, as `CLAUDE.md` asks, rather than glTF's.

## Goals

1. **Asset access.** Assets are read by relative path from a source, which is a directory or memory for now, from any thread. The frame graph reads techniques through it too.
2. **A format-agnostic scene model.** The model holds:
   - a node hierarchy with transforms;
   - meshes of indexed triangles;
   - `UsdPreviewSurface` materials with textures;
   - `UsdGeomCamera` cameras;
   - punctual lights.

   Everything is in the engine's conventions. It's plain data that the renderer, and later the ECS, can read without knowing which format it came from.
3. **glTF import.** `.gltf` and `.glb` files are imported, with their buffers and images, through a source:
   - everything glTF 2.0's core defines for static scenes;
   - `KHR_lights_punctual`;
   - `KHR_materials_emissive_strength`;
   - `KHR_materials_ior`;
   - `KHR_texture_transform`.
4. **Complete geometry.** Every mesh the renderer receives has normals. Every normal-mapped mesh has tangents, generated as glTF specifies when the file has none, unless it lacks the UV set to generate them from, which is reported.
5. **No silent failure.** Everything that isn't imported is in an import report, at the place in the file where it was. Anything that stops the import is an error that names the asset and the place.
6. **Pure cores, thin shells.** Converting a parsed document and processing meshes need no file system. Every part of import is tested with documents built in memory.
7. **Tested on real assets.** A pinned set of the Khronos glTF sample assets imports with the reports expected of it. It covers the features above and two large scenes, DamagedHelmet and Sponza.

## Non-goals

- **Rendering.** Uploading meshes and textures, mip generation, the render snapshot and shading are `0005-scene-rendering`'s. The model has no GPU types.
- **The rest of the asset system.** Packages, a cache of processed assets such as compressed textures, hot reload, and streaming priorities are `0006-assets`'s. Sources here are synchronous reads of whole files.
- **Animation, skins and morph targets.** The scene is static until the ECS exists (ADR 0007). They're skipped and reported.
- **USD, in this design's first slices.** `import-usd` is planned as the last slice, and is designed by a revision of this document before it starts. It's deferred until `0005-scene-rendering` is implemented (see "Implementation slices").
- **Material extensions beyond `UsdPreviewSurface`.** These include clearcoat, transmission, volume, sheen, specular, unlit and the others in `KHR_materials_*`. OpenPBR through MaterialX is `0009-pbr`'s, and it's where they will map. Until then they're reported. `KHR_materials_ior` and `KHR_materials_emissive_strength` map onto `UsdPreviewSurface` exactly, so they're supported.
- **Compressed and alternative image formats.** These are KTX2 with Basis Universal (`KHR_texture_basisu`), WebP (`EXT_texture_webp`) and DDS (`MSFT_texture_dds`). PNG and JPEG are glTF's core formats. A texture with a core fallback uses it. Otherwise the texture is reported, and its material falls back to its constant.
- **Compressed geometry.** Draco (`KHR_draco_mesh_compression`) and meshopt (`EXT_meshopt_compression`, `KHR_mesh_quantization`) are reported, or fail the import when the file requires them.
- **Writing files.** The engine reads scenes and never writes them.
- **Parallel import.** Import runs on the thread that calls it, which may be any thread. Decoding images in parallel waits until import is measured to need it (see "Performance").

## Requirements

| ID | Requirement | Acceptance criterion |
|---|---|---|
| R1 | An `AssetPath` is relative, separated by `/`, and normalised: no empty, `.` or `..` components, nothing absolute, no `\`, no drive letters. Resolving a reference against an asset, as a glTF URI is, can't leave the source's root. | T0 tests of accepted and rejected paths, and of resolving references, including `..` up to the root and past it |
| R2 | A `DirectorySource` reads assets from a directory, and a `MemorySource` from memory, from any thread. A read that fails names the asset's location. On Windows, a path whose case differs from the file's is an error, as it would be on Linux. | T0 tests of each source. A Windows-only T0 test of the case check. |
| R3 | `.gltf` and `.glb` files are imported, with buffers and images from the GLB's binary chunk, from data URIs and from relative URIs, which are percent-decoded and resolved against the file. Any other URI scheme is an error. `import_file` roots its source at the scene file's directory, so only names that come from the scene are asset paths, and a URI that leaves that directory is an error. A caller that needs a higher root calls `import` with a `DirectorySource` rooted there. | T0 tests, in memory and from `testdata/`, including a file name with a space, a URI that starts with `..` and stays within the root, and one that leaves it |
| R4 | The node hierarchy of the file's default scene is imported, or of its first scene if it names none. A matrix is decomposed into translation, rotation and scale. A node with two parents, or a cycle, is an error. | T0 tests |
| R5 | Every mesh is a set of indexed triangle lists with `u32` indices: <br>• strips and fans are converted; <br>• missing indices are generated; <br>• normalised integer attributes are converted to floats; <br>• sparse accessors are applied. <br><br>Points and lines are skipped and reported. An index out of range skips its submesh, and is reported. | T0 tests of each mode and attribute type, and property tests of strip and fan conversion |
| R6 | A submesh without normals gets flat normals, as glTF requires. A normal-mapped submesh without tangents gets MikkTSpace tangents, as glTF recommends. Both are reported, at `DEBUG`, as generated. A normal-mapped submesh without the UV set its normal texture reads gets no tangents, and the normal texture is reported as skipped for it. | T0 tests. Property tests: <br>• generated normals and tangents are unit length; <br>• tangents are orthogonal to normals, with `w` of ±1; <br>• welding keeps every triangle's corners. |
| R7 | glTF's metallic-roughness materials map onto `UsdPreviewSurface`, as "Mapping glTF materials" sets out, including alpha modes, the default material, and vertex colours. Double-sidedness is on the submesh. | A T0 test of each row of the mapping table |
| R8 | Images are decoded from PNG and JPEG into RGBA, 8 or 16 bits a channel. Each texture input has: <br>• its colour space; <br>• its sampler; <br>• its UV set; <br>• its channel; <br>• its scale and bias; <br>• its `KHR_texture_transform` transform, if any. <br><br>An image that can't be read or decoded is reported, and the inputs that use it fall back to their constants. | T0 tests, including a corrupt image and a texture with a `KHR_texture_basisu` source and a PNG fallback |
| R9 | Cameras become `UsdGeomCamera` parameters. A perspective camera's vertical field of view, and an orthographic camera's extent, are what the file says. | T0 tests that convert and project back, for each projection |
| R10 | `KHR_lights_punctual` lights are imported in photometric units: lux for directional lights, and candela for point and spot lights. Spot cone angles and ranges are kept. | T0 tests |
| R11 | Each submesh has its bounding box, and the scene gives its nodes' world transforms and its world bounding box. | T0 and property tests |
| R12 | The report lists every extension used that isn't supported, and every skipped animation, skin, morph target, primitive, image and texture, at its JSON pointer. A required extension that isn't supported fails the import. | A T0 test with a document using each skipped feature, and its whole report |
| R13 | Errors name the asset, and, where it applies, the JSON pointer of the value at fault. Messages are lowercase with no trailing punctuation. | T0 tests of each error's message |
| R14 | The pinned Khronos samples import, and their summaries and reports match snapshots. Without the samples fetched, every other check still passes. | `sample_tests`, ignored unless `cargo xtask check --samples` runs them, as CI does |
| R15 | The frame graph reads technique files through a `Source` | The frame graph's existing technique tests pass, with a missing file's error now the source's |
| R16 | DamagedHelmet imports in under 0.5 s, and Sponza in under 3 s, on one thread in release builds | The `import` benchmark, on the fetched samples |

## Architecture

Three crates, rather than the one `crates/assets` that ADR 0001 planned:

| Crate | Contents | Depends on |
|---|---|---|
| `clockwork-assets` (`crates/assets`) | Asset access: `AssetPath`, the `Source` trait, `DirectorySource` and `MemorySource` | Nothing |
| `clockwork-scene` (`crates/scene`) | The scene model: plain data, and the world transforms and bounds derived from it | `clockwork-types`, `glam` |
| `clockwork-import` (`crates/import`) | The importers: glTF now, USD in its later slice | `clockwork-assets`, `clockwork-scene`, `clockwork-diagnostics`, `gltf`, `image`, `mikktspace`, `base64`, `percent-encoding` |

Splitting them keeps each dependency where it's needed:

- **The frame graph reads through `clockwork-assets` (R15),** which is small. If importers lived in the same crate, the frame graph would build `gltf` and `image` now, and `openusd` later.
- **The application's snapshot builder, and later the ECS, read `clockwork-scene`.** Neither depends on any importer, as `ARCHITECTURE.md`'s diagram draws `import --> scene`. The renderer doesn't read it at all: it reads only the render snapshot, which ADR 0007 has the application build from the scene model until the ECS exists.
- **`openusd` stays in `clockwork-import`,** which only the application depends on. That was ADR 0001's reason for a separate crate.

`ARCHITECTURE.md` gains an asset access box that the frame graph and importers point at. Its source layout gains the three crates. Both change when this design is accepted.

```mermaid
flowchart LR
    app["Application<br/>(--scene, in 0005)"]
    import["clockwork-import<br/>glTF, later USD"]
    scene["clockwork-scene<br/>the scene model"]
    assets["clockwork-assets<br/>AssetPath, Source"]
    graph["clockwork-frame-graph"]

    app --> import
    app --> scene
    import --> scene
    import --> assets
    graph --> assets
    app --> assets
```

### Importing a glTF file

```mermaid
flowchart TD
    read["Read the file through the Source<br/>(shell)"]
    parse["Parse and validate JSON or GLB<br/>with the gltf crate"]
    ext["Check extensions:<br/>required and unsupported is an error,<br/>used and unsupported is reported"]
    buffers["Load buffers: GLB chunk, data URI,<br/>or relative URI through the Source (shell)"]
    images["Read and decode images (shell for URIs)"]
    convert["Convert, with no I/O (core):<br/>materials, meshes, cameras, lights, nodes"]
    out["Scene and ImportReport"]

    read --> parse --> ext --> buffers --> images --> convert --> out
```

The shell reads bytes: the file, its buffers, and its images that are files. Everything after that works on the parsed document and the bytes in memory:

- **Converting** a document into a `Scene` is one function, given the document, its buffers' bytes and its decoded images. It returns the scene and the report.
- **Mesh processing** is in plain functions on vectors, tested without glTF at all:
  - converting strips and fans to lists;
  - generating flat normals;
  - generating tangents;
  - welding;
  - bounds.
- **T0 tests** build documents as JSON in code, with a `MemorySource` holding their buffers and images. So every requirement but R2's directory reads is tested without files. A few files in `crates/import/testdata/` cover the directory source, GLB and percent-encoded names.

Steps, in order:

1. **Extensions.** Each name in `extensionsRequired` must be supported, or the import fails (R12). Each in `extensionsUsed` that isn't supported is reported once, at `/extensionsUsed`.
2. **Buffers** are loaded whole, once each.
3. **Images** that a texture the import keeps uses are decoded, once each. An image no such texture uses is reported as skipped, and isn't read or decoded. A texture's source is its core `source`. A `KHR_texture_basisu`, `EXT_texture_webp` or `MSFT_texture_dds` source isn't supported, so those textures use their core `source` as a fallback if there is one, and are reported. Decoding goes through the `image` crate, with only its PNG and JPEG features. Images are expanded to RGBA, so a channel a material reads, such as metallic in blue, is there whatever the file stored. 16-bit PNGs stay 16-bit, since normal maps lose precision at 8.
4. **Materials** map as "Mapping glTF materials" sets out.
5. **Meshes.** Each glTF primitive becomes a `Submesh`, with its own vertex arrays:
   - Attributes are read with the `gltf` crate's reader, which applies sparse accessors and converts normalised integers.
   - Indices become `u32`. Strips and fans become lists, keeping the winding of the strip's first triangle. A primitive without indices gets `0..n`.
   - Every index is checked against the vertex count.
   - Then, if needed, flat normals are generated, by giving each triangle its own three vertices, and tangents with MikkTSpace. MikkTSpace works on unindexed corners, so the submesh is unindexed, tangents are generated, and corners with identical attributes are welded back into indexed vertices.
   - MikkTSpace needs the UV set the normal texture reads. A submesh without it gets no tangents, and the normal texture is reported as skipped for that submesh, at the primitive's JSON pointer. A submesh without tangents is shaded without its material's normal map, so the material, which other submeshes may share, is unchanged.
   - `TEXCOORD_n` become UV sets, `COLOR_0` the vertex colours, and `JOINTS_n`, `WEIGHTS_n` and morph targets are skipped and reported.
6. **Cameras and lights** convert as "Cameras" and "Lights" set out.
7. **Nodes.** The scene's root nodes and their descendants are imported. Nodes in no scene, and other scenes, are reported as skipped. A file with no scenes imports every node with no parent, and reports that it had no scene. A node reached twice is an error (R4).

Animations, skins, and node `weights` are reported as skipped.

### Coordinate systems and units

glTF's conventions are the engine's: +Y up, right-handed, metres. A camera looks down its local −Z, as in USD, and a light points down its local −Z. So glTF import converts no axes or units. The USD slice converts `upAxis` and `metersPerUnit` on import, so the model is always in the engine's conventions.

A world transform with a negative determinant mirrors geometry, which reverses its triangles' winding, as glTF says. The model keeps the transform as it is. `0005-scene-rendering` flips the front face for such instances.

### Mapping glTF materials

`UsdPreviewSurface` multiplies nothing: each input is a constant or a texture. A texture is read through `UsdUVTexture`, which scales and biases what it samples. glTF's factors multiply its textures, so each factor becomes the texture's scale, and also the input's constant. The constant is what the renderer uses when there's no texture, or the image failed to decode.

| glTF | `UsdPreviewSurface` input | Texture input |
|---|---|---|
| `baseColorFactor.rgb`, `baseColorTexture` | `diffuseColor` | `rgb` of the base colour texture, sRGB, scale `factor.rgb` |
| `baseColorFactor.a`, `baseColorTexture` | `opacity`, for `MASK` and `BLEND` | `a` of the base colour texture, scale `factor.a` |
| `alphaMode` `OPAQUE` | `opacity` 1, no texture, `opacityThreshold` 0 | |
| `alphaMode` `MASK`, `alphaCutoff` | `opacityThreshold` = `alphaCutoff`, default 0.5. A cutoff of 0 keeps every texel, so it's imported as `OPAQUE`, since `UsdPreviewSurface` reads a threshold of 0 as no mask, and would blend. | |
| `alphaMode` `BLEND` | `opacityThreshold` 0, so `opacity` below 1 blends | |
| `metallicFactor`, `metallicRoughnessTexture` | `metallic` | `b`, linear, scale `metallicFactor` |
| `roughnessFactor`, `metallicRoughnessTexture` | `roughness` | `g`, linear, scale `roughnessFactor` |
| `normalTexture`, `scale` s | `normal` | `rgb`, linear, scale (2s, 2s, 2, 1), bias (−s, −s, −1, 0), so XY are scaled as glTF does |
| `occlusionTexture`, `strength` k | `occlusion` | `r`, linear, scale k, bias 1 − k, so 1 + k(o − 1) |
| `emissiveFactor`, `emissiveTexture`, `KHR_materials_emissive_strength` e | `emissiveColor` | `rgb`, sRGB, scale `emissiveFactor` × e |
| `KHR_materials_ior` | `ior`, default 1.5 | |
| `doubleSided` | `Submesh::double_sided` | |
| `COLOR_0` | Multiplies `diffuseColor` and `opacity`, as glTF defines | |
| A primitive with no material | glTF's default material: base colour 1, metallic 1, roughness 1, opaque, one-sided | |

Every glTF material sets every input in this table. So `UsdPreviewSurface`'s own defaults, such as `diffuseColor` 0.18 and `roughness` 0.5, never leak into a glTF scene. They're what `Material::default()` gives, for the USD importer. Inputs glTF has no counterpart for keep `UsdPreviewSurface`'s defaults: `useSpecularWorkflow` 0, `clearcoat` 0. A material with an unsupported extension is still imported with what core glTF says, and the extension is reported.

A texture input's sampler comes from the glTF sampler: magnification and minification filters, mipmap mode, and wrap modes in U and V. A glTF texture with no sampler uses repeat wrapping, and leaves filtering to the renderer. `KHR_texture_transform` gives a texture input a `UvTransform`, with offset, rotation and scale, and the UV set it may override. These correspond to `UsdTransform2d`.

### Cameras

A `Camera` holds `UsdGeomCamera`'s parameters (`CLAUDE.md`, "Camera"). Placement is its node's. glTF gives a field of view, so the conversion fixes one aperture and derives the focal length:

- **Perspective:**
  - `verticalAperture` is 24 mm, the height of a full-frame sensor.
  - `focalLength` = 24 / (2 tan(`yfov` / 2)).
  - `horizontalAperture` = 24 × `aspectRatio`. With no `aspectRatio`, glTF says to use the viewport's, so `Camera::aspect` is `None`. `0005-scene-rendering` then fits the horizontal aperture to the viewport, keeping the vertical field of view.
  - `clippingRange` is (`znear`, `zfar`), with an infinite far plane when `zfar` is absent.
- **Orthographic:**
  - USD's orthographic apertures are in tenths of a world unit, so `horizontalAperture` = 20 × `xmag` and `verticalAperture` = 20 × `ymag`. `xmag` and `ymag` are half-extents.
  - **A deviation from `CLAUDE.md`,** which says apertures are in millimetres. A perspective camera's projection depends only on the ratio of aperture to focal length, so its unit doesn't matter. An orthographic camera's apertures are its extent in the world, so they follow USD's unit, and a USD camera keeps its values. `import-scene` updates `CLAUDE.md` to say so: perspective apertures and focal lengths in millimetres, orthographic apertures in tenths of a world unit.
  - `clippingRange` is (`znear`, `zfar`).
- **Lens and shutter:** glTF has no depth of field or exposure. `fStop` is 0, which turns depth of field off, as in USD. `focusDistance`, `shutter:open`, `shutter:close` and `exposure` keep USD's defaults.

R9's tests convert each camera and derive its field of view or extent back, so the arbitrary 24 mm can't change what's seen.

### Lights

`Light` keeps `KHR_lights_punctual`'s photometric units:

| Kind | Fields |
|---|---|
| `Directional` | `illuminance`, in lux |
| `Point` | `intensity`, in candela; `range` |
| `Spot` | `intensity`, in candela; `range`; `inner_cone_angle` and `outer_cone_angle`, in radians |

Every kind also has a linear RGB `color`, which tints the light, and is white when the file gives none. A light points down its node's −Z. Photometric units are physical and unambiguous, so the model keeps them. Importers keep the bounds `KHR_lights_punctual` sets, so the renderer can rely on them: finite intensities of at least 0, finite ranges above 0, and spot cone angles with 0 ≤ inner < outer ≤ π/2. The USD slice converts `UsdLux`'s intensity and exposure into them (see "Resolved in review").

### Ownership and lifetimes

- **A `Scene` owns everything in it.** It holds arenas of nodes, meshes, materials, images, cameras and lights, which refer to each other by typed index, such as `MeshId`. It borrows nothing, so it can outlive the source and the file it came from, and move between threads.
- **Import borrows the `Source`** for the call, and keeps nothing from it. Buffers' bytes are dropped once the meshes are built. The decoded images move into the `Scene`.
- **Sources own their roots,** a directory path or a map of bytes. `MemorySource` holds `Arc<[u8]>`, so cloning one is cheap and tests can share fixtures.
- **The frame graph's `Assets` shares its `Source`,** as `Arc<dyn Source>` (R15), so it stays `Clone`, with a `DirectorySource` over the shaders directory beside it. `slangc` reads shader sources itself (design 0003, "Techniques"), so each program's source is first read through that `DirectorySource`, and on Windows one whose case differs from its file's fails, as it would on Linux. Modules a shader imports are found by `slangc` alone, and aren't checked.

### Threading

- `Scene`, `ImportReport`, `AssetPath`, `DirectorySource` and `MemorySource` are `Send` and `Sync`. They're plain data, which compile-time assertions keep.
- `Source` requires `Send + Sync`, so an importer can be called on any thread with any source, and sources can be shared.
- Import is a synchronous function on the calling thread. The application in `0005-scene-rendering` calls it on a worker thread, so a large scene doesn't stall the window. The job system, from `0008-ecs`, and streaming, from `0006-assets`, come later.
- Import logs nothing itself: the report is data. The caller logs it, inside its own session's span (see "Error handling").

## API

### `clockwork-assets`

```rust
/// A path to an asset within a source: relative, separated by `/`, and
/// normalised, so it means the same on every platform and can't leave the
/// source's root.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AssetPath(String);

impl AssetPath {
    /// The path `path`.
    ///
    /// # Errors
    ///
    /// Returns an error if it's empty, absolute, has a drive letter or a
    /// `\`, or has an empty, `.` or `..` component.
    pub fn new(path: &str) -> Result<Self, AssetPathError>;

    /// The path, as written.
    pub fn as_str(&self) -> &str;

    /// The last component.
    pub fn file_name(&self) -> &str;

    /// The last component's extension, after its last `.`, if it has one.
    pub fn extension(&self) -> Option<&str>;

    /// The path that `reference`, relative to this asset, refers to, as a
    /// URI reference is resolved against its document: from this path's
    /// directory, with `.` and `..` applied.
    ///
    /// # Errors
    ///
    /// Returns an error if `reference` is absolute, or its `..` components
    /// leave the root.
    pub fn resolve(&self, reference: &str) -> Result<AssetPath, AssetPathError>;
}

/// Where assets are read from.
pub trait Source: Send + Sync + fmt::Debug {
    /// The bytes of the asset at `path`.
    ///
    /// # Errors
    ///
    /// Returns a `ReadError` naming where the asset was looked for, if it's
    /// missing or can't be read.
    fn read(&self, path: &AssetPath) -> Result<Vec<u8>, ReadError>;
}

/// An asset that couldn't be read: "can't read {location}: {error}".
#[derive(Debug)]
pub struct ReadError {
    /// Where the asset was looked for, such as a file's path.
    pub location: String,
    /// Why it couldn't be read.
    pub error: io::Error,
}

/// Assets in a directory, with paths relative to it.
#[derive(Debug, Clone)]
pub struct DirectorySource { /* root: PathBuf */ }

impl DirectorySource {
    /// The assets in the directory `root`.
    pub fn new(root: impl Into<PathBuf>) -> Self;
    /// The directory.
    pub fn root(&self) -> &Path;
}

/// Assets in memory, for tests and for assets built in code.
#[derive(Debug, Clone, Default)]
pub struct MemorySource { /* files: BTreeMap<AssetPath, Arc<[u8]>> */ }

impl MemorySource {
    /// Adds an asset at `path`, replacing any there.
    pub fn insert(&mut self, path: AssetPath, bytes: impl Into<Arc<[u8]>>);
}
```

### `clockwork-scene`

```rust
/// A scene, in the engine's conventions: Y up, right-handed, metres.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Scene {
    pub nodes: Vec<Node>,
    /// The nodes with no parent, in the file's order.
    pub roots: Vec<NodeId>,
    pub meshes: Vec<Mesh>,
    pub materials: Vec<Material>,
    pub images: Vec<Image>,
    pub cameras: Vec<Camera>,
    pub lights: Vec<Light>,
}

impl Scene {
    /// Each node's transform from its space to the world's, by `NodeId`.
    pub fn world_transforms(&self) -> Vec<Mat4>;
    /// The bounding box of every submesh, in world space, or `None` if
    /// the scene has no geometry.
    pub fn bounds(&self) -> Option<Aabb>;
    /// A summary for snapshots: counts, names, hierarchy and materials,
    /// without vertex or pixel data.
    pub fn describe(&self) -> String;
}

/// A node: a transform, its children, and what's placed at it.
#[derive(Debug, Clone, PartialEq)]
pub struct Node {
    pub name: Option<String>,
    pub transform: Transform,
    pub children: Vec<NodeId>,
    pub mesh: Option<MeshId>,
    pub camera: Option<CameraId>,
    pub light: Option<LightId>,
}

/// A transform from a node's space to its parent's: scale, then rotate,
/// then translate.
pub struct Transform { pub translation: Vec3, pub rotation: Quat, pub scale: Vec3 }

/// A mesh: submeshes placed together, each with its own material.
pub struct Mesh { pub name: Option<String>, pub submeshes: Vec<Submesh> }

/// Indexed triangles with one material.
pub struct Submesh {
    pub vertices: Vertices,
    /// Three per triangle, counter-clockwise from the front.
    pub indices: Vec<u32>,
    pub material: MaterialId,
    pub double_sided: bool,
    pub bounds: Aabb,
}

/// Vertex attributes, as one array each, all the same length.
pub struct Vertices {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    /// Tangents, with the bitangent's sign in `w`, if the submesh's
    /// material has a normal map and the submesh has its UV set. Without
    /// them, the submesh is shaded without the normal map.
    pub tangents: Option<Vec<Vec4>>,
    /// Texture coordinates, by UV set.
    pub uvs: Vec<Vec<Vec2>>,
    /// Linear RGBA colours, which multiply the diffuse colour and opacity.
    pub colors: Option<Vec<Vec4>>,
}

/// A `UsdPreviewSurface` material. `Default` gives `UsdPreviewSurface`'s
/// defaults.
pub struct Material {
    pub name: Option<String>,
    pub diffuse_color: Input<Vec3>,
    pub emissive_color: Input<Vec3>,
    pub use_specular_workflow: bool,
    pub specular_color: Input<Vec3>,
    pub metallic: Input<f32>,
    pub roughness: Input<f32>,
    pub clearcoat: Input<f32>,
    pub clearcoat_roughness: Input<f32>,
    pub opacity: Input<f32>,
    pub opacity_threshold: f32,
    pub ior: f32,
    /// A tangent-space normal map, read into [-1, 1] by its scale and bias.
    pub normal: Option<TextureInput>,
    pub occlusion: Input<f32>,
}

/// A material input: a constant, or a texture read through
/// `UsdUVTexture`, with the constant used if the texture can't be.
pub struct Input<T> { pub value: T, pub texture: Option<TextureInput> }

/// A texture read for one input, as `UsdUVTexture` and `UsdTransform2d`
/// read it.
pub struct TextureInput {
    pub image: ImageId,
    pub channel: Channel,          // R, G, B, A or Rgb
    pub color_space: ColorSpace,   // Srgb or Linear
    pub scale: Vec4,
    pub bias: Vec4,
    pub uv_set: u32,
    pub transform: Option<UvTransform>,
    pub sampler: Sampler,
}

/// Decoded pixels: one level, rows top to bottom, tightly packed.
pub struct Image {
    pub name: Option<String>,
    pub width: u32,
    pub height: u32,
    pub format: ImageFormat,       // Rgba8 or Rgba16
    pub pixels: Vec<u8>,
}

/// A camera, as `UsdGeomCamera` describes one. It looks down its node's
/// -Z, with +Y up. Its lens is `clockwork_types::Lens` (ADR 0008): the
/// projection, apertures, focal length, clipping range, f-stop, focus
/// distance, shutter and exposure, with `UsdGeomCamera`'s defaults.
pub struct Camera { pub name: Option<String>, pub lens: Lens }

/// A punctual light, in photometric units. It points down its node's -Z.
pub struct Light { pub name: Option<String>, pub color: Vec3, pub kind: LightKind }
```

Every type derives `Debug`, `Clone` and `PartialEq`. The IDs are `u32` newtypes. Fields are public, since the model is data that importers write and the renderer reads. Its invariants are the ones its types document, such as indices in range, nodes that form a forest, and lights within `KHR_lights_punctual`'s bounds. `Scene::check` verifies them, in debug builds after import and in tests. It returns an `InvalidScene` listing every problem. The full set of fields of `Sampler`, `UvTransform`, `Aabb`, `LightKind` and the enums follows the sections above.

### `clockwork-import`

```rust
/// Imports the scene at `path` from `source`, choosing the importer by
/// its extension: `gltf` or `glb`.
///
/// # Errors
///
/// Returns an `ImportError` if the file can't be read or parsed, has an
/// unknown extension, requires an extension that isn't supported, or is
/// invalid in a way that leaves no scene to import.
pub fn import(source: &dyn Source, path: &AssetPath) -> Result<ImportedScene, ImportError>;

/// Imports the scene in the file at `path`, reading it and its other
/// files through a `DirectorySource` rooted at `path`'s directory. So the
/// directory the caller chose is never part of an asset path, and neither
/// the case check nor `AssetPath`'s rules apply to it. A URI that leaves
/// that directory, such as `../textures/wood.png`, is an error naming the
/// directory: to import such a scene, call `import` with a source rooted
/// higher.
pub fn import_file(path: &Path) -> Result<ImportedScene, ImportError>;

/// A scene, and what wasn't imported of it.
pub struct ImportedScene { pub scene: Scene, pub report: ImportReport }

/// Everything an import skipped, generated or replaced.
pub struct ImportReport { pub issues: Vec<ImportIssue> }

impl ImportReport {
    /// Logs each issue: skipped and replaced ones at `INFO`, generated
    /// ones at `DEBUG`.
    pub fn log(&self, asset: &AssetPath);
}

/// One thing an import skipped, generated or replaced.
pub struct ImportIssue {
    /// Where in the file: a JSON pointer for glTF, such as
    /// `/meshes/3/primitives/1`.
    pub location: String,
    pub kind: IssueKind,
}

pub enum IssueKind {
    UnsupportedExtension { name: String },
    Skipped { feature: SkippedFeature, reason: String },
    Generated { data: GeneratedData },
    NoScene,
}
```

Typical use, from the application in `0005-scene-rendering`:

```rust
let ImportedScene { scene, report } = clockwork_import::import_file(&options.scene)?;
report.log(&AssetPath::new(file_name)?);
let snapshot = RenderSnapshot::from_scene(&scene);
```

## Data structures and layout

- **The model is for interchange, not for the GPU.** Vertex attributes are one array each, which suits processing and lets the renderer choose its layout. `0005-scene-rendering` decides how they're uploaded.
- **Images are one level, RGBA.** Mip chains and compressed formats are made by the renderer in `0005-scene-rendering`, and cached by `0006-assets`. RGBA8 costs a third more than RGB8 for opaque images, which the cache will win back.
- **Location strings** are JSON pointers (RFC 6901) into the glTF document, such as `/materials/2/normalTexture`, so they can be found in the file. USD's will be prim paths.
- **`Scene::describe`** writes a stable summary for snapshot tests: each node indented under its parent, with its name and what it places; each mesh's submesh, vertex and triangle counts, and bounds to four decimals; each material's inputs, naming textures by image name and channel. It writes no vertex or pixel data. An example, with illustrative numbers:

  ```text
  nodes:
    "Helmet" mesh 0
  meshes:
    0 "mesh_helmet_LP_13930damagedHelmet": 1 submesh, 14556 vertices, 15452 triangles, bounds (-0.9443, -0.9010, -0.8169)..(0.9443, 0.8962, 0.9800)
  materials:
    0 "Material_MR": diffuse_color image 0 rgb srgb, metallic image 1 b, roughness image 1 g, normal image 2, occlusion image 3 r, emissive_color image 4 rgb srgb
  images:
    0 2048x2048 rgba8
  ```

## Error handling

| Failure | Handling |
|---|---|
| The file, or a buffer it names, can't be read | `ImportError::Read`, with the `ReadError`'s location |
| An unknown file extension | `ImportError::UnsupportedFormat` |
| Invalid JSON or GLB, or a document that fails the `gltf` crate's validation | `ImportError::Parse`, with the crate's message and the asset |
| A required extension that isn't supported | `ImportError::RequiredExtension`, naming it |
| A node with two parents, or a cycle | `ImportError::Invalid`, with the node's JSON pointer |
| A URI with a scheme other than `data`, or that leaves the root | `ImportError::Invalid`, with the buffer's or image's JSON pointer, and from `import_file`, the scene's directory, which is the root |
| An image that can't be read or decoded | Reported, and the inputs that use it fall back to their constants |
| An index out of range, a submesh with no positions, or an attribute whose count differs from the positions' | Reported, and the submesh is skipped |
| An unsupported extension that isn't required, or a skipped feature | Reported |
| A light outside `KHR_lights_punctual`'s bounds, such as a spot light whose inner cone angle isn't less than its outer | Reported, and the light is skipped, so the renderer never divides by a zero-width falloff |
| `Scene::check` failing after import | A panic: the importer built a scene with an index out of range, which is a bug in the importer |

**Messages.** Errors read as, for example, `can't import scenes/helmet.gltf: /nodes/4 is a child of both /nodes/1 and /nodes/2`. Issues read as, for example, `/animations/0 "Walk": skipped animation, since scenes are static until the ECS`.

**Logging.** Skipping part of a file is an expected limitation of the engine, not something the person running it can act on. So the report is logged at `INFO`, and generated data at `DEBUG` (`ARCHITECTURE.md`, "Diagnostics and logging levels"). Tests assert the whole report rather than its log.

## Performance

Import isn't per frame, so its budgets are for load time, on one thread in release builds, on the Windows desktop's i9-13900K:

| Asset | Size | Budget | What it costs |
|---|---|---|---|
| DamagedHelmet | One mesh, five 2048² JPEG textures | 0.5 s | Decoding the images, then tangents |
| Sponza | About a hundred submeshes, and about 70 textures at up to 1024² | 3 s | Decoding the images |

The `import` benchmark in `crates/import/benches/` measures both on the fetched samples. It needs them fetched first (see "Test plan"). Decoding dominates, so if a budget is missed, decoding images in parallel is the first remedy. It's left out until then, since `0008-ecs` chooses the job system that would run it.

**Memory:** at its peak, an import holds a file's buffers and its decoded images. The buffers are dropped once the meshes are built, so the `Scene` keeps only vertices, indices and decoded pixels.

## Alternatives considered

- **`gltf::import`,** which reads buffers and images from the file system itself and decodes them. It's less code, but it bypasses the `Source`, so assets in memory or, later, packages couldn't be imported, and T0 tests would need files. It also pulls in all of `image`'s formats. Rejected: we parse with `Gltf::from_slice` and load buffers and images ourselves.
- **A glTF parser of our own, over `serde`.** It would have no dependency, but the `gltf` crate validates documents, applies sparse accessors and converts normalised attributes, all of which would have to be rewritten and tested. Rejected.
- **glTF's own types as the scene model.** There'd be no conversion, but the renderer, and later the ECS, would depend on glTF, and USD would have to be converted into glTF's model. Rejected.
- **A general USD-like model of prims and attributes.** It would hold anything either format can, but the renderer would have to interpret schemas at run time. Rejected: the model is typed, and uses USD's terms only where `CLAUDE.md` asks, for materials and cameras.
- **One crate, `crates/assets`, as ADR 0001 planned.** It's simpler, but the frame graph, which reads techniques through asset access, would then build `gltf`, `image` and later `openusd`. Rejected for three crates (see "Architecture").
- **Interleaved vertices in the model.** That's closer to what the GPU reads, but it's the renderer's choice, and generating normals and tangents is simpler on separate arrays. Rejected.
- **Keeping images encoded, for the renderer to decode.** Import would be faster, but a corrupt image would be found after the import's report, and the renderer would need decoders. Rejected: images are decoded on import, and `0006-assets`' cache avoids decoding on every load.
- **Generating mips on import.** The renderer already needs a path for textures, and the RHI's design gives mip generation to compute passes. But sRGB images need filtering in linear space, which `0005-scene-rendering` decides with its upload path. Left to that design.
- **An asynchronous API.** The engine has no async runtime, and import is CPU work on bytes. Rejected: a synchronous function that callers run on whatever thread they choose.
- **Generating tangents for every submesh.** It's simpler for the renderer, but costs time and memory for meshes without normal maps. Rejected: only where a material that uses the submesh has a normal map.

## Test plan

- **T0 unit:**
  - `AssetPath`: accepted and rejected paths, and `resolve` (R1).
  - `MemorySource`, and `DirectorySource` over a temporary directory: reads, missing files, and on Windows, a path whose case differs (R2).
  - glTF documents built in code, through a `MemorySource`, for:
    - buffers and images in a GLB chunk, data URIs, relative and percent-encoded URIs, URIs that leave the root, and rejected schemes (R3);
    - hierarchies, matrices, missing scenes, and shared nodes and cycles (R4);
    - each primitive mode, index type, normalised and sparse attribute, and out-of-range index (R5);
    - generated normals and tangents (R6);
    - each row of the material mapping, alpha mode, vertex colours and the default material (R7);
    - images, samplers, colour spaces, texture transforms, corrupt images and fallbacks (R8);
    - cameras of each projection, converted and projected back (R9);
    - lights of each kind (R10);
    - submesh bounds, world transforms and scene bounds (R11);
    - a document using every skipped feature, with its whole report (R12);
    - each error's message (R13).
  - The files in `crates/import/testdata/`: a `.gltf` with a `.bin` and a PNG, the same as a `.glb`, and an image named with a space (R3).
  - The frame graph's technique tests, through its `Source` (R15).
- **T0 property:**
  - Strip and fan conversion keeps every triangle's corners and winding (R5).
  - Generated normals and tangents are unit length, tangents are orthogonal to normals, and `w` is ±1 (R6).
  - Welding keeps every triangle's corners (R6).
  - World bounds contain every transformed vertex (R11).
- **T0 snapshot:** `Scene::describe` and the report of each sample asset (R14).
- **Samples (`sample_tests`):**
  - **Fetching:** `cargo xtask samples` fetches a pinned commit of Khronos' `glTF-Sample-Assets` repository, with only the listed models, into `target/samples/`. It works as `cargo xtask lavapipe` fetches Mesa.
  - **The models:** Box, BoxTextured, BoxInterleaved, BoxVertexColors, TriangleWithoutIndices, SimpleSparseAccessor, MultiUVTest, TextureCoordinateTest, TextureTransformTest, AlphaBlendModeTest, NormalTangentTest, NormalTangentMirrorTest, MetalRoughSpheres, OrientationTest, Cameras, LightsPunctualLamp, DamagedHelmet, Sponza, and, for evaluating the viewer (design 0005): FlightHelmet, SciFiHelmet, WaterBottle, Lantern, Corset, AntiqueCamera, BoomBox, Suzanne, Avocado, VirtualCity, CesiumMilkTruck, ABeautifulGame, CompareBaseColor, CompareMetallic, CompareRoughness, CompareNormal, CompareAmbientOcclusion, CompareAlphaCoverage, MetalRoughSpheresNoTextures, EmissiveStrengthTest, DirectionalLight, PointLightIntensityTest, PlaysetLightTest, TextureSettingsTest, TextureEncodingTest, TextureLinearInterpolationTest, BoxTexturedNonPowerOfTwo, VertexColorTest, TwoSidedPlane and NegativeScaleTest.
  - **What's tested:** each imports with its snapshot.
  - **How they run:** they're in modules named `sample_tests`, and each is `#[ignore = "needs cargo xtask samples"]`. So plain `cargo test`, and `cargo xtask check` with or without `--gpu`, list them as ignored rather than running them, and pass on a checkout without the samples. `cargo xtask check --samples` runs them, with `--include-ignored` and the filter `sample_tests`. Run without the samples fetched, they fail, saying how to fetch them, rather than passing. CI's Linux job fetches and caches them, keyed by the pinned commit, and runs them.
  - **Licences:** the assets have licences of their own, so they're fetched rather than checked in.
- **T1:** none. Nothing here touches the GPU.
- **T2 bench:** `import`, over DamagedHelmet and Sponza (R16).
- **Fixtures:** documents built in code by a test helper, `GltfBuilder`, which writes JSON with `serde_json` and buffers with `bytemuck`. Small files in `crates/import/testdata/`. The fetched samples in `target/samples/`.

`docs/testing.md` gains `sample_tests`, `--samples` and `cargo xtask samples`.

## Implementation slices

Each slice is a stack of small PRs, as `CLAUDE.md` describes.

| Branch | Contents | Requirements |
|---|---|---|
| `design/importers` | This design (this branch) | |
| `import-assets` | `clockwork-assets`: `AssetPath`, `Source`, `DirectorySource` with the Windows case check, and `MemorySource`. The frame graph reads techniques through a `Source`. `ARCHITECTURE.md`'s diagram and source layout. | R1, R2, R15 |
| `import-scene` | `clockwork-scene`: the model, `check`, world transforms, bounds and `describe`; `CLAUDE.md`'s camera units for orthographic apertures | R11 |
| `import-gltf-geometry` | `clockwork-import`: reading `.gltf` and `.glb` with their buffers; extensions; nodes; meshes, with conversion of primitive modes, flat normals and bounds; the report and errors; `GltfBuilder` and `testdata/` | R3, R4, R5, R12, R13 |
| `import-gltf-materials` | Images, samplers and texture inputs; the material mapping; `KHR_texture_transform`, `KHR_materials_ior` and `KHR_materials_emissive_strength`; MikkTSpace tangents and welding | R6, R7, R8 |
| `import-gltf-cameras-lights` | Cameras and `KHR_lights_punctual` | R9, R10 |
| `import-samples` | `cargo xtask samples`, `sample_tests` with snapshots, `--samples`, the CI job, and the `import` benchmark | R14, R16 |
| `import-usd` (deferred) | USD import into the same model, designed by a revision of this document before it starts. It covers: <br>• the USD library, and keeping its compile in `clockwork-import`; <br>• `upAxis` and `metersPerUnit`; <br>• `UsdGeomMesh` with subsets and primvars; <br>• `UsdGeomXformable`; <br>• `UsdPreviewSurface` and `UsdUVTexture` read directly, including `UsdUVTexture`'s `black` and `useMetadata` wrap modes, which the model's `Wrap`, made for glTF, doesn't have; <br>• `UsdGeomCamera`; <br>• `UsdLux`; <br>• the Khronos assets' USD counterparts, or the USD working group's, as samples. | |

**Order:**
- `import-assets` comes first, since the frame graph's change is small and the rest builds on sources.
- The model comes next, alone, so it's reviewed as data before any importer fills it.
- Geometry comes before materials, so the importer's structure is reviewed on the simpler half.
- `0005-scene-rendering`'s design can be reviewed alongside these slices. Its implementation needs `import-gltf-materials` merged.
- `import-usd` follows the viewer, and doesn't block it.

`import-usd` is deferred until `0005-scene-rendering` is implemented. The glTF slices give the viewer everything it needs, so rendering comes first, and USD resumes as planned, starting with the revision of this document that designs it.

## Risks

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| The `gltf` crate is slow to release, and 1.4.1 lacks something we need | Medium | A fork, or reading the missing parts ourselves | We use its parsing, validation and readers only. Extensions it lacks can be read from raw JSON through its `extensions` feature. |
| The `mikktspace` crate's tangents differ from the reference implementation's, so baked normal maps shade wrongly | Low | Visible seams in the viewer | It's a port of the reference. NormalTangentTest and NormalTangentMirrorTest are among the samples, checked by eye in `0005-scene-rendering`. `bevy_mikktspace` is an alternative. |
| Decoding is slower than the budgets on large scenes | Medium | Slow loads | The `import` benchmark. Parallel decoding, then `0006-assets`' cache of processed images. |
| Decoded RGBA images use too much memory for scenes larger than Sponza | Medium | Scenes that don't fit | Compression and streaming are `0006-assets`'. The viewer's milestone scenes fit. |
| The model doesn't fit USD, and the USD slice has to change it | Medium | A revision that touches the renderer's input | The model uses USD's terms for materials, cameras and placement from the start. The USD slice is designed as a revision before it's built. |
| The pinned samples move or are removed upstream | Low | `cargo xtask samples` fails | The pin is a commit, which GitHub keeps. A mirror is the fallback. |

## Open questions

None.

## Resolved in review

| Question | Resolution |
|---|---|
| Light units: photometric, or `UsdLux`'s | Photometric, as proposed. Lux and candela are physical and unambiguous, and are what Unreal and Unity's physical light units use. The USD slice converts `UsdLux`'s intensity and exposure into them, with a rule for each kind of light. The viewer meters these units into an exposure in EV100 (design 0005, "Shading"). |
| Mips: made by import, or by the renderer | By the renderer, on the CPU when a texture is added, as `0005-scene-rendering` designs. The model keeps images as decoded, so `0006-assets`' cache can later store mips with compression, and a compute path stays possible (see "Non-goals"). |
| Samples in CI: on every PR, or on demand | On every PR, as proposed, with the samples cached by their pinned commit, so a PR that breaks a real file fails before it's merged (see "Test plan") |

## As built

Filled in at close-out.

## Revision history

| Date | Change |
|---|---|
| 2026-12-04 | Proposed |
| 2026-12-04 | Accepted. Its open questions are resolved as proposed: the model keeps photometric light units, mips are made by the renderer, and CI runs the samples on every PR ("Open questions", "Resolved in review") |
| 2026-12-04 | Revised during `import-assets`: `clockwork-assets` depends on nothing, since it logs nothing and its tests need no `TestSession`. An `AssetPath` has no `:` anywhere, rather than no drive letter, since a `:` also starts a URI's scheme and can't be in a Windows file name. It also rejects what Windows reads differently from Linux, so a path names the same file on both: the other characters Windows doesn't allow in file names, `<>"|?*` and control characters; a component that ends in `.` or a space, which Windows drops; and a device's name, such as `nul` or `con.png`. Anything else, such as spaces, punctuation and non-ASCII names, is accepted, since imported files use them. A reference that ends in `.` or `..` names a directory, so it doesn't resolve ("Architecture", "API") |
| 2026-12-04 | Revised during `import-assets`, after review: `import_file` roots its source at the scene file's directory, rather than the file system's root. Rooted at the file system's root, the path the user typed became part of every asset path, so on Windows the case check would fail a scene whose directories were typed in another case, and `AssetPath`'s rules would reject a scene under a directory whose name they don't allow, such as one with a `?` on Linux. Now only names that come from the scene are asset paths. A URI that leaves the scene's directory is an error, as `LeavesRoot`, naming the directory, and a caller that needs such a scene calls `import` with a source rooted higher. Few files reach above their own directory, and a project root is `0006-assets`' to define ("Requirements", "API", "Error handling", "Test plan") |
| 2026-12-04 | Revised during `import-assets`, after review: the frame graph's `Assets` holds its source as `Arc<dyn Source>` rather than `Box`, so it keeps `Clone`, though not `PartialEq`, which a trait object can't give. A technique file read from a directory is named in messages by its full path, as before, and one read from another source by its asset path. A file that can't be read is reported with the source's `ReadError`, so R15's missing-file test checks that message rather than staying unchanged. Each program's shader source is read through a `DirectorySource` before `slangc` compiles it, so the case check covers shaders as well as technique files; modules a shader imports aren't checked ("Requirements", "Architecture") |
| 2026-12-04 | Revised during `import-scene`, after review: the model's `Wrap` has glTF's three wrap modes, so `import-usd` lists `UsdUVTexture`'s `black` and `useMetadata` among what its revision decides, rather than the model guessing now ("Implementation slices") |
| 2026-12-04 | Revised during `import-scene`, after review: a `Light`'s fields have `KHR_lights_punctual`'s bounds, which importers keep, so the renderer can rely on them, and a glTF light outside them is reported and skipped. A `Camera`'s `aspect`, when it's fixed, is the ratio of its apertures, and when it isn't, the horizontal aperture is ignored ("Lights", "Error handling") |
| 2026-12-04 | Revised during `import-scene`: `Scene::check` also checks that the nodes form a forest, with one parent at most, the parentless nodes as the roots, and no cycles, since `world_transforms` walks the hierarchy from the roots. It returns an `InvalidScene` listing every problem, rather than stopping at the first ("API") |
| 2026-12-04 | Revised during `import-scene`: `Scene::describe` writes more than "Data structures and layout" sketches, so snapshots catch more: each node's ID before its name, its transform when it isn't the identity, and the cameras and lights it places; a line for each submesh under its mesh, with its material, counts, attributes and bounds, in place of the mesh's own counts and bounds; the cameras, the lights, and the scene's bounds, written as unknown when the scene fails `check`. Rotations are written in one form of their two quaternions, so equal rotations read the same. Each material has the inputs that differ from `UsdPreviewSurface`'s defaults, with an input's constant as well as its texture, and how the texture is read where that isn't the default. Textures are named by image index, as the sketch's example does, rather than by image name as its text says, since image names are optional and needn't be unique, and each image's name is in the images section ("Data structures and layout") |
| 2026-12-04 | Revised during `import-gltf-geometry`: an `ImportIssue` has the `name` the file gives what's at its location, if any, since the issue messages in "Error handling" name it, as in `/animations/0 "Walk"`. `ImportError`'s variants each hold where the scene is, and `Invalid` its location and the problem, so every message reads "can't import {asset}: …". Where the scene is is its asset path from `import`, and its file's full path from `import_file`, so the message names the directory that's the root. A parser's message is put in R13's form, without the `gltf` crate's trailing semicolon. `SkippedFeature` and `GeneratedData` have what this slice skips and generates, and gain variants with the slices that skip or generate more, such as images, textures and tangents ("API") |
| 2026-12-04 | Revised during `import-gltf-geometry`: required extensions are checked before the `gltf` crate validates the document, since its validation fails one it doesn't know with a message that doesn't name it. Its validation errors are rewritten in R13's form, each at its JSON pointer, as "invalid glTF: /scenes/0/nodes/0 is an index out of range". A primitive's `POSITION` is checked to be in range first, since the crate's validation indexes the accessors with it unchecked, and panics ("Importing a glTF file", "Error handling") |
| 2026-12-04 | Revised during `import-gltf-geometry`: a buffer with no URI must be the first, in a GLB with a binary chunk, which it takes rather than copying, and a buffer whose data is shorter than its `byteLength` is an error, so accessors that fit the buffer can be read. A data URI must be base64, which may be percent-encoded. A relative URI's query is dropped, since it means nothing to a file and no asset's name has a `?`, but a `#` is kept as part of the name, since exporters write file names into URIs unencoded. Only the buffers a buffer view uses are read, rather than every buffer, so a leftover buffer that can't be read doesn't fail an import that needs nothing from it. A URI's scheme is found as RFC 3986 defines it, so `C:/mesh.bin` has the scheme `C` and is rejected. Each is `ImportError::Invalid` at the buffer's JSON pointer ("Importing a glTF file", "Error handling") |
| 2026-12-04 | Revised during `import-gltf-geometry`: nodes are imported each before its descendants, so a node's ID is its place in a depth-first walk of the scene. A node in no scene is reported once with its descendants, at the top of its subtree, or for a cycle no root reaches, at its first node, and a file with no scene is reported at `/scenes`. Only the imported hierarchy is checked, so a part of the file that's skipped can't fail the import. A scene root with a parent, which glTF doesn't allow, and which a cycle through a root gives, is an error at the root's JSON pointer, and so is a node the imported hierarchy reaches twice: as a child of two nodes, twice of one, or as a root the scene lists twice. A rotation is normalised, and one with no direction, such as all zeros, is the identity. A transform with a value that isn't finite, such as one too large for an `f32`, which the `gltf` crate reads as infinite, is reported as skipped, with `SkippedFeature::Transform`, and the node keeps the identity, so the scene's world transforms and bounds stay finite. `import` is public from this PR, importing nodes only, and gains meshes, materials, cameras and lights as their PRs land ("Importing a glTF file", "Error handling") |
| 2026-12-04 | Revised during `import-gltf-geometry`: each accessor a primitive reads is checked before the `gltf` crate's reader reads it, since the reader panics otherwise: its type must be one glTF allows for the attribute, with integer UVs and colours normalised and indices not, since the reader converts them whatever the accessor says, and it must have values, a stride no shorter than a value, and values within its buffer view, as must a sparse substitution's indices and values, and a substitution's indices must increase and be less than the accessor's count, since the reader drops those after one that doesn't without a word. Sizes are computed with checked arithmetic, since counts come from the file. A primitive with an accessor that fails is skipped and reported ("Importing a glTF file", "Error handling") |
| 2026-12-04 | Revised during `import-gltf-geometry`: only the meshes the imported nodes place are converted, once each, in the order they're first placed. Besides one with an accessor that can't be read, a primitive is skipped and reported if its attributes' counts differ, its indices aren't whole triangles, it has no triangles, or a position, normal, UV or colour isn't finite. Attributes' counts are compared before any is read. An accessor with only a sparse substitution has a count no buffer view bounds, so a primitive is skipped and reported if its positions are more than 32-bit indices can reach, which bounds the other attributes, or if there isn't the memory for an accessor's values, which bounds its indices. The `gltf` crate's validation rejects an accessor with neither a buffer view nor a sparse substitution, which glTF defines as zeros, and a primitive without `POSITION`, which glTF allows, so a file with either fails the import until a later PR of this slice accepts them. Until materials are imported, every submesh is shaded with glTF's default material, and a file's tangents aren't kept, since no submesh has a normal map. Attributes, morph targets and sets the engine doesn't use are reported by a later PR of this slice ("Importing a glTF file", "Error handling") |
| 2026-12-04 | Revised during `import-gltf-geometry`: every animation and skin is reported at its JSON pointer, whether or not an imported node uses it, and so are an imported node's morph target weights. A converted primitive's morph targets, and each attribute it has that the engine doesn't use, are reported at the primitive: `TANGENT` until submeshes are normal-mapped, `COLOR_n` past 0, `JOINTS_n` and `WEIGHTS_n`, a `TEXCOORD_n` after a gap in the numbering, which glTF doesn't allow, and an application's own `_NAME` attribute. The `gltf` crate's `extras` feature is enabled, since without it the crate's validation rejects a `_NAME` attribute, which glTF allows, and so fails the import ("Importing a glTF file", "Error handling") |
| 2026-12-04 | Revised during `import-gltf-geometry`: a document is validated by the `gltf` crate but for two of its rules that glTF doesn't have, since both fail files glTF allows. An accessor with neither a buffer view nor a sparse substitution is read as all zeros, as glTF defines it, with an RGB colour's alpha 1, but a `NORMAL` with no data gets flat normals, reported as generated, since zeros aren't directions, and a primitive whose positions or indices are all zeros is skipped and reported, since it draws nothing. A primitive without `POSITION` is skipped and reported, as "Error handling" sets out for a submesh with no positions. Every validation error is collected before the document is used, so leaving those two out skips no other check ("Importing a glTF file", "Error handling") |
| 2026-12-04 | Revised during `import-gltf-geometry`: `crates/import/testdata/` holds a quad as a `.gltf`, whose buffer is named with a space and percent-encoded in its URI, and as a `.glb`, and a `.gltf` whose URI leaves its directory. The PNG, and an image named with a space, are added by `import-gltf-materials`, which imports images. `import_file` names the scene in errors by the path it was given, and its directory as the root a URI can't leave, which for a bare file name is `.`, named in errors as "the current directory". A path with no file name, or a file whose name isn't UTF-8 or isn't an asset path, such as `nul.gltf`, is `ImportError::Read`, since the file can't be read through the source. `.gitattributes` marks `.bin` and `.glb` files as binary ("API", "Test plan") |
| 2026-12-06 | Revised during `import-gltf-materials`: only the materials that converted submeshes use are converted, once each, in the order they're first used, and glTF's default material likewise for a primitive with none, so a material nothing uses adds nothing to the scene and isn't reported, as a mesh nothing uses isn't. A skipped primitive's material isn't converted. A material's value outside the range glTF gives it, such as a factor outside [0, 1] or an alpha cutoff below 0, is reported as skipped at its own JSON pointer, such as `/materials/0/pbrMetallicRoughness/metallicFactor`, with `SkippedFeature::MaterialValue`, and glTF's default is used in its place. A colour's components are checked one by one, so a base colour with an out-of-range red keeps its alpha. A material is its factors' constants until a later PR of this slice imports textures, and until then each texture it reads is reported as skipped at its texture info's JSON pointer ("Mapping glTF materials", "Error handling") |
| 2026-12-06 | Revised during `import-gltf-materials`: `KHR_materials_emissive_strength` multiplies the emissive factor, and so the emissive colour's constant, as it will the emissive texture's scale. `KHR_materials_ior` gives the index of refraction, but for an ior of 0, which the extension allows as an infinite index that switches the material to specular-glossiness, which the engine doesn't support, so it's reported as skipped and the default, 1.5, is used. An emissive strength below 0, or an ior between 0 and 1, which the extensions don't allow, is reported as skipped like any other value out of range ("Mapping glTF materials", "Error handling") |
| 2026-12-06 | Revised during `import-gltf-materials`: an image is read and decoded when a texture of a converted material first reads it, and each image no such texture reads is reported as skipped after the meshes are converted. Every image's URI is checked when the file is read, whether or not the image is read later, so a URI with another scheme, or one that leaves the root, fails the import as a buffer's does. An image that can't be read, whose data URI isn't base64, whose buffer view reaches past its buffer, that isn't a PNG or JPEG, or that can't be decoded, is reported as skipped. An image's format is found from its bytes rather than its MIME type, which some files give wrongly. An image more than 16384 pixels a side, the largest 2D image Vulkan implementations commonly allow, or that needs more than 2 GiB to decode, isn't decoded, and is reported as larger than the importer decodes. An image in a buffer view is decoded from the buffer's bytes in place, rather than from a copy. An image is 16-bit if it has more than 8 bits a channel, and 8-bit otherwise. Until a later PR of this slice imports texture inputs, the scene has the decoded images, but no material reads them ("Importing a glTF file", "Error handling") |
| 2026-12-06 | Revised during `import-gltf-materials`: each input reads its texture as the mapping table sets out, with its factor as the texture's scale. An input that reads one channel has its factor in every component of the scale, since only that channel is read. The base colour texture's alpha is read as opacity only when the material masks or blends. A texture's image is found once, when a material first reads it. A texture whose source is in `KHR_texture_basisu`, `EXT_texture_webp` or `MSFT_texture_dds` reads its core `source`, and the extension's source is reported as skipped, with `SkippedFeature::TextureSource`. A texture with no core source, or no source at all, is reported as skipped, with `SkippedFeature::Texture`, and the inputs that read it use their constants, as they do when its image can't be decoded. The `gltf` crate's `allow_empty_texture` feature is enabled, since its validation otherwise fails a texture with no core source, which glTF allows when an extension gives one, and so is its `extensions` feature, which keeps the extensions the crate doesn't know, so the importer can find those sources. A texture nothing reads isn't reported, as a material nothing uses isn't, though its image is. A normal texture's scale that isn't finite, and an occlusion texture's strength outside [0, 1], are reported as skipped like other values out of range. A normal texture's scale beyond half the largest float is kept to it, since the texture's scale is twice that, and normals are normalised after they're read. A texture read at a UV set a submesh doesn't have is reported at the primitive, with `SkippedFeature::MaterialTexture`, and the material, which a submesh with the UV set may share, keeps it: a submesh without an input's UV set reads its constant ("Mapping glTF materials", "Error handling") |
| 2026-12-06 | Revised during `import-gltf-materials`: `KHR_texture_transform` is supported in every kind of texture info. The `gltf` crate reads it only for the core texture info, so for normal and occlusion textures it's read from their extensions' JSON, when the file is read. A file with a transform that isn't valid, in any kind of texture info, fails the import with `ImportError::Parse`, as the crate fails one for the texture infos it parses: a malformed file is rejected, even in an extension, rather than partly imported. Its `texCoord` overrides the texture info's UV set. A transform with a value that isn't finite, such as a number too large for an `f32`, is reported as skipped at its JSON pointer, with `SkippedFeature::TextureTransform`, and the texture is read without it, at the texture info's UV set. A transform is read once for each texture info, so the base colour texture's two inputs report one that can't be used once. A submesh is checked for the UV set each texture an input reads is read at once the transform overrides it, so a texture whose image can't be read isn't reported again for a submesh. A texture whose transform reads a UV set the submesh lacks is reported, and one whose texture info's UV set it lacks, but whose transform's it has, isn't ("Mapping glTF materials", "Error handling") |
| 2026-12-06 | Revised during `import-gltf-materials`: flat normals are generated by giving each triangle its own corners, then welding them, so triangles that share an edge and face the same way share its vertices, rather than each triangle keeping three vertices of its own. Welding merges vertices whose attributes are identical bit for bit, counting -0 and +0 as one, and keeps the order in which each first appears. It sorts the vertices by a hash of their attributes' bits, then by the bits where hashes are equal, rather than keying a hash map by them, so it needs a hash and a few indices for each vertex, rather than a copy of its attributes. Tangents are welded the same way, by a later PR of this slice ("Importing a glTF file") |
| 2026-12-06 | Revised during `import-gltf-materials`: tangents are generated with the `bevy_mikktspace` crate rather than `mikktspace`, which "Risks" names as the alternative. `mikktspace` needs nalgebra 0.26 or glam 0.15, both long out of date, while `bevy_mikktspace` is a safe port of the reference implementation with no dependencies. A corner MikkTSpace gives no tangent, such as one of a triangle with no area that no other triangle lends one to, gets any direction orthogonal to its normal, and every tangent is made orthogonal to its normal again, so all are unit length and orthogonal. A submesh's material is converted before its tangents are generated, since its normal texture's UV set decides them, but after the submesh's other checks, so a skipped primitive's material still isn't converted. A submesh without the UV set gets no tangents, and its normal texture is reported as skipped for it by the check every texture read at a UV set the submesh lacks gets, with `SkippedFeature::MaterialTexture`, rather than by a report of its own, which says the submesh is shaded without its normal map, since a normal map has no constant to fall back on. A normal texture whose image can't be read gives no tangents. Tangents are generated from the normal texture's UVs as its `KHR_texture_transform` gives them, so they follow the image's axes as it's sampled, whether it's rotated, scaled unevenly or mirrored, while the submesh keeps its own UVs. The extension says nothing of tangents, so this follows from what a normal map's X and Y mean. A file's own tangents, which a later PR keeps, are used as the file gives them. Until a later PR of this slice keeps a file's tangents, a normal-mapped submesh's tangents are always generated, and a file's `TANGENT` is reported as skipped ("Importing a glTF file", "Risks") |
| 2026-12-06 | Revised during `import-gltf-materials`: a normal-mapped submesh keeps its primitive's `TANGENT`, and tangents are generated only for one that has none it can keep. A `TANGENT` it can't keep, since the primitive has no `NORMAL`, as glTF says, or it has no data, can't be read, has a count other than the primitive's, or has a value that isn't finite, is reported as skipped, and tangents are generated in its place, rather than the primitive being skipped, since the submesh is still whole without it. A submesh without a normal texture, or whose normal texture is skipped, doesn't keep its `TANGENT`, which is reported as skipped. A `TANGENT` with a tangent of no direction, or a `w` more than 0.001 from ±1, which glTF doesn't allow, is reported and replaced the same way, since either leaves the normal map without a tangent or bitangent. Each `w` within that of ±1 is made exactly ±1, so the renderer can rely on it, and the directions are kept as they are, without checking that they're unit length ("Importing a glTF file", "Error handling") |
| 2026-12-06 | Revised during `import-gltf-materials`: the quad in `crates/import/testdata/` gains a UV set and a material whose base colour reads a 2×2 PNG. The `.gltf` reads it as a file named with a space, `quad colours.png`, and the `.glb` from its binary chunk, so the two still import the same scene. `.gitattributes` marks `.png` files as binary ("Test plan") |
| 2026-12-06 | Revised during `import-gltf-cameras-lights`: a camera with a value outside the range glTF gives it, such as a `yfov` that isn't above 0 and below π, a `znear` that isn't above 0 (or at least 0 when orthographic), a `zfar` that isn't above `znear`, or an `aspectRatio`, `xmag` or `ymag` that isn't above 0, is skipped and reported, with `SkippedFeature::Camera`, and the nodes that place it have none. It's reported at the camera's JSON pointer, with the value's path in the reason, since the whole camera is skipped, where a skipped material value is reported at its own, since only it is replaced. glTF gives these values no defaults to fall back on. A negative `xmag` or `ymag`, which glTF discourages but allows, is skipped too, since it mirrors the view, which `UsdGeomCamera`'s apertures can't say. So is a camera whose values are in range but too large or small for its aperture, focal length or aspect to be finite. A camera whose type's values are missing, such as a `perspective` one with only `orthographic` values, fails the import as invalid glTF. An orthographic camera's `aspect` is `xmag` / `ymag`, since it fixes both. A perspective camera with no `aspectRatio` has a square horizontal aperture, which the viewport replaces. Each camera is converted once, as its first node places it, and one no imported node places isn't imported ("Cameras", "Error handling") |
| 2026-12-06 | Revised during `import-gltf-cameras-lights`: a light with a value outside the range `KHR_lights_punctual` gives it, such as a negative or infinite intensity, a range that isn't above 0, a colour component outside [0, 1], or cone angles that don't keep 0 ≤ inner < outer ≤ π/2, is skipped and reported, with `SkippedFeature::Light`, and the nodes that place it have none, as a camera is. A value is skipped rather than replaced by the extension's default, since cone angles depend on each other, and a default intensity or range could light a scene very differently. A directional light's range, which the extension says has no effect, is dropped unchecked, so a sun an exporter gives a range of 0 is still imported. A malformed light, such as a spot light without `spot`, fails the import as invalid glTF, and errors write the `gltf` crate's camel-case extension names, such as `khrLightsPunctual`, as the file does ("Lights", "Error handling") |
| 2026-12-06 | Revised during `import-gltf-cameras-lights`: the quad in `crates/import/testdata/` gains a node placing a perspective camera, and one placing a directional `KHR_lights_punctual` light, in both the `.gltf` and the `.glb`, so a file read from disk is checked to import both. The sun has daylight's illuminance, 100,000 lux, so a renderer exposed for daylight shows the quad. The `.glb` is built from the `.gltf`, its `.bin` and its PNG by a test helper: a test checks that the committed file is what it builds, and an ignored test rewrites it ("Test plan") |
| 2026-12-06 | Revised during `import-samples`: flat normals no longer weld only when bit for bit identical. Faces in one plane can get normals that round differently in their last bits, which split Khronos' SimpleSparseAccessor and would split any flat mesh off the axes. So before welding, each corner's flat normal is replaced by the first earlier normal, at a corner whose other attributes are identical, that's within 1e-5 of it, about 0.0006°. Corners that face the same way then share a vertex. Welding itself still merges only identical vertices, and tangents are welded as before. Face normals are also divided by their length, rather than multiplied by its reciprocal, so a normal along an axis is exact ("Importing a glTF file") |
| 2026-12-06 | Revised after `import-samples`: `import-usd` is deferred until `0005-scene-rendering` is implemented. Every glTF slice is merged, and they give the viewer all it needs, so rendering comes first. The slice is unchanged, and resumes with the revision of this document that designs it ("Non-goals", "Implementation slices") |
| 2026-12-07 | Revised during design 0005's `render-cameras`, for ADR 0008: the scene model's plain value types move to `clockwork-types`, which the renderer shares, rather than being copied into it. They're `Aabb`, `LightKind`, `ColorSpace`, `Channel`, `UvTransform`, `ImageFormat`, and the sampler description, `Sampler`, `Filter`, `MipmapMode` and `Wrap`. `clockwork-scene` re-exports them, so the importers' imports don't change. `Camera` becomes a name and a `clockwork_types::Lens`, the same `UsdGeomCamera` parameters the renderer's snapshot holds, so the glTF camera importer sets `camera.lens`'s fields. Behaviour is unchanged. |
| 2026-12-16 | Revised during `render-viewer`: the samples gain 30 models for evaluating the viewer, chosen because they use only what the renderer draws: showcase models, the `Compare*` material tests, light tests, and texture and vertex tests. Each has a sample test, as the others do, so the importer is tested against them too. LightVisibility was considered and left out, since the file doesn't import: see `TODO.md` ("Test plan") |
