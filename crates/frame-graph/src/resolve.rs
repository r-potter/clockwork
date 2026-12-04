//! Resolving a technique file (design 0003, "Techniques"): turning the
//! types that mirror it into a [`GraphDesc`] and the programs it names.
//!
//! Resolving reads what parsing left for it: names, which it looks up in
//! the name table, and values with several forms, such as a texture's size.
//! It reports every mistake it finds, each at the value it's about, rather
//! than stopping at the first, and leaves to compiling what a description
//! built in Rust could get wrong too, such as a cube map whose layers
//! aren't a multiple of six.
//!
//! It resolves the file's declarations, its programs, samplers, textures
//! and buffers, here, and its passes in [`passes`]: each pass's kind, what
//! records it, its queue and side effects, with its attachments, reads and
//! writes in [`uses`], its bindings in [`bindings`], and its repeat and
//! dispatch in [`repeats`].

mod bindings;
mod passes;
mod repeats;
mod uses;

use std::collections::HashMap;
use std::ops::Range;

use clockwork_rhi::{Access, AccessSet, AddressMode, Extent3d, Filter, Format, TextureDimension};
use toml::Spanned;

use crate::desc::{
    BufferId, GraphDesc, ImportDesc, MipCount, OUTPUT, SamplerId, SamplerSettings, TextureId,
    TextureSize, TransientTexture,
};
use crate::names::Named;
use crate::technique_file::{
    BufferEntry, FileError, FileValue, ImportEntry, ProgramEntry, SamplerEntry, TechniqueFile,
    TextureEntry,
};

/// A program a technique file names, for loading to compile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ProgramSource {
    /// Its name, which passes and recorders know it by.
    pub(crate) name: String,
    /// Its Slang source file's name, in `assets/shaders/`.
    pub(crate) source: String,
    /// Its entry points.
    pub(crate) entry_points: EntryPoints,
}

/// A program's entry points: a vertex and a fragment one, or a compute one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum EntryPoints {
    /// A program that rasterizes.
    Raster {
        /// The vertex entry point.
        vertex: String,
        /// The fragment entry point.
        fragment: String,
    },
    /// A program that computes.
    Compute {
        /// The compute entry point.
        compute: String,
    },
}

/// A resolved technique file: its description, and the programs to compile
/// for it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ResolvedTechnique {
    /// The description.
    pub(crate) desc: GraphDesc,
    /// The programs, in the order they're written.
    pub(crate) programs: Vec<ProgramSource>,
}

/// Resolves `file` into a description named `label`, and its programs.
///
/// # Errors
///
/// Returns every mistake in the file, in the order they're written.
pub(crate) fn resolve(
    file: &TechniqueFile,
    label: &str,
) -> Result<ResolvedTechnique, Vec<FileError>> {
    let desc = GraphDesc::new(label);
    let output = desc.output();
    let mut resolver = Resolver {
        resolved: ResolvedTechnique {
            desc,
            programs: Vec::new(),
        },
        program_kinds: HashMap::new(),
        sampler_ids: HashMap::new(),
        texture_ids: HashMap::from([(OUTPUT.to_owned(), Some(output))]),
        buffer_ids: HashMap::new(),
        errors: Vec::new(),
    };
    for (name, program) in &file.programs {
        resolver.program(name, program);
    }
    for (name, sampler) in &file.samplers {
        resolver.sampler(name, sampler);
    }
    for (name, texture) in &file.textures {
        resolver.texture(name, texture);
    }
    for (name, buffer) in &file.buffers {
        resolver.buffer(name, buffer);
    }
    for pass in &file.passes {
        resolver.pass(pass);
    }

    let Resolver {
        resolved,
        mut errors,
        ..
    } = resolver;
    if errors.is_empty() {
        Ok(resolved)
    } else {
        errors.sort_by_key(|error| error.span.as_ref().map(|span| span.start));
        Err(errors)
    }
}

/// What's resolved so far, and the mistakes found.
struct Resolver {
    /// The description and programs resolved so far.
    resolved: ResolvedTechnique,
    /// Every program the file declares, by name, with whether it's a
    /// compute program, or `None` if it has a mistake of its own, so a pass
    /// that uses it isn't reported for it too.
    program_kinds: HashMap<String, Option<bool>>,
    /// Every sampler the file declares, by name, with its ID, or `None` if
    /// it has a mistake of its own.
    sampler_ids: HashMap<String, Option<SamplerId>>,
    /// Every texture the file declares, and the output, by name, with its
    /// ID, or `None` if it has a mistake of its own, so a pass that uses it
    /// isn't reported for it too.
    texture_ids: HashMap<String, Option<TextureId>>,
    /// Every buffer the file declares, by name, with its ID, or `None` if it
    /// has a mistake of its own, so a pass that uses it isn't reported for
    /// it too.
    buffer_ids: HashMap<String, Option<BufferId>>,
    /// The mistakes found so far.
    errors: Vec<FileError>,
}

impl Resolver {
    /// Records a mistake at `span`.
    fn error(&mut self, span: Range<usize>, message: String) {
        self.errors.push(FileError {
            span: Some(span),
            message,
        });
    }

    /// The value `name` names, or `None`, recording the mistake, if none
    /// does.
    fn named<T: Named>(&mut self, name: &Spanned<String>) -> Option<T> {
        self.lookup(name.span(), name.as_ref())
    }

    /// The value `name`, written at `span`, names, or `None`, recording the
    /// mistake, if none does.
    fn lookup<T: Named>(&mut self, span: Range<usize>, name: &str) -> Option<T> {
        T::from_name(name)
            .map_err(|message| self.error(span, message))
            .ok()
    }

    /// Resolves the program `name`.
    fn program(&mut self, name: &Spanned<String>, program: &Spanned<ProgramEntry>) {
        let entry = program.as_ref();
        let entry_points = match (&entry.vertex, &entry.fragment, &entry.compute) {
            (Some(vertex), Some(fragment), None) => EntryPoints::Raster {
                vertex: vertex.as_ref().clone(),
                fragment: fragment.as_ref().clone(),
            },
            (None, None, Some(compute)) => EntryPoints::Compute {
                compute: compute.as_ref().clone(),
            },
            _ => {
                self.error(
                    program.span(),
                    format!(
                        "program {:?} needs a `vertex` and a `fragment` entry point, or a \
                         `compute` one",
                        name.as_ref()
                    ),
                );
                self.program_kinds.insert(name.as_ref().clone(), None);
                return;
            }
        };
        let is_compute = matches!(entry_points, EntryPoints::Compute { .. });
        self.program_kinds
            .insert(name.as_ref().clone(), Some(is_compute));
        self.resolved.programs.push(ProgramSource {
            name: name.as_ref().clone(),
            source: entry.source.as_ref().clone(),
            entry_points,
        });
    }

    /// Resolves the sampler `name`.
    fn sampler(&mut self, name: &Spanned<String>, sampler: &Spanned<SamplerEntry>) {
        self.sampler_ids.insert(name.as_ref().clone(), None);
        let entry = sampler.as_ref();
        // Looked up once, so a mistake in it is reported once, not for each
        // filter it stands for.
        let general = entry
            .filter
            .as_ref()
            .map(|filter| self.named::<Filter>(filter));
        let mut filter =
            |specific: &Option<Spanned<String>>, key: &str, what: &str| match (specific, general) {
                (Some(specific), _) => self.named::<Filter>(specific),
                (None, Some(general)) => general,
                (None, None) => {
                    self.error(
                        sampler.span(),
                        format!(
                            "sampler {:?} has no filter for {what}: give `filter` or `{key}`",
                            name.as_ref()
                        ),
                    );
                    None
                }
            };
        let mag_filter = filter(&entry.mag_filter, "mag-filter", "magnifying");
        let min_filter = filter(&entry.min_filter, "min-filter", "minifying");
        let mip_filter = filter(&entry.mip_filter, "mip-filter", "between mips");
        let address_modes = match &entry.address {
            Some(address) => self.address_modes(address),
            None => {
                self.error(
                    sampler.span(),
                    format!("sampler {:?} has no `address`", name.as_ref()),
                );
                None
            }
        };

        if let (Some(mag_filter), Some(min_filter), Some(mip_filter), Some(address_modes)) =
            (mag_filter, min_filter, mip_filter, address_modes)
        {
            let id = self.resolved.desc.sampler(
                name.as_ref(),
                SamplerSettings {
                    mag_filter,
                    min_filter,
                    mip_filter,
                    address_modes,
                },
            );
            self.sampler_ids.insert(name.as_ref().clone(), Some(id));
        }
    }

    /// A sampler's address modes: a name for every axis, or a list of three.
    fn address_modes(&mut self, address: &Spanned<FileValue>) -> Option<[AddressMode; 3]> {
        match address.as_ref() {
            FileValue::String(mode) => Some([self.lookup(address.span(), mode)?; 3]),
            FileValue::Array(modes)
                if modes.len() == 3
                    && modes.iter().all(|mode| mode.as_ref().as_str().is_some()) =>
            {
                // Each name is looked up, so each that isn't one is reported,
                // at the name.
                let modes: Vec<_> = modes
                    .iter()
                    .filter_map(|mode| Some((mode.span(), mode.as_ref().as_str()?)))
                    .map(|(span, mode)| self.lookup(span, mode))
                    .collect();
                let [u, v, w] = modes[..] else {
                    unreachable!("the list has three names")
                };
                Some([u?, v?, w?])
            }
            _ => {
                self.error(
                    address.span(),
                    "an address mode is a name, or a list of three names, for u, v and w"
                        .to_owned(),
                );
                None
            }
        }
    }

    /// Resolves the texture `name`.
    fn texture(&mut self, name: &Spanned<String>, texture: &Spanned<TextureEntry>) {
        if name.as_ref() == OUTPUT {
            self.error(
                name.span(),
                "\"output\" is the texture the frame renders to, which a file doesn't declare"
                    .to_owned(),
            );
            return;
        }
        self.texture_ids.insert(name.as_ref().clone(), None);
        let entry = texture.as_ref();
        if let Some(import) = &entry.import {
            let created = [
                ("format", entry.format.as_ref().map(Spanned::span)),
                ("size", entry.size.as_ref().map(Spanned::span)),
                ("dimension", entry.dimension.as_ref().map(Spanned::span)),
                ("mips", entry.mips.as_ref().map(Spanned::span)),
                ("layers", entry.layers.as_ref().map(Spanned::span)),
                ("persistent", entry.persistent.as_ref().map(Spanned::span)),
            ];
            self.imported_has("texture", name, &created);
            if let Some(import) = self.import(import) {
                let id = self.resolved.desc.import_texture(name.as_ref(), import);
                self.texture_ids.insert(name.as_ref().clone(), Some(id));
            }
            return;
        }

        let format = match &entry.format {
            Some(format) => self.named::<Format>(format),
            None => self.missing(texture.span(), "texture", name, "format"),
        };
        let size = match &entry.size {
            Some(size) => self.size(name, size),
            None => self.missing(texture.span(), "texture", name, "size"),
        };
        let dimension = match &entry.dimension {
            Some(dimension) => self.named::<TextureDimension>(dimension),
            None => Some(TextureDimension::D2),
        };
        let mips = match &entry.mips {
            Some(mips) => self.mips(name, mips),
            None => Some(MipCount::Count(1)),
        };
        let layers = entry.layers.as_ref().map_or(1, |layers| *layers.as_ref());

        if let (Some(format), Some(size), Some(dimension), Some(mips)) =
            (format, size, dimension, mips)
        {
            let desc = TransientTexture {
                dimension,
                format,
                size,
                mips,
                layers,
            };
            let id = if is_persistent(entry.persistent.as_ref()) {
                self.resolved.desc.persistent_texture(name.as_ref(), desc)
            } else {
                self.resolved.desc.transient_texture(name.as_ref(), desc)
            };
            self.texture_ids.insert(name.as_ref().clone(), Some(id));
        }
    }

    /// A texture's size: `"output"`, `{ relative = "output", scale }`, or a
    /// fixed `[width, height]` or `[width, height, depth]`.
    fn size(&mut self, name: &Spanned<String>, size: &Spanned<FileValue>) -> Option<TextureSize> {
        let resolved = match size.as_ref() {
            FileValue::String(output) if output == OUTPUT => {
                Some(TextureSize::Output { scale: 1.0 })
            }
            FileValue::Table(table) if table.len() == 2 => {
                let relative = table.get("relative").map(Spanned::as_ref);
                match (relative, table.get("scale")) {
                    (Some(FileValue::String(output)), Some(scale)) if output == OUTPUT => {
                        number(scale.as_ref()).map(|scale| TextureSize::Output { scale })
                    }
                    _ => None,
                }
            }
            FileValue::Array(texels) if matches!(texels.len(), 2 | 3) => {
                let texels: Option<Vec<u32>> =
                    texels.iter().map(|texel| count(texel.as_ref())).collect();
                texels.map(|texels| {
                    TextureSize::Fixed(Extent3d {
                        width: texels[0],
                        height: texels[1],
                        depth: texels.get(2).copied().unwrap_or(1),
                    })
                })
            }
            _ => None,
        };
        if resolved.is_none() {
            self.error(
                size.span(),
                format!(
                    "the size of texture {:?} is \"output\", {{ relative = \"output\", scale = \
                     0.5 }}, [width, height] or [width, height, depth]",
                    name.as_ref()
                ),
            );
        }
        resolved
    }

    /// How many mips a texture has: a count, or `"full"`.
    fn mips(&mut self, name: &Spanned<String>, mips: &Spanned<FileValue>) -> Option<MipCount> {
        let resolved = match mips.as_ref() {
            FileValue::String(full) if full == "full" => Some(MipCount::Full),
            value => count(value).map(MipCount::Count),
        };
        if resolved.is_none() {
            self.error(
                mips.span(),
                format!(
                    "the mips of texture {:?} are a count or \"full\"",
                    name.as_ref()
                ),
            );
        }
        resolved
    }

    /// Resolves the buffer `name`.
    fn buffer(&mut self, name: &Spanned<String>, buffer: &Spanned<BufferEntry>) {
        self.buffer_ids.insert(name.as_ref().clone(), None);
        let entry = buffer.as_ref();
        if let Some(import) = &entry.import {
            let created = [
                ("size", entry.size.as_ref().map(Spanned::span)),
                ("persistent", entry.persistent.as_ref().map(Spanned::span)),
            ];
            self.imported_has("buffer", name, &created);
            if let Some(import) = self.import(import) {
                let id = self.resolved.desc.import_buffer(name.as_ref(), import);
                self.buffer_ids.insert(name.as_ref().clone(), Some(id));
            }
            return;
        }

        let Some(size) = entry.size.as_ref() else {
            self.missing::<()>(buffer.span(), "buffer", name, "size");
            return;
        };
        let id = if is_persistent(entry.persistent.as_ref()) {
            self.resolved
                .desc
                .persistent_buffer(name.as_ref(), *size.as_ref())
        } else {
            self.resolved
                .desc
                .transient_buffer(name.as_ref(), *size.as_ref())
        };
        self.buffer_ids.insert(name.as_ref().clone(), Some(id));
    }

    /// Records each of `keys` written, at its span, for an imported
    /// resource, a `kind` called `name`, which has only the accesses it's
    /// imported in.
    fn imported_has(
        &mut self,
        kind: &str,
        name: &Spanned<String>,
        keys: &[(&str, Option<Range<usize>>)],
    ) {
        for (key, span) in keys {
            if let Some(span) = span {
                self.error(
                    span.clone(),
                    format!(
                        "{kind} {:?} is imported, so it has no `{key}`: the caller's {kind} has \
                         its own",
                        name.as_ref()
                    ),
                );
            }
        }
    }

    /// Records that a `kind` called `name`, at `span`, has no `key`, which
    /// it needs, and returns `None`.
    fn missing<T>(
        &mut self,
        span: Range<usize>,
        kind: &str,
        name: &Spanned<String>,
        key: &str,
    ) -> Option<T> {
        self.error(span, format!("{kind} {:?} has no `{key}`", name.as_ref()));
        None
    }

    /// The accesses an imported resource is in before and after the frame.
    fn import(&mut self, import: &Spanned<ImportEntry>) -> Option<ImportDesc> {
        let entry = import.as_ref();
        let before = self.accesses(&entry.before);
        let after = self.accesses(&entry.after);
        Some(ImportDesc {
            before: before?,
            after: after?,
        })
    }

    /// Accesses: a name, or a list of them.
    fn accesses(&mut self, accesses: &Spanned<FileValue>) -> Option<AccessSet> {
        // Each name with its span, so a mistake in one is reported at it.
        let names: Option<Vec<(Range<usize>, &str)>> = match accesses.as_ref() {
            FileValue::String(name) => Some(vec![(accesses.span(), name)]),
            FileValue::Array(names) if !names.is_empty() => names
                .iter()
                .map(|name| Some((name.span(), name.as_ref().as_str()?)))
                .collect(),
            _ => None,
        };
        let Some(names) = names else {
            self.error(
                accesses.span(),
                "accesses are a name, or a list of one or more names".to_owned(),
            );
            return None;
        };
        // Each name is looked up, so each that isn't one is reported, at the
        // name.
        let looked_up: Vec<Option<Access>> = names
            .into_iter()
            .map(|(span, name)| self.lookup(span, name))
            .collect();
        let looked_up: Vec<Access> = looked_up.into_iter().collect::<Option<_>>()?;
        let (&first, rest) = looked_up.split_first()?;
        Some(
            rest.iter()
                .fold(AccessSet::from(first), |set, &access| set | access),
        )
    }
}

/// Whether `persistent`, which is false if it's left out, is true.
fn is_persistent(persistent: Option<&Spanned<bool>>) -> bool {
    persistent.is_some_and(|persistent| *persistent.as_ref())
}

/// `value` as a count, if it's an integer a `u32` holds.
fn count(value: &FileValue) -> Option<u32> {
    match value {
        FileValue::Integer(integer) => u32::try_from(*integer).ok(),
        _ => None,
    }
}

/// `value` as a number, if it's a float or an integer, as the `f32` a
/// scale, a clear colour or a constant is. One out of the range of an
/// `f32` becomes infinite, which a constant rejects.
fn number(value: &FileValue) -> Option<f32> {
    match value {
        FileValue::Float(float) => Some(*float as f32),
        FileValue::Integer(integer) => Some(*integer as f32),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::technique_file::parse;

    /// Resolves `text`, which must parse.
    pub(super) fn resolve_text(text: &str) -> Result<ResolvedTechnique, Vec<FileError>> {
        resolve(&parse(text).expect("the file parses"), "test")
    }

    /// The errors resolving `text` reports, each as `path:line:column:
    /// message`.
    pub(super) fn errors(text: &str) -> Vec<String> {
        resolve_text(text)
            .expect_err("the file has mistakes")
            .iter()
            .map(|error| error.located("test.toml", text))
            .collect()
    }

    /// The design's triangle's programs and sampler, and every form of a
    /// program and a sampler, resolve to what the API would build, in the
    /// order they're written.
    #[test]
    fn programs_and_samplers_resolve() {
        let resolved = resolve_text(
            r#"
[programs.triangle]
source = "triangle.slang"
vertex = "vertexMain"
fragment = "fragmentMain"

[programs.present]
source = "present.slang"
vertex = "fullscreenVertex"
fragment = "presentFragment"

[programs.downsample]
source = "bloom.slang"
compute = "downsample"

[samplers.nearest]
filter = "nearest"
address = "clamp-to-edge"

[samplers.mixed]
filter = "linear"
mip-filter = "nearest"
address = ["repeat", "mirrored-repeat", "clamp-to-edge"]
"#,
        )
        .expect("the programs and samplers resolve");

        let program = |name: &str, source: &str, entry_points| ProgramSource {
            name: name.to_owned(),
            source: source.to_owned(),
            entry_points,
        };
        let raster = |vertex: &str, fragment: &str| EntryPoints::Raster {
            vertex: vertex.to_owned(),
            fragment: fragment.to_owned(),
        };
        assert_eq!(
            resolved.programs,
            [
                program(
                    "triangle",
                    "triangle.slang",
                    raster("vertexMain", "fragmentMain")
                ),
                program(
                    "present",
                    "present.slang",
                    raster("fullscreenVertex", "presentFragment")
                ),
                program(
                    "downsample",
                    "bloom.slang",
                    EntryPoints::Compute {
                        compute: "downsample".to_owned()
                    }
                ),
            ]
        );

        let mut desc = GraphDesc::new("test");
        desc.sampler(
            "nearest",
            SamplerSettings::new(Filter::Nearest, AddressMode::ClampToEdge),
        );
        desc.sampler(
            "mixed",
            SamplerSettings {
                mag_filter: Filter::Linear,
                min_filter: Filter::Linear,
                mip_filter: Filter::Nearest,
                address_modes: [
                    AddressMode::Repeat,
                    AddressMode::MirroredRepeat,
                    AddressMode::ClampToEdge,
                ],
            },
        );
        assert_eq!(resolved.desc, desc);
    }

    /// Every mistake in a program or sampler is reported, at the value it's
    /// about, in the order they're written: entry points that aren't a
    /// raster or compute program's, a filter with neither `filter` nor its
    /// own key, a missing address, an address that isn't one name or three,
    /// and names that aren't a filter or address mode, each once and at the
    /// name, even in a list.
    #[test]
    fn program_and_sampler_mistakes_are_reported() {
        let text = r#"[programs.both]
source = "both.slang"
vertex = "v"
compute = "c"

[programs.neither]
source = "neither.slang"

[samplers.unaddressed]
filter = "cubic"

[samplers.partial]
mag-filter = "linear"
min-filter = "linear"
address = ["repeat", "repeat"]

[samplers.typed]
filter = "linear"
address = ["repeat", 1, "repeat"]

[samplers.misnamed]
filter = "linear"
address = ["repeat", "wrap", "warp"]
"#;
        assert_eq!(
            errors(text),
            [
                "test.toml:1:1: program \"both\" needs a `vertex` and a `fragment` entry point, \
                 or a `compute` one",
                "test.toml:6:1: program \"neither\" needs a `vertex` and a `fragment` entry \
                 point, or a `compute` one",
                "test.toml:9:1: sampler \"unaddressed\" has no `address`",
                "test.toml:10:10: \"cubic\" isn't a filter: one of nearest, linear",
                "test.toml:12:1: sampler \"partial\" has no filter for between mips: give \
                 `filter` or `mip-filter`",
                "test.toml:15:11: an address mode is a name, or a list of three names, for u, \
                 v and w",
                "test.toml:19:11: an address mode is a name, or a list of three names, for u, \
                 v and w",
                "test.toml:23:22: \"wrap\" isn't an address mode: one of repeat, \
                 mirrored-repeat, clamp-to-edge",
                "test.toml:23:30: \"warp\" isn't an address mode: one of repeat, \
                 mirrored-repeat, clamp-to-edge",
            ]
        );
    }

    /// The design's triangle's texture, and every form of a texture and a
    /// buffer, resolve to what the API would build, in the order they're
    /// written.
    #[test]
    fn textures_and_buffers_resolve() {
        let resolved = resolve_text(
            r#"
[textures.scene]
format = "rgba16-float"
size = "output"

[textures.bloom]
format = "rgba16-float"
size = { relative = "output", scale = 0.5 }
mips = "full"

[textures.history]
format = "rgba8-unorm"
size = { relative = "output", scale = 1 }
persistent = true

[textures.volume]
format = "r32-uint"
size = [32, 16, 8]
dimension = "3d"
mips = 3

[textures.sky]
format = "rgba16-float"
size = [64, 64]
dimension = "cube"
layers = 6

[textures.shadow]
import = { before = "fragment-shader-sampled-read", after = ["fragment-shader-sampled-read", "compute-shader-sampled-read"] }

[buffers.particles]
size = 4096

[buffers.counts]
size = 16
persistent = true

[buffers.readback]
import = { before = "none", after = "copy-write" }
"#,
        )
        .expect("the textures and buffers resolve");
        assert!(resolved.programs.is_empty());

        let mut desc = GraphDesc::new("test");
        desc.transient_texture(
            "scene",
            TransientTexture::new(Format::Rgba16Float, TextureSize::Output { scale: 1.0 }),
        );
        desc.transient_texture(
            "bloom",
            TransientTexture {
                mips: MipCount::Full,
                ..TransientTexture::new(Format::Rgba16Float, TextureSize::Output { scale: 0.5 })
            },
        );
        desc.persistent_texture(
            "history",
            TransientTexture::new(Format::Rgba8Unorm, TextureSize::Output { scale: 1.0 }),
        );
        desc.transient_texture(
            "volume",
            TransientTexture {
                dimension: TextureDimension::D3,
                mips: MipCount::Count(3),
                ..TransientTexture::new(
                    Format::R32Uint,
                    TextureSize::Fixed(Extent3d {
                        width: 32,
                        height: 16,
                        depth: 8,
                    }),
                )
            },
        );
        desc.transient_texture(
            "sky",
            TransientTexture {
                dimension: TextureDimension::Cube,
                layers: 6,
                ..TransientTexture::new(
                    Format::Rgba16Float,
                    TextureSize::Fixed(Extent3d::new_2d(64, 64)),
                )
            },
        );
        desc.import_texture(
            "shadow",
            ImportDesc {
                before: Access::FragmentShaderSampledRead.into(),
                after: Access::FragmentShaderSampledRead | Access::ComputeShaderSampledRead,
            },
        );
        desc.transient_buffer("particles", 4096);
        desc.persistent_buffer("counts", 16);
        desc.import_buffer(
            "readback",
            ImportDesc {
                before: Access::None.into(),
                after: Access::CopyWrite.into(),
            },
        );
        assert_eq!(resolved.desc, desc);
    }

    /// Every mistake in a texture or buffer is reported, at the value it's
    /// about, in the order they're written: declaring the output, missing
    /// keys, values with none of their forms, a name that isn't a
    /// dimension, an access that isn't one, reported at its name in a list,
    /// and an import with more than its accesses.
    #[test]
    fn texture_and_buffer_mistakes_are_reported() {
        let text = r#"[textures.output]
format = "rgba8-unorm"

[textures.unsized]
dimension = "2D"

[textures.odd]
format = "rgba8-unorm"
size = [1, 2, 3, 4]
mips = "all"

[textures.imported]
format = "rgba8-unorm"
import = { before = [], after = "present" }

[textures.misnamed]
import = { before = ["none", "vertex-read"], after = "present" }

[buffers.unsized]
persistent = true

[buffers.imported]
size = 16
import = { before = "none", after = 3 }
"#;
        assert_eq!(
            errors(text),
            [
                "test.toml:1:11: \"output\" is the texture the frame renders to, which a file \
                 doesn't declare",
                "test.toml:4:1: texture \"unsized\" has no `format`",
                "test.toml:4:1: texture \"unsized\" has no `size`",
                "test.toml:5:13: \"2D\" isn't a dimension: one of 2d, 3d, cube",
                "test.toml:9:8: the size of texture \"odd\" is \"output\", { relative = \
                 \"output\", scale = 0.5 }, [width, height] or [width, height, depth]",
                "test.toml:10:8: the mips of texture \"odd\" are a count or \"full\"",
                "test.toml:13:10: texture \"imported\" is imported, so it has no `format`: the \
                 caller's texture has its own",
                "test.toml:14:21: accesses are a name, or a list of one or more names",
                "test.toml:17:30: \"vertex-read\" isn't an access: one of none, indirect-read, \
                 index-read, vertex-shader-read, fragment-shader-read, \
                 fragment-shader-sampled-read, compute-shader-read, \
                 compute-shader-sampled-read, compute-shader-write, color-attachment-read, \
                 color-attachment-write, depth-attachment-read, depth-attachment-write, \
                 copy-read, copy-write, host-write, host-read, present, acquired",
                "test.toml:19:1: buffer \"unsized\" has no `size`",
                "test.toml:23:8: buffer \"imported\" is imported, so it has no `size`: the \
                 caller's buffer has its own",
                "test.toml:24:37: accesses are a name, or a list of one or more names",
            ]
        );
    }
}
