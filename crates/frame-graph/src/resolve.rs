//! Resolving a technique file (design 0003, "Techniques"): turning the
//! types that mirror it into a [`GraphDesc`] and the programs it names.
//!
//! Resolving reads what parsing left for it: names, which it looks up in
//! the name table, and values with several forms, such as a sampler's
//! address modes. It reports every mistake it finds, each at the value it's
//! about, rather than stopping at the first, and leaves to compiling what a
//! description built in Rust could get wrong too.
//!
//! So far it resolves the file's programs and samplers. Its textures,
//! buffers and passes follow, in `graph-techniques`.

use std::ops::Range;

use clockwork_rhi::{AddressMode, Filter};
use toml::Spanned;

use crate::desc::{GraphDesc, SamplerSettings};
use crate::names::Named;
use crate::technique_file::{FileError, FileValue, ProgramEntry, SamplerEntry, TechniqueFile};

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
pub(crate) struct Resolved {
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
pub(crate) fn resolve(file: &TechniqueFile, label: &str) -> Result<Resolved, Vec<FileError>> {
    let mut resolver = Resolver {
        resolved: Resolved {
            desc: GraphDesc::new(label),
            programs: Vec::new(),
        },
        errors: Vec::new(),
    };
    for (name, program) in &file.programs {
        resolver.program(name, program);
    }
    for (name, sampler) in &file.samplers {
        resolver.sampler(name, sampler);
    }

    let Resolver {
        resolved,
        mut errors,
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
    resolved: Resolved,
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
                return;
            }
        };
        self.resolved.programs.push(ProgramSource {
            name: name.as_ref().clone(),
            source: entry.source.as_ref().clone(),
            entry_points,
        });
    }

    /// Resolves the sampler `name`.
    fn sampler(&mut self, name: &Spanned<String>, sampler: &Spanned<SamplerEntry>) {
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
            self.resolved.desc.sampler(
                name.as_ref(),
                SamplerSettings {
                    mag_filter,
                    min_filter,
                    mip_filter,
                    address_modes,
                },
            );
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::technique_file::parse;

    /// Resolves `text`, which must parse.
    fn resolve_text(text: &str) -> Result<Resolved, Vec<FileError>> {
        resolve(&parse(text).expect("the file parses"), "test")
    }

    /// The errors resolving `text` reports, each as `path:line:column:
    /// message`.
    fn errors(text: &str) -> Vec<String> {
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
}
