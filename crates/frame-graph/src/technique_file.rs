//! Technique files as written (design 0003, "Techniques"): TOML, parsed
//! with `serde` into types that mirror the file, which resolving turns into
//! a `GraphDesc`.
//!
//! Parsing checks the file's structure: its tables and keys, which are
//! kebab case and checked against the types, so a misspelled key is an
//! error, and the types of values that have one form. A value that takes
//! several forms, such as a texture's size, which is `"output"`, a table
//! scaling the output, or a fixed `[width, height]`, is kept as a
//! [`FileValue`], for resolving to read and report on with a message that
//! says what it can be. So are names, such as formats and accesses, which
//! resolving looks up. Every value keeps its span, the bytes of the file
//! it was parsed from, and so does each item of a list or a table, so an
//! error points at it.

use std::fmt;
use std::ops::Range;

use indexmap::IndexMap;
use serde::Deserialize;
use serde::de::{self, Deserializer, MapAccess, SeqAccess, Visitor};
use toml::Spanned;
use toml::value::Datetime;
use toml_datetime::de::VisitMap;

/// A technique file, as written.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
pub(crate) struct TechniqueFile {
    /// Its programs, by name, in the order they're written.
    #[serde(default)]
    pub(crate) programs: IndexMap<Spanned<String>, Spanned<ProgramEntry>>,
    /// Its samplers, by name, in the order they're written.
    #[serde(default)]
    pub(crate) samplers: IndexMap<Spanned<String>, Spanned<SamplerEntry>>,
    /// Its textures, by name, besides the output, in the order they're
    /// written.
    #[serde(default)]
    pub(crate) textures: IndexMap<Spanned<String>, Spanned<TextureEntry>>,
    /// Its buffers, by name, in the order they're written.
    #[serde(default)]
    pub(crate) buffers: IndexMap<Spanned<String>, Spanned<BufferEntry>>,
    /// Its passes, in the order they're written.
    #[serde(default)]
    pub(crate) passes: Vec<Spanned<PassEntry>>,
}

/// A program: its Slang source, in `assets/shaders/`, and its entry points,
/// a vertex and a fragment one, or a compute one.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
pub(crate) struct ProgramEntry {
    /// The source file's name.
    pub(crate) source: Spanned<String>,
    /// The vertex entry point.
    pub(crate) vertex: Option<Spanned<String>>,
    /// The fragment entry point.
    pub(crate) fragment: Option<Spanned<String>>,
    /// The compute entry point.
    pub(crate) compute: Option<Spanned<String>>,
}

/// A sampler: its filters, one for all three or each of its own, and its
/// address modes, one name for every axis or a list of three.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
pub(crate) struct SamplerEntry {
    /// The filter when magnified, minified and between mips, unless one of
    /// those is given.
    pub(crate) filter: Option<Spanned<String>>,
    /// The filter when magnified.
    pub(crate) mag_filter: Option<Spanned<String>>,
    /// The filter when minified.
    pub(crate) min_filter: Option<Spanned<String>>,
    /// The filter between mips.
    pub(crate) mip_filter: Option<Spanned<String>>,
    /// The address mode: a name, or a list of three, for u, v and w.
    pub(crate) address: Option<Spanned<FileValue>>,
}

/// A texture the graph creates, transient or persistent, or one it imports.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
pub(crate) struct TextureEntry {
    /// Its format's name.
    pub(crate) format: Option<Spanned<String>>,
    /// Its size: `"output"`, `{ relative = "output", scale = 0.5 }`, or
    /// `[width, height]` or `[width, height, depth]`.
    pub(crate) size: Option<Spanned<FileValue>>,
    /// Its dimension: `"2d"`, the default, `"cube"` or `"3d"`.
    pub(crate) dimension: Option<Spanned<String>>,
    /// How many mips it has: a count, or `"full"`.
    pub(crate) mips: Option<Spanned<FileValue>>,
    /// How many layers it has.
    pub(crate) layers: Option<Spanned<u32>>,
    /// Whether its contents are kept from one frame to the next.
    pub(crate) persistent: Option<Spanned<bool>>,
    /// The accesses the caller gives it in and takes it back in, for one the
    /// graph imports, which has nothing else.
    pub(crate) import: Option<Spanned<ImportEntry>>,
}

/// A buffer the graph creates, transient or persistent, or one it imports.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
pub(crate) struct BufferEntry {
    /// Its size, in bytes.
    pub(crate) size: Option<Spanned<u64>>,
    /// Whether its contents are kept from one frame to the next.
    pub(crate) persistent: Option<Spanned<bool>>,
    /// The accesses the caller gives it in and takes it back in, for one the
    /// graph imports, which has nothing else.
    pub(crate) import: Option<Spanned<ImportEntry>>,
}

/// The accesses an imported resource is in before each frame, and must be
/// left in after it: each an access's name, or a list of them.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
pub(crate) struct ImportEntry {
    /// The accesses before the frame.
    pub(crate) before: Spanned<FileValue>,
    /// The accesses after it.
    pub(crate) after: Spanned<FileValue>,
}

/// A pass.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
pub(crate) struct PassEntry {
    /// Its name.
    pub(crate) name: Spanned<String>,
    /// Its kind: `"raster"`, `"fullscreen"`, `"compute"` or `"transfer"`.
    pub(crate) kind: Spanned<String>,
    /// The recorder that records it, for a raster, transfer or recorded
    /// compute pass.
    pub(crate) recorder: Option<Spanned<String>>,
    /// The program the graph records it with, for a fullscreen pass or a
    /// compute pass the graph dispatches.
    pub(crate) program: Option<Spanned<String>>,
    /// The kind of queue it asks for.
    pub(crate) queue: Option<Spanned<String>>,
    /// Whether it's kept even if nothing reads what it writes.
    pub(crate) side_effects: Option<Spanned<bool>>,
    /// Its colour attachments, by number.
    #[serde(default)]
    pub(crate) colour: Vec<Spanned<AttachmentEntry>>,
    /// Its depth attachment.
    pub(crate) depth: Option<Spanned<AttachmentEntry>>,
    /// What it reads, other than through bindings and attachments.
    #[serde(default)]
    pub(crate) reads: Vec<Spanned<UseEntry>>,
    /// What it writes, other than through bindings and attachments.
    #[serde(default)]
    pub(crate) writes: Vec<Spanned<UseEntry>>,
    /// What the graph puts in its push data, in order, for a pass the graph
    /// records.
    #[serde(default)]
    pub(crate) bindings: Vec<Spanned<BindingEntry>>,
    /// How it's repeated for each mip of a texture.
    pub(crate) for_each_mip: Option<Spanned<RepeatEntry>>,
    /// How many workgroups it dispatches, for a compute pass the graph
    /// dispatches.
    pub(crate) dispatch: Option<Spanned<DispatchEntry>>,
}

/// An attachment: one mip of one layer of a texture, and how it starts.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
pub(crate) struct AttachmentEntry {
    /// The texture's name.
    pub(crate) texture: Spanned<String>,
    /// The mip: a number, or `"current"` or `"previous"` in a repeated pass.
    pub(crate) mip: Option<Spanned<FileValue>>,
    /// The layer.
    pub(crate) layer: Option<Spanned<u32>>,
    /// How it starts: `{ clear = value }`, `"keep"` or `"discard"`.
    pub(crate) load: Spanned<FileValue>,
}

/// A use of a resource, read or written: a part of a texture, or a buffer,
/// with its accesses.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
pub(crate) struct UseEntry {
    /// The texture's name, for a use of a texture.
    pub(crate) texture: Option<Spanned<String>>,
    /// The buffer's name, for a use of a buffer.
    pub(crate) buffer: Option<Spanned<String>>,
    /// One mip: a number, or `"current"` or `"previous"` in a repeated pass.
    pub(crate) mip: Option<Spanned<FileValue>>,
    /// A range of mips, `[first, last]`, both included.
    pub(crate) mips: Option<Spanned<[u32; 2]>>,
    /// A range of layers, `[first, last]`, both included.
    pub(crate) layers: Option<Spanned<[u32; 2]>>,
    /// The accesses: a name, or a list of them.
    pub(crate) access: Spanned<FileValue>,
}

/// One entry of the push data of a pass the graph records: a use of a
/// texture or buffer, a sampler, or a constant.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
pub(crate) struct BindingEntry {
    /// The texture's name, for a bound texture.
    pub(crate) texture: Option<Spanned<String>>,
    /// The buffer's name, for a bound buffer.
    pub(crate) buffer: Option<Spanned<String>>,
    /// One mip of a bound texture: a number, or `"current"` or
    /// `"previous"` in a repeated pass.
    pub(crate) mip: Option<Spanned<FileValue>>,
    /// A range of a bound texture's mips, `[first, last]`, both included.
    pub(crate) mips: Option<Spanned<[u32; 2]>>,
    /// A range of a bound texture's layers, `[first, last]`, both included.
    pub(crate) layers: Option<Spanned<[u32; 2]>>,
    /// A bound texture's or buffer's accesses: a name, or a list of them.
    pub(crate) access: Option<Spanned<FileValue>>,
    /// The sampler's name, for a bound sampler.
    pub(crate) sampler: Option<Spanned<String>>,
    /// The constant's type, for a constant: `"float"`, `"int"`, `"uint"`
    /// or `"float4"`.
    pub(crate) constant: Option<Spanned<String>>,
    /// The constant's value.
    pub(crate) value: Option<Spanned<FileValue>>,
}

/// How a pass is repeated for each mip of a texture: its direction, and the
/// first and last mips its repetitions make, both included, each going as
/// far as the chain allows when left out.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
pub(crate) struct RepeatEntry {
    /// The texture's name.
    pub(crate) texture: Spanned<String>,
    /// The direction: `"down"` or `"up"`.
    pub(crate) direction: Spanned<String>,
    /// The first mip the repetitions make.
    pub(crate) first: Option<Spanned<u32>>,
    /// The last mip the repetitions make.
    pub(crate) last: Option<Spanned<u32>>,
}

/// How many workgroups a compute pass the graph dispatches runs: a fixed
/// count, or enough workgroups of a group's size for a mip of a texture.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
pub(crate) struct DispatchEntry {
    /// A fixed count along each axis.
    pub(crate) groups: Option<Spanned<[u32; 3]>>,
    /// The texture a mip of which it covers.
    pub(crate) mip_of: Option<Spanned<String>>,
    /// The mip: a number, or `"current"` in a repeated pass. Left out, it's
    /// the current mip in a repeated pass, and mip 0 in any other.
    pub(crate) mip: Option<Spanned<FileValue>>,
    /// The invocations in a workgroup along each axis.
    pub(crate) group: Option<Spanned<[u32; 3]>>,
}

/// A TOML value, as [`toml::Value`] is, but keeping the span of each item of
/// a list and each value in a table, so an error about one points at it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum FileValue {
    /// A string.
    String(String),
    /// An integer.
    Integer(i64),
    /// A floating-point number.
    Float(f64),
    /// A boolean.
    Boolean(bool),
    /// A date, a time, or both.
    Datetime(Datetime),
    /// A list.
    Array(Vec<Spanned<FileValue>>),
    /// A table, in the order it's written.
    Table(IndexMap<String, Spanned<FileValue>>),
}

impl FileValue {
    /// The string, if the value is one.
    pub(crate) fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(string) => Some(string),
            _ => None,
        }
    }
}

impl<'de> Deserialize<'de> for FileValue {
    /// Deserializes a value of any type, with the spans of its items.
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(FileValueVisitor)
    }
}

/// Builds a [`FileValue`] from whatever value the file has.
struct FileValueVisitor;

impl<'de> Visitor<'de> for FileValueVisitor {
    type Value = FileValue;

    /// Says it expects any TOML value.
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a TOML value")
    }

    /// A boolean.
    fn visit_bool<E: de::Error>(self, value: bool) -> Result<FileValue, E> {
        Ok(FileValue::Boolean(value))
    }

    /// An integer.
    fn visit_i64<E: de::Error>(self, value: i64) -> Result<FileValue, E> {
        Ok(FileValue::Integer(value))
    }

    /// An integer, which TOML's integers, being 64-bit signed, can hold only
    /// up to `i64::MAX`.
    fn visit_u64<E: de::Error>(self, value: u64) -> Result<FileValue, E> {
        i64::try_from(value)
            .map(FileValue::Integer)
            .map_err(|_| E::custom("integer number overflowed"))
    }

    /// A floating-point number.
    fn visit_f64<E: de::Error>(self, value: f64) -> Result<FileValue, E> {
        Ok(FileValue::Float(value))
    }

    /// A string.
    fn visit_str<E: de::Error>(self, value: &str) -> Result<FileValue, E> {
        Ok(FileValue::String(value.to_owned()))
    }

    /// A string, which is moved rather than copied.
    fn visit_string<E: de::Error>(self, value: String) -> Result<FileValue, E> {
        Ok(FileValue::String(value))
    }

    /// A list, with each item's span.
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<FileValue, A::Error> {
        let mut items = Vec::new();
        while let Some(item) = seq.next_element()? {
            items.push(item);
        }
        Ok(FileValue::Array(items))
    }

    /// A table, with each value's span, or a date or time, which `toml`
    /// gives as a table with a key of its own.
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<FileValue, A::Error> {
        let mut table = IndexMap::new();
        while let Some(key) = VisitMap::next_key_seed(&mut map)? {
            match key {
                VisitMap::Datetime(datetime) => return Ok(FileValue::Datetime(datetime)),
                VisitMap::Key(key) => {
                    table.insert(key.into_owned(), map.next_value()?);
                }
            }
        }
        Ok(FileValue::Table(table))
    }
}

/// A mistake in a technique file, at the bytes `span` covers, if parsing
/// could tell where.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FileError {
    /// The bytes of the file the mistake is in.
    pub(crate) span: Option<Range<usize>>,
    /// What's wrong, as a sentence without a full stop.
    pub(crate) message: String,
}

impl FileError {
    /// The mistake as `path:line:column: message`, where it is in `text`,
    /// the file at `path`, or as `path: message` if parsing couldn't tell.
    pub(crate) fn located(&self, path: &str, text: &str) -> String {
        match &self.span {
            Some(span) => format!(
                "{path}:{}: {}",
                Position::of(text, span.start),
                self.message
            ),
            None => format!("{path}: {}", self.message),
        }
    }
}

/// Parses `text`, a technique file, into the types that mirror it.
///
/// # Errors
///
/// Returns the first mistake in the file's syntax or structure: a key the
/// types don't have, a table or key missing, or a value of the wrong type.
pub(crate) fn parse(text: &str) -> Result<TechniqueFile, FileError> {
    toml::from_str(text).map_err(|error| FileError {
        span: error.span(),
        message: error.message().trim_end_matches('\n').to_owned(),
    })
}

/// A place in a text file, as a person counts it: the line and column,
/// each from 1, with columns counted in characters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Position {
    /// The line.
    pub(crate) line: usize,
    /// The column.
    pub(crate) column: usize,
}

impl Position {
    /// The position of the byte at `offset` in `text`, which must be at a
    /// character's start, or the end of the text.
    pub(crate) fn of(text: &str, offset: usize) -> Self {
        let before = &text[..offset];
        let line_start = before.rfind('\n').map_or(0, |newline| newline + 1);
        Self {
            line: before.matches('\n').count() + 1,
            column: before[line_start..].chars().count() + 1,
        }
    }
}

impl fmt::Display for Position {
    /// Writes `line:column`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.line, self.column)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The triangle's technique, as design 0003 writes it.
    const TRIANGLE: &str = r#"# The triangle, drawn into an HDR target, then copied to the output.

[programs.triangle]
source = "triangle.slang"
vertex = "vertexMain"
fragment = "fragmentMain"

[programs.present]
source = "present.slang"
vertex = "fullscreenVertex"
fragment = "presentFragment"

[samplers.nearest]
filter = "nearest"
address = "clamp-to-edge"

[textures.scene]
format = "rgba16-float"
size = "output"

[[passes]]
name = "triangle"
kind = "raster"
recorder = "triangle"
colour = [{ texture = "scene", load = { clear = [0.02, 0.05, 0.1, 1.0] } }]

[[passes]]
name = "present"
kind = "fullscreen"
program = "present"
bindings = [
  { texture = "scene", access = "fragment-shader-sampled-read" },
  { sampler = "nearest" },
]
colour = [{ texture = "output", load = "discard" }]
"#;

    /// A bloom chain's downsample, as design 0003 writes it.
    const BLOOM: &str = r#"[textures.bloom]
format = "rgba16-float"
size = { relative = "output", scale = 0.5 }
mips = "full"

[[passes]]
name = "bloom downsample"
kind = "compute"
queue = "compute"
program = "downsample"
for-each-mip = { texture = "bloom", direction = "down", first = 1, last = 5 }
bindings = [
  { texture = "bloom", mip = "previous", access = "compute-shader-sampled-read" },
  { texture = "bloom", mip = "current", access = "compute-shader-write" },
  { sampler = "linear" },
  { constant = "float", value = 0.5 },
]
dispatch = { mip-of = "bloom", group = [8, 8, 1] }
"#;

    /// The text of `file` that `spanned` was parsed from.
    fn text<'a, T>(file: &'a str, spanned: &Spanned<T>) -> &'a str {
        &file[spanned.span()]
    }

    /// The design's triangle parses into its programs, sampler, texture and
    /// passes, in the order they're written, each value with its span, and
    /// declarations can be looked up by name.
    #[test]
    fn the_triangle_parses() {
        let file = parse(TRIANGLE).expect("the triangle's file parses");

        let programs: Vec<_> = file
            .programs
            .keys()
            .map(|name| name.as_ref().as_str())
            .collect();
        assert_eq!(programs, ["triangle", "present"], "in the written order");
        let triangle = file.programs["triangle"].as_ref();
        assert_eq!(triangle.source.as_ref(), "triangle.slang");
        assert_eq!(
            text(TRIANGLE, triangle.vertex.as_ref().unwrap()),
            "\"vertexMain\""
        );
        assert_eq!(triangle.compute, None);

        let sampler = &file.samplers["nearest"];
        assert_eq!(
            sampler.as_ref().filter.as_ref().unwrap().as_ref(),
            "nearest"
        );
        assert_eq!(
            sampler.as_ref().address.as_ref().unwrap().as_ref(),
            &FileValue::String("clamp-to-edge".to_owned())
        );

        let scene = &file.textures["scene"];
        assert_eq!(
            scene.as_ref().format.as_ref().unwrap().as_ref(),
            "rgba16-float"
        );
        assert_eq!(
            scene.as_ref().size.as_ref().unwrap().as_ref(),
            &FileValue::String("output".to_owned())
        );

        let passes: Vec<_> = file
            .passes
            .iter()
            .map(|pass| {
                (
                    pass.as_ref().name.as_ref().as_str(),
                    pass.as_ref().kind.as_ref().as_str(),
                )
            })
            .collect();
        assert_eq!(passes, [("triangle", "raster"), ("present", "fullscreen")]);
        let present = file.passes[1].as_ref();
        assert_eq!(present.bindings.len(), 2);
        assert_eq!(
            present.bindings[1]
                .as_ref()
                .sampler
                .as_ref()
                .unwrap()
                .as_ref(),
            "nearest"
        );
        assert_eq!(
            text(TRIANGLE, &present.colour[0]),
            r#"{ texture = "output", load = "discard" }"#
        );
    }

    /// The design's bloom chain parses, with its repeat, its bindings of
    /// relative mips, a constant, and its dispatch by a mip.
    #[test]
    fn the_bloom_chain_parses() {
        let file = parse(BLOOM).expect("the bloom chain's file parses");
        let pass = file.passes[0].as_ref();
        let repeat = pass.for_each_mip.as_ref().unwrap().as_ref();
        assert_eq!(repeat.direction.as_ref(), "down");
        assert_eq!(
            (repeat.first.as_ref().map(|first| *first.as_ref())),
            Some(1)
        );
        assert_eq!((repeat.last.as_ref().map(|last| *last.as_ref())), Some(5));
        assert_eq!(
            pass.bindings[0].as_ref().mip.as_ref().unwrap().as_ref(),
            &FileValue::String("previous".to_owned())
        );
        let constant = pass.bindings[3].as_ref();
        assert_eq!(constant.constant.as_ref().unwrap().as_ref(), "float");
        assert_eq!(
            constant.value.as_ref().unwrap().as_ref(),
            &FileValue::Float(0.5)
        );
        let dispatch = pass.dispatch.as_ref().unwrap().as_ref();
        assert_eq!(dispatch.mip_of.as_ref().unwrap().as_ref(), "bloom");
        assert_eq!(
            dispatch.group.as_ref().map(|group| *group.as_ref()),
            Some([8, 8, 1])
        );
        assert_eq!(dispatch.groups, None);
    }

    /// A value with several forms keeps the span of each item of a list and
    /// each value in a table, in the order they're written, and a date is a
    /// date rather than a table.
    #[test]
    fn values_keep_the_spans_of_their_items() {
        let source = r#"[samplers.mixed]
address = ["repeat", "clamp-to-edge", "repeat"]

[textures.half]
size = { scale = 0.5, relative = "output" }
mips = 1979-05-27
"#;
        let file = parse(source).expect("the file parses");

        let address = file.samplers["mixed"].as_ref().address.as_ref().unwrap();
        let FileValue::Array(modes) = address.as_ref() else {
            panic!("the address is a list: {address:?}");
        };
        let modes: Vec<_> = modes.iter().map(|mode| text(source, mode)).collect();
        assert_eq!(modes, ["\"repeat\"", "\"clamp-to-edge\"", "\"repeat\""]);

        let half = file.textures["half"].as_ref();
        let size = half.size.as_ref().unwrap();
        let FileValue::Table(size) = size.as_ref() else {
            panic!("the size is a table: {size:?}");
        };
        let size: Vec<_> = size
            .iter()
            .map(|(key, value)| (key.as_str(), text(source, value)))
            .collect();
        assert_eq!(size, [("scale", "0.5"), ("relative", "\"output\"")]);
        assert!(matches!(
            half.mips.as_ref().unwrap().as_ref(),
            FileValue::Datetime(_)
        ));
    }

    /// An empty file is a technique with nothing, for resolving to report.
    #[test]
    fn an_empty_file_parses() {
        let file = parse("").expect("an empty file parses");
        assert!(file.programs.is_empty() && file.passes.is_empty());
    }

    /// A key the types don't have, a missing key, a value of the wrong type
    /// and a syntax error are each reported where they are.
    #[test]
    fn mistakes_are_reported_where_they_are() {
        let cases = [
            (
                "[textures.scene]\nformta = \"rgba8-unorm\"\n",
                "formta",
                2,
                1,
            ),
            ("[textures.scene]\nlayers = \"two\"\n", "string", 2, 10),
            ("[[passes]]\nname = \"a\"\n", "kind", 1, 1),
            ("[[passes]\nname = \"a\"\n", "expected `]`", 1, 10),
        ];
        for (text, mentions, line, column) in cases {
            let error = parse(text).expect_err("the file has a mistake");
            assert!(
                error.message.contains(mentions),
                "{text:?}: {:?} mentions {mentions:?}",
                error.message
            );
            let span = error.span.expect("the mistake has a span");
            assert_eq!(
                Position::of(text, span.start),
                Position { line, column },
                "{text:?}: {}",
                error.message
            );
        }
    }

    /// A located mistake gives the path and position, or only the path
    /// without a span.
    #[test]
    fn mistakes_are_located() {
        let text = "a = 1\nb = 2\n";
        let at = |span| FileError {
            span,
            message: "wrong".to_owned(),
        };
        assert_eq!(at(Some(6..7)).located("x.toml", text), "x.toml:2:1: wrong");
        assert_eq!(at(None).located("x.toml", text), "x.toml: wrong");
    }

    /// A position counts lines and columns from 1, with columns in
    /// characters rather than bytes.
    #[test]
    fn positions_count_from_one_in_characters() {
        let text = "a = 1\n# é\nb = 2";
        assert_eq!(Position::of(text, 0), Position { line: 1, column: 1 });
        assert_eq!(Position::of(text, 4), Position { line: 1, column: 5 });
        let b = text.find('b').unwrap();
        assert_eq!(Position::of(text, b), Position { line: 3, column: 1 });
        let after_e = text.find('é').unwrap() + 'é'.len_utf8();
        assert_eq!(Position::of(text, after_e), Position { line: 2, column: 4 });
        assert_eq!(Position::of(text, b).to_string(), "3:1");
    }
}
