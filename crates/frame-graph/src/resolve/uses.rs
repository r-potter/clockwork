//! Resolving a pass's uses of resources: its colour and depth attachments,
//! and what it reads and writes other than through them.
//!
//! A use names a texture or buffer the file declares, or the output. A
//! texture's use names one mip, a range of them, or all of them, and its
//! layers. A mip is a number, or, in a pass repeated with `for-each-mip`,
//! the `"current"` or `"previous"` one, relative to each repetition, which
//! compiling checks names the texture the pass is repeated for. A buffer is
//! used whole. Whether a use's accesses read or write as it says, and suit
//! its pass, is left to compiling, as for a description built in Rust.

use std::collections::HashMap;
use std::ops::Range;

use clockwork_rhi::{AccessSet, Subresource};
use toml::Spanned;

use super::bindings::float4;
use super::{Resolver, count, number};
use crate::desc::{BufferId, TextureId};
use crate::pass::{Attachment, AttachmentTarget, RelativeMip, RepeatedUse, ResourceUse, TargetMip};
use crate::technique_file::{AttachmentEntry, FileValue, UseEntry};

/// What a use names: a texture or buffer, and which of a texture's mips
/// and layers. A read or write has these, as does a binding of a texture
/// or buffer, which may be missing its accesses.
#[derive(Clone, Copy)]
pub(super) struct UsedResource<'a> {
    /// The texture's name, for a use of a texture.
    pub(super) texture: Option<&'a Spanned<String>>,
    /// The buffer's name, for a use of a buffer.
    pub(super) buffer: Option<&'a Spanned<String>>,
    /// One mip: a number, or `"current"` or `"previous"` in a repeated pass.
    pub(super) mip: Option<&'a Spanned<FileValue>>,
    /// A range of mips, `[first, last]`, both included.
    pub(super) mips: Option<&'a Spanned<[u32; 2]>>,
    /// A range of layers, `[first, last]`, both included.
    pub(super) layers: Option<&'a Spanned<[u32; 2]>>,
}

impl<'a> From<&'a UseEntry> for UsedResource<'a> {
    fn from(entry: &'a UseEntry) -> Self {
        Self {
            texture: entry.texture.as_ref(),
            buffer: entry.buffer.as_ref(),
            mip: entry.mip.as_ref(),
            mips: entry.mips.as_ref(),
            layers: entry.layers.as_ref(),
        }
    }
}

/// A mip, as a pass names it.
pub(super) enum Mip {
    /// This mip.
    Index(u32),
    /// A mip relative to each repetition of a repeated pass.
    Relative(RelativeMip),
}

impl From<Mip> for TargetMip {
    /// The mip, as an attachment or dispatch names it.
    fn from(mip: Mip) -> Self {
        match mip {
            Mip::Index(mip) => Self::Index(mip),
            Mip::Relative(mip) => Self::Relative(mip),
        }
    }
}

impl Resolver {
    /// A colour attachment of the pass `pass`, which is repeated for each
    /// mip if `repeated`.
    pub(super) fn colour(
        &mut self,
        pass: &str,
        repeated: bool,
        attachment: &Spanned<AttachmentEntry>,
    ) -> Option<(AttachmentTarget, Attachment<[f32; 4]>)> {
        let target = self.target(pass, repeated, attachment);
        let load = self.load(&attachment.as_ref().load, "[r, g, b, a]", float4);
        Some((target?, load?))
    }

    /// The depth attachment of the pass `pass`, which is repeated for each
    /// mip if `repeated`.
    pub(super) fn depth(
        &mut self,
        pass: &str,
        repeated: bool,
        attachment: &Spanned<AttachmentEntry>,
    ) -> Option<(AttachmentTarget, Attachment<f32>)> {
        let target = self.target(pass, repeated, attachment);
        let load = self.load(&attachment.as_ref().load, "depth", number);
        Some((target?, load?))
    }

    /// The mip of a layer of a texture an attachment renders to: mip 0 and
    /// layer 0 unless it says otherwise.
    fn target(
        &mut self,
        pass: &str,
        repeated: bool,
        attachment: &Spanned<AttachmentEntry>,
    ) -> Option<AttachmentTarget> {
        let entry = attachment.as_ref();
        let texture = self.texture_id(pass, &entry.texture);
        let mip = match &entry.mip {
            Some(mip) => self.mip(pass, repeated, mip),
            None => Some(Mip::Index(0)),
        };
        let layer = entry.layer.as_ref().map_or(0, |layer| *layer.as_ref());
        Some(AttachmentTarget {
            texture: texture?,
            mip: mip?.into(),
            layer,
        })
    }

    /// How an attachment starts: `"keep"`, `"discard"`, or `{ clear =
    /// value }`, where `clear` reads the value, written in messages as
    /// `value`.
    fn load<T>(
        &mut self,
        load: &Spanned<FileValue>,
        value: &str,
        clear: impl Fn(&FileValue) -> Option<T>,
    ) -> Option<Attachment<T>> {
        let resolved = match load.as_ref() {
            FileValue::String(keep) if keep == "keep" => Some(Attachment::Keep),
            FileValue::String(discard) if discard == "discard" => Some(Attachment::Discard),
            FileValue::Table(table) if table.len() == 1 => table
                .get("clear")
                .and_then(|value| clear(value.as_ref()))
                .map(Attachment::Clear),
            _ => None,
        };
        if resolved.is_none() {
            self.error(
                load.span(),
                format!("an attachment's `load` is \"keep\", \"discard\" or {{ clear = {value} }}"),
            );
        }
        resolved
    }

    /// A use of a texture or buffer by the pass `pass`, which is repeated for
    /// each mip if `repeated`, with its accesses.
    pub(super) fn resource_use(
        &mut self,
        pass: &str,
        repeated: bool,
        resource_use: &Spanned<UseEntry>,
    ) -> Option<(ResourceUse, AccessSet)> {
        let entry = resource_use.as_ref();
        let resource = self.used_resource(
            pass,
            repeated,
            resource_use.span(),
            UsedResource::from(entry),
        );
        let accesses = self.accesses(&entry.access);
        Some((resource?, accesses?))
    }

    /// The texture or buffer a use by the pass `pass` names, and which of
    /// it, where the use is at `span`, if the pass is repeated for each mip
    /// if `repeated`.
    pub(super) fn used_resource(
        &mut self,
        pass: &str,
        repeated: bool,
        span: Range<usize>,
        used: UsedResource,
    ) -> Option<ResourceUse> {
        match (used.texture, used.buffer) {
            (Some(texture), None) => self.texture_use(pass, repeated, texture, used),
            (None, Some(buffer)) => self.buffer_use(pass, buffer, used),
            (Some(_), Some(buffer)) => {
                self.error(
                    buffer.span(),
                    format!("a use in pass {pass:?} names a `texture` and a `buffer`: give one"),
                );
                None
            }
            (None, None) => {
                self.error(
                    span,
                    format!("a use in pass {pass:?} names no `texture` or `buffer`"),
                );
                None
            }
        }
    }

    /// A use of `texture`: one mip, a range of mips or all of them, and a
    /// range of layers or all of them.
    fn texture_use(
        &mut self,
        pass: &str,
        repeated: bool,
        texture: &Spanned<String>,
        used: UsedResource,
    ) -> Option<ResourceUse> {
        let id = self.texture_id(pass, texture);
        let mips = match (used.mip, used.mips) {
            (Some(_), Some(mips)) => {
                self.error(
                    mips.span(),
                    format!(
                        "a use of texture {:?} in pass {pass:?} has a `mip` and `mips`: give one",
                        texture.as_ref()
                    ),
                );
                None
            }
            (Some(mip), None) => self.mip(pass, repeated, mip).map(|mip| match mip {
                Mip::Index(mip) => Ok(mip..mip.saturating_add(1)),
                Mip::Relative(mip) => Err(mip),
            }),
            (None, Some(mips)) => self.range(pass, texture, "mips", mips).map(Ok),
            (None, None) => Some(Ok(0..Subresource::REMAINING)),
        };
        let layers = match used.layers {
            Some(layers) => self.range(pass, texture, "layers", layers),
            None => Some(0..Subresource::REMAINING),
        };
        let (texture, layers) = (id?, layers?);
        Some(match mips? {
            Ok(mips) => ResourceUse::Texture(texture.subresource(Subresource { mips, layers })),
            Err(mip) => ResourceUse::Repeated(RepeatedUse {
                texture,
                mip,
                layers,
            }),
        })
    }

    /// A use of `buffer`, which is used whole, so has no mips or layers.
    fn buffer_use(
        &mut self,
        pass: &str,
        buffer: &Spanned<String>,
        used: UsedResource,
    ) -> Option<ResourceUse> {
        let parts = [
            ("mip", used.mip.map(Spanned::span)),
            ("mips", used.mips.map(Spanned::span)),
            ("layers", used.layers.map(Spanned::span)),
        ];
        let mut whole = true;
        for (key, span) in parts {
            if let Some(span) = span {
                self.error(
                    span,
                    format!(
                        "a use of buffer {:?} in pass {pass:?} has `{key}`, but a buffer is used \
                         whole",
                        buffer.as_ref()
                    ),
                );
                whole = false;
            }
        }
        let id = self.buffer_id(pass, buffer);
        whole.then_some(ResourceUse::Buffer(id?))
    }

    /// A mip: a number, or `"current"` or `"previous"` in a pass repeated
    /// for each mip, if `repeated`.
    pub(super) fn mip(
        &mut self,
        pass: &str,
        repeated: bool,
        mip: &Spanned<FileValue>,
    ) -> Option<Mip> {
        let resolved = match mip.as_ref() {
            FileValue::String(current) if current == "current" => {
                Some(Mip::Relative(RelativeMip::Current))
            }
            FileValue::String(previous) if previous == "previous" => {
                Some(Mip::Relative(RelativeMip::Previous))
            }
            value => count(value).map(Mip::Index),
        };
        match resolved {
            Some(Mip::Relative(relative)) if !repeated => {
                let name = match relative {
                    RelativeMip::Current => "current",
                    RelativeMip::Previous => "previous",
                };
                self.error(
                    mip.span(),
                    format!(
                        "pass {pass:?} isn't repeated with `for-each-mip`, so it has no {name:?} \
                         mip"
                    ),
                );
                None
            }
            None => {
                self.error(
                    mip.span(),
                    "a mip is a number, or \"current\" or \"previous\" in a pass repeated with \
                     `for-each-mip`"
                        .to_owned(),
                );
                None
            }
            resolved => resolved,
        }
    }

    /// A range of `key`, the mips or layers of `texture` the pass `pass`
    /// uses, written as `[first, last]`, both included.
    fn range(
        &mut self,
        pass: &str,
        texture: &Spanned<String>,
        key: &str,
        range: &Spanned<[u32; 2]>,
    ) -> Option<Range<u32>> {
        let [first, last] = *range.as_ref();
        if first > last {
            self.error(
                range.span(),
                format!(
                    "a use of texture {:?} in pass {pass:?} has `{key}` from {first} back to \
                     {last}: give the first, then the last",
                    texture.as_ref()
                ),
            );
            return None;
        }
        Some(first..last.saturating_add(1))
    }

    /// The ID of the texture `name`, which the pass `pass` uses.
    pub(super) fn texture_id(&mut self, pass: &str, name: &Spanned<String>) -> Option<TextureId> {
        self.id(|resolver| &resolver.texture_ids, "texture", pass, name)
    }

    /// The ID of the buffer `name`, which the pass `pass` uses.
    fn buffer_id(&mut self, pass: &str, name: &Spanned<String>) -> Option<BufferId> {
        self.id(|resolver| &resolver.buffer_ids, "buffer", pass, name)
    }

    /// The ID of the `kind` of declaration `name`, which the pass `pass` uses,
    /// from `ids`, its kind's IDs by name, or `None`, recording the mistake,
    /// if the file doesn't declare it, or if it has a mistake of its own,
    /// which was reported.
    pub(super) fn id<T: Copy>(
        &mut self,
        ids: impl Fn(&Self) -> &HashMap<String, Option<T>>,
        kind: &str,
        pass: &str,
        name: &Spanned<String>,
    ) -> Option<T> {
        let declared = ids(self).get(name.as_ref()).copied();
        declared.unwrap_or_else(|| {
            self.error(
                name.span(),
                format!(
                    "pass {pass:?} uses {kind} {:?}, which the file doesn't declare",
                    name.as_ref()
                ),
            );
            None
        })
    }
}

#[cfg(test)]
mod tests {
    use clockwork_rhi::{Access, Extent3d, Format, Subresource};

    use crate::desc::{GraphDesc, MipCount, TextureSize, TransientTexture};
    use crate::pass::{Attachment, ComputeRecorder, MipDirection};
    use crate::resolve::tests::{errors, resolve_text};

    /// Every form of attachment resolves to what the API would build:
    /// cleared, kept and discarded attachments, a mip and layer, a relative
    /// mip in a repeated pass, and the output.
    #[test]
    fn attachments_resolve() {
        let resolved = resolve_text(
            r#"
[programs.blit]
source = "blit.slang"
vertex = "v"
fragment = "f"

[textures.scene]
format = "rgba16-float"
size = "output"

[textures.depth]
format = "depth32-float"
size = "output"

[textures.bloom]
format = "rgba16-float"
size = [64, 64]
mips = "full"

[[passes]]
name = "draw"
kind = "raster"
recorder = "draw"
colour = [
  { texture = "scene", load = { clear = [0, 0.5, 1, 1] } },
  { texture = "bloom", mip = 1, layer = 0, load = "keep" },
]
depth = { texture = "depth", load = { clear = 0 } }

[[passes]]
name = "downsample"
kind = "fullscreen"
program = "blit"
for-each-mip = { texture = "bloom", direction = "down" }
colour = [{ texture = "bloom", mip = "current", load = "discard" }]

[[passes]]
name = "present"
kind = "fullscreen"
program = "blit"
colour = [{ texture = "output", load = "discard" }]
"#,
        )
        .expect("the attachments resolve");

        let mut desc = GraphDesc::new("test");
        let scene = desc.transient_texture(
            "scene",
            TransientTexture::new(Format::Rgba16Float, TextureSize::Output { scale: 1.0 }),
        );
        let depth = desc.transient_texture(
            "depth",
            TransientTexture::new(Format::Depth32Float, TextureSize::Output { scale: 1.0 }),
        );
        let bloom = desc.transient_texture(
            "bloom",
            TransientTexture {
                mips: MipCount::Full,
                ..TransientTexture::new(
                    Format::Rgba16Float,
                    TextureSize::Fixed(Extent3d::new_2d(64, 64)),
                )
            },
        );
        desc.raster_pass("draw", "draw")
            .colour(scene, Attachment::Clear([0.0, 0.5, 1.0, 1.0]))
            .colour(bloom.attachment(1, 0), Attachment::Keep)
            .depth(depth, Attachment::Clear(0.0));
        desc.fullscreen_pass("downsample", "blit")
            .colour(bloom.current_mip().attachment(0), Attachment::Discard)
            .for_each_mip(bloom, MipDirection::Down, ..);
        let output = desc.output();
        desc.fullscreen_pass("present", "blit")
            .colour(output, Attachment::Discard);
        assert_eq!(resolved.desc, desc);
    }

    /// Every mistake in an attachment is reported, at the value it's about,
    /// in the order they're written. An attachment to a texture with a
    /// mistake of its own isn't reported for it.
    #[test]
    fn attachment_mistakes_are_reported() {
        let text = r#"[textures.scene]
format = "rgba8-unorm"
size = "output"

[textures.broken]
format = "rgba8-unorm"

[[passes]]
name = "draw"
kind = "raster"
recorder = "draw"
colour = [
  { texture = "missing", load = "clear" },
  { texture = "broken", mip = -1, load = "keep" },
]
depth = { texture = "scene", mip = "current", load = { clear = [1.0] } }
"#;
        assert_eq!(
            errors(text),
            [
                "test.toml:5:1: texture \"broken\" has no `size`",
                "test.toml:13:15: pass \"draw\" uses texture \"missing\", which the file \
                 doesn't declare",
                "test.toml:13:33: an attachment's `load` is \"keep\", \"discard\" or { clear = \
                 [r, g, b, a] }",
                "test.toml:14:31: a mip is a number, or \"current\" or \"previous\" in a pass \
                 repeated with `for-each-mip`",
                "test.toml:16:36: pass \"draw\" isn't repeated with `for-each-mip`, so it has \
                 no \"current\" mip",
                "test.toml:16:54: an attachment's `load` is \"keep\", \"discard\" or { clear = \
                 depth }",
            ]
        );
    }

    /// Every form of read and write resolves to what the API would build:
    /// one mip, a range of mips and layers, a whole texture, relative mips
    /// in a repeated pass, the output, and a buffer, in a pass of each kind
    /// that has them.
    #[test]
    fn reads_and_writes_resolve() {
        let resolved = resolve_text(
            r#"
[textures.scene]
format = "rgba16-float"
size = "output"

[textures.bloom]
format = "rgba16-float"
size = [64, 64]
mips = "full"

[buffers.particles]
size = 1024

[[passes]]
name = "draw"
kind = "raster"
recorder = "draw"
reads = [{ buffer = "particles", access = "vertex-shader-read" }]
# No access writes in a raster pass, so compiling reports this, but
# resolving gives it to the builder as a write, as the API would.
writes = [{ texture = "scene", access = "fragment-shader-read" }]

[[passes]]
name = "simulate"
kind = "compute"
recorder = "simulate"
reads = [{ texture = "bloom", mips = [2, 4], layers = [0, 0], access = "compute-shader-read" }]
writes = [{ buffer = "particles", access = ["compute-shader-read", "compute-shader-write"] }]

[[passes]]
name = "downsample"
kind = "compute"
recorder = "downsample"
for-each-mip = { texture = "bloom", direction = "down" }
reads = [{ texture = "bloom", mip = "previous", access = "compute-shader-read" }]
writes = [{ texture = "bloom", mip = "current", access = "compute-shader-write" }]

[[passes]]
name = "copy"
kind = "transfer"
recorder = "copy"
reads = [{ texture = "scene", mip = 0, access = "copy-read" }]
writes = [{ texture = "output", access = "copy-write" }]
"#,
        )
        .expect("the reads and writes resolve");

        let mut desc = GraphDesc::new("test");
        let scene = desc.transient_texture(
            "scene",
            TransientTexture::new(Format::Rgba16Float, TextureSize::Output { scale: 1.0 }),
        );
        let bloom = desc.transient_texture(
            "bloom",
            TransientTexture {
                mips: MipCount::Full,
                ..TransientTexture::new(
                    Format::Rgba16Float,
                    TextureSize::Fixed(Extent3d::new_2d(64, 64)),
                )
            },
        );
        let particles = desc.transient_buffer("particles", 1024);
        desc.raster_pass("draw", "draw")
            .read(particles, Access::VertexShaderRead)
            .write(scene, Access::FragmentShaderRead);
        desc.compute_pass("simulate", ComputeRecorder::recorder("simulate"))
            .read(
                bloom.subresource(Subresource {
                    mips: 2..5,
                    layers: 0..1,
                }),
                Access::ComputeShaderRead,
            )
            .write(
                particles,
                Access::ComputeShaderRead | Access::ComputeShaderWrite,
            );
        desc.compute_pass("downsample", ComputeRecorder::recorder("downsample"))
            .read(bloom.previous_mip(), Access::ComputeShaderRead)
            .write(bloom.current_mip(), Access::ComputeShaderWrite)
            .for_each_mip(bloom, MipDirection::Down, ..);
        let output = desc.output();
        desc.transfer_pass("copy", "copy")
            .read(scene.mip(0), Access::CopyRead)
            .write(output, Access::CopyWrite);
        assert_eq!(resolved.desc, desc);
    }

    /// Every mistake in a read or write is reported, at the value it's
    /// about, in the order they're written. A use of a texture with a
    /// mistake of its own isn't reported for it.
    #[test]
    fn read_and_write_mistakes_are_reported() {
        let text = r#"[textures.scene]
format = "rgba8-unorm"
size = "output"

[textures.broken]
format = "rgba8-unorm"

[buffers.particles]
size = 64

[[passes]]
name = "draw"
kind = "raster"
recorder = "draw"
reads = [
  { texture = "scene", mip = 0, mips = [0, 1], access = "fragment-shader-read" },
  { texture = "scene", layers = [2, 1], access = "fragment-shader-read" },
  { buffer = "particles", mip = 0, access = "vertex-shader-read" },
  { texture = "scene", buffer = "particles", access = "vertex-shader-read" },
  { access = "vertex-shader-read" },
  { texture = "broken", mip = -1, access = "vertex-shader-read" },
  { buffer = "unknown", access = "vertex-shader-read" },
]
writes = [{ texture = "scene", mip = "current", access = "copy-write" }]
"#;
        assert_eq!(
            errors(text),
            [
                "test.toml:5:1: texture \"broken\" has no `size`",
                "test.toml:16:40: a use of texture \"scene\" in pass \"draw\" has a `mip` and \
                 `mips`: give one",
                "test.toml:17:33: a use of texture \"scene\" in pass \"draw\" has `layers` from 2 \
                 back to 1: give the first, then the last",
                "test.toml:18:33: a use of buffer \"particles\" in pass \"draw\" has `mip`, but a \
                 buffer is used whole",
                "test.toml:19:33: a use in pass \"draw\" names a `texture` and a `buffer`: give \
                 one",
                "test.toml:20:3: a use in pass \"draw\" names no `texture` or `buffer`",
                "test.toml:21:31: a mip is a number, or \"current\" or \"previous\" in a pass \
                 repeated with `for-each-mip`",
                "test.toml:22:14: pass \"draw\" uses buffer \"unknown\", which the file doesn't \
                 declare",
                "test.toml:24:38: pass \"draw\" isn't repeated with `for-each-mip`, so it has \
                 no \"current\" mip",
            ]
        );
    }
}
