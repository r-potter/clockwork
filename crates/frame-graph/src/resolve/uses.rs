//! Resolving a pass's uses of resources: its colour and depth attachments.
//! What it reads and writes other than through them follows, in
//! `graph-techniques`.
//!
//! An attachment names a texture the file declares, or the output, and a
//! mip and layer of it. A mip is a number, or, in a pass repeated with
//! `for-each-mip`, the `"current"` or `"previous"` one, relative to each
//! repetition, which compiling checks names the texture the pass is
//! repeated for.

use std::collections::HashMap;

use toml::Spanned;

use super::{Resolver, count, number};
use crate::desc::TextureId;
use crate::pass::{Attachment, AttachmentTarget, RelativeMip, TargetMip};
use crate::technique_file::{AttachmentEntry, FileValue};

/// A mip, as a pass names it.
enum Mip {
    /// This mip.
    Index(u32),
    /// A mip relative to each repetition of a repeated pass.
    Relative(RelativeMip),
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
        let load = self.load(&attachment.as_ref().load, "[r, g, b, a]", |value| {
            let FileValue::Array(channels) = value else {
                return None;
            };
            let channels: Option<Vec<f32>> = channels
                .iter()
                .map(|channel| number(channel.as_ref()))
                .collect();
            channels?.try_into().ok()
        });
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
        let mip = match mip? {
            Mip::Index(mip) => TargetMip::Index(mip),
            Mip::Relative(mip) => TargetMip::Relative(mip),
        };
        Some(AttachmentTarget {
            texture: texture?,
            mip,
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

    /// A mip: a number, or `"current"` or `"previous"` in a pass repeated
    /// for each mip, if `repeated`.
    fn mip(&mut self, pass: &str, repeated: bool, mip: &Spanned<FileValue>) -> Option<Mip> {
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

    /// The ID of the texture `name`, which the pass `pass` uses.
    fn texture_id(&mut self, pass: &str, name: &Spanned<String>) -> Option<TextureId> {
        self.id(|resolver| &resolver.texture_ids, "texture", pass, name)
    }

    /// The ID of the `kind` of resource `name`, which the pass `pass` uses,
    /// from `ids`, its kind's IDs by name, or `None`, recording the mistake,
    /// if the file doesn't declare it, or if it has a mistake of its own,
    /// which was reported.
    fn id<T: Copy>(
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
    use clockwork_rhi::{Extent3d, Format};

    use crate::desc::{GraphDesc, MipCount, TextureSize, TransientTexture};
    use crate::pass::Attachment;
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
            .colour(bloom.current_mip().attachment(0), Attachment::Discard);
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
}
