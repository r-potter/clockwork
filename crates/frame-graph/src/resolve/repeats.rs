//! Resolving how a pass is repeated for each mip of a texture, and how many
//! workgroups a compute pass the graph dispatches runs, which a repeated
//! pass can size by the mip each repetition makes.
//!
//! A repeat's mips run from `first` to `last`, both included, either going
//! as far as the chain allows when left out. Whether they fit the texture's
//! chain is left to compiling, which knows its mips.
//!
//! A dispatch sized by the previous mip is a mistake compiling reports too,
//! for a description built in Rust, but it's reported here as well, at the
//! mip, with what to give instead, which compiling can't point to.

use std::ops::Bound;

use toml::Spanned;

use super::Resolver;
use super::uses::Mip;
use crate::desc::TextureId;
use crate::names::named;
use crate::pass::{DispatchSize, MipDirection, RelativeMip};
use crate::technique_file::{DispatchEntry, RepeatEntry};

named!(MipDirection, "a direction", {
    Down => "down",
    Up => "up",
});

/// A pass's repeat, resolved: the texture, which way the repetitions walk
/// its chain, and the mips they make.
pub(super) struct Repeat {
    /// The texture.
    pub(super) texture: TextureId,
    /// Which way the repetitions walk its chain.
    pub(super) direction: MipDirection,
    /// The mips the repetitions make.
    pub(super) mips: (Bound<u32>, Bound<u32>),
}

impl Resolver {
    /// How the pass `pass` is repeated for each mip of a texture.
    pub(super) fn repeat(&mut self, pass: &str, repeat: &Spanned<RepeatEntry>) -> Option<Repeat> {
        let entry = repeat.as_ref();
        let texture = self.texture_id(pass, &entry.texture);
        let direction = self.named::<MipDirection>(&entry.direction);
        if let (Some(first), Some(last)) = (&entry.first, &entry.last)
            && first.as_ref() > last.as_ref()
        {
            self.error(
                last.span(),
                format!(
                    "pass {pass:?} is repeated for mips from {} back to {}: give the first, then \
                     the last",
                    first.as_ref(),
                    last.as_ref()
                ),
            );
            return None;
        }
        let first = entry.first.as_ref().map(|first| *first.as_ref());
        let last = entry.last.as_ref().map(|last| *last.as_ref());
        let bound = |mip: Option<u32>| mip.map_or(Bound::Unbounded, Bound::Included);
        Some(Repeat {
            texture: texture?,
            direction: direction?,
            mips: (bound(first), bound(last)),
        })
    }

    /// How many workgroups the pass `pass`, a compute pass the graph
    /// dispatches, runs, which is repeated for each mip if `repeated`.
    pub(super) fn dispatch(
        &mut self,
        pass: &str,
        repeated: bool,
        dispatch: &Spanned<DispatchEntry>,
    ) -> Option<DispatchSize> {
        let entry = dispatch.as_ref();
        match (&entry.groups, &entry.mip_of) {
            (Some(groups), None) => {
                let keys = [
                    ("mip", entry.mip.as_ref().map(Spanned::span)),
                    ("group", entry.group.as_ref().map(Spanned::span)),
                ];
                let mut fine = true;
                for (key, span) in keys {
                    if let Some(span) = span {
                        self.error(
                            span,
                            format!(
                                "pass {pass:?} dispatches a fixed number of `groups`, so its \
                                 dispatch has no `{key}`"
                            ),
                        );
                        fine = false;
                    }
                }
                fine.then_some(DispatchSize::Groups(*groups.as_ref()))
            }
            (None, Some(texture)) => {
                let id = self.texture_id(pass, texture);
                let mip = match &entry.mip {
                    Some(mip) => match self.mip(pass, repeated, mip) {
                        Some(Mip::Relative(RelativeMip::Previous)) => {
                            self.error(
                                mip.span(),
                                format!(
                                    "pass {pass:?} sizes its dispatch by the previous mip of \
                                     texture {:?}, but a repetition's dispatch is sized by the \
                                     mip it makes: give \"current\" or a number",
                                    texture.as_ref()
                                ),
                            );
                            None
                        }
                        mip => mip,
                    },
                    None if repeated => Some(Mip::Relative(RelativeMip::Current)),
                    None => Some(Mip::Index(0)),
                };
                let Some(group) = &entry.group else {
                    self.error(
                        dispatch.span(),
                        format!(
                            "pass {pass:?} dispatches by a mip of texture {:?}, but has no \
                             `group`, the invocations in a workgroup",
                            texture.as_ref()
                        ),
                    );
                    return None;
                };
                Some(DispatchSize::MipOf {
                    texture: id?,
                    mip: mip?.into(),
                    group: *group.as_ref(),
                })
            }
            (Some(_), Some(texture)) => {
                self.error(
                    texture.span(),
                    format!("pass {pass:?} dispatches by `groups` and `mip-of`: give one"),
                );
                None
            }
            (None, None) => {
                self.error(
                    dispatch.span(),
                    format!("pass {pass:?}'s dispatch has no `groups` or `mip-of`"),
                );
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use clockwork_rhi::{Extent3d, Format};

    use crate::desc::{GraphDesc, MipCount, TextureSize, TransientTexture};
    use crate::pass::{
        Attachment, ComputeRecorder, DispatchSize, MipDirection, RelativeMip, TargetMip,
    };
    use crate::resolve::tests::{errors, resolve_text};

    /// Every form of repeat and dispatch resolves to what the API would
    /// build: repeats down and up a chain, with both bounds or one, and
    /// dispatches of a fixed size, and by a mip, given, current in a
    /// repeated pass, or mip 0 in any other.
    #[test]
    fn repeats_and_dispatches_resolve() {
        let resolved = resolve_text(
            r#"
[programs.blit]
source = "blit.slang"
vertex = "v"
fragment = "f"

[programs.downsample]
source = "downsample.slang"
compute = "main"

[textures.bloom]
format = "rgba16-float"
size = [64, 64]
mips = "full"

[[passes]]
name = "bloom downsample"
kind = "compute"
program = "downsample"
for-each-mip = { texture = "bloom", direction = "down", first = 1, last = 5 }
dispatch = { mip-of = "bloom", group = [8, 8, 1] }

[[passes]]
name = "bloom upsample"
kind = "fullscreen"
program = "blit"
for-each-mip = { texture = "bloom", direction = "up", first = 2 }
colour = [{ texture = "bloom", mip = "current", load = "keep" }]

[[passes]]
name = "fixed"
kind = "compute"
program = "downsample"
dispatch = { groups = [4, 2, 1] }

[[passes]]
name = "given mip"
kind = "compute"
program = "downsample"
dispatch = { mip-of = "bloom", mip = 2, group = [8, 8, 1] }

[[passes]]
name = "first mip"
kind = "compute"
program = "downsample"
dispatch = { mip-of = "bloom", group = [16, 16, 1] }
"#,
        )
        .expect("the repeats and dispatches resolve");

        let mut desc = GraphDesc::new("test");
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
        let downsample = || ComputeRecorder::dispatch("downsample");
        desc.compute_pass("bloom downsample", downsample())
            .for_each_mip(bloom, MipDirection::Down, 1..=5)
            .dispatch(DispatchSize::MipOf {
                texture: bloom,
                mip: TargetMip::Relative(RelativeMip::Current),
                group: [8, 8, 1],
            });
        desc.fullscreen_pass("bloom upsample", "blit")
            .colour(bloom.current_mip().attachment(0), Attachment::Keep)
            .for_each_mip(bloom, MipDirection::Up, 2..);
        desc.compute_pass("fixed", downsample())
            .dispatch(DispatchSize::Groups([4, 2, 1]));
        desc.compute_pass("given mip", downsample())
            .dispatch(DispatchSize::MipOf {
                texture: bloom,
                mip: TargetMip::Index(2),
                group: [8, 8, 1],
            });
        desc.compute_pass("first mip", downsample())
            .dispatch(DispatchSize::MipOf {
                texture: bloom,
                mip: TargetMip::Index(0),
                group: [16, 16, 1],
            });
        assert_eq!(resolved.desc, desc);
    }

    /// Every mistake in a repeat or dispatch is reported, at the value it's
    /// about, in the order they're written.
    #[test]
    fn repeat_and_dispatch_mistakes_are_reported() {
        let text = r#"[programs.compute]
source = "compute.slang"
compute = "main"

[textures.bloom]
format = "rgba16-float"
size = [64, 64]
mips = "full"

[[passes]]
name = "backwards"
kind = "compute"
program = "compute"
for-each-mip = { texture = "missing", direction = "sideways", first = 5, last = 1 }
dispatch = { groups = [1, 1, 1], mip = 0, group = [8, 8, 1] }

[[passes]]
name = "both"
kind = "compute"
program = "compute"
dispatch = { groups = [1, 1, 1], mip-of = "bloom" }

[[passes]]
name = "neither"
kind = "compute"
program = "compute"
dispatch = { group = [8, 8, 1] }

[[passes]]
name = "previous"
kind = "compute"
program = "compute"
for-each-mip = { texture = "bloom", direction = "down" }
dispatch = { mip-of = "bloom", mip = "previous", group = [8, 8, 1] }

[[passes]]
name = "groupless"
kind = "compute"
program = "compute"
dispatch = { mip-of = "unknown" }
"#;
        assert_eq!(
            errors(text),
            [
                "test.toml:14:28: pass \"backwards\" uses texture \"missing\", which the file \
                 doesn't declare",
                "test.toml:14:51: \"sideways\" isn't a direction: one of down, up",
                "test.toml:14:81: pass \"backwards\" is repeated for mips from 5 back to 1: give \
                 the first, then the last",
                "test.toml:15:40: pass \"backwards\" dispatches a fixed number of `groups`, so \
                 its dispatch has no `mip`",
                "test.toml:15:51: pass \"backwards\" dispatches a fixed number of `groups`, so \
                 its dispatch has no `group`",
                "test.toml:21:43: pass \"both\" dispatches by `groups` and `mip-of`: give one",
                "test.toml:27:12: pass \"neither\"'s dispatch has no `groups` or `mip-of`",
                "test.toml:34:38: pass \"previous\" sizes its dispatch by the previous mip of \
                 texture \"bloom\", but a repetition's dispatch is sized by the mip it makes: \
                 give \"current\" or a number",
                "test.toml:40:12: pass \"groupless\" dispatches by a mip of texture \"unknown\", \
                 but has no `group`, the invocations in a workgroup",
                "test.toml:40:23: pass \"groupless\" uses texture \"unknown\", which the file \
                 doesn't declare",
            ]
        );
    }
}
