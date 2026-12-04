//! Resolving the bindings of a pass the graph records: the entries of its
//! push data, in order, each a texture or buffer it uses, a sampler, or a
//! constant.
//!
//! A binding of a texture or buffer names it as a read or write does, and
//! is a use of it too, so it's resolved as one. Whether the bindings match
//! the program's push data is checked against its reflection when the
//! technique loads.

use clockwork_rhi::AccessSet;
use toml::Spanned;

use super::uses::UsedResource;
use super::{Resolver, count, number};
use crate::desc::SamplerId;
use crate::names::named;
use crate::pass::{Constant, ResourceUse};
use crate::technique_file::{BindingEntry, FileValue};

/// A binding, resolved.
pub(super) enum Binding {
    /// A use of a texture or buffer, with its accesses.
    Use(ResourceUse, AccessSet),
    /// A sampler.
    Sampler(SamplerId),
    /// A constant.
    Constant(Constant),
}

/// A constant's type, as files name it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConstantType {
    /// A 4-byte `float`.
    Float,
    /// A 4-byte `int`.
    Int,
    /// A 4-byte `uint`.
    Uint,
    /// A 16-byte `float4`.
    Float4,
}

named!(ConstantType, "a constant type", {
    Float => "float",
    Int => "int",
    Uint => "uint",
    Float4 => "float4",
});

impl ConstantType {
    /// `value` as a constant of this type, if it's one.
    fn constant(self, value: &FileValue) -> Option<Constant> {
        match self {
            Self::Float => number(value)
                .filter(|float| float.is_finite())
                .map(Constant::Float),
            Self::Int => match value {
                FileValue::Integer(integer) => i32::try_from(*integer).ok().map(Constant::Int),
                _ => None,
            },
            Self::Uint => count(value).map(Constant::Uint),
            Self::Float4 => float4(value)
                .filter(|float4| float4.iter().all(|float| float.is_finite()))
                .map(Constant::Float4),
        }
    }

    /// What a constant of this type's value is, for messages.
    fn expected(self) -> &'static str {
        match self {
            Self::Float => "a `float` constant's value is a finite number",
            Self::Int => {
                "an `int` constant's value is a whole number from -2147483648 to 2147483647"
            }
            Self::Uint => "a `uint` constant's value is a whole number from 0 to 4294967295",
            Self::Float4 => "a `float4` constant's value is four finite numbers, [x, y, z, w]",
        }
    }
}

/// `value` as four numbers, if it's a list of them.
pub(super) fn float4(value: &FileValue) -> Option<[f32; 4]> {
    let FileValue::Array(numbers) = value else {
        return None;
    };
    let numbers: Option<Vec<f32>> = numbers
        .iter()
        .map(|number_value| number(number_value.as_ref()))
        .collect();
    numbers?.try_into().ok()
}

impl Resolver {
    /// A binding of the pass `pass`, which is repeated for each mip if
    /// `repeated`.
    pub(super) fn binding(
        &mut self,
        pass: &str,
        repeated: bool,
        binding: &Spanned<BindingEntry>,
    ) -> Option<Binding> {
        let entry = binding.as_ref();
        let resource = entry.texture.as_ref().or(entry.buffer.as_ref());
        // What the binding names, with the key that names it, in the order
        // a file is read.
        let named = [
            ("texture", entry.texture.as_ref()),
            ("buffer", entry.buffer.as_ref()),
            ("sampler", entry.sampler.as_ref()),
            ("constant", entry.constant.as_ref()),
        ];
        let mut named = named
            .into_iter()
            .filter_map(|(key, name)| Some((key, name?)));
        let Some((first, _)) = named.next() else {
            self.error(
                binding.span(),
                format!(
                    "a binding in pass {pass:?} names no `texture`, `buffer`, `sampler` or \
                     `constant`"
                ),
            );
            return None;
        };
        // A texture and a buffer are reported as a use reports them.
        if let Some((second, name)) = named.find(|&(key, _)| {
            !(matches!(first, "texture" | "buffer") && matches!(key, "texture" | "buffer"))
        }) {
            self.error(
                name.span(),
                format!("a binding in pass {pass:?} names a `{first}` and a `{second}`: give one"),
            );
            return None;
        }

        if let Some(resource) = resource {
            // A use checks its mips and layers, and a buffer's having any.
            let subject = format!("{first} {:?}", resource.as_ref());
            let fine = self.check_keys(
                pass,
                binding,
                &subject,
                &["mip", "mips", "layers", "access"],
            );
            let used = UsedResource {
                texture: entry.texture.as_ref(),
                buffer: entry.buffer.as_ref(),
                mip: entry.mip.as_ref(),
                mips: entry.mips.as_ref(),
                layers: entry.layers.as_ref(),
            };
            let used = self.used_resource(pass, repeated, binding.span(), used);
            // A missing access is reported with the use's other mistakes.
            let accesses = match &entry.access {
                Some(access) => self.accesses(access),
                None => {
                    self.error(
                        binding.span(),
                        format!(
                            "a binding of {first} {:?} in pass {pass:?} has no `access`",
                            resource.as_ref()
                        ),
                    );
                    None
                }
            };
            let (used, accesses) = (used?, accesses?);
            fine.then_some(Binding::Use(used, accesses))
        } else if let Some(sampler) = &entry.sampler {
            let subject = format!("sampler {:?}", sampler.as_ref());
            let fine = self.check_keys(pass, binding, &subject, &[]);
            let id = self.id(|resolver| &resolver.sampler_ids, "sampler", pass, sampler);
            fine.then_some(Binding::Sampler(id?))
        } else {
            let Some(constant) = &entry.constant else {
                unreachable!("a binding that names no resource or sampler names a constant")
            };
            let fine = self.check_keys(pass, binding, "a constant", &["value"]);
            let constant_type = self.named::<ConstantType>(constant);
            let Some(value) = &entry.value else {
                self.error(
                    binding.span(),
                    format!("a binding of a constant in pass {pass:?} has no `value`"),
                );
                return None;
            };
            let constant_type = constant_type?;
            let Some(resolved) = constant_type.constant(value.as_ref()) else {
                self.error(value.span(), constant_type.expected().to_owned());
                return None;
            };
            fine.then_some(Binding::Constant(resolved))
        }
    }

    /// Records a mistake for each key of `binding`, a binding of `subject`
    /// in the pass `pass`, other than what it names, that isn't one of
    /// `allowed`, and returns whether there were none.
    fn check_keys(
        &mut self,
        pass: &str,
        binding: &Spanned<BindingEntry>,
        subject: &str,
        allowed: &[&str],
    ) -> bool {
        let entry = binding.as_ref();
        let keys = [
            ("mip", entry.mip.as_ref().map(Spanned::span)),
            ("mips", entry.mips.as_ref().map(Spanned::span)),
            ("layers", entry.layers.as_ref().map(Spanned::span)),
            ("access", entry.access.as_ref().map(Spanned::span)),
            ("value", entry.value.as_ref().map(Spanned::span)),
        ];
        let mut fine = true;
        for (key, span) in keys {
            if let Some(span) = span
                && !allowed.contains(&key)
            {
                self.error(
                    span,
                    format!(
                        "a binding of {subject} in pass {pass:?} has `{key}`, which it doesn't take"
                    ),
                );
                fine = false;
            }
        }
        fine
    }
}

#[cfg(test)]
mod tests {
    use clockwork_rhi::{Access, AddressMode, Extent3d, Filter, Format, Subresource};

    use crate::desc::{GraphDesc, MipCount, SamplerSettings, TextureSize, TransientTexture};
    use crate::pass::{Attachment, ComputeRecorder, Constant, MipDirection};
    use crate::resolve::tests::{errors, resolve_text};

    /// Every form of binding resolves to what the API would build, in the
    /// order they're written: textures and buffers, a relative mip in a
    /// repeated pass, a sampler, and a constant of each type. A pass's
    /// attachments come before its bindings in its uses.
    #[test]
    fn bindings_resolve() {
        let resolved = resolve_text(
            r#"
[programs.blit]
source = "blit.slang"
vertex = "v"
fragment = "f"

[programs.simulate]
source = "simulate.slang"
compute = "main"

[samplers.linear]
filter = "linear"
address = "clamp-to-edge"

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
name = "present"
kind = "fullscreen"
program = "blit"
bindings = [
  { texture = "scene", access = "fragment-shader-sampled-read" },
  { sampler = "linear" },
  { constant = "float", value = 0.5 },
  { constant = "int", value = -2 },
  { constant = "uint", value = 3 },
  { constant = "float4", value = [1, 2, 3, 4] },
]
colour = [{ texture = "output", load = "discard" }]

[[passes]]
name = "simulate"
kind = "compute"
program = "simulate"
bindings = [
  { buffer = "particles", access = "compute-shader-write" },
  { texture = "bloom", mips = [1, 2], access = "compute-shader-read" },
]

[[passes]]
name = "blur"
kind = "fullscreen"
program = "blit"
for-each-mip = { texture = "bloom", direction = "down" }
bindings = [{ texture = "bloom", mip = "previous", access = "fragment-shader-sampled-read" }]
colour = [{ texture = "bloom", mip = "current", load = "discard" }]
"#,
        )
        .expect("the bindings resolve");

        let mut desc = GraphDesc::new("test");
        let linear = desc.sampler(
            "linear",
            SamplerSettings {
                mag_filter: Filter::Linear,
                min_filter: Filter::Linear,
                mip_filter: Filter::Linear,
                address_modes: [AddressMode::ClampToEdge; 3],
            },
        );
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
        let output = desc.output();
        desc.fullscreen_pass("present", "blit")
            .colour(output, Attachment::Discard)
            .bind(scene, Access::FragmentShaderSampledRead)
            .bind_sampler(linear)
            .bind_constant(Constant::Float(0.5))
            .bind_constant(Constant::Int(-2))
            .bind_constant(Constant::Uint(3))
            .bind_constant(Constant::Float4([1.0, 2.0, 3.0, 4.0]));
        desc.compute_pass("simulate", ComputeRecorder::dispatch("simulate"))
            .bind(particles, Access::ComputeShaderWrite)
            .bind(
                bloom.subresource(Subresource {
                    mips: 1..3,
                    layers: 0..Subresource::REMAINING,
                }),
                Access::ComputeShaderRead,
            );
        desc.fullscreen_pass("blur", "blit")
            .colour(bloom.current_mip().attachment(0), Attachment::Discard)
            .bind(bloom.previous_mip(), Access::FragmentShaderSampledRead)
            .for_each_mip(bloom, MipDirection::Down, ..);
        assert_eq!(resolved.desc, desc);
    }

    /// Every mistake in a binding is reported, at the value it's about, in
    /// the order they're written, the rest of a use's with a missing
    /// access. A binding of a sampler with a mistake of its own isn't
    /// reported for it.
    #[test]
    fn binding_mistakes_are_reported() {
        let text = r#"[programs.blit]
source = "blit.slang"
vertex = "v"
fragment = "f"

[samplers.linear]
filter = "linear"
address = "clamp-to-edge"

[samplers.broken]
filter = "linear"

[textures.scene]
format = "rgba8-unorm"
size = "output"

[[passes]]
name = "present"
kind = "fullscreen"
program = "blit"
bindings = [
  { texture = "scene" },
  { texture = "unknown", mips = [2, 1] },
  { texture = "scene", access = "fragment-shader-sampled-read", value = 1 },
  { texture = "scene", sampler = "linear", access = "fragment-shader-sampled-read" },
  { sampler = "linear", mip = 0 },
  { sampler = "unknown" },
  { sampler = "broken" },
  { constant = "float" },
  { constant = "double", value = 1 },
  { constant = "int", value = 1.5 },
  { constant = "float4", value = [1, 2, 3], access = "copy-read" },
  { constant = "float", value = 1e39 },
  { constant = "float4", value = [0, 0, 0, inf] },
  { mip = 0 },
]
"#;
        assert_eq!(
            errors(text),
            [
                "test.toml:10:1: sampler \"broken\" has no `address`",
                "test.toml:22:3: a binding of texture \"scene\" in pass \"present\" has no \
                 `access`",
                "test.toml:23:3: a binding of texture \"unknown\" in pass \"present\" has no \
                 `access`",
                "test.toml:23:15: pass \"present\" uses texture \"unknown\", which the file \
                 doesn't declare",
                "test.toml:23:33: a use of texture \"unknown\" in pass \"present\" has `mips` from \
                 2 back to 1: give the first, then the last",
                "test.toml:24:73: a binding of texture \"scene\" in pass \"present\" has `value`, \
                 which it doesn't take",
                "test.toml:25:34: a binding in pass \"present\" names a `texture` and a \
                 `sampler`: give one",
                "test.toml:26:31: a binding of sampler \"linear\" in pass \"present\" has `mip`, \
                 which it doesn't take",
                "test.toml:27:15: pass \"present\" uses sampler \"unknown\", which the file \
                 doesn't declare",
                "test.toml:29:3: a binding of a constant in pass \"present\" has no `value`",
                "test.toml:30:16: \"double\" isn't a constant type: one of float, int, uint, \
                 float4",
                "test.toml:31:31: an `int` constant's value is a whole number from -2147483648 to \
                 2147483647",
                "test.toml:32:34: a `float4` constant's value is four finite numbers, [x, y, z, w]",
                "test.toml:32:54: a binding of a constant in pass \"present\" has `access`, which \
                 it doesn't take",
                "test.toml:33:33: a `float` constant's value is a finite number",
                "test.toml:34:34: a `float4` constant's value is four finite numbers, [x, y, z, w]",
                "test.toml:35:3: a binding in pass \"present\" names no `texture`, `buffer`, \
                 `sampler` or `constant`",
            ]
        );
    }
}
