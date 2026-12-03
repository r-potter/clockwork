//! The push data of the passes the graph records itself, fullscreen passes
//! and compute passes it dispatches (design 0003, "Data structures and
//! layout", R14).
//!
//! Their bindings are laid out in order: a texture view or a sampler is a
//! 4-byte heap index, a buffer an 8-byte address aligned to 8, and a
//! constant 4 bytes (`float`, `int` or `uint`), or 16 aligned to 16 for a
//! `float4`, as Slang lays out a struct of them. Validation checks that a
//! pass's fit the RHI's [`MAX_PUSH_DATA_SIZE`](clockwork_rhi::MAX_PUSH_DATA_SIZE)
//! bytes by the same layout, each frame the executor fills them from the
//! handles it bound, and loading a technique checks each pass's against
//! its program's reflection, so the layout is in one place.

use clockwork_rhi::{DescriptorIndex, GpuAddress};

use crate::ResourceUse;
use crate::SamplerId;
use crate::pass::{Binding, Constant, PassDesc};

/// Each of `pass`'s bindings, in order, with where it goes in the push data
/// and how many bytes it takes.
fn laid_out(pass: &PassDesc) -> impl Iterator<Item = (Binding, u32, u32)> + '_ {
    let mut offset = 0_u32;
    pass.bindings.iter().map(move |&binding| {
        let (size, alignment) = match binding {
            Binding::Use(index) => match pass.uses[index].resource {
                ResourceUse::Buffer(_) => (8, 8),
                ResourceUse::Texture(_) | ResourceUse::Repeated(_) => (4, 4),
            },
            Binding::Sampler(_)
            | Binding::Constant(Constant::Float(_) | Constant::Int(_) | Constant::Uint(_)) => {
                (4, 4)
            }
            Binding::Constant(Constant::Float4(_)) => (16, 16),
        };
        let at = offset.next_multiple_of(alignment);
        offset = at.saturating_add(size);
        (binding, at, size)
    })
}

/// The size, in bytes, of the push data `pass`'s bindings lay out: the end
/// of the last, or 0 for none. It's a multiple of 4, as push data must be.
pub(crate) fn size(pass: &PassDesc) -> u32 {
    laid_out(pass)
        .last()
        .map_or(0, |(_, offset, size)| offset.saturating_add(size))
}

/// A field of a program's push data, as its reflection gives it.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "loading techniques, later in `graph-techniques`, checks their passes"
    )
)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PushField {
    /// The field's name.
    pub(crate) name: String,
    /// Where it starts, in bytes.
    pub(crate) offset: u32,
    /// How many bytes it takes.
    pub(crate) size: u32,
}

/// Checks that `pass`'s bindings lay out the push data of its program,
/// `program`, whose fields are `fields`: each binding is a field of the
/// same offset and size, in order, and there are no more fields.
///
/// # Errors
///
/// Returns a message naming the first binding or field that differs.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "loading techniques, later in `graph-techniques`, checks their passes"
    )
)]
pub(crate) fn check(pass: &PassDesc, program: &str, fields: &[PushField]) -> Result<(), String> {
    let mut bindings = laid_out(pass).enumerate();
    let mut fields = fields.iter();
    loop {
        match (bindings.next(), fields.next()) {
            (None, None) => return Ok(()),
            (Some((index, (binding, offset, size))), field) => {
                let binding = format!(
                    "pass {:?}'s binding {}, {}, is {size} bytes at offset {offset} of its push \
                     data",
                    pass.name,
                    index + 1,
                    what(pass, binding)
                );
                match field {
                    Some(field) if (field.offset, field.size) == (offset, size) => {}
                    Some(field) => {
                        return Err(format!(
                            "{binding}, but field {:?} of program {program:?}'s is {} bytes at \
                             offset {}",
                            field.name, field.size, field.offset
                        ));
                    }
                    None => {
                        return Err(format!(
                            "{binding}, but program {program:?}'s has no field there"
                        ));
                    }
                }
            }
            (None, Some(field)) => {
                return Err(format!(
                    "program {program:?}'s push data has field {:?}, {} bytes at offset {}, \
                     which none of pass {:?}'s bindings fills",
                    field.name, field.size, field.offset, pass.name
                ));
            }
        }
    }
}

/// What `binding`, one of `pass`'s, puts in the push data, for messages.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "loading techniques, later in `graph-techniques`, checks their passes"
    )
)]
fn what(pass: &PassDesc, binding: Binding) -> &'static str {
    match binding {
        Binding::Use(index) => match pass.uses[index].resource {
            ResourceUse::Buffer(_) => "a buffer's address",
            ResourceUse::Texture(_) | ResourceUse::Repeated(_) => "a texture's heap index",
        },
        Binding::Sampler(_) => "a sampler's heap index",
        Binding::Constant(Constant::Float(_)) => "a `float`",
        Binding::Constant(Constant::Int(_)) => "an `int`",
        Binding::Constant(Constant::Uint(_)) => "a `uint`",
        Binding::Constant(Constant::Float4(_)) => "a `float4`",
    }
}

/// What a bound use of a resource puts in the push data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PushValue {
    /// A texture view's heap index.
    Index(DescriptorIndex),
    /// A buffer's address.
    Address(GpuAddress),
}

/// Fills `data` with `pass`'s push data, in the host's byte order, as push
/// data is copied as written, keeping `data`'s memory. `resource` gives
/// what the use at each index puts there, and `sampler` each sampler's heap
/// index. The bytes between bindings are 0.
///
/// # Panics
///
/// Panics if `resource` gives an address for a texture or a heap index for
/// a buffer, which is a bug in the executor.
pub(crate) fn fill(
    pass: &PassDesc,
    mut resource: impl FnMut(usize) -> PushValue,
    mut sampler: impl FnMut(SamplerId) -> DescriptorIndex,
    data: &mut Vec<u8>,
) {
    data.clear();
    data.resize(size(pass) as usize, 0);
    for (binding, offset, size) in laid_out(pass) {
        let at = offset as usize;
        match binding {
            Binding::Use(index) => match (resource(index), size) {
                (PushValue::Index(DescriptorIndex(slot)), 4) => put(data, at, &slot.to_ne_bytes()),
                (PushValue::Address(GpuAddress(address)), 8) => {
                    put(data, at, &address.to_ne_bytes());
                }
                (bound, _) => panic!(
                    "use {index} of pass \"{}\" is bound as {bound:?}, which isn't what its \
                     resource binds",
                    pass.name
                ),
            },
            Binding::Sampler(id) => put(data, at, &sampler(id).0.to_ne_bytes()),
            Binding::Constant(Constant::Float(value)) => put(data, at, &value.to_ne_bytes()),
            Binding::Constant(Constant::Int(value)) => put(data, at, &value.to_ne_bytes()),
            Binding::Constant(Constant::Uint(value)) => put(data, at, &value.to_ne_bytes()),
            Binding::Constant(Constant::Float4(values)) => {
                for (index, value) in values.iter().enumerate() {
                    put(data, at + 4 * index, &value.to_ne_bytes());
                }
            }
        }
    }
}

/// Writes `bytes` into `data` at `at`.
fn put(data: &mut [u8], at: usize, bytes: &[u8]) {
    data[at..at + bytes.len()].copy_from_slice(bytes);
}

#[cfg(test)]
mod tests {
    //! T0 tests of the push data the graph's passes lay out and fill (R14).

    use clockwork_rhi::{Access, AddressMode, Extent3d, Filter, Format};

    use super::*;
    use crate::{
        Attachment, ComputeRecorder, GraphDesc, SamplerSettings, TextureSize, TransientTexture,
    };

    /// A fullscreen pass that binds a texture, a buffer, a sampler, a
    /// `float` and a `float4`, so the buffer and the `float4` are aligned
    /// past padding.
    fn graph() -> GraphDesc {
        let mut graph = GraphDesc::new("push data");
        let size = TextureSize::Fixed(Extent3d::new_2d(16, 16));
        let scene =
            graph.transient_texture("scene", TransientTexture::new(Format::Rgba16Float, size));
        let lights = graph.transient_buffer("lights", 64);
        let linear = graph.sampler(
            "linear",
            SamplerSettings::new(Filter::Linear, AddressMode::ClampToEdge),
        );
        let output = graph.output();
        graph
            .fullscreen_pass("composite", "composite")
            .bind(scene, Access::FragmentShaderSampledRead)
            .bind(lights, Access::FragmentShaderRead)
            .bind_sampler(linear)
            .bind_constant(Constant::Float(0.5))
            .bind_constant(Constant::Float4([1.0, 2.0, 3.0, 4.0]))
            .colour(output, Attachment::Discard);
        graph
            .compute_pass("measure", ComputeRecorder::recorder("measure"))
            .read(scene, Access::ComputeShaderSampledRead);
        graph
    }

    /// The scene's heap index, the lights' address and the sampler's heap
    /// index, as an executor would look them up.
    fn bound(index: usize) -> PushValue {
        match index {
            0 => PushValue::Index(DescriptorIndex(7)),
            _ => PushValue::Address(GpuAddress(0x1122_3344_5566_7788)),
        }
    }

    /// Bindings are laid out in order, a buffer's address aligned to 8 and
    /// a `float4` to 16, and filled with what each binds, with 0 between
    /// them.
    #[test]
    fn bindings_are_laid_out_and_filled_in_order() {
        let graph = graph();
        let pass = &graph.passes[0];
        // The index at 0, padding to 8, the address at 8, the sampler at 16,
        // the float at 20, padding to 32, and the float4 at 32.
        assert_eq!(size(pass), 48);
        let mut data = vec![0xff; 3];
        fill(pass, bound, |_| DescriptorIndex(3), &mut data);
        let mut expected = Vec::new();
        expected.extend(7_u32.to_ne_bytes());
        expected.extend([0; 4]);
        expected.extend(0x1122_3344_5566_7788_u64.to_ne_bytes());
        expected.extend(3_u32.to_ne_bytes());
        expected.extend(0.5_f32.to_ne_bytes());
        expected.extend([0; 8]);
        for value in [1.0_f32, 2.0, 3.0, 4.0] {
            expected.extend(value.to_ne_bytes());
        }
        assert_eq!(data, expected);
    }

    /// A pass with no bindings has no push data, and filling it empties
    /// what was there.
    #[test]
    fn no_bindings_have_no_push_data() {
        let graph = graph();
        let pass = &graph.passes[1];
        assert_eq!(size(pass), 0);
        let mut data = vec![1, 2, 3, 4];
        fill(pass, bound, |_| DescriptorIndex(0), &mut data);
        assert_eq!(data, Vec::<u8>::new());
    }

    /// The fields of the composite pass's push data, as its program's
    /// reflection would give them, named for its bindings.
    fn fields() -> Vec<PushField> {
        [
            ("scene", 0, 4),
            ("lights", 8, 8),
            ("linear", 16, 4),
            ("strength", 20, 4),
            ("tint", 32, 16),
        ]
        .into_iter()
        .map(|(name, offset, size)| PushField {
            name: name.to_owned(),
            offset,
            size,
        })
        .collect()
    }

    /// A program whose push data has a field of the same offset and size
    /// for each binding, in order, matches, as does one with none for a
    /// pass with no bindings.
    #[test]
    fn matching_push_data_passes() {
        let graph = graph();
        assert_eq!(check(&graph.passes[0], "composite", &fields()), Ok(()));
        assert_eq!(check(&graph.passes[1], "measure", &[]), Ok(()));
    }

    /// The first binding whose field differs, has none, or a field no
    /// binding fills, is reported, naming both.
    #[test]
    fn mismatched_push_data_names_the_first_difference() {
        let graph = graph();
        let pass = &graph.passes[0];

        // The shader's buffer field is a 4-byte index.
        let mut fields = fields();
        fields[1].size = 4;
        assert_eq!(
            check(pass, "composite", &fields),
            Err(
                "pass \"composite\"'s binding 2, a buffer's address, is 8 bytes at offset 8 of \
                 its push data, but field \"lights\" of program \"composite\"'s is 4 bytes at \
                 offset 8"
                    .to_owned()
            )
        );

        let mut fields = self::fields();
        fields.pop();
        assert_eq!(
            check(pass, "composite", &fields),
            Err(
                "pass \"composite\"'s binding 5, a `float4`, is 16 bytes at offset 32 of its \
                 push data, but program \"composite\"'s has no field there"
                    .to_owned()
            )
        );

        let mut fields = self::fields();
        fields.push(PushField {
            name: "exposure".to_owned(),
            offset: 48,
            size: 4,
        });
        assert_eq!(
            check(pass, "composite", &fields),
            Err(
                "program \"composite\"'s push data has field \"exposure\", 4 bytes at offset \
                 48, which none of pass \"composite\"'s bindings fills"
                    .to_owned()
            )
        );
    }

    /// A texture given an address, rather than a heap index, is a bug in
    /// the executor, and panics, naming the pass.
    #[test]
    #[should_panic(
        expected = "use 0 of pass \"composite\" is bound as Address(GpuAddress(1)), which isn't \
                    what its resource binds"
    )]
    fn a_texture_bound_as_an_address_panics() {
        let graph = graph();
        let mut data = Vec::new();
        fill(
            &graph.passes[0],
            |_| PushValue::Address(GpuAddress(1)),
            |_| DescriptorIndex(0),
            &mut data,
        );
    }
}
