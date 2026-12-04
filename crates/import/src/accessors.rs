//! Accessors (design 0004, "Importing a glTF file"): checking that one can
//! be read before the `gltf` crate's reader reads it. The reader panics on
//! an accessor of a type it doesn't expect, with no values, with a stride
//! shorter than its values, or so large its size overflows, so a file with
//! one would crash the import rather than have its primitive skipped. It
//! also reads, without a word, what glTF doesn't allow: integer UVs and
//! colours that aren't marked normalised, which it scales as if they were,
//! and a sparse substitution whose indices are out of order, after which it
//! drops the rest. So those are checked too.

use gltf::accessor::sparse::Sparse;
use gltf::accessor::{Accessor, DataType, Dimensions};

/// A type an accessor's values can have: its `componentType`, its `type`,
/// and whether it's `normalized`.
pub(crate) type AccessorKind = (DataType, Dimensions, bool);

/// The types glTF allows `POSITION` and `NORMAL`.
pub(crate) const FLOAT_VEC3: &[AccessorKind] = &[(DataType::F32, Dimensions::Vec3, false)];

/// The types glTF allows `TEXCOORD_n`: floats, or normalised integers.
pub(crate) const UV: &[AccessorKind] = &[
    (DataType::F32, Dimensions::Vec2, false),
    (DataType::U8, Dimensions::Vec2, true),
    (DataType::U16, Dimensions::Vec2, true),
];

/// The types glTF allows `COLOR_n`: RGB or RGBA, as floats or normalised
/// integers.
pub(crate) const COLOR: &[AccessorKind] = &[
    (DataType::F32, Dimensions::Vec3, false),
    (DataType::U8, Dimensions::Vec3, true),
    (DataType::U16, Dimensions::Vec3, true),
    (DataType::F32, Dimensions::Vec4, false),
    (DataType::U8, Dimensions::Vec4, true),
    (DataType::U16, Dimensions::Vec4, true),
];

/// The types glTF allows a primitive's indices: integers that aren't
/// normalised.
pub(crate) const INDEX: &[AccessorKind] = &[
    (DataType::U8, Dimensions::Scalar, false),
    (DataType::U16, Dimensions::Scalar, false),
    (DataType::U32, Dimensions::Scalar, false),
];

/// What stops `accessor`, whose buffers' bytes are `buffers`, being read as
/// one of `kinds`, if anything, written to follow the accessor: a type glTF
/// doesn't allow there, no values, a stride shorter than a value, values
/// past the end of a buffer view, or a sparse substitution whose indices
/// don't increase or reach past the accessor's values. The sizes are
/// computed with checked arithmetic, since the counts come from the file.
pub(crate) fn accessor_problem(
    accessor: &Accessor<'_>,
    kinds: &[AccessorKind],
    buffers: &[Vec<u8>],
) -> Option<String> {
    let kind = (
        accessor.data_type(),
        accessor.dimensions(),
        accessor.normalized(),
    );
    if !kinds.contains(&kind) {
        return Some(format!(
            "is {}, which glTF doesn't allow there",
            kind_name(kind)
        ));
    }
    if accessor.count() == 0 {
        return Some("has no values".to_owned());
    }
    let size = accessor.size();
    if let Some(view) = accessor.view()
        && let Some(problem) = view_problem(&view, accessor.offset(), accessor.count(), size)
    {
        return Some(problem);
    }
    if let Some(sparse) = accessor.sparse() {
        if sparse.count() == 0 {
            return Some("has a sparse substitution of no values".to_owned());
        }
        let indices = sparse.indices();
        let values = sparse.values();
        let problem = view_problem(
            &indices.view(),
            indices.offset(),
            sparse.count(),
            indices.index_type().size(),
        )
        .or_else(|| view_problem(&values.view(), values.offset(), sparse.count(), size))
        .or_else(|| sparse_index_problem(&sparse, accessor.count(), buffers));
        if let Some(problem) = problem {
            return Some(format!("in its sparse substitution, {problem}"));
        }
    }
    None
}

/// What stops `count` values of `size` bytes, from `offset` in `view`,
/// being read, if anything: a stride shorter than a value, or values past
/// the end of the view.
fn view_problem(
    view: &gltf::buffer::View<'_>,
    offset: usize,
    count: usize,
    size: usize,
) -> Option<String> {
    let stride = view.stride().unwrap_or(size);
    if stride < size {
        return Some("has a stride shorter than its values".to_owned());
    }
    let end = stride
        .checked_mul(count - 1)
        .and_then(|span| span.checked_add(offset))
        .and_then(|span| span.checked_add(size));
    match end {
        Some(end) if end <= view.length() => None,
        _ => Some("reaches past the end of its buffer view".to_owned()),
    }
}

/// What's wrong with `sparse`'s indices, read from `buffers`, if anything:
/// glTF requires them to increase, and to be less than `count`, the number
/// of values of the accessor they substitute into. The `gltf` crate's
/// reader applies each when it reaches it, so it would drop the ones after
/// an index out of order without a word. Indices in a buffer view that
/// reaches past its buffer aren't checked here, since reading the accessor
/// fails.
fn sparse_index_problem(sparse: &Sparse<'_>, count: usize, buffers: &[Vec<u8>]) -> Option<String> {
    let indices = sparse.indices();
    let view = indices.view();
    let size = indices.index_type().size();
    let stride = view.stride().unwrap_or(size);
    let bytes = buffers
        .get(view.buffer().index())?
        .get(view.offset()..)?
        .get(..view.length())?;
    let mut previous = None;
    for position in 0..sparse.count() {
        // In range, since the view holds every index.
        let start = indices.offset() + stride * position;
        let index = bytes[start..start + size]
            .iter()
            .rev()
            .fold(0_usize, |index, &byte| index << 8 | usize::from(byte));
        if previous.is_some_and(|previous| index <= previous) {
            return Some("has indices that don't increase".to_owned());
        }
        if index >= count {
            return Some(format!(
                "has the index {index}, but the accessor has {count} values"
            ));
        }
        previous = Some(index);
    }
    None
}

/// `kind` as glTF names it, such as `UNSIGNED_BYTE VEC2, not normalised`.
/// Whether an integer is normalised is always said, since whether glTF
/// allows it may depend on it.
fn kind_name((data_type, dimensions, normalized): AccessorKind) -> String {
    let normalisation = match (data_type, normalized) {
        (_, true) => ", normalised",
        (DataType::F32, false) => "",
        (_, false) => ", not normalised",
    };
    format!(
        "{} {}{normalisation}",
        component_type_name(data_type),
        type_name(dimensions)
    )
}

/// The name glTF gives `data_type`, as an accessor's `componentType`.
fn component_type_name(data_type: DataType) -> &'static str {
    match data_type {
        DataType::I8 => "BYTE",
        DataType::U8 => "UNSIGNED_BYTE",
        DataType::I16 => "SHORT",
        DataType::U16 => "UNSIGNED_SHORT",
        DataType::U32 => "UNSIGNED_INT",
        DataType::F32 => "FLOAT",
    }
}

/// The name glTF gives `dimensions`, as an accessor's `type`.
fn type_name(dimensions: Dimensions) -> &'static str {
    match dimensions {
        Dimensions::Scalar => "SCALAR",
        Dimensions::Vec2 => "VEC2",
        Dimensions::Vec3 => "VEC3",
        Dimensions::Vec4 => "VEC4",
        Dimensions::Mat2 => "MAT2",
        Dimensions::Mat3 => "MAT3",
        Dimensions::Mat4 => "MAT4",
    }
}

#[cfg(test)]
mod tests {
    use base64::Engine as _;
    use base64::engine::general_purpose::STANDARD;
    use gltf::Gltf;
    use serde_json::json;

    use super::*;
    use crate::gltf_builder::GltfBuilder;

    /// glTF's `componentType` for `FLOAT`.
    const FLOAT: u32 = 5126;
    /// glTF's `componentType` for `UNSIGNED_BYTE`.
    const UNSIGNED_BYTE: u32 = 5121;
    /// glTF's `componentType` for `UNSIGNED_SHORT`.
    const UNSIGNED_SHORT: u32 = 5123;

    /// What stops the accessor at `index` in `gltf` being read as one of
    /// `kinds`, if anything. Every buffer is a data URI.
    fn problem(gltf: &GltfBuilder, index: usize, kinds: &[AccessorKind]) -> Option<String> {
        let document = Gltf::from_slice(&gltf.gltf()).unwrap_or_else(|error| panic!("{error}"));
        let buffers: Vec<Vec<u8>> = document
            .buffers()
            .map(|buffer| match buffer.source() {
                gltf::buffer::Source::Uri(uri) => {
                    let (_, data) = uri.split_once(',').expect("it's a data URI");
                    STANDARD.decode(data).expect("it's base64")
                }
                gltf::buffer::Source::Bin => panic!("the tests use data URIs"),
            })
            .collect();
        let accessor = document
            .accessors()
            .nth(index)
            .expect("the accessor exists");
        accessor_problem(&accessor, kinds, &buffers)
    }

    /// The index of the buffer view of the accessor at `index`.
    fn view_of(gltf: &GltfBuilder, index: usize) -> usize {
        let view = gltf.root_value("accessors", index)["bufferView"].as_u64();
        usize::try_from(view.expect("it has a buffer view")).expect("it's small")
    }

    /// An accessor of a type glTF allows, whose values fit its buffer view,
    /// can be read, and one of another type, or normalised when glTF
    /// requires it not to be or the other way around, can't.
    #[test]
    fn types_are_checked() {
        let mut gltf = GltfBuilder::new();
        let indices = gltf.accessor(&[0_u16, 1, 2], UNSIGNED_SHORT, "SCALAR");
        let uvs = gltf.normalised_accessor(&[[0_u8, 255]; 2], UNSIGNED_BYTE, "VEC2");
        let raw_uvs = gltf.accessor(&[[0_u8, 255]; 2], UNSIGNED_BYTE, "VEC2");
        let normals = gltf.accessor(&[[0_u16, 0, 1]; 2], UNSIGNED_SHORT, "VEC3");
        let normalised_indices = gltf.normalised_accessor(&[0_u16, 1, 2], UNSIGNED_SHORT, "SCALAR");
        assert_eq!(problem(&gltf, indices, INDEX), None);
        assert_eq!(problem(&gltf, uvs, UV), None);
        assert_eq!(
            problem(&gltf, raw_uvs, UV).as_deref(),
            Some("is UNSIGNED_BYTE VEC2, not normalised, which glTF doesn't allow there")
        );
        assert_eq!(
            problem(&gltf, normals, FLOAT_VEC3).as_deref(),
            Some("is UNSIGNED_SHORT VEC3, not normalised, which glTF doesn't allow there")
        );
        assert_eq!(
            problem(&gltf, normalised_indices, INDEX).as_deref(),
            Some("is UNSIGNED_SHORT SCALAR, normalised, which glTF doesn't allow there")
        );
        assert_eq!(
            problem(&gltf, indices, COLOR).as_deref(),
            Some("is UNSIGNED_SHORT SCALAR, not normalised, which glTF doesn't allow there")
        );
    }

    /// An accessor with no values, a stride shorter than its values, or
    /// values past the end of its buffer view can't be read, including one
    /// so large its size overflows.
    #[test]
    fn sizes_are_checked() {
        let cases = [
            ("count", json!(0), "has no values"),
            ("count", json!(4), "reaches past the end of its buffer view"),
            (
                "byteOffset",
                json!(4),
                "reaches past the end of its buffer view",
            ),
            (
                "count",
                json!(1_u64 << 62),
                "reaches past the end of its buffer view",
            ),
        ];
        for (key, value, expected) in cases {
            let mut gltf = GltfBuilder::new();
            let normals = gltf.accessor(&[[0.0_f32, 0.0, 1.0]; 2], FLOAT, "VEC3");
            gltf.set_in("accessors", normals, key, value);
            assert_eq!(
                problem(&gltf, normals, FLOAT_VEC3).as_deref(),
                Some(expected),
                "{key}"
            );
        }

        let mut gltf = GltfBuilder::new();
        let normals = gltf.accessor(&[[0.0_f32, 0.0, 1.0]; 2], FLOAT, "VEC3");
        let view = view_of(&gltf, normals);
        gltf.set_in("bufferViews", view, "byteStride", json!(4));
        assert_eq!(
            problem(&gltf, normals, FLOAT_VEC3).as_deref(),
            Some("has a stride shorter than its values")
        );
    }

    /// The parts of a sparse accessor for `sparse_substitutions_are_checked`.
    #[derive(Clone, Copy)]
    struct SparseCase<'a> {
        /// The base values' bytes, if it has a buffer view.
        base: Option<usize>,
        /// The accessor's `count`.
        values: usize,
        /// The substitution's `count`.
        count: usize,
        /// Its indices' `componentType`.
        index_type: u32,
        /// Its indices' bytes, little-endian.
        indices: &'a [u8],
        /// Its values' bytes.
        value_bytes: usize,
        /// Its values' buffer view's stride, if it has one.
        value_stride: Option<usize>,
    }

    /// A substitution of two values, at 0 and 2, that can be read.
    const READABLE: SparseCase<'static> = SparseCase {
        base: None,
        values: 4,
        count: 2,
        index_type: UNSIGNED_BYTE,
        indices: &[0, 2],
        value_bytes: 24,
        value_stride: None,
    };

    /// A sparse substitution's indices and values are checked as the base
    /// values are, a substitution of no values can't be read, and nor can
    /// one whose indices don't increase or reach past the accessor's values,
    /// read little-endian whatever their width.
    #[test]
    fn sparse_substitutions_are_checked() {
        let sparse = |case: SparseCase<'_>| {
            let mut gltf = GltfBuilder::new();
            let indices = gltf.data_uri_buffer(case.indices);
            let indices = gltf.buffer_view(indices, case.indices.len());
            let values = gltf.data_uri_buffer(&vec![0; case.value_bytes]);
            let values = gltf.buffer_view(values, case.value_bytes);
            if let Some(stride) = case.value_stride {
                gltf.set_in("bufferViews", values, "byteStride", json!(stride));
            }
            let mut accessor = json!({
                "componentType": FLOAT,
                "count": case.values,
                "type": "VEC3",
                "sparse": {
                    "count": case.count,
                    "indices": { "bufferView": indices, "componentType": case.index_type },
                    "values": { "bufferView": values },
                },
            });
            if let Some(bytes) = case.base {
                let base = gltf.data_uri_buffer(&vec![0; bytes]);
                accessor["bufferView"] = json!(gltf.buffer_view(base, bytes));
            }
            let accessor = gltf.push("accessors", accessor);
            problem(&gltf, accessor, FLOAT_VEC3)
        };
        let cases = [
            (READABLE, None),
            (
                SparseCase {
                    base: Some(48),
                    ..READABLE
                },
                None,
            ),
            (
                SparseCase {
                    base: Some(36),
                    ..READABLE
                },
                Some("reaches past the end of its buffer view"),
            ),
            (
                SparseCase {
                    count: 0,
                    ..READABLE
                },
                Some("has a sparse substitution of no values"),
            ),
            (
                SparseCase {
                    indices: &[0],
                    ..READABLE
                },
                Some("in its sparse substitution, reaches past the end of its buffer view"),
            ),
            (
                SparseCase {
                    value_bytes: 12,
                    ..READABLE
                },
                Some("in its sparse substitution, reaches past the end of its buffer view"),
            ),
            (
                SparseCase {
                    value_stride: Some(8),
                    ..READABLE
                },
                Some("in its sparse substitution, has a stride shorter than its values"),
            ),
            (
                SparseCase {
                    indices: &[2, 1],
                    ..READABLE
                },
                Some("in its sparse substitution, has indices that don't increase"),
            ),
            (
                SparseCase {
                    indices: &[1, 1],
                    ..READABLE
                },
                Some("in its sparse substitution, has indices that don't increase"),
            ),
            (
                SparseCase {
                    indices: &[1, 4],
                    ..READABLE
                },
                Some("in its sparse substitution, has the index 4, but the accessor has 4 values"),
            ),
            // Two-byte indices, 1 and 256, whose high bytes order them.
            (
                SparseCase {
                    values: 300,
                    index_type: UNSIGNED_SHORT,
                    indices: &[1, 0, 0, 1],
                    ..READABLE
                },
                None,
            ),
            (
                SparseCase {
                    values: 300,
                    index_type: UNSIGNED_SHORT,
                    indices: &[0, 1, 1, 0],
                    ..READABLE
                },
                Some("in its sparse substitution, has indices that don't increase"),
            ),
            (
                SparseCase {
                    index_type: UNSIGNED_SHORT,
                    indices: &[1, 0, 0, 1],
                    ..READABLE
                },
                Some(
                    "in its sparse substitution, has the index 256, but the accessor has 4 values",
                ),
            ),
        ];
        for (case, expected) in cases {
            assert_eq!(
                sparse(case).as_deref(),
                expected,
                "{:?}, {:?}",
                case.indices,
                case.base
            );
        }
    }
}
