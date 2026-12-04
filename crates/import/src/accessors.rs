//! Accessors (design 0004, "Importing a glTF file"): checking that one can
//! be read before the `gltf` crate's reader reads it. The reader panics on
//! an accessor of a type it doesn't expect, with no values, with a stride
//! shorter than its values, or so large its size overflows, so a file with
//! one would crash the import rather than have its primitive skipped.

use gltf::accessor::{Accessor, DataType, Dimensions};

/// The types glTF allows `POSITION` and `NORMAL`.
pub(crate) const FLOAT_VEC3: &[(DataType, Dimensions)] = &[(DataType::F32, Dimensions::Vec3)];

/// The types glTF allows `TEXCOORD_n`: floats, or normalised integers.
pub(crate) const UV: &[(DataType, Dimensions)] = &[
    (DataType::F32, Dimensions::Vec2),
    (DataType::U8, Dimensions::Vec2),
    (DataType::U16, Dimensions::Vec2),
];

/// The types glTF allows `COLOR_n`: RGB or RGBA, as floats or normalised
/// integers.
pub(crate) const COLOR: &[(DataType, Dimensions)] = &[
    (DataType::F32, Dimensions::Vec3),
    (DataType::U8, Dimensions::Vec3),
    (DataType::U16, Dimensions::Vec3),
    (DataType::F32, Dimensions::Vec4),
    (DataType::U8, Dimensions::Vec4),
    (DataType::U16, Dimensions::Vec4),
];

/// The types glTF allows a primitive's indices.
pub(crate) const INDEX: &[(DataType, Dimensions)] = &[
    (DataType::U8, Dimensions::Scalar),
    (DataType::U16, Dimensions::Scalar),
    (DataType::U32, Dimensions::Scalar),
];

/// What stops `accessor` being read as one of `kinds`, if anything, written
/// to follow the accessor: a type glTF doesn't allow there, no values, a
/// stride shorter than a value, or values past the end of a buffer view.
/// The sizes are computed with checked arithmetic, since the counts come
/// from the file.
pub(crate) fn accessor_problem(
    accessor: &Accessor<'_>,
    kinds: &[(DataType, Dimensions)],
) -> Option<String> {
    let kind = (accessor.data_type(), accessor.dimensions());
    if !kinds.contains(&kind) {
        return Some(format!(
            "is {} {}, which glTF doesn't allow there",
            component_type_name(kind.0),
            type_name(kind.1)
        ));
    }
    if accessor.count() == 0 {
        return Some("has no values".to_owned());
    }
    let size = accessor.size();
    // Whether `count` values of `size` bytes, from `offset` in `view`,
    // fit in it, or the problem if not.
    let fits = |view: gltf::buffer::View<'_>, offset: usize, count: usize, size: usize| {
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
    };
    if let Some(view) = accessor.view()
        && let Some(problem) = fits(view, accessor.offset(), accessor.count(), size)
    {
        return Some(problem);
    }
    if let Some(sparse) = accessor.sparse() {
        if sparse.count() == 0 {
            return Some("has a sparse substitution of no values".to_owned());
        }
        let indices = sparse.indices();
        let problem = fits(
            indices.view(),
            indices.offset(),
            sparse.count(),
            indices.index_type().size(),
        )
        .or_else(|| {
            let values = sparse.values();
            fits(values.view(), values.offset(), sparse.count(), size)
        });
        if let Some(problem) = problem {
            return Some(format!("in its sparse substitution, {problem}"));
        }
    }
    None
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
    /// `kinds`, if anything.
    fn problem(
        gltf: &GltfBuilder,
        index: usize,
        kinds: &[(DataType, Dimensions)],
    ) -> Option<String> {
        let document = Gltf::from_slice(&gltf.gltf()).unwrap_or_else(|error| panic!("{error}"));
        let accessor = document
            .accessors()
            .nth(index)
            .expect("the accessor exists");
        accessor_problem(&accessor, kinds)
    }

    /// The index of the buffer view of the accessor at `index`.
    fn view_of(gltf: &GltfBuilder, index: usize) -> usize {
        let view = gltf.root_value("accessors", index)["bufferView"].as_u64();
        usize::try_from(view.expect("it has a buffer view")).expect("it's small")
    }

    /// An accessor of a type glTF allows, whose values fit its buffer view,
    /// can be read, and one of another type can't.
    #[test]
    fn types_are_checked() {
        let mut gltf = GltfBuilder::new();
        let indices = gltf.accessor(&[0_u16, 1, 2], UNSIGNED_SHORT, "SCALAR");
        let uvs = gltf.accessor(&[[0_u8, 255]; 2], UNSIGNED_BYTE, "VEC2");
        let normals = gltf.accessor(&[[0_u16, 0, 1]; 2], UNSIGNED_SHORT, "VEC3");
        assert_eq!(problem(&gltf, indices, INDEX), None);
        assert_eq!(problem(&gltf, uvs, UV), None);
        assert_eq!(
            problem(&gltf, normals, FLOAT_VEC3).as_deref(),
            Some("is UNSIGNED_SHORT VEC3, which glTF doesn't allow there")
        );
        assert_eq!(
            problem(&gltf, indices, COLOR).as_deref(),
            Some("is UNSIGNED_SHORT SCALAR, which glTF doesn't allow there")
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

    /// A sparse substitution's indices and values are checked as the base
    /// values are, and a substitution of no values can't be read.
    #[test]
    fn sparse_substitutions_are_checked() {
        let sparse = |count: usize, index_bytes: usize, value_bytes: usize| {
            let mut gltf = GltfBuilder::new();
            let indices = gltf.data_uri_buffer(&vec![0; index_bytes]);
            let indices = gltf.buffer_view(indices, index_bytes);
            let values = gltf.data_uri_buffer(&vec![0; value_bytes]);
            let values = gltf.buffer_view(values, value_bytes);
            let accessor = gltf.push(
                "accessors",
                json!({
                    "componentType": FLOAT,
                    "count": 4,
                    "type": "VEC3",
                    "sparse": {
                        "count": count,
                        "indices": { "bufferView": indices, "componentType": UNSIGNED_BYTE },
                        "values": { "bufferView": values },
                    },
                }),
            );
            problem(&gltf, accessor, FLOAT_VEC3)
        };
        assert_eq!(sparse(2, 2, 24), None);
        assert_eq!(
            sparse(0, 2, 24).as_deref(),
            Some("has a sparse substitution of no values")
        );
        assert_eq!(
            sparse(2, 1, 24).as_deref(),
            Some("in its sparse substitution, reaches past the end of its buffer view")
        );
        assert_eq!(
            sparse(2, 2, 12).as_deref(),
            Some("in its sparse substitution, reaches past the end of its buffer view")
        );
    }
}
