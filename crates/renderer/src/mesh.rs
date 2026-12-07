//! How a mesh is laid out on the GPU (design 0005, "GPU data", R3).
//!
//! A mesh's vertices are one GPU-only buffer. It starts with the mesh's
//! [`GpuMesh`], the addresses of its attributes, so a draw reaches the
//! whole mesh through one address. Each attribute follows in its own
//! range, as a tightly packed array of `float`s, which shaders read by
//! index. Its `u32` indices are another buffer, which draws bind.

use std::mem::size_of;

use bytemuck::{Pod, Zeroable};
use clockwork_rhi::GpuAddress;

use crate::MeshData;

/// What the shaders read of a mesh, at the start of its vertex buffer, as
/// `GpuMesh` in the shaders lays it out: the address of each attribute, or
/// 0 for one the mesh doesn't have.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub(crate) struct GpuMesh {
    /// Positions, three `float`s each.
    pub(crate) positions: u64,
    /// Normals, three `float`s each.
    pub(crate) normals: u64,
    /// Tangents, four `float`s each, or 0. The forward shader skips the
    /// material's normal map without them.
    pub(crate) tangents: u64,
    /// UV sets 0 and 1, two `float`s each, or 0.
    pub(crate) uvs: [u64; 2],
    /// Colours, four `float`s each, or 0.
    pub(crate) colors: u64,
}

// Six pointers, as the shaders' `GpuMesh` is.
const _: () = assert!(size_of::<GpuMesh>() == 48);

/// The alignment of each attribute's range in a mesh's vertex buffer.
/// Shaders read `float`s, which need 4, but 16 keeps every range aligned
/// for any wider read.
const ALIGNMENT: u64 = 16;

/// Where each of a mesh's attributes is in its vertex buffer, in bytes
/// from its start.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MeshLayout {
    /// The buffer's size.
    pub(crate) size: u64,
    /// The positions' offset.
    pub(crate) positions: u64,
    /// The normals' offset.
    pub(crate) normals: u64,
    /// The tangents' offset, if the mesh has them.
    pub(crate) tangents: Option<u64>,
    /// The offsets of UV sets 0 and 1, for those the mesh has.
    pub(crate) uvs: [Option<u64>; 2],
    /// The colours' offset, if the mesh has them.
    pub(crate) colors: Option<u64>,
}

impl MeshLayout {
    /// The layout of `mesh`'s vertex buffer: its [`GpuMesh`], then each
    /// attribute it has, in [`GpuMesh`]'s order, each aligned.
    pub(crate) fn of(mesh: &MeshData<'_>) -> Self {
        let mut size = size_of::<GpuMesh>() as u64;
        let mut place = |bytes: usize| {
            let offset = size.next_multiple_of(ALIGNMENT);
            size = offset + bytes as u64;
            offset
        };
        let positions = place(size_of_val(mesh.positions));
        let normals = place(size_of_val(mesh.normals));
        let tangents = mesh.tangents.map(|t| place(size_of_val(t)));
        let uvs = mesh.uvs.map(|uvs| uvs.map(|uvs| place(size_of_val(uvs))));
        let colors = mesh.colors.map(|c| place(size_of_val(c)));
        Self {
            size,
            positions,
            normals,
            tangents,
            uvs,
            colors,
        }
    }

    /// The [`GpuMesh`] for a vertex buffer with this layout at `base`.
    pub(crate) fn header(&self, base: GpuAddress) -> GpuMesh {
        let address = |offset: Option<u64>| offset.map_or(0, |offset| base.0 + offset);
        GpuMesh {
            positions: base.0 + self.positions,
            normals: base.0 + self.normals,
            tangents: address(self.tangents),
            uvs: self.uvs.map(address),
            colors: address(self.colors),
        }
    }

    /// The bytes of `mesh`'s vertex buffer at `base`: its [`GpuMesh`], and
    /// each attribute at its offset, with zeros between.
    pub(crate) fn contents(&self, mesh: &MeshData<'_>, base: GpuAddress) -> Vec<u8> {
        let mut bytes = vec![0; self.size as usize];
        let mut write = |offset: u64, data: &[u8]| {
            let offset = offset as usize;
            bytes[offset..offset + data.len()].copy_from_slice(data);
        };
        write(0, bytemuck::bytes_of(&self.header(base)));
        write(self.positions, bytemuck::cast_slice(mesh.positions));
        write(self.normals, bytemuck::cast_slice(mesh.normals));
        if let (Some(offset), Some(tangents)) = (self.tangents, mesh.tangents) {
            write(offset, bytemuck::cast_slice(tangents));
        }
        for (offset, uvs) in self.uvs.into_iter().zip(mesh.uvs) {
            if let (Some(offset), Some(uvs)) = (offset, uvs) {
                write(offset, bytemuck::cast_slice(uvs));
            }
        }
        if let (Some(offset), Some(colors)) = (self.colors, mesh.colors) {
            write(offset, bytemuck::cast_slice(colors));
        }
        bytes
    }
}

/// Checks that `mesh` can be drawn: it has triangles, every attribute has
/// a value per vertex, and every index names a vertex.
///
/// # Panics
///
/// Panics if it can't, since the snapshot builder converts meshes the
/// scene model has already checked.
pub(crate) fn check(mesh: &MeshData<'_>) {
    let label = mesh.label;
    let vertices = mesh.positions.len();
    assert!(
        !mesh.indices.is_empty() && mesh.indices.len().is_multiple_of(3),
        "mesh {label:?} has {} indices, which aren't whole triangles",
        mesh.indices.len()
    );
    let lengths = [
        ("normals", Some(mesh.normals.len())),
        ("tangents", mesh.tangents.map(<[_]>::len)),
        ("UV set 0", mesh.uvs[0].map(<[_]>::len)),
        ("UV set 1", mesh.uvs[1].map(<[_]>::len)),
        ("colours", mesh.colors.map(<[_]>::len)),
    ];
    for (attribute, length) in lengths {
        if let Some(length) = length {
            assert_eq!(
                length, vertices,
                "mesh {label:?} has {length} {attribute} for {vertices} vertices"
            );
        }
    }
    if let Some(&index) = mesh
        .indices
        .iter()
        .find(|&&index| index as usize >= vertices)
    {
        panic!("mesh {label:?} has index {index}, past its {vertices} vertices");
    }
}

#[cfg(test)]
mod tests {
    use clockwork_types::Aabb;
    use glam::{Vec2, Vec3, Vec4};

    use super::*;

    /// Positions of a triangle.
    const POSITIONS: [Vec3; 3] = [Vec3::ZERO, Vec3::X, Vec3::Y];
    /// Normals of a triangle facing +Z.
    const NORMALS: [Vec3; 3] = [Vec3::Z; 3];
    /// Tangents along +X.
    const TANGENTS: [Vec4; 3] = [Vec4::new(1.0, 0.0, 0.0, 1.0); 3];
    /// UVs of a triangle.
    const UVS: [Vec2; 3] = [Vec2::ZERO, Vec2::X, Vec2::Y];
    /// White.
    const COLORS: [Vec4; 3] = [Vec4::ONE; 3];

    /// A triangle with positions and normals only.
    fn triangle() -> MeshData<'static> {
        MeshData {
            label: "triangle",
            positions: &POSITIONS,
            normals: &NORMALS,
            tangents: None,
            uvs: [None, None],
            colors: None,
            indices: &[0, 1, 2],
            bounds: Aabb::from_points(POSITIONS).unwrap(),
        }
    }

    /// The header comes first, then positions and normals, each aligned,
    /// and attributes the mesh lacks have no range.
    #[test]
    fn attributes_follow_the_header() {
        let layout = MeshLayout::of(&triangle());
        assert_eq!(
            layout,
            MeshLayout {
                size: 48 + 36 + 12 + 36,
                positions: 48,
                normals: 96,
                tangents: None,
                uvs: [None, None],
                colors: None,
            }
        );
    }

    /// Every attribute a mesh has gets its own aligned range, in
    /// `GpuMesh`'s order, and a missing UV set leaves no gap.
    #[test]
    fn every_attribute_has_its_own_range() {
        let mesh = MeshData {
            tangents: Some(&TANGENTS),
            uvs: [None, Some(&UVS)],
            colors: Some(&COLORS),
            ..triangle()
        };
        let layout = MeshLayout::of(&mesh);
        assert_eq!(layout.tangents, Some(144));
        assert_eq!(layout.uvs, [None, Some(192)]);
        assert_eq!(layout.colors, Some(224));
        assert_eq!(layout.size, 224 + 48);
    }

    /// The header holds each attribute's address from the buffer's, and 0
    /// for attributes the mesh lacks.
    #[test]
    fn header_holds_addresses() {
        let mesh = MeshData {
            uvs: [Some(&UVS), None],
            ..triangle()
        };
        let layout = MeshLayout::of(&mesh);
        let header = layout.header(GpuAddress(0x1000));
        assert_eq!(
            header,
            GpuMesh {
                positions: 0x1000 + 48,
                normals: 0x1000 + 96,
                tangents: 0,
                uvs: [0x1000 + 144, 0],
                colors: 0,
            }
        );
    }

    /// The contents are the header, then each attribute's floats at its
    /// offset.
    #[test]
    fn contents_hold_the_attributes() {
        let mesh = MeshData {
            colors: Some(&COLORS),
            ..triangle()
        };
        let layout = MeshLayout::of(&mesh);
        let contents = layout.contents(&mesh, GpuAddress(0x1000));
        assert_eq!(contents.len() as u64, layout.size);
        assert_eq!(
            &contents[..48],
            bytemuck::bytes_of(&layout.header(GpuAddress(0x1000)))
        );
        let floats = |offset: u64, count: usize| -> Vec<f32> {
            let start = offset as usize;
            contents[start..start + count * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&bytes| f32::from_le_bytes(bytes))
                .collect()
        };
        assert_eq!(
            floats(layout.positions, 9),
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        );
        assert_eq!(floats(layout.normals, 3), [0.0, 0.0, 1.0]);
        assert_eq!(floats(layout.colors.unwrap(), 4), [1.0; 4]);
    }

    /// A mesh whose attributes have different lengths panics.
    #[test]
    #[should_panic(expected = "has 2 UV set 0 for 3 vertices")]
    fn mismatched_attributes_panic() {
        check(&MeshData {
            uvs: [Some(&UVS[..2]), None],
            ..triangle()
        });
    }

    /// A mesh whose indices aren't whole triangles panics.
    #[test]
    #[should_panic(expected = "aren't whole triangles")]
    fn partial_triangles_panic() {
        check(&MeshData {
            indices: &[0, 1],
            ..triangle()
        });
    }

    /// A mesh with an index past its vertices panics.
    #[test]
    #[should_panic(expected = "has index 3, past its 3 vertices")]
    fn indices_past_the_vertices_panic() {
        check(&MeshData {
            indices: &[0, 1, 3],
            ..triangle()
        });
    }
}
