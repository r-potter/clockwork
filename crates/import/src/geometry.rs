//! Mesh processing as plain functions on vectors (design 0004, "Importing
//! a glTF file"), which the glTF importer calls and which are tested
//! without glTF: turning strips and fans into triangle lists, numbering
//! the vertices of a primitive without indices, checking indices,
//! generating flat normals and tangents, and unwelding and welding
//! vertices.

use std::hash::{DefaultHasher, Hasher as _};

use bevy_mikktspace::TangentSpace;
use clockwork_scene::{UvTransform, Vertices};
use glam::{Vec2, Vec3};

/// The indices `0..count`, for a primitive without indices, whose vertices
/// are taken in order.
pub(crate) fn sequential_indices(count: u32) -> Vec<u32> {
    (0..count).collect()
}

/// The triangle list a triangle strip's `indices` describe. Triangle `i` is
/// `indices[i]`, `indices[i + 1 + i % 2]` and `indices[i + 2 - i % 2]`, as
/// glTF defines, so every triangle keeps the winding of the first. A strip
/// of fewer than three indices has no triangles.
pub(crate) fn strip_to_list(indices: &[u32]) -> Vec<u32> {
    let count = indices.len().saturating_sub(2);
    let mut list = Vec::with_capacity(count * 3);
    for i in 0..count {
        let parity = i % 2;
        list.extend([indices[i], indices[i + 1 + parity], indices[i + 2 - parity]]);
    }
    list
}

/// The triangle list a triangle fan's `indices` describe. Triangle `i` is
/// `indices[i + 1]`, `indices[i + 2]` and `indices[0]`, as glTF defines, so
/// every triangle keeps the winding of the first. A fan of fewer than three
/// indices has no triangles.
pub(crate) fn fan_to_list(indices: &[u32]) -> Vec<u32> {
    let count = indices.len().saturating_sub(2);
    let mut list = Vec::with_capacity(count * 3);
    for i in 0..count {
        list.extend([indices[i + 1], indices[i + 2], indices[0]]);
    }
    list
}

/// The first of `indices` that isn't less than `vertex_count`, if any,
/// with its position in `indices`.
pub(crate) fn first_index_out_of_range(
    indices: &[u32],
    vertex_count: usize,
) -> Option<(usize, u32)> {
    indices
        .iter()
        .copied()
        .enumerate()
        .find(|&(_, index)| index as usize >= vertex_count)
}

/// How far apart two unit normals can be, about in radians, and still be
/// taken as facing the same way: around 0.0006°, far below what shading
/// shows, but far above the few bits by which [`face_normal`] rounds the
/// normals of faces in one plane differently.
const SAME_FACING: f32 = 1.0e-5;

/// `vertices`, indexed by the triangle list `indices`, with flat normals, as
/// glTF asks of a primitive without normals: each triangle's corners copy
/// its vertices' attributes, with [`face_normal`]'s normal, and are then
/// [`welded`], so triangles that share an edge and face the same way share
/// its vertices. Faces in one plane can get normals that differ in their
/// last bits, which welding wouldn't merge, so first [`with_shared_normals`]
/// gives corners that face the same way, within [`SAME_FACING`], one
/// normal. Tangents are dropped, since glTF says to ignore a
/// primitive's tangents when it has no normals: they were made for other
/// normals, and are generated afresh where a normal map needs them.
///
/// # Panics
///
/// Panics if an index is out of range of `vertices`' positions or of
/// another attribute, which the caller checks first, if `indices` isn't a
/// whole number of triangles, or if there are 2^32 indices or more, which
/// no glTF accessor holds.
pub(crate) fn with_flat_normals(vertices: &Vertices, indices: &[u32]) -> (Vertices, Vec<u32>) {
    assert!(
        indices.len().is_multiple_of(3),
        "a triangle list's indices are three a triangle"
    );
    let mut corners = unwelded(vertices, indices);
    corners.tangents = None;
    corners.normals = corners
        .positions
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|triangle| [face_normal(triangle); 3])
        .collect();
    welded(&with_shared_normals(corners))
}

/// `corners` with each normal replaced by the first earlier one, at a
/// corner whose other attributes are identical, that's within
/// [`SAME_FACING`] of it, if there is one. Corners that face the same way
/// then have identical normals, and [`welded`] merges them. Comparing each
/// with the first normal of its kind, rather than the last, keeps a run of
/// normals that each differ slightly from the one before from drifting.
fn with_shared_normals(mut corners: Vertices) -> Vertices {
    // Corners with identical attributes but for their normals: welding
    // without normals numbers them alike.
    let without_normals = Vertices {
        normals: Vec::new(),
        ..corners.clone()
    };
    let (_, groups) = welded(&without_normals);
    // The distinct normals found so far at each group's corners. A vertex
    // is shared by a handful of triangles, so each list is short.
    let mut kinds: Vec<Vec<Vec3>> = Vec::new();
    for (normal, &group) in corners.normals.iter_mut().zip(&groups) {
        let group = group as usize;
        // Welding numbers vertices in the order each first appears, so a
        // group not seen before is the next.
        if group == kinds.len() {
            kinds.push(Vec::new());
        }
        match kinds[group]
            .iter()
            .find(|kind| kind.distance_squared(*normal) <= SAME_FACING * SAME_FACING)
        {
            Some(&kind) => *normal = kind,
            None => kinds[group].push(*normal),
        }
    }
    corners
}

/// `vertices`, indexed by the triangle list `indices`, with MikkTSpace
/// tangents generated from their normals and their UV set `uv_set`, as glTF
/// recommends for a normal-mapped primitive without tangents. The UVs are
/// read through `transform`, the normal texture's `KHR_texture_transform`,
/// if it has one, so the tangents follow the image's axes as the texture
/// is sampled, whether it's rotated, scaled unevenly or mirrored. The
/// vertices keep their own UVs. MikkTSpace
/// works on each triangle's corners, so the corners are [`unwelded`], given
/// tangents, and [`welded`] again, so a vertex is split where the triangles
/// that share it need different tangents.
///
/// Each tangent is unit length and orthogonal to its normal, with the
/// bitangent's sign, ±1, in `w`. MikkTSpace gives no tangent to a corner of
/// a triangle with no area or no UV area that no other triangle lends one
/// to, and such a corner gets any direction orthogonal to its normal, since
/// it covers no pixels or has no normal map to orient. Normals needn't be
/// unit length, and one of zero length counts as +Y.
///
/// # Panics
///
/// Panics if an index is out of range of `vertices`' positions or of
/// another attribute, if `vertices` has no normals or no UV set `uv_set`,
/// if `indices` isn't a whole number of triangles, or if there are 2^32
/// indices or more.
pub(crate) fn with_tangents(
    vertices: &Vertices,
    indices: &[u32],
    uv_set: usize,
    transform: Option<&UvTransform>,
) -> (Vertices, Vec<u32>) {
    assert!(
        indices.len().is_multiple_of(3),
        "a triangle list's indices are three a triangle"
    );
    let mut corners = unwelded(vertices, indices);
    let uvs: Vec<Vec2> = match transform {
        Some(transform) => corners.uvs[uv_set]
            .iter()
            .map(|&uv| transformed(transform, uv))
            .collect(),
        None => corners.uvs[uv_set].clone(),
    };
    let mut geometry = Corners {
        positions: &corners.positions,
        normals: corners
            .normals
            .iter()
            .map(|normal| normal.try_normalize().unwrap_or(Vec3::Y))
            .collect(),
        uvs: &uvs,
        tangents: vec![None; indices.len()],
    };
    // The crate has no errors yet, but may add some, and the corners'
    // tangents would then be made up as a degenerate corner's are.
    if bevy_mikktspace::generate_tangents(&mut geometry).is_err() {
        geometry.tangents.fill(None);
    }
    let tangents = geometry
        .normals
        .iter()
        .zip(geometry.tangents)
        .map(|(&normal, tangent)| {
            let [x, y, z, w] = tangent.map_or([0.0; 4], |tangent| tangent.tangent_encoded());
            // MikkTSpace's tangents are orthogonal to the normals it's
            // given, but are made so again, so rounding can't undo it.
            let direction = Vec3::new(x, y, z);
            let direction = (direction - normal * normal.dot(direction))
                .try_normalize()
                .unwrap_or_else(|| normal.any_orthonormal_vector());
            direction.extend(if w < 0.0 { -1.0 } else { 1.0 })
        })
        .collect();
    corners.tangents = Some(tangents);
    welded(&corners)
}

/// `uv` through `transform`, as `KHR_texture_transform` applies it: scaled,
/// then rotated counter-clockwise, then offset.
fn transformed(transform: &UvTransform, uv: Vec2) -> Vec2 {
    let scaled = uv * transform.scale;
    transform.offset + Vec2::from_angle(transform.rotation).rotate(scaled)
}

/// A triangle list's corners, three a triangle, as MikkTSpace reads them,
/// and the tangents it writes.
struct Corners<'a> {
    /// Each corner's position.
    positions: &'a [Vec3],
    /// Each corner's normal, unit length.
    normals: Vec<Vec3>,
    /// Each corner's UVs in the set the tangents are generated from.
    uvs: &'a [Vec2],
    /// Each corner's tangent, once MikkTSpace gives it one.
    tangents: Vec<Option<TangentSpace>>,
}

impl bevy_mikktspace::Geometry for Corners<'_> {
    fn num_faces(&self) -> usize {
        self.positions.len() / 3
    }

    fn num_vertices_of_face(&self, _face: usize) -> usize {
        3
    }

    fn position(&self, face: usize, vert: usize) -> [f32; 3] {
        self.positions[face * 3 + vert].to_array()
    }

    fn normal(&self, face: usize, vert: usize) -> [f32; 3] {
        self.normals[face * 3 + vert].to_array()
    }

    fn tex_coord(&self, face: usize, vert: usize) -> [f32; 2] {
        self.uvs[face * 3 + vert].to_array()
    }

    fn set_tangent(&mut self, tangent_space: Option<TangentSpace>, face: usize, vert: usize) {
        self.tangents[face * 3 + vert] = tangent_space;
    }
}

/// `vertices`, indexed by `indices`, as one vertex for each index, with the
/// attributes of the vertex it indexes. An attribute `vertices` doesn't
/// have, such as normals when there are none, stays empty.
///
/// # Panics
///
/// Panics if an index is out of range of an attribute `vertices` has.
pub(crate) fn unwelded(vertices: &Vertices, indices: &[u32]) -> Vertices {
    /// `values` at each of `indices`, in order.
    fn gather<T: Copy>(values: &[T], indices: &[u32]) -> Vec<T> {
        indices
            .iter()
            .map(|&index| values[index as usize])
            .collect()
    }
    /// `values` at each of `indices`, or none if there are none.
    fn gather_any<T: Copy>(values: &[T], indices: &[u32]) -> Vec<T> {
        if values.is_empty() {
            Vec::new()
        } else {
            gather(values, indices)
        }
    }
    Vertices {
        positions: gather(&vertices.positions, indices),
        normals: gather_any(&vertices.normals, indices),
        tangents: vertices
            .tangents
            .as_ref()
            .map(|tangents| gather(tangents, indices)),
        uvs: vertices
            .uvs
            .iter()
            .map(|uvs| gather(uvs, indices))
            .collect(),
        colors: vertices
            .colors
            .as_ref()
            .map(|colors| gather(colors, indices)),
    }
}

/// `vertices` with the vertices whose attributes are all identical, bit
/// for bit but for the sign of zero, merged into one, and the indices of
/// the merged vertices that give back each of `vertices`, in order.
/// Merged vertices keep the order in which each first appears, so welding
/// vertices that are all distinct changes nothing.
///
/// The vertices are sorted by a hash of their attributes' bits, then by
/// the bits themselves where hashes are equal, to find those that are
/// identical. That needs a hash and a few indices for each vertex, rather
/// than a copy of its attributes, as a hash map keyed by them would.
///
/// # Panics
///
/// Panics if there are 2^32 vertices or more, which no glTF accessor
/// holds.
pub(crate) fn welded(vertices: &Vertices) -> (Vertices, Vec<u32>) {
    let count = vertices.positions.len();
    // Each vertex's attributes are read once to hash them, and again only
    // to compare vertices whose hashes are equal.
    let hashes: Vec<u64> = (0..count)
        .map(|vertex| vertex_hash(vertices, vertex))
        .collect();
    let mut order: Vec<usize> = (0..count).collect();
    order.sort_unstable_by(|&a, &b| {
        hashes[a]
            .cmp(&hashes[b])
            .then_with(|| vertex_bits(vertices, a).cmp(vertex_bits(vertices, b)))
            .then(a.cmp(&b))
    });
    let is_identical = |a: usize, b: usize| {
        hashes[a] == hashes[b] && vertex_bits(vertices, a).eq(vertex_bits(vertices, b))
    };
    // Each vertex's first identical vertex, which the sort puts first.
    let mut first = vec![0; count];
    for group in order.chunk_by(|&a, &b| is_identical(a, b)) {
        for &vertex in group {
            first[vertex] = group[0];
        }
    }
    let mut kept = Vec::new();
    let mut new_index = vec![0; count];
    let indices = (0..count)
        .map(|vertex| {
            if first[vertex] == vertex {
                new_index[vertex] =
                    u32::try_from(kept.len()).expect("a submesh has fewer than 2^32 vertices");
                kept.push(u32::try_from(vertex).expect("it's below the count"));
            }
            new_index[first[vertex]]
        })
        .collect();
    (unwelded(vertices, &kept), indices)
}

/// A hash of [`vertex_bits`], so vertices whose hashes differ aren't
/// identical.
fn vertex_hash(vertices: &Vertices, index: usize) -> u64 {
    let mut hasher = DefaultHasher::new();
    for bits in vertex_bits(vertices, index) {
        hasher.write_u32(bits);
    }
    hasher.finish()
}

/// The bits of every attribute of `vertices`' vertex `index`, in a fixed
/// order, so two vertices' are equal only if their attributes are, with
/// -0 written as +0.
fn vertex_bits(vertices: &Vertices, index: usize) -> impl Iterator<Item = u32> + '_ {
    let position = vertices.positions[index].to_array();
    let normal = vertices.normals.get(index).map(|normal| normal.to_array());
    let tangent = vertices
        .tangents
        .as_ref()
        .map(|tangents| tangents[index].to_array());
    let uvs = vertices
        .uvs
        .iter()
        .flat_map(move |uvs| uvs[index].to_array());
    let color = vertices
        .colors
        .as_ref()
        .map(|colors| colors[index].to_array());
    position
        .into_iter()
        .chain(normal.into_iter().flatten())
        .chain(tangent.into_iter().flatten())
        .chain(uvs)
        .chain(color.into_iter().flatten())
        // -0 and +0 are the same value, which a computed normal may have
        // either of, so they weld.
        .map(|value| if value == 0.0 { 0 } else { value.to_bits() })
}

/// The unit normal of `triangle`'s face, wound counter-clockwise, or +Y
/// for a triangle with no area, which has no face, and for which any
/// normal will do, since it covers no pixels. So is one whose edges aren't
/// finite, or are below `f32`'s smallest normal number, around 1e-38.
///
/// Nothing in between underflows or overflows to the +Y of a triangle
/// with no area. The edges are scaled to a largest component of one before
/// they're crossed, so a triangle can be tiny or huge. And the cross
/// product is scaled the same way before its length is taken, so a sliver,
/// whose cross product is tiny even with its edges scaled, doesn't square
/// it to zero.
///
/// The scaled cross product is divided by its length, rather than
/// multiplied by the length's reciprocal, as `Vec3::normalize` does. A
/// normal along an axis is then exactly one, so the faces of a flat mesh
/// along an axis get identical normals, and weld.
fn face_normal(triangle: &[Vec3; 3]) -> Vec3 {
    let edges = [triangle[1] - triangle[0], triangle[2] - triangle[0]];
    let scale = edges[0].abs().max(edges[1].abs()).max_element();
    if !scale.is_normal() {
        return Vec3::Y;
    }
    let normal = (edges[0] / scale).cross(edges[1] / scale);
    let largest = normal.abs().max_element();
    // Zero for a triangle with no area, and NaN for one with a corner that
    // isn't finite, which `max_element` may have passed over in `scale`.
    if !(largest > 0.0 && largest.is_finite()) {
        return Vec3::Y;
    }
    let normal = normal / largest;
    normal / normal.length()
}

#[cfg(test)]
mod tests {
    use glam::{Vec2, Vec4};
    use proptest::prelude::*;

    use super::*;

    /// A primitive without indices numbers its vertices in order.
    #[test]
    fn sequential_indices_count_up() {
        assert_eq!(sequential_indices(0), Vec::<u32>::new());
        assert_eq!(sequential_indices(4), [0, 1, 2, 3]);
    }

    /// Strips and fans become lists by glTF's formulas, and those too
    /// short for a triangle have none.
    #[test]
    fn strips_and_fans_become_lists() {
        assert_eq!(
            strip_to_list(&[0, 1, 2, 3, 4, 5]),
            [0, 1, 2, 1, 3, 2, 2, 3, 4, 3, 5, 4]
        );
        assert_eq!(fan_to_list(&[0, 1, 2, 3, 4]), [1, 2, 0, 2, 3, 0, 3, 4, 0]);
        for short in [&[][..], &[7], &[7, 8]] {
            assert_eq!(strip_to_list(short), Vec::<u32>::new());
            assert_eq!(fan_to_list(short), Vec::<u32>::new());
        }
    }

    /// The first index out of range is found, with its position.
    #[test]
    fn indices_out_of_range_are_found() {
        assert_eq!(first_index_out_of_range(&[0, 2, 5, 1, 7], 5), Some((2, 5)));
        assert_eq!(first_index_out_of_range(&[0, 4, 4], 5), None);
        assert_eq!(first_index_out_of_range(&[0], 0), Some((0, 0)));
    }

    /// A flat mesh along an axis gets the same normal for every face,
    /// whatever their sizes, so its vertices weld back together.
    /// Multiplying by the reciprocal length instead gave the first triangle
    /// here, whose edges are scaled by a third, a normal one bit short of
    /// +Z, which split the vertices of Khronos' SimpleSparseAccessor.
    #[test]
    fn flat_normals_along_an_axis_are_exact() {
        let positions = vec![
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(3.0, 0.0, 0.0),
            Vec3::new(3.0, 3.0, 0.0),
            Vec3::new(2.0, 1.0, 0.0),
        ];
        assert_eq!(
            face_normal(&[positions[0], positions[1], positions[2]]),
            Vec3::Z
        );
        let vertices = Vertices {
            positions,
            normals: Vec::new(),
            tangents: None,
            uvs: Vec::new(),
            colors: None,
        };
        let (flat, flat_indices) = with_flat_normals(&vertices, &[0, 1, 2, 0, 2, 3]);
        assert_eq!(flat.positions.len(), 4);
        assert_eq!(flat_indices, [0, 1, 2, 0, 2, 3]);
        assert_eq!(flat.normals, [Vec3::Z; 4]);
    }

    /// A flat mesh in a plane off the axes welds back together too, though
    /// its faces' normals, computed from edges of different lengths and
    /// directions, round differently: here, a grid in the plane through the
    /// origin with normal (1, -2, 6), split into triangles of several
    /// shapes.
    #[test]
    fn flat_normals_in_a_tilted_plane_weld() {
        // A 4 by 4 grid of points a (2, 1, 0) + b (0, 3, 1), whose
        // coordinates are whole numbers, so exactly in the plane, spaced
        // unevenly so the triangles' edges differ.
        let coordinates = [0.0, 1.0, 3.0, 7.0];
        let positions: Vec<Vec3> = coordinates
            .iter()
            .flat_map(|&b| {
                coordinates
                    .iter()
                    .map(move |&a| a * Vec3::new(2.0, 1.0, 0.0) + b * Vec3::new(0.0, 3.0, 1.0))
            })
            .collect();
        let mut indices = Vec::new();
        for row in 0..3 {
            for column in 0..3 {
                let corner = row * 4 + column;
                let quad = [corner, corner + 1, corner + 5, corner + 4];
                // Alternate the diagonal, so the triangles' shapes vary.
                if (row + column) % 2 == 0 {
                    indices.extend([quad[0], quad[1], quad[2], quad[0], quad[2], quad[3]]);
                } else {
                    indices.extend([quad[0], quad[1], quad[3], quad[1], quad[2], quad[3]]);
                }
            }
        }
        let vertices = Vertices {
            positions,
            normals: Vec::new(),
            tangents: None,
            uvs: Vec::new(),
            colors: None,
        };
        let (flat, _) = with_flat_normals(&vertices, &indices);
        assert_eq!(flat.positions.len(), 16, "{:?}", flat.normals);
    }

    /// Each triangle gets its own vertices, with its corners' attributes
    /// and its face's normal, and a triangle with no area gets +Y. The
    /// primitive's tangents are dropped, as glTF says.
    #[test]
    fn flat_normals_are_the_faces_normals() {
        let vertices = Vertices {
            positions: vec![
                Vec3::ZERO,
                Vec3::X,
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::Y,
                Vec3::new(2.0, 0.0, 0.0),
            ],
            normals: Vec::new(),
            tangents: Some(vec![Vec4::new(1.0, 0.0, 0.0, 1.0); 5]),
            uvs: vec![vec![Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y, Vec2::ZERO]],
            colors: Some((0..5).map(|i| Vec4::splat(i as f32)).collect()),
        };
        // A quad of two triangles sharing an edge, wound counter-clockwise
        // seen from +Z, then a triangle along the X axis, with no area.
        let indices = [0, 1, 2, 0, 2, 3, 0, 1, 4];
        let (flat, flat_indices) = with_flat_normals(&vertices, &indices);
        // The quad's triangles share their edge's vertices, but the third
        // triangle, facing another way, shares none.
        assert_eq!(flat.positions.len(), 7);
        assert_eq!(flat_indices, [0, 1, 2, 0, 2, 3, 4, 5, 6]);
        let flat = unwelded(&flat, &flat_indices);
        assert_eq!(
            flat.positions,
            indices
                .iter()
                .map(|&index| vertices.positions[index as usize])
                .collect::<Vec<_>>()
        );
        assert_eq!(
            flat.normals,
            [[Vec3::Z; 3], [Vec3::Z; 3], [Vec3::Y; 3]].concat()
        );
        assert_eq!(
            flat.uvs,
            [[0, 1, 2, 0, 2, 3, 0, 1, 4].map(|index| vertices.uvs[0][index])]
        );
        assert_eq!(
            flat.colors,
            Some(indices.map(|index| Vec4::splat(index as f32)).to_vec())
        );
        assert_eq!(flat.tangents, None);
    }

    /// A quad's tangents point along its U axis, with the bitangent's sign
    /// +1 where V runs along the normal crossed with the tangent, and -1
    /// where its UVs are mirrored, and its corners stay welded.
    #[test]
    fn tangents_follow_the_uvs() {
        let quad = |uvs: Vec<Vec2>| Vertices {
            positions: vec![Vec3::ZERO, Vec3::X, Vec3::new(1.0, 1.0, 0.0), Vec3::Y],
            normals: vec![Vec3::Z; 4],
            uvs: vec![uvs],
            ..Vertices::default()
        };
        let indices = [0, 1, 2, 0, 2, 3];
        let (tangent, tangent_indices) = with_tangents(
            &quad(vec![Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y]),
            &indices,
            0,
            None,
        );
        assert_eq!(tangent_indices, indices);
        assert_eq!(
            tangent.tangents,
            Some(vec![Vec4::new(1.0, 0.0, 0.0, 1.0); 4])
        );
        // U runs along -X, so the tangent does, and the normal crossed with
        // it is -Y, against V.
        let (mirrored, _) = with_tangents(
            &quad(vec![Vec2::X, Vec2::ZERO, Vec2::Y, Vec2::ONE]),
            &indices,
            0,
            None,
        );
        assert_eq!(
            mirrored.tangents,
            Some(vec![Vec4::new(-1.0, 0.0, 0.0, -1.0); 4])
        );
    }

    /// Tangents follow the UVs as the normal texture's transform gives
    /// them: a quarter turn turns them, a negative U scale mirrors them,
    /// and an offset leaves them as they are, while the vertices keep their
    /// own UVs.
    #[test]
    fn tangents_follow_the_normal_textures_transform() {
        let uvs = vec![Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y];
        let quad = Vertices {
            positions: vec![Vec3::ZERO, Vec3::X, Vec3::new(1.0, 1.0, 0.0), Vec3::Y],
            normals: vec![Vec3::Z; 4],
            uvs: vec![uvs.clone()],
            ..Vertices::default()
        };
        let indices = [0, 1, 2, 0, 2, 3];
        let tangents = |offset: Vec2, rotation: f32, scale: Vec2| {
            let transform = UvTransform {
                offset,
                rotation,
                scale,
            };
            let (vertices, _) = with_tangents(&quad, &indices, 0, Some(&transform));
            assert_eq!(vertices.uvs, std::slice::from_ref(&uvs));
            vertices.tangents.expect("tangents were generated")
        };
        let is_near = |tangents: &[Vec4], expected: Vec4| {
            tangents
                .iter()
                .all(|tangent| tangent.abs_diff_eq(expected, 1e-5))
        };
        // A quarter turn takes U to -V and V to U, so U runs along -Y, and
        // V along +X, the normal crossed with -Y.
        let turned = tangents(Vec2::ZERO, std::f32::consts::FRAC_PI_2, Vec2::ONE);
        assert!(
            is_near(&turned, Vec4::new(0.0, -1.0, 0.0, 1.0)),
            "{turned:?}"
        );
        let mirrored = tangents(Vec2::ZERO, 0.0, Vec2::new(-1.0, 1.0));
        assert!(
            is_near(&mirrored, Vec4::new(-1.0, 0.0, 0.0, -1.0)),
            "{mirrored:?}"
        );
        let offset = tangents(Vec2::new(0.25, 0.5), 0.0, Vec2::ONE);
        assert!(
            is_near(&offset, Vec4::new(1.0, 0.0, 0.0, 1.0)),
            "{offset:?}"
        );
    }

    /// A triangle's normal doesn't depend on its size, however tiny or
    /// huge, or however thin, and only one with no area, or with corners
    /// that aren't finite, gets +Y.
    #[test]
    fn face_normals_hold_at_any_size() {
        for size in [1.0e-20, 1.0e-3, 1.0, 1.0e20] {
            let triangle = [
                Vec3::ZERO,
                Vec3::new(size, 0.0, 0.0),
                Vec3::new(0.0, size, 0.0),
            ];
            assert_eq!(face_normal(&triangle), Vec3::Z, "at size {size}");
        }
        // A sliver, 1e-25 as wide as it's long: its cross product's
        // length squared would underflow to zero.
        assert_eq!(
            face_normal(&[Vec3::ZERO, Vec3::X, Vec3::new(1.0, 1.0e-25, 0.0)]),
            Vec3::Z
        );
        assert_eq!(face_normal(&[Vec3::ONE; 3]), Vec3::Y);
        assert_eq!(
            face_normal(&[Vec3::ZERO, Vec3::X, Vec3::new(f32::NAN, 1.0, 0.0)]),
            Vec3::Y
        );
    }

    /// The signed area of the triangle `a`, `b`, `c` in the XY plane:
    /// positive if it's wound counter-clockwise seen from +Z.
    fn winding(a: Vec3, b: Vec3, c: Vec3) -> f32 {
        (b - a).cross(c - a).z
    }

    proptest! {
        /// A strip's triangles each have three consecutive corners of the
        /// strip, and on a ribbon that zigzags across the XY plane, all are
        /// wound as the first is (R5).
        #[test]
        fn strips_keep_their_corners_and_winding(
            widths in prop::collection::vec(0.1_f32..10.0, 3..40),
        ) {
            let positions: Vec<Vec3> = widths
                .iter()
                .scan(0.0, |x, width| {
                    *x += width;
                    Some(*x)
                })
                .enumerate()
                .map(|(k, x)| Vec3::new(x, (k % 2) as f32, 0.0))
                .collect();
            // Distinct indices, out of order, so a corner taken from the
            // wrong place in the strip is found.
            let indices: Vec<u32> = (0..positions.len() as u32).rev().collect();
            let positions: Vec<Vec3> = positions.into_iter().rev().collect();
            let list = strip_to_list(&indices);
            prop_assert_eq!(list.len(), (indices.len() - 2) * 3);
            let first = winding(
                positions[list[0] as usize],
                positions[list[1] as usize],
                positions[list[2] as usize],
            );
            for (i, triangle) in list.as_chunks::<3>().0.iter().enumerate() {
                let mut corners = triangle.to_vec();
                corners.sort_unstable();
                let mut window = indices[i..i + 3].to_vec();
                window.sort_unstable();
                prop_assert_eq!(corners, window);
                let [a, b, c] = [0, 1, 2].map(|corner| positions[triangle[corner] as usize]);
                prop_assert!(winding(a, b, c).signum() == first.signum());
            }
        }

        /// A fan's triangles each have its centre and two consecutive
        /// corners, and on a convex fan in the XY plane, all are wound as
        /// the first is (R5).
        #[test]
        fn fans_keep_their_corners_and_winding(
            steps in prop::collection::vec(0.01_f32..0.08, 2..40),
        ) {
            let mut positions = vec![Vec3::ZERO];
            positions.extend(steps.iter().scan(0.0, |angle, step| {
                *angle += step;
                Some(Vec3::new(angle.cos(), angle.sin(), 0.0))
            }));
            // Distinct indices, out of order, so a corner taken from the
            // wrong place in the fan is found.
            let indices: Vec<u32> = (0..positions.len() as u32).rev().collect();
            let positions: Vec<Vec3> = positions.into_iter().rev().collect();
            let list = fan_to_list(&indices);
            prop_assert_eq!(list.len(), (indices.len() - 2) * 3);
            let first = winding(
                positions[list[0] as usize],
                positions[list[1] as usize],
                positions[list[2] as usize],
            );
            for (i, triangle) in list.as_chunks::<3>().0.iter().enumerate() {
                prop_assert_eq!(triangle, &[indices[i + 1], indices[i + 2], indices[0]]);
                prop_assert_eq!(positions[triangle[2] as usize], Vec3::ZERO);
                let [a, b, c] = [0, 1, 2].map(|corner| positions[triangle[corner] as usize]);
                prop_assert!(winding(a, b, c).signum() == first.signum());
            }
        }

        /// Flat normals keep every triangle's corners, in order, and are
        /// unit length, perpendicular to the triangle, and on the side its
        /// winding faces (R6).
        #[test]
        fn flat_normals_are_unit_and_face_the_winding(
            corners in prop::collection::vec(
                prop::array::uniform3(-10.0_f32..10.0),
                1..30,
            ),
        ) {
            let positions: Vec<Vec3> = corners.into_iter().map(Vec3::from).collect();
            let triangle_count = positions.len() / 3;
            let vertices = Vertices {
                positions: positions.clone(),
                ..Vertices::default()
            };
            let indices: Vec<u32> = (0..triangle_count as u32 * 3).rev().collect();
            let (flat, flat_indices) = with_flat_normals(&vertices, &indices);
            prop_assert_eq!(flat_indices.len(), indices.len());
            let flat = unwelded(&flat, &flat_indices);
            for (triangle, (corners, normals)) in indices
                .as_chunks::<3>().0.iter()
                .zip(flat.positions.as_chunks::<3>().0.iter().zip(flat.normals.as_chunks::<3>().0.iter()))
            {
                let expected: Vec<Vec3> =
                    triangle.iter().map(|&index| positions[index as usize]).collect();
                prop_assert_eq!(corners, &expected[..]);
                prop_assert!(normals.iter().all(|&normal| normal == normals[0]));
                let normal = normals[0];
                prop_assert!((normal.length() - 1.0).abs() < 1e-4);
                let face = (corners[1] - corners[0]).cross(corners[2] - corners[0]);
                if face.length() > 1e-2 {
                    prop_assert!(normal.dot(face) > 0.0);
                    for edge in [corners[1] - corners[0], corners[2] - corners[0]] {
                        prop_assert!(normal.dot(edge).abs() <= 1e-3 * edge.length().max(1.0));
                    }
                }
            }
        }

        /// Generated tangents keep every triangle's corners, and are unit
        /// length and orthogonal to their normals, with `w` of ±1, whatever
        /// the triangles, normals and UVs, even degenerate ones (R6).
        #[test]
        fn tangents_are_unit_and_orthogonal(
            corners in prop::collection::vec(
                (
                    prop::array::uniform3(-10.0_f32..10.0),
                    prop::array::uniform3(-1.0_f32..1.0),
                    prop::array::uniform2(-2.0_f32..2.0),
                ),
                3..30,
            ),
            degenerate in any::<bool>(),
        ) {
            let count = corners.len() / 3 * 3;
            let mut vertices = Vertices {
                positions: corners[..count].iter().map(|corner| Vec3::from(corner.0)).collect(),
                normals: corners[..count].iter().map(|corner| Vec3::from(corner.1)).collect(),
                uvs: vec![corners[..count].iter().map(|corner| Vec2::from(corner.2)).collect()],
                ..Vertices::default()
            };
            if degenerate {
                // A triangle with no area, one with no UV area, and a zero
                // normal.
                vertices.positions[..3].fill(Vec3::ONE);
                let uv = vertices.uvs[0][count - 1];
                vertices.uvs[0][count - 3..].fill(uv);
                vertices.normals[count / 2] = Vec3::ZERO;
            }
            let indices: Vec<u32> = (0..count as u32).rev().collect();
            let (tangent, tangent_indices) = with_tangents(&vertices, &indices, 0, None);
            prop_assert_eq!(tangent_indices.len(), indices.len());
            let tangent = unwelded(&tangent, &tangent_indices);
            let corners = unwelded(&vertices, &indices);
            prop_assert_eq!(&tangent.positions, &corners.positions);
            prop_assert_eq!(&tangent.normals, &corners.normals);
            prop_assert_eq!(&tangent.uvs, &corners.uvs);
            let tangents = tangent.tangents.expect("tangents were generated");
            for (normal, tangent) in corners.normals.iter().zip(&tangents) {
                prop_assert!((tangent.truncate().length() - 1.0).abs() < 1e-4);
                let normal = normal.try_normalize().unwrap_or(Vec3::Y);
                prop_assert!(normal.dot(tangent.truncate()).abs() < 1e-4);
                prop_assert!(tangent.w == 1.0 || tangent.w == -1.0);
            }
        }

        /// Welding keeps every corner's attributes, merges every pair of
        /// identical vertices and no others, and keeps the order in which
        /// each first appears (R6).
        #[test]
        fn welding_keeps_every_corner(
            picks in prop::collection::vec(0_usize..6, 0..60),
            has_tangents in any::<bool>(),
        ) {
            // Six distinct vertices, which differ in one attribute or
            // another, picked from with repeats.
            let pool = Vertices {
                positions: vec![Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, Vec3::X, Vec3::X, Vec3::Y],
                normals: vec![Vec3::Z, Vec3::Y, Vec3::Z, Vec3::Z, Vec3::Z, Vec3::Z],
                tangents: has_tangents.then(|| {
                    vec![Vec4::X, Vec4::X, Vec4::NEG_X, Vec4::X, Vec4::X, Vec4::X]
                }),
                uvs: vec![vec![Vec2::ZERO, Vec2::ZERO, Vec2::ZERO, Vec2::ZERO, Vec2::X, Vec2::ZERO]],
                colors: Some(vec![Vec4::ONE; 6]),
            };
            let picks: Vec<u32> = picks.into_iter().map(|pick| pick as u32).collect();
            let corners = unwelded(&pool, &picks);
            let (welded_vertices, indices) = welded(&corners);
            prop_assert_eq!(unwelded(&welded_vertices, &indices), corners);
            let mut distinct = picks.clone();
            distinct.sort_unstable();
            distinct.dedup();
            // Without tangents, picks 0 and 2 differ only in their tangents,
            // so they're identical.
            let expected = if has_tangents {
                distinct.len()
            } else {
                distinct.iter().filter(|&&pick| pick != 2 || !distinct.contains(&0)).count()
            };
            prop_assert_eq!(welded_vertices.positions.len(), expected);
            let mut seen = Vec::new();
            for &index in &indices {
                if !seen.contains(&index) {
                    prop_assert_eq!(index as usize, seen.len());
                    seen.push(index);
                }
            }
        }
    }
}
