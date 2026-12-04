//! Mesh processing as plain functions on vectors (design 0004, "Importing
//! a glTF file"), which the glTF importer calls and which are tested
//! without glTF: turning strips and fans into triangle lists, numbering
//! the vertices of a primitive without indices, checking indices, and
//! generating flat normals.

use clockwork_scene::Vertices;
use glam::Vec3;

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

/// `vertices`, indexed by the triangle list `indices`, with flat normals, as
/// glTF asks of a primitive without normals: each triangle gets three
/// vertices of its own, which copy its corners' attributes, and whose
/// normal is [`face_normal`]'s. Tangents are dropped, since glTF says to
/// ignore a primitive's tangents when it has no normals: they were made
/// for other normals, and are generated afresh where a normal map needs
/// them. Returns the new vertices and their indices,
/// `0..indices.len()`.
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
    let corners: Vec<usize> = indices.iter().map(|&index| index as usize).collect();
    /// `values`, one for each corner, in order.
    fn gather<T: Copy>(values: &[T], corners: &[usize]) -> Vec<T> {
        corners.iter().map(|&corner| values[corner]).collect()
    }
    let positions = gather(&vertices.positions, &corners);
    let normals = positions
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|triangle| [face_normal(triangle); 3])
        .collect();
    let unindexed = Vertices {
        normals,
        tangents: None,
        uvs: vertices
            .uvs
            .iter()
            .map(|uvs| gather(uvs, &corners))
            .collect(),
        colors: vertices
            .colors
            .as_ref()
            .map(|colors| gather(colors, &corners)),
        positions,
    };
    let count = u32::try_from(indices.len()).expect("a primitive has fewer than 2^32 indices");
    (unindexed, sequential_indices(count))
}

/// The unit normal of `triangle`'s face, wound counter-clockwise, or +Y
/// for a triangle with no area, which has no face, and for which any
/// normal will do, since it covers no pixels. So is one whose edges aren't
/// finite, or are below `f32`'s smallest normal number, around 1e-38. The edges are scaled to a
/// largest component of one before they're crossed, so a triangle that's
/// tiny or huge, but not flat, doesn't underflow or overflow to the +Y of
/// one with no area.
fn face_normal(triangle: &[Vec3; 3]) -> Vec3 {
    let edges = [triangle[1] - triangle[0], triangle[2] - triangle[0]];
    let scale = edges[0].abs().max(edges[1].abs()).max_element();
    if !scale.is_normal() {
        return Vec3::Y;
    }
    (edges[0] / scale)
        .cross(edges[1] / scale)
        .try_normalize()
        .unwrap_or(Vec3::Y)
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
        assert_eq!(flat_indices, (0..9).collect::<Vec<u32>>());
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

    /// A triangle's normal doesn't depend on its size, however tiny or
    /// huge, and only one with no area, or with corners that aren't
    /// finite, gets +Y.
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
    }
}
