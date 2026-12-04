//! Meshes: indexed triangles with their vertex attributes.

use glam::{Vec2, Vec3, Vec4};

use crate::MaterialId;

/// A mesh: submeshes placed together, each with its own material.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Mesh {
    /// The mesh's name in the file, if it has one.
    pub name: Option<String>,
    /// The mesh's parts, each drawn with one material.
    pub submeshes: Vec<Submesh>,
}

/// Indexed triangles with one material.
#[derive(Debug, Clone, PartialEq)]
pub struct Submesh {
    /// The vertices the indices refer to.
    pub vertices: Vertices,
    /// Three per triangle, counter-clockwise from the front.
    pub indices: Vec<u32>,
    /// The material the triangles are shaded with.
    pub material: MaterialId,
    /// Whether the triangles' backs are drawn too, lit as their fronts are.
    pub double_sided: bool,
    /// The bounding box of the vertices, in the mesh's space.
    pub bounds: Aabb,
}

/// Vertex attributes, as one array each, all the same length. The renderer
/// chooses how they're laid out on the GPU (design 0004, "Data structures
/// and layout").
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Vertices {
    /// Positions, in metres.
    pub positions: Vec<Vec3>,
    /// Unit normals.
    pub normals: Vec<Vec3>,
    /// Tangents, with the bitangent's sign in `w`, if the submesh's
    /// material has a normal map and the submesh has its UV set. Without
    /// them, the submesh is shaded without the normal map.
    pub tangents: Option<Vec<Vec4>>,
    /// Texture coordinates, by UV set.
    pub uvs: Vec<Vec<Vec2>>,
    /// Linear RGBA colours, which multiply the diffuse colour and opacity.
    pub colors: Option<Vec<Vec4>>,
}

/// An axis-aligned bounding box.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb {
    /// The corner with the least coordinates.
    pub min: Vec3,
    /// The corner with the greatest coordinates.
    pub max: Vec3,
}
