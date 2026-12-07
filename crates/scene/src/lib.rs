//! The scene model (design 0004, "API"): a scene's nodes, meshes, materials,
//! images, cameras and lights, in the engine's conventions, whatever format
//! it came from.
//!
//! The model is plain data. A [`Scene`] owns everything in it, in arenas
//! that refer to each other by typed index, such as [`MeshId`], so it
//! borrows nothing and can move between threads. Fields are public, since
//! importers write them and the renderer's snapshot builder reads them.
//! Materials are `UsdPreviewSurface`'s, and cameras `UsdGeomCamera`'s, as
//! `CLAUDE.md` asks, and lights are in photometric units.

mod camera;
mod check;
mod describe;
mod image;
mod light;
mod material;
mod mesh;
mod node;
mod world;

pub use camera::Camera;
pub use check::InvalidScene;
pub use image::{Image, ImageFormat};
pub use light::{Light, LightKind};
pub use material::{
    Channel, ColorSpace, Filter, Input, Material, MipmapMode, Sampler, TextureInput, UvTransform,
    Wrap,
};
pub use mesh::{Mesh, Submesh, Vertices};
pub use node::{Node, Transform};

// The value types the scene model shares with the renderer (ADR 0008).
pub use clockwork_types::{Aabb, Lens, Projection};

/// A scene, in the engine's conventions: Y up, right-handed, metres.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Scene {
    /// Every node, by [`NodeId`].
    pub nodes: Vec<Node>,
    /// The nodes with no parent, in the file's order.
    pub roots: Vec<NodeId>,
    /// Every mesh, by [`MeshId`].
    pub meshes: Vec<Mesh>,
    /// Every material, by [`MaterialId`].
    pub materials: Vec<Material>,
    /// Every decoded image, by [`ImageId`].
    pub images: Vec<Image>,
    /// Every camera, by [`CameraId`].
    pub cameras: Vec<Camera>,
    /// Every light, by [`LightId`].
    pub lights: Vec<Light>,
}

/// Declares an index into one of a [`Scene`]'s arenas.
macro_rules! id {
    ($(#[$doc:meta])* $name:ident) => {
        $(#[$doc])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(pub u32);

        impl $name {
            /// The index this is, into its arena.
            pub fn index(self) -> usize {
                self.0 as usize
            }
        }
    };
}

id! {
    /// A node, by its index in [`Scene::nodes`].
    NodeId
}
id! {
    /// A mesh, by its index in [`Scene::meshes`].
    MeshId
}
id! {
    /// A material, by its index in [`Scene::materials`].
    MaterialId
}
id! {
    /// An image, by its index in [`Scene::images`].
    ImageId
}
id! {
    /// A camera, by its index in [`Scene::cameras`].
    CameraId
}
id! {
    /// A light, by its index in [`Scene::lights`].
    LightId
}

// The model is plain data, shared between threads (design 0004,
// "Threading").
const _: () = {
    /// Compiles only for types that are `Send` and `Sync`.
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Scene>();
};

#[cfg(test)]
mod tests {
    use super::*;

    /// An ID is the index it holds.
    #[test]
    fn ids_are_indices() {
        assert_eq!(MeshId(3).index(), 3);
        assert_eq!(NodeId(u32::MAX).index(), u32::MAX as usize);
    }
}
