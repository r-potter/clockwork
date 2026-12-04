//! Nodes: the scene's hierarchy, and what's placed at each node.

use glam::{Mat4, Quat, Vec3};

use crate::{CameraId, LightId, MeshId, NodeId};

/// A node: a transform, its children, and what's placed at it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Node {
    /// The node's name in the file, if it has one.
    pub name: Option<String>,
    /// The transform from the node's space to its parent's.
    pub transform: Transform,
    /// The node's children, in the file's order.
    pub children: Vec<NodeId>,
    /// The mesh placed at the node, if any.
    pub mesh: Option<MeshId>,
    /// The camera placed at the node, if any. It looks down the node's -Z.
    pub camera: Option<CameraId>,
    /// The light placed at the node, if any. It points down the node's -Z.
    pub light: Option<LightId>,
}

/// A transform from a node's space to its parent's: scale, then rotate,
/// then translate. `Default` gives the identity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transform {
    /// The translation, in metres.
    pub translation: Vec3,
    /// The rotation, a unit quaternion.
    pub rotation: Quat,
    /// The scale along each axis, which may be negative, mirroring.
    pub scale: Vec3,
}

impl Transform {
    /// The transform that changes nothing.
    pub const IDENTITY: Self = Self {
        translation: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
    };

    /// The transform as a matrix.
    pub fn matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
    }
}

impl Default for Transform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec4;

    use super::*;

    /// A transform scales, then rotates, then translates. The scale is
    /// along X only, so it moves the point only if it's applied before the
    /// rotation turns X to -Z.
    #[test]
    fn transforms_scale_then_rotate_then_translate() {
        let transform = Transform {
            translation: Vec3::new(1.0, 0.0, 0.0),
            rotation: Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
            scale: Vec3::new(2.0, 1.0, 1.0),
        };
        let moved = transform.matrix() * Vec4::new(1.0, 0.0, 0.0, 1.0);
        assert!(
            moved
                .truncate()
                .abs_diff_eq(Vec3::new(1.0, 0.0, -2.0), 1e-6),
            "{moved}"
        );
        assert_eq!(Transform::default().matrix(), Mat4::IDENTITY);
    }
}
