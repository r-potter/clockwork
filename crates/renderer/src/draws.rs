//! The order instances are drawn in (design 0005, "Architecture" and
//! "Performance").
//!
//! Opaque and masked instances are sorted by the render state they draw
//! with, then by mesh, so the recorders set state only when it changes,
//! about four times a frame, and the depth prepass leaves each pixel to be
//! shaded once whatever the order. Blended instances are sorted back to
//! front by their meshes' bounds' centres, as blending over what's behind
//! needs.
#![cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "`SceneFrame::prepare` sorts with it, later in render-technique"
    )
)]

use glam::Mat4;

use crate::material::AlphaMode;
use crate::{Aabb, Instance, MaterialId, MeshId};

/// What decides how an instance is drawn, besides its program: the parts
/// of its render state that vary between instances. Draws are sorted by
/// it, so it orders opaque before masked, then single-sided before
/// double-sided, then unmirrored before mirrored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct DrawState {
    /// Whether its material discards fragments below its opacity
    /// threshold, which needs the depth prepass's masked program.
    pub(crate) masked: bool,
    /// Whether both sides of its triangles are drawn, so none are culled.
    pub(crate) double_sided: bool,
    /// Whether its transform mirrors, so its front faces are clockwise.
    pub(crate) mirrored: bool,
}

/// An instance to draw, in the order it's drawn.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Draw {
    /// How it's drawn.
    pub(crate) state: DrawState,
    /// Its mesh.
    pub(crate) mesh: MeshId,
    /// Its material.
    pub(crate) material: MaterialId,
    /// Its index in the snapshot's instances, which is its index in the
    /// frame's instances on the GPU.
    pub(crate) instance: u32,
    /// How far in front of the camera its mesh's bounds' centre is, along
    /// the view axis, which blended draws are sorted by.
    pub(crate) depth: f32,
}

/// Whether `transform` mirrors what it transforms, turning
/// counter-clockwise triangles clockwise: whether its determinant is
/// negative.
pub(crate) fn mirrors(transform: &Mat4) -> bool {
    transform.determinant() < 0.0
}

/// What a frame draws, sorted: the opaque and masked draws, which the
/// depth prepass and the forward pass draw, and the blended ones, which
/// only the forward pass draws, after them. It keeps its lists'
/// allocations from frame to frame.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct DrawOrder {
    /// Opaque and masked draws, by state, then mesh, then instance.
    pub(crate) opaque: Vec<Draw>,
    /// Blended draws, furthest first.
    pub(crate) blended: Vec<Draw>,
}

impl DrawOrder {
    /// Replaces the draws with `instances`, seen through `view`, the world
    /// to view transform, with `bounds` giving each mesh's bounds and
    /// `alpha_mode` each material's.
    ///
    /// # Panics
    ///
    /// Panics if there are 2³² instances or more.
    pub(crate) fn sort(
        &mut self,
        instances: &[Instance],
        view: Mat4,
        bounds: impl Fn(MeshId) -> Aabb,
        alpha_mode: impl Fn(MaterialId) -> AlphaMode,
    ) {
        self.opaque.clear();
        self.blended.clear();
        for (index, instance) in (0..).zip(instances) {
            let index: u32 = index;
            let mode = alpha_mode(instance.material);
            let centre =
                (view * instance.transform).transform_point3(bounds(instance.mesh).centre());
            let draw = Draw {
                state: DrawState {
                    masked: mode == AlphaMode::Masked,
                    double_sided: instance.double_sided,
                    mirrored: mirrors(&instance.transform),
                },
                mesh: instance.mesh,
                material: instance.material,
                instance: index,
                // The camera looks down its -Z.
                depth: -centre.z,
            };
            match mode {
                AlphaMode::Opaque | AlphaMode::Masked => self.opaque.push(draw),
                AlphaMode::Blended => self.blended.push(draw),
            }
        }
        self.opaque
            .sort_unstable_by_key(|draw| (draw.state, draw.mesh, draw.instance));
        self.blended.sort_unstable_by(|a, b| {
            b.depth
                .total_cmp(&a.depth)
                .then(a.instance.cmp(&b.instance))
        });
    }
}

/// How many times the state changes drawing `draws` in order, counting
/// the first draw's.
#[cfg(test)]
fn state_changes(draws: &[Draw]) -> usize {
    let mut last = None;
    draws
        .iter()
        .filter(|draw| last.replace(draw.state) != Some(draw.state))
        .count()
}

#[cfg(test)]
mod tests {
    use glam::Vec3;

    use super::*;

    /// A unit box about the origin.
    const UNIT: Aabb = Aabb {
        min: Vec3::splat(-0.5),
        max: Vec3::splat(0.5),
    };

    /// Material 0 is opaque, 1 masked and 2 blended.
    fn alpha_mode(material: MaterialId) -> AlphaMode {
        [AlphaMode::Opaque, AlphaMode::Masked, AlphaMode::Blended][material.0 as usize]
    }

    /// An instance of `mesh` with `material` at `transform`.
    fn instance(mesh: u32, material: u32, transform: Mat4) -> Instance {
        Instance {
            mesh: MeshId(mesh),
            material: MaterialId(material),
            transform,
            double_sided: false,
        }
    }

    /// Sorts `instances` seen from the origin, every mesh a unit box.
    fn sorted(instances: &[Instance]) -> DrawOrder {
        let mut order = DrawOrder::default();
        order.sort(instances, Mat4::IDENTITY, |_| UNIT, alpha_mode);
        order
    }

    /// Opaque draws come before masked ones, single-sided before
    /// double-sided, unmirrored before mirrored, and within a state, by
    /// mesh.
    #[test]
    fn opaque_draws_are_sorted_by_state_then_mesh() {
        let mirror = Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0));
        let mut double_sided = instance(0, 0, Mat4::IDENTITY);
        double_sided.double_sided = true;
        let instances = [
            instance(2, 1, Mat4::IDENTITY),
            instance(1, 0, mirror),
            double_sided,
            instance(3, 0, Mat4::IDENTITY),
            instance(1, 0, Mat4::IDENTITY),
        ];
        let order = sorted(&instances);
        let drawn: Vec<u32> = order.opaque.iter().map(|draw| draw.instance).collect();
        assert_eq!(drawn, [4, 3, 1, 2, 0]);
        assert!(order.opaque[2].state.mirrored && order.opaque[3].state.double_sided);
        assert!(order.opaque[4].state.masked);
        assert!(order.blended.is_empty());
    }

    /// Blended draws are kept apart from the others, and sorted furthest
    /// first, by their bounds' centres in view space.
    #[test]
    fn blended_draws_are_sorted_back_to_front() {
        let at = |z: f32| Mat4::from_translation(Vec3::new(0.0, 0.0, z));
        let instances = [
            instance(0, 2, at(-2.0)),
            instance(0, 0, at(-1.0)),
            instance(0, 2, at(-5.0)),
            instance(0, 2, at(-3.0)),
        ];
        let order = sorted(&instances);
        let drawn: Vec<u32> = order.blended.iter().map(|draw| draw.instance).collect();
        assert_eq!(drawn, [2, 3, 0]);
        assert_eq!(order.blended[0].depth, 5.0);
        assert_eq!(order.opaque.len(), 1);
    }

    /// Blended draws are sorted by their meshes' bounds' centres, moved
    /// by their transforms and the view, not by their transforms' origins.
    #[test]
    fn blended_draws_are_sorted_by_their_bounds() {
        let offset = Aabb {
            min: Vec3::new(0.0, 0.0, -10.0),
            max: Vec3::new(0.0, 0.0, -8.0),
        };
        let instances = [
            instance(0, 2, Mat4::IDENTITY),
            instance(1, 2, Mat4::IDENTITY),
        ];
        let mut order = DrawOrder::default();
        // The camera is at z = 4, looking down -Z.
        let view = Mat4::from_translation(Vec3::new(0.0, 0.0, -4.0));
        order.sort(
            &instances,
            view,
            |mesh| if mesh.0 == 1 { offset } else { UNIT },
            alpha_mode,
        );
        let drawn: Vec<u32> = order.blended.iter().map(|draw| draw.instance).collect();
        assert_eq!(drawn, [1, 0]);
        assert_eq!(
            (order.blended[0].depth, order.blended[1].depth),
            (13.0, 4.0)
        );
    }

    /// A frame of many instances, in the four usual states, changes state
    /// four times, however its instances were ordered.
    #[test]
    fn state_changes_once_per_state() {
        let mirror = Mat4::from_scale(Vec3::new(1.0, 1.0, -1.0));
        let instances: Vec<Instance> = (0..100)
            .map(|index: u32| {
                let mut drawn = instance(index % 7, 0, Mat4::IDENTITY);
                match index % 4 {
                    0 => {}
                    1 => drawn.double_sided = true,
                    2 => drawn.transform = mirror,
                    _ => drawn.material = MaterialId(1),
                }
                drawn
            })
            .collect();
        let order = sorted(&instances);
        assert_eq!(order.opaque.len(), 100);
        assert_eq!(state_changes(&order.opaque), 4);
    }

    /// Sorting again replaces the last frame's draws, keeping the lists'
    /// allocations.
    #[test]
    fn sorting_again_replaces_the_draws() {
        let mut order = sorted(&[
            instance(0, 0, Mat4::IDENTITY),
            instance(0, 2, Mat4::IDENTITY),
        ]);
        let capacity = (order.opaque.capacity(), order.blended.capacity());
        order.sort(
            &[instance(1, 0, Mat4::IDENTITY)],
            Mat4::IDENTITY,
            |_| UNIT,
            alpha_mode,
        );
        assert_eq!(order.opaque.len(), 1);
        assert_eq!(order.opaque[0].mesh, MeshId(1));
        assert!(order.blended.is_empty());
        assert_eq!(
            (order.opaque.capacity(), order.blended.capacity()),
            capacity
        );
    }

    /// `mirrors` is true for a transform with a negative determinant.
    #[test]
    fn mirroring_is_a_negative_determinant() {
        assert!(!mirrors(&Mat4::from_rotation_y(2.0)));
        assert!(mirrors(&Mat4::from_scale(Vec3::new(1.0, -2.0, 1.0))));
        assert!(!mirrors(&Mat4::from_scale(Vec3::new(-1.0, -1.0, 1.0))));
    }
}
