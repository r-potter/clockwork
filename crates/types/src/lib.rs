//! Plain value types that describe a scene's content in the engine's
//! conventions, shared by the scene model and the renderer (ADR 0008), so
//! neither depends on the other, and each is defined once.
//!
//! A type belongs here only if it's plain data, with no IDs, names or
//! arrays, more than one subsystem describes the same thing with it, and
//! its meaning doesn't depend on a file format or a GPU API. Cameras are
//! `UsdGeomCamera`'s, as `CLAUDE.md` asks.

mod bounds;
mod lens;

pub use bounds::Aabb;
pub use lens::{Lens, Projection};
