//! The residency (design 0005, "API"): the GPU's copies of a scene's
//! meshes, textures, samplers and materials, each named by a typed ID.
//!
//! Assets are added from the renderer's descriptions, which borrow the
//! caller's arrays, and uploaded through the caller's [`Uploader`], so
//! they can be built on any thread (design 0005, "Threading").

use std::sync::Arc;

use clockwork_rhi::{
    Access, Buffer, BufferDesc, BufferUsage, Extent3d, GpuResources, MemoryLocation, RhiResult,
    Subresource, Texture, TextureCopy, TextureDesc, TextureDimension, TextureUsage, TextureView,
    Uploader,
};
use clockwork_types::Sampler;

use crate::material::{self, GpuMaterial, Slots, SurfaceMaterial, TextureInput};
use crate::mesh::{self, MeshLayout};
use crate::{ImageData, MeshData, mips, texture};

/// A mesh in a [`RenderAssets`], which issued it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MeshId(pub(crate) u32);

/// A texture in a [`RenderAssets`], which issued it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TextureId(pub(crate) u32);

/// A sampler in a [`RenderAssets`], which issued it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SamplerId(pub(crate) u32);

/// A material in a [`RenderAssets`], which issued it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MaterialId(pub(crate) u32);

/// The next ID of an arena of `len` entries.
///
/// # Panics
///
/// Panics if the arena has 2^32 entries already.
fn next_id(len: usize) -> u32 {
    u32::try_from(len).expect("an arena has fewer than 2^32 entries")
}

/// The GPU's copies of a scene's meshes, textures, samplers and materials.
///
/// It owns every buffer, texture and sampler it creates, and destroys them when it's dropped,
/// through the RHI's deferred destruction, so frames in flight finish with
/// them (design 0005, "Ownership and lifetimes").
#[derive(Debug)]
pub struct RenderAssets {
    /// Where the assets are created.
    resources: Arc<dyn GpuResources>,
    /// Every mesh, by [`MeshId`].
    pub(crate) meshes: Vec<MeshEntry>,
    /// Every texture, by [`TextureId`].
    pub(crate) textures: Vec<Texture>,
    /// Every sampler, by [`SamplerId`], with the description it was
    /// created from.
    pub(crate) samplers: Vec<(Sampler, clockwork_rhi::Sampler)>,
    /// Every material, by [`MaterialId`], until [`finish`](Self::finish)
    /// packs them.
    materials: Vec<SurfaceMaterial>,
    /// The packed materials, in GPU-only memory, once
    /// [`finish`](Self::finish) uploads them. `None` before, and if there
    /// are none.
    pub(crate) material_table: Option<Buffer>,
    /// Whether [`finish`](Self::finish) has been called.
    is_finished: bool,
}

/// A mesh's buffers.
#[derive(Debug)]
pub(crate) struct MeshEntry {
    /// Its [`GpuMesh`](crate::mesh::GpuMesh), then its attributes, in
    /// GPU-only memory.
    pub(crate) vertices: Buffer,
    /// Its indices, in GPU-only memory.
    pub(crate) indices: Buffer,
}

impl RenderAssets {
    /// No assets, created on `resources`.
    pub fn new(resources: Arc<dyn GpuResources>) -> Self {
        Self {
            resources,
            meshes: Vec::new(),
            textures: Vec::new(),
            samplers: Vec::new(),
            materials: Vec::new(),
            material_table: None,
            is_finished: false,
        }
    }

    /// Uploads a mesh's vertices and indices, for shaders to read by
    /// address and draws to bind (design 0005, R3).
    ///
    /// The upload is part of `uploader`'s next flush, whose [`Upload`] the
    /// first frame that draws the mesh acquires.
    ///
    /// # Errors
    ///
    /// Returns an error if a buffer can't be created, or the upload fails.
    /// Buffers created before an upload fails are kept, and destroyed with
    /// the assets.
    ///
    /// # Panics
    ///
    /// Panics if the mesh has no triangles, an attribute doesn't have a
    /// value per vertex, or an index is past the vertices.
    ///
    /// [`Upload`]: clockwork_rhi::Upload
    pub fn add_mesh(&mut self, mesh: &MeshData<'_>, uploader: &mut Uploader) -> RhiResult<MeshId> {
        mesh::check(mesh);
        let layout = MeshLayout::of(mesh);
        let vertices = self.resources.create_buffer(&BufferDesc {
            label: &format!("{} vertices", mesh.label),
            size: layout.size,
            usage: BufferUsage::STORAGE,
            location: MemoryLocation::Device,
        })?;
        let indices = self.resources.create_buffer(&BufferDesc {
            label: &format!("{} indices", mesh.label),
            size: size_of_val(mesh.indices) as u64,
            usage: BufferUsage::INDEX,
            location: MemoryLocation::Device,
        });
        let indices = match indices {
            Ok(indices) => indices,
            Err(error) => {
                self.resources.destroy_buffer(vertices);
                return Err(error);
            }
        };
        let id = MeshId(next_id(self.meshes.len()));
        self.meshes.push(MeshEntry { vertices, indices });
        let contents = layout.contents(mesh, self.resources.buffer_address(vertices));
        uploader.upload_buffer(vertices, 0, &contents, Access::VertexShaderRead)?;
        uploader.upload_buffer(
            indices,
            0,
            bytemuck::cast_slice(mesh.indices),
            Access::IndexRead,
        )?;
        Ok(id)
    }

    /// Uploads an image as a texture with a full mip chain, made by
    /// [`mips::generate`], in the format its colour space and depth give,
    /// preserving alpha coverage at its threshold if it has one (design
    /// 0005, R4).
    ///
    /// The upload is part of `uploader`'s next flush, as for
    /// [`add_mesh`](Self::add_mesh), and leaves every mip ready for
    /// fragment shaders to sample.
    ///
    /// # Errors
    ///
    /// Returns an error if the texture can't be created, or the upload
    /// fails. A texture created before an upload fails is kept, and
    /// destroyed with the assets.
    ///
    /// # Panics
    ///
    /// Panics as [`mips::generate`] does, if the image is empty or its
    /// pixels don't match its size and format.
    pub fn add_texture(
        &mut self,
        image: &ImageData<'_>,
        uploader: &mut Uploader,
    ) -> RhiResult<TextureId> {
        let chain = mips::generate(image);
        let texture = self.resources.create_texture(&TextureDesc {
            label: image.label,
            dimension: TextureDimension::D2,
            format: chain.format,
            extent: Extent3d::new_2d(image.width, image.height),
            mip_levels: next_id(chain.levels.len()),
            array_layers: 1,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DESTINATION,
        })?;
        let id = TextureId(next_id(self.textures.len()));
        self.textures.push(texture);
        for (mip, level) in (0..).zip(&chain.levels) {
            let copy = TextureCopy {
                texture,
                mip,
                layers: 0..1,
                origin: [0, 0, 0],
                extent: Extent3d::new_2d(level.width, level.height),
            };
            uploader.upload_texture(copy, &level.texels, Access::FragmentShaderSampledRead)?;
        }
        Ok(id)
    }

    /// A sampler, as a file describes it, shared with any earlier one with
    /// the same description (design 0005, R5).
    ///
    /// # Errors
    ///
    /// Returns an error if the sampler heap is full, or the sampler can't
    /// be created otherwise.
    pub fn add_sampler(&mut self, sampler: &Sampler) -> RhiResult<SamplerId> {
        if let Some(index) = self.samplers.iter().position(|(s, _)| s == sampler) {
            return Ok(SamplerId(next_id(index)));
        }
        let id = SamplerId(next_id(self.samplers.len()));
        let label = format!("sampler {}", id.0);
        let created = self
            .resources
            .create_sampler(&texture::sampler_desc(sampler, &label))?;
        self.samplers.push((*sampler, created));
        Ok(id)
    }

    /// Adds a material, naming textures and samplers added before (design
    /// 0005, R5). It's packed and uploaded by [`finish`](Self::finish).
    ///
    /// # Panics
    ///
    /// Panics if the assets are finished, the material names a texture or
    /// sampler these assets didn't issue, or an input reads a UV set other
    /// than 0 or 1, the sets meshes have on the GPU.
    pub fn add_material(&mut self, material: &SurfaceMaterial) -> MaterialId {
        assert!(!self.is_finished, "a material is added after `finish`");
        for input in material::texture_inputs(material) {
            assert!(
                (input.texture.0 as usize) < self.textures.len(),
                "a material names {:?}, which these assets didn't issue",
                input.texture
            );
            assert!(
                (input.sampler.0 as usize) < self.samplers.len(),
                "a material names {:?}, which these assets didn't issue",
                input.sampler
            );
            assert!(
                input.uv_set < 2,
                "a material reads UV set {}, but meshes have sets 0 and 1",
                input.uv_set
            );
        }
        let id = MaterialId(next_id(self.materials.len()));
        self.materials.push(material.clone());
        id
    }

    /// Packs the materials into the table shaders read, and uploads it
    /// through `uploader`'s next flush, for fragment shaders to read. Called
    /// once, after the last material.
    ///
    /// Each texture input reads its texture through a sampled view of
    /// every mip, or of the first mip alone if its sampler disables mips.
    ///
    /// # Errors
    ///
    /// Returns an error if the resource heap has no slot for a texture's
    /// view, or the table can't be created or uploaded.
    ///
    /// # Panics
    ///
    /// Panics if it's called twice.
    pub fn finish(&mut self, uploader: &mut Uploader) -> RhiResult<()> {
        assert!(!self.is_finished, "`finish` is called twice");
        self.is_finished = true;
        if self.materials.is_empty() {
            return Ok(());
        }
        let mut table = Vec::with_capacity(self.materials.len());
        for surface in &self.materials {
            let mut slots = Vec::new();
            for input in material::texture_inputs(surface) {
                slots.push(self.slots(input)?);
            }
            let mut slots = slots.into_iter();
            table.push(material::pack(surface, |_| {
                slots.next().expect("a slot for each texture input")
            }));
        }
        let buffer = self.resources.create_buffer(&BufferDesc {
            label: "materials",
            size: size_of_val(table.as_slice()) as u64,
            usage: BufferUsage::STORAGE,
            location: MemoryLocation::Device,
        })?;
        self.material_table = Some(buffer);
        uploader.upload_buffer(
            buffer,
            0,
            bytemuck::cast_slice::<GpuMaterial, u8>(&table),
            Access::FragmentShaderRead,
        )
    }

    /// The heap slots of the texture and sampler `input` reads: a view of
    /// every mip of the texture, or of the first alone if the sampler
    /// disables mips.
    ///
    /// # Errors
    ///
    /// Returns an error if the resource heap has no slot for the view.
    fn slots(&self, input: &TextureInput) -> RhiResult<Slots> {
        let (description, sampler) = self.samplers[input.sampler.0 as usize];
        let view = if texture::is_base_mip_only(&description) {
            TextureView::Sampled(Subresource::mip(0))
        } else {
            TextureView::sampled()
        };
        let texture = self.textures[input.texture.0 as usize];
        let texture_slot = self.resources.texture_index(texture, view)?;
        Ok((texture_slot.0, self.resources.sampler_index(sampler).0))
    }
}

impl Drop for RenderAssets {
    fn drop(&mut self) {
        for mesh in &self.meshes {
            self.resources.destroy_buffer(mesh.vertices);
            self.resources.destroy_buffer(mesh.indices);
        }
        for &texture in &self.textures {
            self.resources.destroy_texture(texture);
        }
        for &(_, sampler) in &self.samplers {
            self.resources.destroy_sampler(sampler);
        }
        if let Some(table) = self.material_table {
            self.resources.destroy_buffer(table);
        }
    }
}

// Residency is built on the loading thread and moved to the main thread
// (design 0005, "Threading").
const _: () = {
    /// Compiles only for types that are `Send`.
    const fn assert_send<T: Send>() {}
    assert_send::<RenderAssets>();
};
