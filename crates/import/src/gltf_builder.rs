//! `GltfBuilder` (design 0004, "Test plan"): glTF documents built in code
//! for tests, written as `.gltf` JSON or as a `.glb`.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use bytemuck::NoUninit;
use serde_json::{Map, Value, json};

/// A glTF document under construction, with the bytes of its GLB binary
/// chunk, if it has one.
#[derive(Debug, Clone)]
pub(crate) struct GltfBuilder {
    /// The document's top-level object.
    root: Map<String, Value>,
    /// The binary chunk a `.glb` holds, if any.
    chunk: Option<Vec<u8>>,
}

impl GltfBuilder {
    /// A document with only its `asset`, which glTF requires.
    pub(crate) fn new() -> Self {
        let mut root = Map::new();
        root.insert("asset".to_owned(), json!({ "version": "2.0" }));
        Self { root, chunk: None }
    }

    /// Sets the top-level property `key` to `value`, such as
    /// `extensionsUsed`.
    pub(crate) fn set(&mut self, key: &str, value: Value) -> &mut Self {
        self.root.insert(key.to_owned(), value);
        self
    }

    /// Appends `value` to the top-level array `array`, such as `buffers`,
    /// creating it if needed, and returns its index.
    pub(crate) fn push(&mut self, array: &str, value: Value) -> usize {
        let Value::Array(items) = self
            .root
            .entry(array)
            .or_insert_with(|| Value::Array(Vec::new()))
        else {
            panic!("{array} is set to something other than an array");
        };
        items.push(value);
        items.len() - 1
    }

    /// Sets `key` of the object at `index` in the top-level array `array`,
    /// such as an accessor's `sparse`.
    pub(crate) fn set_in(&mut self, array: &str, index: usize, key: &str, value: Value) {
        self.root[array][index][key] = value;
    }

    /// The object at `index` in the top-level array `array`.
    pub(crate) fn root_value(&self, array: &str, index: usize) -> &Value {
        &self.root[array][index]
    }

    /// The index of the buffer view of the accessor at `accessor`, which
    /// must have one.
    pub(crate) fn view_of(&self, accessor: usize) -> usize {
        let view = self.root_value("accessors", accessor)["bufferView"].as_u64();
        usize::try_from(view.expect("it has a buffer view")).expect("it's small")
    }

    /// Adds a buffer holding `bytes` in the GLB's binary chunk, which must
    /// be the first buffer, and returns its index.
    pub(crate) fn chunk_buffer(&mut self, bytes: &[u8]) -> usize {
        assert!(self.chunk.is_none(), "a GLB has one binary chunk");
        assert!(
            !self.root.contains_key("buffers"),
            "only the first buffer can be the binary chunk"
        );
        self.chunk = Some(bytes.to_vec());
        self.push("buffers", json!({ "byteLength": bytes.len() }))
    }

    /// Adds a buffer holding `bytes` in a base64 data URI, and returns its
    /// index.
    pub(crate) fn data_uri_buffer(&mut self, bytes: &[u8]) -> usize {
        let uri = format!(
            "data:application/octet-stream;base64,{}",
            STANDARD.encode(bytes)
        );
        self.push("buffers", json!({ "byteLength": bytes.len(), "uri": uri }))
    }

    /// Adds a buffer of `length` bytes read from `uri`, and returns its
    /// index.
    pub(crate) fn uri_buffer(&mut self, uri: &str, length: usize) -> usize {
        self.push("buffers", json!({ "byteLength": length, "uri": uri }))
    }

    /// Adds a buffer view of the first `length` bytes of `buffer`, and
    /// returns its index.
    pub(crate) fn buffer_view(&mut self, buffer: usize, length: usize) -> usize {
        self.push(
            "bufferViews",
            json!({ "buffer": buffer, "byteLength": length }),
        )
    }

    /// Adds an accessor of `values`, each of glTF's `kind`, such as `VEC3`,
    /// with components of `component_type`, such as 5126 for `FLOAT`, in a
    /// buffer and buffer view of their own, and returns its index.
    pub(crate) fn accessor<T: NoUninit>(
        &mut self,
        values: &[T],
        component_type: u32,
        kind: &str,
    ) -> usize {
        let bytes: &[u8] = bytemuck::cast_slice(values);
        let buffer = self.data_uri_buffer(bytes);
        let view = self.buffer_view(buffer, bytes.len());
        self.push(
            "accessors",
            json!({
                "bufferView": view,
                "componentType": component_type,
                "count": values.len(),
                "type": kind,
            }),
        )
    }

    /// Adds an accessor of `values` as [`Self::accessor`] does, marked
    /// `normalized`, as glTF requires integer UVs and colours to be, and
    /// returns its index.
    pub(crate) fn normalised_accessor<T: NoUninit>(
        &mut self,
        values: &[T],
        component_type: u32,
        kind: &str,
    ) -> usize {
        let accessor = self.accessor(values, component_type, kind);
        self.set_in("accessors", accessor, "normalized", json!(true));
        accessor
    }

    /// Adds an accessor of `positions`, with the bounds glTF requires of
    /// them, and returns its index.
    pub(crate) fn positions(&mut self, positions: &[[f32; 3]]) -> usize {
        let accessor = self.accessor(positions, 5126, "VEC3");
        let (mut min, mut max) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for position in positions {
            for axis in 0..3 {
                min[axis] = min[axis].min(position[axis]);
                max[axis] = max[axis].max(position[axis]);
            }
        }
        self.root["accessors"][accessor]["min"] = json!(min);
        self.root["accessors"][accessor]["max"] = json!(max);
        accessor
    }

    /// Adds an image of one white pixel, a PNG in a data URI, and returns
    /// its index.
    pub(crate) fn white_image(&mut self) -> usize {
        let pixel = image::RgbaImage::from_pixel(1, 1, image::Rgba([255; 4]));
        let mut png = std::io::Cursor::new(Vec::new());
        pixel
            .write_to(&mut png, image::ImageFormat::Png)
            .expect("encoding to memory doesn't fail");
        let uri = format!(
            "data:image/png;base64,{}",
            STANDARD.encode(png.into_inner())
        );
        self.push("images", json!({ "uri": uri }))
    }

    /// Adds a texture of `image`, with no sampler, and returns its index.
    pub(crate) fn texture(&mut self, image: usize) -> usize {
        self.push("textures", json!({ "source": image }))
    }

    /// The document as a `.gltf` file's JSON. A binary chunk isn't written.
    pub(crate) fn gltf(&self) -> Vec<u8> {
        serde_json::to_vec(&self.root).expect("a JSON value can be written")
    }

    /// The document as a `.glb`: its header, its JSON chunk, and its binary
    /// chunk if it has one, each chunk padded to four bytes as GLB requires.
    pub(crate) fn glb(&self) -> Vec<u8> {
        let mut json = self.gltf();
        json.resize(json.len().next_multiple_of(4), b' ');
        let mut chunks = vec![(0x4E4F_534A_u32, json)];
        if let Some(chunk) = &self.chunk {
            let mut bin = chunk.clone();
            bin.resize(bin.len().next_multiple_of(4), 0);
            chunks.push((0x004E_4942, bin));
        }
        let length = 12 + chunks.iter().map(|(_, data)| 8 + data.len()).sum::<usize>();
        let mut glb = Vec::with_capacity(length);
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2_u32.to_le_bytes());
        glb.extend_from_slice(&u32::try_from(length).expect("it's small").to_le_bytes());
        for (kind, data) in chunks {
            glb.extend_from_slice(&u32::try_from(data.len()).expect("it's small").to_le_bytes());
            glb.extend_from_slice(&kind.to_le_bytes());
            glb.extend_from_slice(&data);
        }
        glb
    }
}
