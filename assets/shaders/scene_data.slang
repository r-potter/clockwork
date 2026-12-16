// What the scene's shaders read (design 0005, "GPU data"), laid out as
// `crates/renderer/src/gpu_frame.rs`, `mesh.rs` and `material.rs` lay out
// their namesakes. Every structure is made of `float4`s, `float3`s
// followed by a scalar, pointers and 32-bit scalars, so its layout is the
// same under every buffer layout rule.

module scene_data;

// A 4×4 matrix, as `glam` stores one: four columns. Kept as columns,
// rather than a `float4x4`, so its layout doesn't depend on the compiler's
// matrix layout option.
public struct Matrix4
{
    public float4 c0;
    public float4 c1;
    public float4 c2;
    public float4 c3;

    // The matrix times `v`.
    public float4 apply(float4 v)
    {
        return c0 * v.x + c1 * v.y + c2 * v.z + c3 * v.w;
    }
}

// The lights' kinds, as `GpuLight::kind` gives them.
public static const uint LIGHT_DIRECTIONAL = 0;
public static const uint LIGHT_POINT = 1;
public static const uint LIGHT_SPOT = 2;

// A punctual light.
public struct GpuLight
{
    // Its colour times its illuminance, in lux, or its intensity, in
    // candela.
    public float3 colour;
    // LIGHT_DIRECTIONAL, LIGHT_POINT or LIGHT_SPOT.
    public uint kind;
    // Its position, in world space.
    public float3 position;
    // 1 over its range, or 0 if it reaches everywhere.
    public float inverseRange;
    // The direction its light travels, in world space.
    public float3 direction;
    // With coneOffset, the cone attenuation at cosine c from the axis is
    // saturate(c * coneScale + coneOffset)², 1 for lights without a cone.
    public float coneScale;
    public float coneOffset;
    uint padding0;
    uint padding1;
    uint padding2;
};

// What every draw in a frame reads.
public struct FrameConstants
{
    // From world space to view space.
    public Matrix4 view;
    // From view space to clip space, with reverse-Z.
    public Matrix4 projection;
    // From world space to clip space.
    public Matrix4 viewProjection;
    // The camera's position with w 1, or for an orthographic camera the
    // direction it looks from with w 0.
    public float4 eye;
    // The sky's radiance, in nits.
    public float3 ambientSky;
    // How many lights there are.
    public uint lightCount;
    // The ground's radiance, in nits.
    public float3 ambientGround;
    // What the forward pass multiplies radiance by.
    public float exposureScale;
    // The colour where nothing is drawn, as radiance in nits.
    public float3 background;
    uint padding0;
    // The lights.
    public GpuLight* lights;
    // Padding to 16 bytes, as two words, since a 64-bit integer would need
    // the shaderInt64 feature.
    uint padding1;
    uint padding2;

    // The unit direction from `position` to the viewer.
    public float3 toViewer(float3 position)
    {
        return normalize(eye.xyz - position * eye.w);
    }
};

// GpuInstance's flags.
public static const uint INSTANCE_MIRRORED = 1;
public static const uint INSTANCE_DOUBLE_SIDED = 2;

// An instance of a mesh.
public struct GpuInstance
{
    // From the mesh's space to the world's.
    public Matrix4 transform;
    // Transforms normals into the world's, up to a positive scale, by
    // columns whose last components are 0.
    public float4 normalColumns[3];
    // INSTANCE_MIRRORED and INSTANCE_DOUBLE_SIDED.
    public uint flags;
    uint padding0;
    uint padding1;
    uint padding2;

    // `normal`, in the mesh's space, in the world's, unnormalized.
    public float3 transformNormal(float3 normal)
    {
        return normalColumns[0].xyz * normal.x + normalColumns[1].xyz * normal.y
            + normalColumns[2].xyz * normal.z;
    }
};

// A mesh's attributes: the address of each, or null for one it doesn't
// have. Each is a tightly packed array of floats.
public struct GpuMesh
{
    // Three per vertex.
    public float* positions;
    // Three per vertex.
    public float* normals;
    // Four per vertex, or null.
    public float* tangents;
    // Two per vertex, or null.
    public float* uv0;
    // Two per vertex, or null.
    public float* uv1;
    // Four per vertex, or null.
    public float* colors;
};

// GpuMesh's addresses, each as its two 32-bit halves, to tell which are
// null: comparing a pointer with null converts it to a 64-bit integer,
// which needs the shaderInt64 feature, and casting a pointer doesn't.
public struct GpuMeshAddresses
{
    // GpuMesh::positions.
    public uint2 positions;
    // GpuMesh::normals.
    public uint2 normals;
    // GpuMesh::tangents.
    public uint2 tangents;
    // GpuMesh::uv0.
    public uint2 uv0;
    // GpuMesh::uv1.
    public uint2 uv1;
    // GpuMesh::colors.
    public uint2 colors;
};

// Whether `address`, one of GpuMeshAddresses', isn't null.
public bool isPresent(uint2 address)
{
    return any(address != uint2(0));
}

// The texture index of an input without a texture.
public static const uint NO_TEXTURE = 0xFFFFFFFF;

// A material input, as `UsdUVTexture` and `UsdTransform2d` read it.
public struct GpuInput
{
    // The constant, in its first components.
    public float4 constant;
    // Multiplies what's read from the texture.
    public float4 scale;
    // Is added to what's read, after scaling.
    public float4 bias;
    // The UV transform's rows: U' = dot(uvRowU.xyz, float3(u, v, 1)).
    public float4 uvRowU;
    public float4 uvRowV;
    // The texture's slot in the resource heap, or NO_TEXTURE.
    public uint texture;
    // The sampler's slot in the sampler heap.
    public uint sampler;
    // The channel read: 0 to 3 for R, G, B and A, or 4 for RGB.
    public uint channel;
    // The UV set read, 0 or 1.
    public uint uvSet;
};

// How a material's fragments are combined, as `AlphaMode` gives it.
public static const uint ALPHA_OPAQUE = 0;
public static const uint ALPHA_MASKED = 1;
public static const uint ALPHA_BLENDED = 2;

// A UsdPreviewSurface material.
public struct GpuMaterial
{
    public GpuInput diffuseColor;
    public GpuInput emissiveColor;
    public GpuInput specularColor;
    public GpuInput metallic;
    public GpuInput roughness;
    public GpuInput opacity;
    // With no texture if there's no normal map.
    public GpuInput normal;
    public GpuInput occlusion;
    public float opacityThreshold;
    public float ior;
    // 1 in the specular workflow, 0 in the metallic one.
    public uint specularWorkflow;
    // ALPHA_OPAQUE, ALPHA_MASKED or ALPHA_BLENDED.
    public uint alphaMode;
};

// A draw's push data: the addresses of everything it reads.
public struct DrawPushData
{
    public FrameConstants* frame;
    public GpuInstance* instance;
    public GpuMesh* mesh;
    public GpuMaterial* material;
};
