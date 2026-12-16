// The scene technique's raster programs (design 0005, "The technique" and
// "Shading"): the depth prepass, the forward pass's UsdPreviewSurface
// shading, and its background. Every draw reads what it needs through the
// addresses in its push data, DrawPushData, which
// `crates/renderer/src/gpu_frame.rs` lays out to match.

import graph;
import lights;
import scene_data;
import surface;

[[vk::push_constant]] ConstantBuffer<DrawPushData> push;

// The `count` floats of an attribute at `vertex`, from an array of
// `count` floats per vertex.
float3 read3(float* attribute, uint vertex)
{
    float* at = attribute + vertex * 3;
    return float3(at[0], at[1], at[2]);
}

// As `read3`, for two floats per vertex.
float2 read2(float* attribute, uint vertex)
{
    float* at = attribute + vertex * 2;
    return float2(at[0], at[1]);
}

// As `read3`, for four floats per vertex.
float4 read4(float* attribute, uint vertex)
{
    float* at = attribute + vertex * 4;
    return float4(at[0], at[1], at[2], at[3]);
}

// A vertex's position, in world space and clip space.
struct Placed
{
    // In world space.
    float3 world;
    // In clip space.
    float4 clip;
};

// Where `vertex` of the draw's mesh is. Both passes' vertex shaders call
// it, and it's `precise`, so the compiler can't contract or reorder its
// arithmetic differently in each, and the forward pass's
// `GreaterOrEqual` test passes exactly where the prepass wrote.
Placed place(uint vertex)
{
    precise float4 local = float4(read3(push.mesh->positions, vertex), 1.0);
    precise float4 world = push.instance->transform.apply(local);
    precise float4 clip = push.frame->viewProjection.apply(world);
    Placed placed;
    placed.world = world.xyz;
    placed.clip = clip;
    return placed;
}

// The draw's mesh's addresses, to tell which attributes it has.
GpuMeshAddresses* addresses()
{
    return (GpuMeshAddresses*)push.mesh;
}

// The UVs of `vertex`, 0 for a set the mesh doesn't have.
Uvs readUvs(uint vertex)
{
    Uvs uvs;
    uvs.uv0 = isPresent(addresses()->uv0) ? read2(push.mesh->uv0, vertex) : float2(0.0);
    uvs.uv1 = isPresent(addresses()->uv1) ? read2(push.mesh->uv1, vertex) : float2(0.0);
    return uvs;
}

// The colour of `vertex`, white if the mesh has none.
float4 readColour(uint vertex)
{
    return isPresent(addresses()->colors) ? read4(push.mesh->colors, vertex) : float4(1.0);
}

// The opaque prepass's vertex: only where it is, since its fragment
// shader reads nothing.
[shader("vertex")]
float4 depthVertex(uint vertex: SV_VertexID) : SV_Position
{
    return place(vertex).clip;
}

// The opaque prepass's fragment shader, which does nothing but let depth
// be written: the frame graph's raster programs have a fragment stage.
[shader("fragment")]
void depthFragment()
{
}

// The masked prepass's vertex: where it is, and what its fragment
// shader reads opacity with.
struct MaskedDepthVertex
{
    // In clip space.
    float4 position : SV_Position;
    // UV set 0.
    float2 uv0 : TEXCOORD0;
    // UV set 1.
    float2 uv1 : TEXCOORD1;
    // The vertex colour's alpha, which multiplies opacity.
    float alpha : COLOR;
};

[shader("vertex")]
MaskedDepthVertex depthMaskedVertex(uint vertex: SV_VertexID)
{
    Uvs uvs = readUvs(vertex);
    MaskedDepthVertex output;
    output.position = place(vertex).clip;
    output.uv0 = uvs.uv0;
    output.uv1 = uvs.uv1;
    output.alpha = readColour(vertex).a;
    return output;
}

// The masked prepass's fragment shader: discards a fragment whose opacity
// is below its material's threshold, as the forward pass does, so neither
// writes depth nor shades where the material is cut out.
[shader("fragment")]
void depthMaskedFragment(MaskedDepthVertex input)
{
    GpuMaterial* material = push.material;
    Uvs uvs = { input.uv0, input.uv1 };
    float opacity = readInput(material->opacity, uvs).x * input.alpha;
    if (opacity < material->opacityThreshold)
    {
        discard;
    }
}

// The forward pass's vertex.
struct ForwardVertex
{
    // In clip space.
    float4 position : SV_Position;
    // In world space.
    float3 world : POSITION;
    // The normal, in world space, unnormalized.
    float3 normal : NORMAL;
    // The tangent, in world space, unnormalized, and in w the sign of
    // the bitangent, which is 0 if the mesh has no tangents.
    float4 tangent : TANGENT;
    // UV set 0.
    float2 uv0 : TEXCOORD0;
    // UV set 1.
    float2 uv1 : TEXCOORD1;
    // The vertex colour.
    float4 colour : COLOR;
};

[shader("vertex")]
ForwardVertex forwardVertex(uint vertex: SV_VertexID)
{
    GpuInstance* instance = push.instance;
    Placed placed = place(vertex);
    Uvs uvs = readUvs(vertex);
    ForwardVertex output;
    output.position = placed.clip;
    output.world = placed.world;
    output.normal = instance->transformNormal(read3(push.mesh->normals, vertex));
    output.tangent = float4(0.0);
    if (isPresent(addresses()->tangents))
    {
        float4 tangent = read4(push.mesh->tangents, vertex);
        // A mirroring transform turns the tangent frame's handedness, so
        // the bitangent's sign turns with it.
        float sign = (instance->flags & INSTANCE_MIRRORED) != 0 ? -tangent.w : tangent.w;
        output.tangent = float4(instance->transform.apply(float4(tangent.xyz, 0.0)).xyz, sign);
    }
    output.uv0 = uvs.uv0;
    output.uv1 = uvs.uv1;
    output.colour = readColour(vertex);
    return output;
}

// The unit shading normal: the material's normal map in the vertex's
// tangent frame, or the vertex normal if there's no map or no tangents,
// turned to face the viewer for a back face, which only double-sided
// instances draw.
float3 shadingNormal(GpuMaterial* material, ForwardVertex input, Uvs uvs, bool isFrontFace)
{
    float3 normal = normalize(input.normal);
    if (material->normal.texture != NO_TEXTURE && input.tangent.w != 0.0)
    {
        float3 tangent = normalize(input.tangent.xyz - normal * dot(normal, input.tangent.xyz));
        float3 bitangent = cross(normal, tangent) * input.tangent.w;
        float3 mapped = readInput(material->normal, uvs).xyz;
        normal = normalize(tangent * mapped.x + bitangent * mapped.y + normal * mapped.z);
    }
    return isFrontFace ? normal : -normal;
}

[shader("fragment")]
float4 forwardFragment(ForwardVertex input, bool isFrontFace: SV_IsFrontFace) : SV_Target
{
    FrameConstants* frame = push.frame;
    GpuMaterial* material = push.material;
    Uvs uvs = { input.uv0, input.uv1 };
    SurfacePoint surface = readSurface(*material, uvs, input.colour);
    // The prepass discarded the same fragments, but it isn't the forward
    // pass's depth test that removes them.
    if (material->alphaMode == ALPHA_MASKED && surface.opacity < material->opacityThreshold)
    {
        discard;
    }
    float3 normal = shadingNormal(material, input, uvs, isFrontFace);
    float3 toViewer = frame->toViewer(input.world);
    float3 radiance = surface.emissive
        + ambient(surface, normal, toViewer, frame->ambientSky, frame->ambientGround);
    for (uint index = 0; index < frame->lightCount; index++)
    {
        Incident light = incident(frame->lights[index], input.world);
        radiance += brdfCosine(surface, normal, light.toLight, toViewer) * light.illuminance;
    }
    float opacity = material->alphaMode == ALPHA_BLENDED ? surface.opacity : 1.0;
    // Clamped to the largest finite half float, so the HDR target holds no
    // infinities, which tone mapping would turn into NaNs.
    return float4(clamp(radiance * frame->exposureScale, 0.0, 65504.0), opacity);
}

[shader("vertex")]
FullscreenVertex backgroundVertex(uint vertexIndex: SV_VertexID)
{
    return fullscreen(vertexIndex);
}

// The background, drawn by a fullscreen triangle at depth 0, the far
// plane, so it's kept only where nothing else is: the snapshot's
// background radiance, exposed as surfaces are. It reads only the frame
// constants from its push data.
[shader("fragment")]
float4 backgroundFragment(FullscreenVertex input) : SV_Target
{
    FrameConstants* frame = push.frame;
    return float4(clamp(frame->background * frame->exposureScale, 0.0, 65504.0), 1.0);
}
