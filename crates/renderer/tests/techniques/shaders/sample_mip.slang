// A test shader (design 0005, "Test plan"): draws a triangle that covers
// the whole output, whose fragment shader samples one mip of a texture at
// the centre of the texel with the fragment's coordinates. With an output
// the mip's size and a nearest sampler, the output is the mip's texels.
//
// `crates/renderer/src/gpu_tests.rs` lays out `PushData` to match.

import heap;

struct PushData
{
    // The texture, through a sampled view of every mip.
    ResourceIndex<Texture2D<float4>> texture;
    // A sampler that filters nearest, within and between mips.
    SamplerIndex sampler;
    // The mip sampled.
    uint mip;
};

[[vk::push_constant]] ConstantBuffer<PushData> push;

// Clip-space corners of a triangle that covers the clip-space square, -1
// to 1 on each axis, with its other half off-screen.
static const float2 corners[3] = {
    float2(-1.0, -1.0),
    float2(3.0, -1.0),
    float2(-1.0, 3.0),
};

[shader("vertex")]
float4 vertexMain(uint vertexIndex: SV_VertexID) : SV_Position
{
    return float4(corners[vertexIndex], 0.0, 1.0);
}

[shader("fragment")]
float4 fragmentMain(float4 position: SV_Position) : SV_Target
{
    Texture2D<float4> texture = push.texture.get();
    uint width;
    uint height;
    uint mips;
    texture.GetDimensions(push.mip, width, height, mips);
    // A fragment's position is its centre, in pixels.
    float2 uv = position.xy / float2(width, height);
    return texture.SampleLevel(push.sampler.get(), uv, float(push.mip));
}
