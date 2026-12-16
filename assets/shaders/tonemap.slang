// The scene technique's tone mapping pass (design 0005, "Shading"), a
// fullscreen pass: reads the pre-exposed HDR target, through the heap
// indices of the target and a sampler that its bindings put in its push
// data, in that order, and writes display-linear colour, which the
// output's sRGB format encodes. The reference's ToneCurve computes the
// same.

import graph;
import heap;

struct PushData
{
    // The HDR target, sampled.
    ResourceIndex<Texture2D<float4>> hdr;
    // The sampler.
    SamplerIndex sampler;
};

[[vk::push_constant]] ConstantBuffer<PushData> push;

[shader("vertex")]
FullscreenVertex fullscreenVertex(uint vertexIndex: SV_VertexID)
{
    return fullscreen(vertexIndex);
}

// Khronos PBR Neutral, as its specification's GLSL gives it: an offset
// that darkens the shadows a little, then above 0.76 a compression of the
// peak channel towards 1, desaturating as it compresses.
float3 pbrNeutral(float3 colour)
{
    const float startCompression = 0.8 - 0.04;
    const float desaturation = 0.15;
    float x = min(colour.r, min(colour.g, colour.b));
    float offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
    colour -= offset;
    float peak = max(colour.r, max(colour.g, colour.b));
    if (peak < startCompression)
    {
        return colour;
    }
    const float d = 1.0 - startCompression;
    float newPeak = 1.0 - d * d / (peak + d - startCompression);
    colour *= newPeak / peak;
    float g = 1.0 - 1.0 / (desaturation * (peak - newPeak) + 1.0);
    return lerp(colour, float3(newPeak), g);
}

// The HDR target's texel under `input`.
float3 hdr(FullscreenVertex input)
{
    return push.hdr.get().Sample(push.sampler.get(), input.uv).rgb;
}

// Tone maps with PBR Neutral.
[shader("fragment")]
float4 tonemapFragment(FullscreenVertex input) : SV_Target
{
    return float4(pbrNeutral(hdr(input)), 1.0);
}
