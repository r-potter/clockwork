// The scene technique's tone mapping pass (design 0005, "Shading"), a
// fullscreen pass: reads the pre-exposed HDR target, through the heap
// indices of the target and a sampler that its bindings put in its push
// data, in that order, and writes display-linear colour, which the
// output's sRGB format encodes. Each tone curve has its own fragment
// entry point, which its technique names. The reference's ToneCurve
// computes the same.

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

// The matrix into AgX's working space, as Blender's AgX gives it for
// Rec. 709 primaries, by columns.
static const float3 AGX_INSET[3] = {
    float3(0.84247906, 0.04232824, 0.042375655),
    float3(0.0784336, 0.8784686, 0.0784336),
    float3(0.079223745, 0.07916613, 0.879143),
};

// The matrix out of AgX's working space, AGX_INSET's inverse, by columns.
static const float3 AGX_OUTSET[3] = {
    float3(1.196879, -0.05289685, -0.052971635),
    float3(-0.09802088, 1.1519031, -0.09804345),
    float3(-0.09902974, -0.09896118, 1.1510737),
};

// The least and greatest exposures AgX's log encoding covers, in stops
// from mid grey's 0.18.
static const float AGX_MIN_EV = -12.47393;
static const float AGX_MAX_EV = 4.026069;

// `v` times the matrix of `columns`.
float3 times(float3 columns[3], float3 v)
{
    return columns[0] * v.x + columns[1] * v.y + columns[2] * v.z;
}

// Sobotka's AgX with its "Base" look, through the published polynomial
// fit of its log curve: into its working space, a log encoding over
// [AGX_MIN_EV, AGX_MAX_EV], the curve, out of its working space, and
// decoded with a 2.2 gamma to display-linear light.
float3 agx(float3 colour)
{
    float3 working = times(AGX_INSET, colour);
    float3 stops = select(working > 0.0, log2(max(working, 1e-30)), float3(AGX_MIN_EV));
    float3 x = (clamp(stops, AGX_MIN_EV, AGX_MAX_EV) - AGX_MIN_EV) / (AGX_MAX_EV - AGX_MIN_EV);
    float3 x2 = x * x;
    float3 x4 = x2 * x2;
    float3 curved = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2
        + 0.1191 * x - 0.00232;
    return pow(max(times(AGX_OUTSET, curved), 0.0), 2.2);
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

// Tone maps with AgX.
[shader("fragment")]
float4 tonemapAgxFragment(FullscreenVertex input) : SV_Target
{
    return float4(agx(hdr(input)), 1.0);
}
