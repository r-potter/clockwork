// A test shader for a fullscreen pass: copies a texture to its attachment
// by sampling it, through the heap indices of the texture and a sampler
// that its bindings put in its push data, in that order.

import graph;
import heap;

struct PushData
{
    // The texture, sampled.
    ResourceIndex<Texture2D<float4>> source;
    // The sampler.
    SamplerIndex sampler;
};

[[vk::push_constant]] ConstantBuffer<PushData> push;

[shader("vertex")]
FullscreenVertex vertexMain(uint vertexIndex: SV_VertexID)
{
    return fullscreen(vertexIndex);
}

[shader("fragment")]
float4 fragmentMain(FullscreenVertex input) : SV_Target
{
    return push.source.get().Sample(push.sampler.get(), input.uv);
}
