// The triangle technique's last pass, a fullscreen pass: copies the scene
// to the output by sampling it, through the heap indices of the scene and
// a sampler that its bindings put in its push data, in that order.

import graph;
import heap;

struct PushData
{
    // The scene, sampled.
    ResourceIndex<Texture2D<float4>> scene;
    // The sampler.
    SamplerIndex sampler;
};

[[vk::push_constant]] ConstantBuffer<PushData> push;

[shader("vertex")]
FullscreenVertex fullscreenVertex(uint vertexIndex: SV_VertexID)
{
    return fullscreen(vertexIndex);
}

[shader("fragment")]
float4 presentFragment(FullscreenVertex input) : SV_Target
{
    return push.scene.get().Sample(push.sampler.get(), input.uv);
}
