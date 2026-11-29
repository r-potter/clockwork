// A test shader for a fullscreen pass: fills its attachment with the
// colour its one binding, a `float4` constant, puts in its push data.

import graph;

struct PushData
{
    // The colour, as the binding gives it.
    float4 colour;
};

[[vk::push_constant]] ConstantBuffer<PushData> push;

[shader("vertex")]
FullscreenVertex vertexMain(uint vertexIndex: SV_VertexID)
{
    return fullscreen(vertexIndex);
}

[shader("fragment")]
float4 fragmentMain() : SV_Target
{
    return push.colour;
}
