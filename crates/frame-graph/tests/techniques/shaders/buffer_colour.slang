// A test shader for a fullscreen pass: fills its attachment with the
// colour at the address its second binding puts in its push data, a
// buffer's, multiplied by its first, a `float` constant. The address is
// aligned to 8, so 4 bytes of padding follow the constant.

import graph;

struct PushData
{
    // What the colour is multiplied by.
    float scale;
    // The colour.
    float4* colour;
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
    return *push.colour * push.scale;
}
