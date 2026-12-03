// A fullscreen pass that fills its attachment with a colour from its push
// data, for tests of loading techniques. It doesn't import `graph`, which
// is in the application's assets, not the tests'.

struct PushData {
    float4 tint;
};

[[vk::push_constant]] ConstantBuffer<PushData> push;

[shader("vertex")]
float4 vertexMain(uint vertex: SV_VertexID) : SV_Position {
    float2 corner = float2((vertex << 1) & 2, vertex & 2);
    return float4(corner * 2.0 - 1.0, 0.0, 1.0);
}

[shader("fragment")]
float4 fragmentMain() : SV_Target {
    return push.tint;
}
