// What the frame graph's own passes share (design 0003, "Data structures
// and layout").
//
// A fullscreen pass is one draw of three vertices, with no vertex data:
// a triangle that covers the attachment. Its program's vertex shader calls
// `fullscreen`, so every shader written for the graph starts from the
// same place.

module graph;

// Clip-space corners of a triangle that covers the clip-space square, -1
// to 1 on each axis, with its other half off-screen.
static const float2 corners[3] = {
    float2(-1.0, -1.0),
    float2(3.0, -1.0),
    float2(-1.0, 3.0),
};

// A vertex of the fullscreen triangle.
public struct FullscreenVertex
{
    // Its clip-space position.
    public float4 position : SV_Position;
    // Its texture coordinates: 0 to 1 across the attachment, from its
    // top-left corner, as the RHI's viewport has +Y pointing down.
    public float2 uv : TEXCOORD0;
};

// The fullscreen triangle's vertex `vertexIndex`, from 0 to 2.
public FullscreenVertex fullscreen(uint vertexIndex)
{
    float2 corner = corners[vertexIndex];
    FullscreenVertex vertex;
    vertex.position = float4(corner, 0.0, 1.0);
    vertex.uv = corner * 0.5 + 0.5;
    return vertex;
}
