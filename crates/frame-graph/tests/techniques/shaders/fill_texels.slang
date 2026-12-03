// A test shader for a compute pass the graph dispatches: writes each texel
// of the storage view whose heap index its one binding puts in its push
// data, with its coordinates, so a test can tell every texel was written.
// Texel (x, y) gets red x / 3 and green y / 3, for a 4 × 4 texture. Its
// workgroups are 3 × 3, so covering 4 texels takes two, and invocations
// past the texture's edge write nothing.

import heap;

struct PushData
{
    // The texture, as a storage view.
    ResourceIndex<RWTexture2D<float4>> image;
};

[[vk::push_constant]] ConstantBuffer<PushData> push;

[shader("compute")]
[numthreads(3, 3, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    RWTexture2D<float4> image = push.image.get();
    uint width;
    uint height;
    image.GetDimensions(width, height);
    if (id.x < width && id.y < height)
    {
        image[id.xy] = float4(id.x / 3.0, id.y / 3.0, 0.0, 1.0);
    }
}
