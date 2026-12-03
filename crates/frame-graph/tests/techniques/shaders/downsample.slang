// A test shader for a compute pass the graph repeats down a mip chain:
// writes each texel of the current mip, the storage view its second binding
// puts in its push data, as the average of the 2 × 2 block of texels under
// it in the previous mip, the sampled view its first binding puts there,
// with a box filter. Each view covers one mip, so the source is read at its
// own level 0, with no sampler. Its workgroups are 8 × 8, and invocations
// past the current mip's edge write nothing.

import heap;

struct PushData
{
    // The previous mip, sampled.
    ResourceIndex<Texture2D<float4>> source;
    // The current mip, as a storage view.
    ResourceIndex<RWTexture2D<float4>> destination;
};

[[vk::push_constant]] ConstantBuffer<PushData> push;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    RWTexture2D<float4> destination = push.destination.get();
    uint width;
    uint height;
    destination.GetDimensions(width, height);
    if (id.x < width && id.y < height)
    {
        Texture2D<float4> source = push.source.get();
        int2 corner = int2(id.xy * 2);
        float4 sum = source.Load(int3(corner, 0))
            + source.Load(int3(corner + int2(1, 0), 0))
            + source.Load(int3(corner + int2(0, 1), 0))
            + source.Load(int3(corner + int2(1, 1), 0));
        destination[id.xy] = sum * 0.25;
    }
}
