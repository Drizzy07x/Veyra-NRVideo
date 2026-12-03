// SPDX-License-Identifier: GPL-3.0-only
// Linux frame generation (linux/fg/FrameInterpolator.cpp): the network output
// (sRGB-encoded planar float RGB, padded) -> a linear-light working picture,
// cropped, alpha 1. When RifeShotChange.hlsl flagged the pair as a cut the
// network would morph two unrelated pictures, so the newest frame's planes are
// shown instead (the Windows backend skips the conversion by predication).
//
// Static pixels keep the source: where the earlier and newest pictures agree
// within capture noise over a 9x9 neighbourhood (menus, HUD, text, still
// backgrounds), the output is their blend at the timestep instead of the
// network's picture. The network warps with a flow computed at reduced
// resolution (flow scale 0.5 at 1080p), which erodes thin static detail; on a
// 120 Hz display that alternation made static text tremble. Pixels that move
// keep the network's picture, with a smooth transition between the two.

cbuffer Constants : register(b0)
{
    uint width;
    uint height;
    uint paddedWidth;
    uint paddedHeight;
    float timestep;     // position between the earlier (0) and newest (1) picture
    uint staticDetect;  // 1: generated picture, keep static pixels from the sources; 0: a source picture
    uint pad1, pad2;
};

RWByteAddressBuffer generated : register(u0);   // network output
RWByteAddressBuffer newest : register(u1);      // newest frame's planes
RWByteAddressBuffer flags : register(u2);       // RifeShotChange flags: cut at offset 0
RWTexture2D<float4> output : register(u3);
RWByteAddressBuffer earlier : register(u4);     // earlier frame's planes (static pixels)

// Mean change over the 9x9 neighbourhood (encoded 0..1, largest channel): below the first a
// pixel is static, above the second it moves. Capture noise between identical HDMI frames is
// up to 7/255 per pixel but averages below 1/255; motion over texture averages far higher, and
// motion over flat areas blends correctly anyway (the error is bounded by the change itself).
static const float kStaticBelow = 1.5 / 255.0;
static const float kMovingAbove = 3.0 / 255.0;

float3 LoadPlanes(RWByteAddressBuffer b, uint index, uint plane)
{
    return float3(asfloat(b.Load(index * 4)), asfloat(b.Load((plane + index) * 4)), asfloat(b.Load((2 * plane + index) * 4)));
}

float3 SrgbDecode(float3 signal)
{
    return select(signal <= 0.04045, signal / 12.92, pow(max((signal + 0.055) / 1.055, 0.0), 2.4));
}

// |newest - earlier| (largest channel) for the group's 16x16 pixels and 4 around them, computed
// once per group instead of once per tap.
groupshared float changeTile[24 * 24];

[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID, uint local : SV_GroupIndex)
{
    const uint plane = paddedWidth * paddedHeight;
    if (staticDetect != 0) {
        const int originX = int(group.x * 16) - 4, originY = int(group.y * 16) - 4;
        for (uint k = local; k < 24 * 24; k += 256) {
            const uint x = uint(clamp(originX + int(k % 24), 0, int(width) - 1));
            const uint y = uint(clamp(originY + int(k / 24), 0, int(height) - 1));
            const uint i = y * paddedWidth + x;
            const float3 d = abs(LoadPlanes(newest, i, plane) - LoadPlanes(earlier, i, plane));
            changeTile[k] = max(d.r, max(d.g, d.b));
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (id.x >= width || id.y >= height) return;
    const uint index = id.y * paddedWidth + id.x;
    const bool cut = flags.Load(0) != 0;
    float3 rgb;
    if (cut) {
        rgb = LoadPlanes(newest, index, plane);
    } else {
        rgb = LoadPlanes(generated, index, plane);
        if (staticDetect != 0) {
            // 9x9 area sampled every other pixel (25 taps): a moving smooth area almost always has
            // texture somewhere around it, a static one (menu, text) is static across it.
            const uint lx = id.x - group.x * 16 + 4, ly = id.y - group.y * 16 + 4;
            float change = 0.0;
            [unroll] for (int dy = -4; dy <= 4; dy += 2)
                [unroll] for (int dx = -4; dx <= 4; dx += 2)
                    change += changeTile[(ly + dy) * 24 + lx + dx];
            const float moving = smoothstep(kStaticBelow, kMovingAbove, change * (1.0 / 25.0));
            if (moving < 1.0) {
                const float3 still = lerp(LoadPlanes(earlier, index, plane), LoadPlanes(newest, index, plane), timestep);
                rgb = lerp(still, rgb, moving);
            }
        }
    }
    output[id.xy] = float4(SrgbDecode(saturate(rgb)), 1.0);
}
