// SPDX-License-Identifier: GPL-3.0-only
// Linux frame generation (linux/fg/FrameInterpolator.cpp): the network output
// (sRGB-encoded planar float RGB, padded) -> a linear-light working picture,
// cropped, alpha 1. When RifeShotChange.hlsl flagged the pair as a cut the
// network would morph two unrelated pictures, so the newest frame's planes are
// shown instead (the Windows backend skips the conversion by predication).

cbuffer Constants : register(b0)
{
    uint width;
    uint height;
    uint paddedWidth;
    uint paddedHeight;
};

RWByteAddressBuffer generated : register(u0);   // network output
RWByteAddressBuffer newest : register(u1);      // newest frame's planes
RWByteAddressBuffer flags : register(u2);       // RifeShotChange flags: cut at offset 0
RWTexture2D<float4> output : register(u3);

float3 SrgbDecode(float3 signal)
{
    return select(signal <= 0.04045, signal / 12.92, pow(max((signal + 0.055) / 1.055, 0.0), 2.4));
}

[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= width || id.y >= height) return;
    const uint plane = paddedWidth * paddedHeight;
    const uint index = id.y * paddedWidth + id.x;
    const bool cut = flags.Load(0) != 0;
    float3 rgb;
    if (cut) rgb = float3(asfloat(newest.Load(index * 4)), asfloat(newest.Load((plane + index) * 4)), asfloat(newest.Load((2 * plane + index) * 4)));
    else rgb = float3(asfloat(generated.Load(index * 4)), asfloat(generated.Load((plane + index) * 4)), asfloat(generated.Load((2 * plane + index) * 4)));
    output[id.xy] = float4(SrgbDecode(saturate(rgb)), 1.0);
}
