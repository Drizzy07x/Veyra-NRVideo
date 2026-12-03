// SPDX-License-Identifier: GPL-3.0-only
// Linux frame generation (linux/fg/FrameInterpolator.cpp): a linear-light
// working picture -> sRGB-encoded planar float RGB in [0, 1], NCHW, padded to
// the network size by repeating the last row/column. RIFE is trained on
// display-referred pictures, like the colour frame the Windows RifePack.hlsl
// reads; the Linux chain works in linear light, so the encode happens here.

float3 SrgbEncode(float3 lin)
{
    return select(lin <= 0.0031308, lin * 12.92, 1.055 * pow(max(lin, 1e-6), 1.0 / 2.4) - 0.055);
}

cbuffer Constants : register(b0)
{
    uint width;          // picture
    uint height;
    uint paddedWidth;    // network tensor
    uint paddedHeight;
};

Texture2D<float4> color : register(t0);
RWByteAddressBuffer planes : register(u0);

[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= paddedWidth || id.y >= paddedHeight) return;
    const uint plane = paddedWidth * paddedHeight;
    const uint index = id.y * paddedWidth + id.x;
    const float3 lin = saturate(color.Load(int3(min(id.x, width - 1), min(id.y, height - 1), 0)).rgb);
    const float3 rgb = saturate(SrgbEncode(lin));
    planes.Store((0 * plane + index) * 4, asuint(rgb.r));
    planes.Store((1 * plane + index) * 4, asuint(rgb.g));
    planes.Store((2 * plane + index) * 4, asuint(rgb.b));
}
