// SPDX-License-Identifier: GPL-3.0-only
// Linux frame generation, screen-edge repair (linux/fg/BorderGuard.cpp), ported from the
// Windows BorderGuardFastLuma.hlsl: a slot's sRGB planes (already perceptual) -> a compact
// colour picture (passMode 0, at most 640x360), then its 4x smaller coarse level (passMode 1,
// anti-aliased 6x6 filter). Pictures are float4 arrays, row-major.

cbuffer Constants : register(b0)
{
    uint srcW;
    uint srcH;
    uint dstW;
    uint dstH;
    uint passMode;
    uint paddedW;   // passMode 0: the planes' row length and plane height
    uint paddedH;
    uint pad0;
};

RWByteAddressBuffer planes : register(u0);
RWStructuredBuffer<float4> srcColor : register(u1);
RWStructuredBuffer<float4> dstColor : register(u2);

float3 LoadPlanes(uint2 p)
{
    const uint index = p.y * paddedW + p.x, plane = paddedW * paddedH;
    return saturate(float3(asfloat(planes.Load(index * 4)), asfloat(planes.Load((plane + index) * 4)),
        asfloat(planes.Load((2 * plane + index) * 4))));
}

[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= dstW || id.y >= dstH) return;
    if (passMode == 1u) {
        const int2 origin = int2(id.xy) * 4 - int2(1, 1);
        const int2 maxPt = int2(int(srcW) - 1, int(srcH) - 1);
        static const float w[6] = { 1.0, 4.0, 7.0, 7.0, 4.0, 1.0 };
        float3 sum = 0.0;
        [unroll] for (int oy = 0; oy < 6; ++oy) {
            float3 row = 0.0;
            [unroll] for (int ox = 0; ox < 6; ++ox) {
                const int2 q = clamp(origin + int2(ox, oy), int2(0, 0), maxPt);
                row += w[ox] * srcColor[q.y * srcW + q.x].rgb;
            }
            sum += w[oy] * row;
        }
        dstColor[id.y * dstW + id.x] = float4(sum * (1.0 / (24.0 * 24.0)), 1.0);
        return;
    }
    const float2 scale = float2(srcW, srcH) / float2(dstW, dstH);
    const float2 center = (float2(id.xy) + 0.5) * scale;
    const float2 q = max(scale * 0.25, float2(0.25, 0.25));
    const int2 maxPt = int2(int(srcW) - 1, int(srcH) - 1);
    const float3 c0 = LoadPlanes(uint2(clamp(int2(center + float2(-q.x, -q.y)), int2(0, 0), maxPt)));
    const float3 c1 = LoadPlanes(uint2(clamp(int2(center + float2( q.x, -q.y)), int2(0, 0), maxPt)));
    const float3 c2 = LoadPlanes(uint2(clamp(int2(center + float2(-q.x,  q.y)), int2(0, 0), maxPt)));
    const float3 c3 = LoadPlanes(uint2(clamp(int2(center + float2( q.x,  q.y)), int2(0, 0), maxPt)));
    dstColor[id.y * dstW + id.x] = float4(0.25 * (c0 + c1 + c2 + c3), 1.0);
}
