// SPDX-License-Identifier: GPL-3.0-only
// Linux frame generation, screen-edge repair (linux/fg/BorderGuard.cpp), ported from the
// Windows BorderGuardResolve.hlsl: the splatted edge pixels into the generated picture, in
// place, within the 4 border bands only (a 20x20 shared-memory splat cache, static-pixel
// protection, 3x3 / 5x5 crack filling, 5x5 coverage feathering). The sources are the slots'
// sRGB planes; the generated picture is linear, so a transported colour is decoded first.

RWByteAddressBuffer realA : register(u0);            // earlier picture's planes
RWByteAddressBuffer realB : register(u1);            // newer picture's planes
RWStructuredBuffer<float4> uCurTex : register(u2);   // newer picture's flow (B->A)
RWByteAddressBuffer splatTex : register(u3);         // workW x workH uint
RWByteAddressBuffer cutFlags : register(u4);         // RifeShotChange flags of the pair: cut at 0
RWTexture2D<float4> generatedTex : register(u5);     // linear RGBA16F

cbuffer Constants : register(b0) {
    uint workW;
    uint workH;
    uint bandOriginX;
    uint bandOriginY;
    uint bandW;
    uint bandH;
    uint bandId;        // 0=Left, 1=Right, 2=Top, 3=Bottom
    uint fullBandW;
    uint fullBandH;
    uint paddedW;       // the planes' row length and plane height
    uint paddedH;
    uint flowW;
    uint flowH;
    uint pad0;
    uint pad1;
    uint pad2;
};

groupshared uint sSplat[20][20];

float3 LoadPlanes(RWByteAddressBuffer b, int2 p)
{
    const uint index = uint(p.y) * paddedW + uint(p.x), plane = paddedW * paddedH;
    return float3(asfloat(b.Load(index * 4)), asfloat(b.Load((plane + index) * 4)), asfloat(b.Load((2 * plane + index) * 4)));
}

float3 SrgbDecode(float3 c)
{
    return select(c <= 0.04045, c / 12.92, pow(max((c + 0.055) / 1.055, 0.0), 2.4));
}

int2 decodeCoord(uint pack) {
    const uint side = (pack >> 21u) & 3u;
    const int along = int((pack >> 8u) & 0x1FFFu);
    const int depth = int(pack & 0xFFu);
    if (side == 0u) return int2(depth, along);
    if (side == 1u) return int2(int(workW) - 1 - depth, along);
    if (side == 2u) return int2(along, depth);
    return int2(along, int(workH) - 1 - depth);
}

float4 flowAt(uint2 wp) {
    const int2 fc = clamp(int2((float2(wp) + 0.5) * float2(flowW, flowH) / float2(workW, workH)),
        int2(0, 0), int2(int(flowW) - 1, int(flowH) - 1));
    return uCurTex[fc.y * flowW + fc.x];
}

// The sources agree here (and around it when the flow says it moves): a static HUD, letterbox
// or still border, never replaced or transported.
bool staticPixel(int2 ip, int2 maxPt, float3 a, float3 b, float2 curFlow) {
    const float eps = 2.0 / 255.0;
    if (!all(abs(a - b) <= eps)) return false;
    if (dot(curFlow, curFlow) < 0.25) return true;
    uint same = 0u;
    [unroll] for (int dy = -1; dy <= 1; ++dy) {
        [unroll] for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            const int2 q = clamp(ip + int2(dx, dy), int2(0, 0), maxPt);
            if (all(abs(LoadPlanes(realA, q) - LoadPlanes(realB, q)) <= eps)) ++same;
        }
    }
    return same >= 3u;
}

[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint gidx : SV_GroupIndex) {
    // Across a cut the generated picture is the newer source (RifeFrameUnpack): nothing to repair.
    if (cutFlags.Load(0u) != 0u) return;

    const int2 tileOrigin = int2(int(bandOriginX) + int(gid.x * 16u) - 2, int(bandOriginY) + int(gid.y * 16u) - 2);
    for (uint k = gidx; k < 400u; k += 256u) {
        const uint lx = k % 20u;
        const uint ly = k / 20u;
        const int2 gp = tileOrigin + int2(int(lx), int(ly));
        uint val = 0u;
        if (gp.x >= 0 && gp.y >= 0 && gp.x < int(workW) && gp.y < int(workH)) {
            const uint gx = uint(gp.x);
            const uint gy = uint(gp.y);
            if (gx < fullBandW || gx >= (workW - fullBandW) || gy < fullBandH || gy >= (workH - fullBandH))
                val = splatTex.Load((gy * workW + gx) * 4u);
        }
        sSplat[ly][lx] = val;
    }
    GroupMemoryBarrierWithGroupSync();

    if (id.x >= bandW || id.y >= bandH) return;
    const uint2 p = uint2(bandOriginX + id.x, bandOriginY + id.y);
    if (p.x >= workW || p.y >= workH) return;

    const int cx = int(gtid.x) + 2;
    const int cy = int(gtid.y) + 2;
    uint bestPack = sSplat[cy][cx];
    int2 bestDelta = int2(0, 0);
    const bool directHit = (bestPack != 0u);
    if (!directHit) {
        [unroll] for (int dy = -1; dy <= 1; ++dy) {
            [unroll] for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                const uint candidate = sSplat[cy + dy][cx + dx];
                if (candidate > bestPack) { bestPack = candidate; bestDelta = int2(-dx, -dy); }
            }
        }
    }
    if (bestPack == 0u) {
        [unroll] for (int dy = -2; dy <= 2; ++dy) {
            [unroll] for (int dx = -2; dx <= 2; ++dx) {
                if (abs(dx) <= 1 && abs(dy) <= 1) continue;
                const uint candidate = sSplat[cy + dy][cx + dx];
                if (candidate > bestPack) { bestPack = candidate; bestDelta = int2(-dx, -dy); }
            }
        }
    }
    if (bestPack == 0u) return;   // most band pixels: nothing splatted nearby

    const int2 maxPt = int2(int(workW) - 1, int(workH) - 1);
    const int2 ip = int2(p);
    const float3 aHere = LoadPlanes(realA, ip);
    const float3 bHere = LoadPlanes(realB, ip);
    if (staticPixel(ip, maxPt, aHere, bHere, flowAt(p).xy)) return;

    const uint srcBit = (bestPack >> 23u) & 1u;
    const int2 srcCoord = clamp(decodeCoord(bestPack) + bestDelta, int2(0, 0), maxPt);
    const float3 srcA = LoadPlanes(realA, srcCoord);
    const float3 srcB = LoadPlanes(realB, srcCoord);
    if (staticPixel(srcCoord, maxPt, srcA, srcB, float2(1.0, 0.0))) return;

    const float3 encoded = (srcBit == 0u) ? srcA : srcB;
    if (!all(isfinite(encoded))) return;
    const float3 color = SrgbDecode(saturate(encoded));

    float alpha = 1.0;
    if (!directHit) {
        uint covered = 0u;
        [unroll] for (int dy = -2; dy <= 2; ++dy) {
            [unroll] for (int dx = -2; dx <= 2; ++dx) {
                if (sSplat[cy + dy][cx + dx] != 0u) ++covered;
            }
        }
        alpha = saturate((float(covered) - 6.0) / 12.0);
    }
    if (alpha <= 0.0) return;
    const float4 gen = generatedTex[p];
    float3 outRgb = lerp(gen.rgb, color, alpha);
    if (!all(isfinite(outRgb))) outRgb = gen.rgb;
    generatedTex[p] = float4(outRgb, gen.a);
}
