// SPDX-License-Identifier: GPL-3.0-only
// Linux frame generation, screen-edge repair (linux/fg/BorderGuard.cpp), ported from the
// Windows BorderGuardEdgeVel.hlsl: the velocity entering along each of the 4 edges from the
// 64 px strip inside each border band (mode 0), then filled into empty rows / columns from up
// to 32 neighbours (mode 1). Output [4][maxDim]: xy = mean B->A flow, z = count.

RWStructuredBuffer<float4> inputTex : register(u0);   // mode 0: fine flow (flowW x flowH); mode 1: mode 0's output
RWStructuredBuffer<float4> outputTex : register(u1);

cbuffer Constants : register(b0) {
    uint workW;
    uint workH;
    uint bandW;
    uint bandH;
    uint maxDim;
    uint passMode;
    uint flowW;
    uint flowH;
};

// int2(x, y): mode 0 reads the flow picture, mode 1 the [4][maxDim] edge table (x = index, y = edge).
float4 LdIn(int2 q) { return passMode == 0u ? inputTex[q.y * flowW + q.x] : inputTex[q.y * maxDim + q.x]; }

uint mapCoord(uint coord, uint dstDim, uint srcDim) {
    return min(uint((float(coord) + 0.5) * float(dstDim) / float(srcDim)), dstDim - 1u);
}

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    const uint idx = id.x;
    const uint edge = id.y;
    if (edge >= 4u) return;
    const uint limit = (edge < 2u) ? workH : workW;
    if (idx >= maxDim) return;
    if (idx >= limit) {
        outputTex[edge * maxDim + idx] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    if (passMode == 0u) {
        float2 sum = float2(0.0, 0.0);
        float count = 0.0;
        if (edge == 0u) {
            // Left inner strip: [bandW, min(workW, bandW + 64))
            const uint x0 = min(bandW, workW);
            const uint x1 = min(workW, bandW + 64u);
            const uint fy = mapCoord(idx, flowH, workH);
            if (x0 < x1) {
                const uint fx0 = mapCoord(x0, flowW, workW);
                const uint fx1 = mapCoord(x1 - 1u, flowW, workW);
                for (uint fx = fx0; fx <= fx1; ++fx) {
                    const float4 v = LdIn(int2(fx, fy));
                    if (v.z >= 0.5 && all(isfinite(v.xy))) { sum += v.xy; count += 1.0; }
                }
            }
        } else if (edge == 1u) {
            // Right inner strip: [max(0, workW - bandW - 64), workW - bandW)
            const uint x1 = (workW > bandW) ? (workW - bandW) : 0u;
            const uint x0 = (x1 > 64u) ? (x1 - 64u) : 0u;
            const uint fy = mapCoord(idx, flowH, workH);
            if (x0 < x1) {
                const uint fx0 = mapCoord(x0, flowW, workW);
                const uint fx1 = mapCoord(x1 - 1u, flowW, workW);
                for (uint fx = fx0; fx <= fx1; ++fx) {
                    const float4 v = LdIn(int2(fx, fy));
                    if (v.z >= 0.5 && all(isfinite(v.xy))) { sum += v.xy; count += 1.0; }
                }
            }
        } else if (edge == 2u) {
            // Top inner strip: [bandH, min(workH, bandH + 64))
            const uint y0 = min(bandH, workH);
            const uint y1 = min(workH, bandH + 64u);
            const uint fx = mapCoord(idx, flowW, workW);
            if (y0 < y1) {
                const uint fy0 = mapCoord(y0, flowH, workH);
                const uint fy1 = mapCoord(y1 - 1u, flowH, workH);
                for (uint fy = fy0; fy <= fy1; ++fy) {
                    const float4 v = LdIn(int2(fx, fy));
                    if (v.z >= 0.5 && all(isfinite(v.xy))) { sum += v.xy; count += 1.0; }
                }
            }
        } else {
            // Bottom inner strip: [max(0, workH - bandH - 64), workH - bandH)
            const uint y1 = (workH > bandH) ? (workH - bandH) : 0u;
            const uint y0 = (y1 > 64u) ? (y1 - 64u) : 0u;
            const uint fx = mapCoord(idx, flowW, workW);
            if (y0 < y1) {
                const uint fy0 = mapCoord(y0, flowH, workH);
                const uint fy1 = mapCoord(y1 - 1u, flowH, workH);
                for (uint fy = fy0; fy <= fy1; ++fy) {
                    const float4 v = LdIn(int2(fx, fy));
                    if (v.z >= 0.5 && all(isfinite(v.xy))) { sum += v.xy; count += 1.0; }
                }
            }
        }
        outputTex[edge * maxDim + idx] = (count > 0.5) ? float4(sum / count, count, 0.0) : float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    // Mode 1: propagate valid edge velocity to empty rows/cols up to 32 neighbors away.
    const float4 selfVal = LdIn(int2(idx, edge));
    if (selfVal.z > 0.5) {
        outputTex[edge * maxDim + idx] = selfVal;
        return;
    }
    for (int d = 1; d <= 32; ++d) {
        float2 accum = float2(0.0, 0.0);
        float found = 0.0;
        const int prevIdx = int(idx) - d;
        if (prevIdx >= 0) {
            const float4 v = LdIn(int2(prevIdx, edge));
            if (v.z > 0.5) { accum += v.xy; found += 1.0; }
        }
        const int nextIdx = int(idx) + d;
        if (nextIdx < int(limit)) {
            const float4 v = LdIn(int2(nextIdx, edge));
            if (v.z > 0.5) { accum += v.xy; found += 1.0; }
        }
        if (found > 0.5) {
            outputTex[edge * maxDim + idx] = float4(accum / found, 1.0, 0.0);
            return;
        }
    }
    outputTex[edge * maxDim + idx] = float4(0.0, 0.0, 0.0, 0.0);
}
