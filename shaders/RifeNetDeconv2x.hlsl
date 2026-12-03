// SPDX-License-Identifier: GPL-3.0-only
// RIFE on Vulkan (linux/fg/RifeVk.cpp): ConvTranspose with kernel 4, stride 2,
// padding 1 (the IFBlock "lastconv" and the feature encoder) as four 2x2
// sub-pixel convolutions. One thread owns the 2x2 output block above input
// pixel (by, bx); output row 2by + py takes kernel rows
//   py = 0: ky = 1 from input row by, ky = 3 from row by - 1
//   py = 1: ky = 0 from input row by + 1, ky = 2 from row by
// (columns alike), so each input channel costs one 3x3 neighbourhood read and
// every weight is used once, uniformly across the workgroup.
// Same constants, weights layout and epilogue as RifeNetConv.hlsl.

#include "RifeNet.hlsli"

#ifndef RIFE_OCT
#define RIFE_OCT 16
#endif
#define RIFE_QUADS (RIFE_OCT / 4)

cbuffer Constants : register(b0)
{
    uint4 segInfo[RIFE_MAX_SEGMENTS];
    uint4 segStrides[RIFE_MAX_SEGMENTS];
    uint4 inDims;
    uint4 resStrides;
    uint resOffset;
    uint resSpace;
    uint outOffset;
    uint outSpace;
    uint outChannels;
    uint outH;
    uint outW;
    uint kernelSize;
    uint stride;
    uint pad;
    uint weightOffset4;
    uint biasOffset;
    uint betaOffset;
    uint flags;          // 2 LeakyRelu, 8 depth-to-space 2x (CRD)
    uint groupsX;
    uint ocGroups;
    float alpha;
    uint nBase;          // first batch index of this dispatch (encoder reuse runs batch 1 only)
};

void store(uint n, uint m, uint y, uint x, float v)
{
    v += constF[biasOffset + m];
    if (flags & 2) v = v >= 0.0 ? v : v * alpha;
    if (flags & 8) {
        const uint c = m >> 2, i = (m >> 1) & 1, j = m & 1, w2 = outW * 2;
        storeAt(outSpace, outOffset + ((n * (outChannels >> 2) + c) * outH * 2 + y * 2 + i) * w2 + x * 2 + j, v);
    } else {
        storeAt(outSpace, outOffset + ((n * outChannels + m) * outH + y) * outW + x, v);
    }
}

[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint tid : SV_GroupIndex)
{
    const uint cell = (group.y * groupsX + group.x) * 64 + tid;
    const uint inH = inDims.z, inW = inDims.w;
    if (cell >= inH * inW) return;
    const uint ocg = group.z % ocGroups;
    const uint n = group.z / ocGroups + nBase;
    const int by = int(cell / inW), bx = int(cell % inW);

    float4 acc[4][RIFE_QUADS];
    [unroll] for (uint p = 0; p < 4; ++p)
        [unroll] for (uint q = 0; q < RIFE_QUADS; ++q) acc[p][q] = float4(0, 0, 0, 0);

    bool rowIn[3], colIn[3];
    uint rowIdx[3], colIdx[3];
    [unroll] for (int d = 0; d < 3; ++d) {
        const int r = by + d - 1, c = bx + d - 1;
        rowIn[d] = r >= 0 && r < int(inH);
        colIn[d] = c >= 0 && c < int(inW);
        rowIdx[d] = rowIn[d] ? uint(r) : 0;
        colIdx[d] = colIn[d] ? uint(c) : 0;
    }
    // Kernel row/column for (phase, tap) and the neighbourhood index it reads.
    const uint kOf[2][2] = {{1, 3}, {0, 2}};
    const uint dOf[2][2] = {{1, 0}, {2, 1}};

    uint seg = 0;
    for (uint c = 0; c < inDims.y; ++c) {
        while (c >= segInfo[seg].z) ++seg;
        const uint space = segInfo[seg].w, sy = segStrides[seg].z, sx = segStrides[seg].w;
        const uint base = segInfo[seg].x + n * segStrides[seg].x + (c - segInfo[seg].y) * segStrides[seg].y;
        const uint w = weightOffset4 + (ocg * inDims.y + c) * 64;
        float v[3][3];
        [unroll] for (uint r = 0; r < 3; ++r)
            [unroll] for (uint s = 0; s < 3; ++s)
                v[r][s] = rowIn[r] && colIn[s] ? loadAt(space, base + rowIdx[r] * sy + colIdx[s] * sx) : 0.0;
        [unroll] for (uint py = 0; py < 2; ++py)
            [unroll] for (uint ty = 0; ty < 2; ++ty)
                [unroll] for (uint px = 0; px < 2; ++px)
                    [unroll] for (uint tx = 0; tx < 2; ++tx) {
                        const float val = v[dOf[py][ty]][dOf[px][tx]];
                        const uint t = w + (kOf[py][ty] * 4 + kOf[px][tx]) * 4;
                        [unroll] for (uint q = 0; q < RIFE_QUADS; ++q) acc[py * 2 + px][q] += val * constF4[t + q];
                    }
    }

    [unroll] for (uint p = 0; p < 4; ++p) {
        const uint y = uint(by) * 2 + p / 2, x = uint(bx) * 2 + p % 2;
        [unroll] for (uint j = 0; j < RIFE_OCT; ++j) {
            const uint m = ocg * 16 + j;
            if (m >= outChannels) break;
            store(n, m, y, x, acc[p][j / 4][j % 4]);
        }
    }
}
