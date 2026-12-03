// SPDX-License-Identifier: GPL-3.0-only
// RIFE on Vulkan (linux/fg/RifeVk.cpp): 3x3 Conv (stride 1 or 2, padding 1)
// with register blocking: one thread computes RIFE_PX horizontally adjacent
// output pixels x RIFE_OCT output channels. The PX pixels share the input
// columns of their 3x3 windows ((PX - 1) * stride + 3 loads per row instead
// of 3 * PX) and every weight read feeds PX times more multiply-adds.
// Same constants, weights and epilogue as RifeNetConv.hlsl (not transposed,
// no depth-to-space); RIFE_PIXELS counts threads ("cells") per workgroup.

#include "RifeNet.hlsli"

#ifndef RIFE_PIXELS
#define RIFE_PIXELS 64
#endif
#ifndef RIFE_SPLIT
#define RIFE_SPLIT 1
#endif
#ifndef RIFE_OCT
#define RIFE_OCT 16
#endif
#ifndef RIFE_PX
#define RIFE_PX 2
#endif
#ifndef RIFE_STRIDE
#define RIFE_STRIDE 1
#endif
#define RIFE_QUADS (RIFE_OCT / 4)
#define RIFE_WIN ((RIFE_PX - 1) * RIFE_STRIDE + 3)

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
    uint flags;          // 1 residual, 2 LeakyRelu
    uint groupsX;
    uint ocGroups;
    float alpha;
    uint nBase;          // first batch index of this dispatch (encoder reuse runs batch 1 only)
};

#if RIFE_SPLIT > 1
groupshared float4 partial[RIFE_SPLIT][RIFE_PIXELS][RIFE_PX * RIFE_QUADS];
#endif

void store(uint n, uint m, uint y, uint x, float v)
{
    v += constF[biasOffset + m];
    if (flags & 1) v = v * constF[betaOffset + m] + loadAt(resSpace, resOffset + n * resStrides.x + m * resStrides.y + y * resStrides.z + x * resStrides.w);
    if (flags & 2) v = v >= 0.0 ? v : v * alpha;
    storeAt(outSpace, outOffset + ((n * outChannels + m) * outH + y) * outW + x, v);
}

[numthreads(RIFE_PIXELS * RIFE_SPLIT, 1, 1)]
void main(uint3 group : SV_GroupID, uint tid : SV_GroupIndex)
{
    const uint local = tid % RIFE_PIXELS;
    const uint split = tid / RIFE_PIXELS;
    const uint cellsPerRow = (outW + RIFE_PX - 1) / RIFE_PX;
    const uint cell = (group.y * groupsX + group.x) * RIFE_PIXELS + local;
    const bool active = cell < outH * cellsPerRow;
    const uint ocg = group.z % ocGroups;
    const uint n = group.z / ocGroups + nBase;
    const uint y = active ? cell / cellsPerRow : 0, x0 = active ? (cell % cellsPerRow) * RIFE_PX : 0;
    const int iy0 = int(y * RIFE_STRIDE) - 1, ix0 = int(x0 * RIFE_STRIDE) - 1;
    const uint channels = inDims.y;

    float4 acc[RIFE_PX][RIFE_QUADS];
    [unroll] for (uint p = 0; p < RIFE_PX; ++p)
        [unroll] for (uint q = 0; q < RIFE_QUADS; ++q) acc[p][q] = float4(0, 0, 0, 0);
    bool colIn[RIFE_WIN];
    [unroll] for (uint i = 0; i < RIFE_WIN; ++i) colIn[i] = ix0 + int(i) >= 0 && ix0 + int(i) < int(inDims.w);

    uint seg = 0;
    if (active) {
        for (uint c = split; c < channels; c += RIFE_SPLIT) {
            while (c >= segInfo[seg].z) ++seg;
            const uint space = segInfo[seg].w, sy = segStrides[seg].z, sx = segStrides[seg].w;
            const uint base = segInfo[seg].x + n * segStrides[seg].x + (c - segInfo[seg].y) * segStrides[seg].y;
            uint w = weightOffset4 + (ocg * channels + c) * 9 * 4;
            [unroll] for (uint ky = 0; ky < 3; ++ky, w += 12) {
                const int iy = iy0 + int(ky);
                const bool rowIn = iy >= 0 && iy < int(inDims.z);
                const uint row = base + uint(max(iy, 0)) * sy;
                float v[RIFE_WIN];
                [branch] if (space == RIFE_ARENA) {
                    [unroll] for (uint i = 0; i < RIFE_WIN; ++i)
                        v[i] = rowIn && colIn[i] ? float(arenaIn[row + uint(ix0 + int(i)) * sx]) : 0.0;
                } else {
                    [unroll] for (uint i = 0; i < RIFE_WIN; ++i)
                        v[i] = rowIn && colIn[i] ? loadAt(space, row + uint(ix0 + int(i)) * sx) : 0.0;
                }
                [unroll] for (uint kx = 0; kx < 3; ++kx) {
                    float4 wq[RIFE_QUADS];
                    [unroll] for (uint q = 0; q < RIFE_QUADS; ++q) wq[q] = constF4[w + kx * 4 + q];
                    [unroll] for (uint p = 0; p < RIFE_PX; ++p)
                        [unroll] for (uint q = 0; q < RIFE_QUADS; ++q) acc[p][q] += v[p * RIFE_STRIDE + kx] * wq[q];
                }
            }
        }
    }

#if RIFE_SPLIT > 1
    [unroll] for (uint p = 0; p < RIFE_PX; ++p)
        [unroll] for (uint q = 0; q < RIFE_QUADS; ++q) partial[split][local][p * RIFE_QUADS + q] = acc[p][q];
    GroupMemoryBarrierWithGroupSync();
    for (uint idx = tid; idx < RIFE_PIXELS * RIFE_PX * RIFE_OCT; idx += RIFE_PIXELS * RIFE_SPLIT) {
        const uint l = idx % RIFE_PIXELS, rest = idx / RIFE_PIXELS, p = rest % RIFE_PX, j = rest / RIFE_PX;
        const uint cl = (group.y * groupsX + group.x) * RIFE_PIXELS + l;
        const uint m = ocg * 16 + j;
        if (cl >= outH * cellsPerRow || m >= outChannels) continue;
        const uint yy = cl / cellsPerRow, xx = (cl % cellsPerRow) * RIFE_PX + p;
        if (xx >= outW) continue;
        float v = 0.0;
        [unroll] for (uint s = 0; s < RIFE_SPLIT; ++s) v += partial[s][l][p * RIFE_QUADS + j / 4][j % 4];
        store(n, m, yy, xx, v);
    }
#else
    if (!active) return;
    [unroll] for (uint p = 0; p < RIFE_PX; ++p) {
        if (x0 + p >= outW) break;
        [unroll] for (uint j = 0; j < RIFE_OCT; ++j) {
            const uint m = ocg * 16 + j;
            if (m >= outChannels) break;
            store(n, m, y, x0 + p, acc[p][j / 4][j % 4]);
        }
    }
#endif
}
