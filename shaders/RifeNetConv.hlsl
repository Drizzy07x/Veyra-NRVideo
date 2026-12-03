// SPDX-License-Identifier: GPL-3.0-only
// RIFE on Vulkan (linux/fg/RifeVk.cpp): one Conv or ConvTranspose layer of the
// planned network (linux/fg/RifePlan.h), square kernel, symmetric padding.
// The input is an operand (up to 8 channel ranges, RifeNet.hlsli).
// Epilogue: + bias, optionally y * beta[c] + residual (the IFBlock ResConv),
// optionally LeakyRelu, optionally written through depth-to-space (CRD, 2x).
// Weights: [ceil(M / 16)][C][K][K][16] fp32; a workgroup works on one group of
// OCT (16 or 4) output channels, so its weight reads are uniform.
//
// Variants (compile-time):
//   RIFE_PIXELS  output pixels per workgroup
//   RIFE_SPLIT   threads sharing one pixel, each summing every SPLIT-th input
//                channel; the partial sums meet in groupshared memory. Used for
//                the small, deep layers where one thread per pixel leaves the
//                GPU idle.
//   RIFE_OCT     output channels per thread (16, or 4 for the 4-channel layers)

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
#define RIFE_QUADS (RIFE_OCT / 4)

cbuffer Constants : register(b0)
{
    uint4 segInfo[RIFE_MAX_SEGMENTS];
    uint4 segStrides[RIFE_MAX_SEGMENTS];
    uint4 inDims;        // N, C, H, W of the input operand
    uint4 resStrides;    // residual view (dims = kernel output dims)
    uint resOffset;
    uint resSpace;
    uint outOffset;      // output: dense [N, M, outH, outW] (before depth-to-space)
    uint outSpace;
    uint outChannels;    // M
    uint outH;
    uint outW;
    uint kernelSize;
    uint stride;
    uint pad;
    uint weightOffset4;  // float4 index into the constants
    uint biasOffset;
    uint betaOffset;
    uint flags;          // 1 residual, 2 LeakyRelu, 4 transposed, 8 depth-to-space 2x (CRD)
    uint groupsX;
    uint ocGroups;
    float alpha;
    uint nBase;          // first batch index of this dispatch (encoder reuse runs batch 1 only)
};

#if RIFE_SPLIT > 1
groupshared float4 partial[RIFE_SPLIT][RIFE_PIXELS][RIFE_QUADS];
#endif

void store(uint n, uint m, uint y, uint x, float v)
{
    v += constF[biasOffset + m];
    if (flags & 1) v = v * constF[betaOffset + m] + loadAt(resSpace, resOffset + n * resStrides.x + m * resStrides.y + y * resStrides.z + x * resStrides.w);
    if (flags & 2) v = v >= 0.0 ? v : v * alpha;
    if (flags & 8) {
        // DepthToSpace CRD, block 2: channel m = c * 4 + i * 2 + j -> (c, 2y + i, 2x + j).
        const uint c = m >> 2, i = (m >> 1) & 1, j = m & 1, w2 = outW * 2;
        storeAt(outSpace, outOffset + ((n * (outChannels >> 2) + c) * outH * 2 + y * 2 + i) * w2 + x * 2 + j, v);
    } else {
        storeAt(outSpace, outOffset + ((n * outChannels + m) * outH + y) * outW + x, v);
    }
}

[numthreads(RIFE_PIXELS * RIFE_SPLIT, 1, 1)]
void main(uint3 group : SV_GroupID, uint tid : SV_GroupIndex)
{
    const uint local = tid % RIFE_PIXELS;
    const uint split = tid / RIFE_PIXELS;
    const uint pixel = (group.y * groupsX + group.x) * RIFE_PIXELS + local;
    const bool active = pixel < outH * outW;
    const uint ocg = group.z % ocGroups;
    const uint n = group.z / ocGroups + nBase;
    const uint y = active ? pixel / outW : 0, x = active ? pixel % outW : 0;
    const uint channels = inDims.y, k = kernelSize, kk = k * k;
    const bool transposed = (flags & 4) != 0;

    float4 acc[RIFE_QUADS];
    [unroll] for (uint q = 0; q < RIFE_QUADS; ++q) acc[q] = float4(0, 0, 0, 0);
    uint seg = 0;
    if (active) {
        if (!transposed) {
            const int y0 = int(y * stride) - int(pad), x0 = int(x * stride) - int(pad);
            for (uint c = split; c < channels; c += RIFE_SPLIT) {
                while (c >= segInfo[seg].z) ++seg;
                const uint space = segInfo[seg].w, sy = segStrides[seg].z, sx = segStrides[seg].w;
                const uint base = segInfo[seg].x + n * segStrides[seg].x + (c - segInfo[seg].y) * segStrides[seg].y;
                uint w = weightOffset4 + (ocg * channels + c) * kk * 4;
                // The space is uniform per channel: one loop per buffer keeps the branch out of the taps.
#define RIFE_TAPS(LOAD)                                                                         \
                for (uint ky = 0; ky < k; ++ky) {                                               \
                    const int iy = y0 + int(ky);                                                \
                    const bool rowInside = iy >= 0 && iy < int(inDims.z);                       \
                    for (uint kx = 0; kx < k; ++kx, w += 4) {                                   \
                        const int ix = x0 + int(kx);                                            \
                        const bool inside = rowInside && ix >= 0 && ix < int(inDims.w);         \
                        const uint idx = base + uint(iy) * sy + uint(ix) * sx;                  \
                        const float v = inside ? LOAD : 0.0;                                    \
                        [unroll] for (uint q = 0; q < RIFE_QUADS; ++q) acc[q] += v * constF4[w + q]; \
                    }                                                                           \
                }
                [branch] if (space == RIFE_ARENA) { RIFE_TAPS(float(arenaIn[idx])) }
                else { RIFE_TAPS(loadAt(space, idx)) }
#undef RIFE_TAPS
            }
        } else {
            // Output (y, x) receives input (iy, ix) through tap ky = y + pad - iy * stride.
            const uint ky0 = (y + pad) % stride, kx0 = (x + pad) % stride;
            for (uint c = split; c < channels; c += RIFE_SPLIT) {
                while (c >= segInfo[seg].z) ++seg;
                const uint space = segInfo[seg].w, sy = segStrides[seg].z, sx = segStrides[seg].w;
                const uint base = segInfo[seg].x + n * segStrides[seg].x + (c - segInfo[seg].y) * segStrides[seg].y;
                const uint w = weightOffset4 + (ocg * channels + c) * kk * 4;
                for (uint ky = ky0; ky < k; ky += stride) {
                    const int iy = (int(y + pad) - int(ky)) / int(stride);
                    if (int(y + pad) < int(ky) || iy >= int(inDims.z)) continue;
                    for (uint kx = kx0; kx < k; kx += stride) {
                        const int ix = (int(x + pad) - int(kx)) / int(stride);
                        if (int(x + pad) < int(kx) || ix >= int(inDims.w)) continue;
                        const float v = loadAt(space, base + uint(iy) * sy + uint(ix) * sx);
                        const uint t = w + (ky * k + kx) * 4;
                        [unroll] for (uint q = 0; q < RIFE_QUADS; ++q) acc[q] += v * constF4[t + q];
                    }
                }
            }
        }
    }

#if RIFE_SPLIT > 1
    [unroll] for (uint q = 0; q < RIFE_QUADS; ++q) partial[split][local][q] = acc[q];
    GroupMemoryBarrierWithGroupSync();
    // Thread (pixel p, channel j) adds the SPLIT partial sums of one output.
    for (uint idx = tid; idx < RIFE_PIXELS * RIFE_OCT; idx += RIFE_PIXELS * RIFE_SPLIT) {
        const uint p = idx % RIFE_PIXELS, j = idx / RIFE_PIXELS;
        const uint px = (group.y * groupsX + group.x) * RIFE_PIXELS + p;
        const uint m = ocg * 16 + j;
        if (px >= outH * outW || m >= outChannels) continue;
        float v = 0.0;
        [unroll] for (uint s = 0; s < RIFE_SPLIT; ++s) v += partial[s][p][j / 4][j % 4];
        store(n, m, px / outW, px % outW, v);
    }
#else
    if (!active) return;
    [unroll] for (uint j = 0; j < RIFE_OCT; ++j) {
        const uint m = ocg * 16 + j;
        if (m >= outChannels) break;
        store(n, m, y, x, acc[j / 4][j % 4]);
    }
#endif
}
