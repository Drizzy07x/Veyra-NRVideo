// SPDX-License-Identifier: GPL-3.0-only
// RIFE on Vulkan (linux/fg/RifeVk.cpp): Conv as an implicit GEMM on
// cooperative matrices (VK_KHR_cooperative_matrix, 16x16x16, fp16 inputs,
// fp32 accumulation). One 64-lane subgroup per workgroup computes 64 output
// pixels x 32 output channels; K runs over (kernel tap, 16-channel block):
// each step gathers the 64 x 16 input values of one tap into groupshared
// memory (consecutive pixels read consecutive addresses) and multiplies them
// with two 16 x 16 fp16 weight blocks.
// Same constants and epilogue as RifeNetConv.hlsl, except: weightOffset4 is
// the fp16 weight block offset (t4, [ocTile16][tap][cBlock][16 c][16 oc]) and
// ocGroups counts 32-channel groups. Needs a required subgroup size of 64.

#include "RifeNet.hlsli"
#include "vk/khr/cooperative_matrix.h"

typedef vk::khr::CooperativeMatrixA<float16_t, vk::ScopeSubgroup, 16, 16> MatA;
typedef vk::khr::CooperativeMatrixB<float16_t, vk::ScopeSubgroup, 16, 16> MatB;
typedef vk::khr::CooperativeMatrixAccumulator<float, vk::ScopeSubgroup, 16, 16> MatC;

// fp16 x fp16 + fp32 (the header's helper wants one component type for all three).
MatC mulAdd(MatA a, MatB b, MatC c)
{
    MatC r;
    r._matrix = __builtin_spv_CooperativeMatrixMulAddKHR<MatC::SpirvMatrixType>(a._matrix, b._matrix, c._matrix,
        vk::CooperativeMatrixOperandsMaskNone);
    return r;
}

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
    uint weightOffset4;  // here: fp16 weight blocks offset (elements of t4)
    uint biasOffset;
    uint betaOffset;
    uint flags;          // 1 residual, 2 LeakyRelu
    uint groupsX;
    uint ocGroups;       // here: 32-channel groups
    float alpha;
    uint nBase;          // first batch index of this dispatch (encoder reuse runs batch 1 only)
};

StructuredBuffer<float16_t> weightsH : register(t4);

groupshared float16_t tileA[64 * 16];   // [pixel][channel of the block]
groupshared float tileC[64 * 32];       // [pixel][output channel of the group]

void store(uint n, uint m, uint y, uint x, float v)
{
    v += constF[biasOffset + m];
    if (flags & 1) v = v * constF[betaOffset + m] + loadAt(resSpace, resOffset + n * resStrides.x + m * resStrides.y + y * resStrides.z + x * resStrides.w);
    if (flags & 2) v = v >= 0.0 ? v : v * alpha;
    storeAt(outSpace, outOffset + ((n * outChannels + m) * outH + y) * outW + x, v);
}

#define ACC(m, h) acc##m##h
#define MMA(m) { MatA a = MatA::Load<vk::CooperativeMatrixLayoutRowMajorKHR>(vk::GetGroupSharedAddress(tileA[(m) * 256]), 16); \
                 ACC(m, 0) = mulAdd(a, b0, ACC(m, 0)); ACC(m, 1) = mulAdd(a, b1, ACC(m, 1)); }
#define STORE(m, h) ACC(m, h).Store<vk::CooperativeMatrixLayoutRowMajorKHR>(vk::GetGroupSharedAddress(tileC[(m) * 16 * 32 + (h) * 16]), 32)

[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint tid : SV_GroupIndex)
{
    const uint plane = outH * outW;
    const uint pixel = (group.y * groupsX + group.x) * 64 + tid;
    const bool active = pixel < plane;
    const uint og = group.z % ocGroups;
    const uint n = group.z / ocGroups + nBase;
    const uint y = active ? pixel / outW : 0, x = active ? pixel % outW : 0;
    const int y0 = int(y * stride) - int(pad), x0 = int(x * stride) - int(pad);
    const uint channels = inDims.y, k = kernelSize, kk = k * k;
    const uint cBlocks = (channels + 15) / 16;

    MatC ACC(0, 0) = MatC::Splat(0.0), ACC(0, 1) = MatC::Splat(0.0), ACC(1, 0) = MatC::Splat(0.0), ACC(1, 1) = MatC::Splat(0.0);
    MatC ACC(2, 0) = MatC::Splat(0.0), ACC(2, 1) = MatC::Splat(0.0), ACC(3, 0) = MatC::Splat(0.0), ACC(3, 1) = MatC::Splat(0.0);

    for (uint t = 0; t < kk; ++t) {
        const int iy = y0 + int(t / k), ix = x0 + int(t % k);
        const bool inside = active && iy >= 0 && iy < int(inDims.z) && ix >= 0 && ix < int(inDims.w);
        uint seg = 0;
        for (uint cb = 0; cb < cBlocks; ++cb) {
            const uint c0 = cb * 16;
            while (c0 >= segInfo[seg].z) ++seg;
            // Fast path: the whole block lies in one arena segment (the common case).
            if (segInfo[seg].w == RIFE_ARENA && c0 + 16 <= segInfo[seg].z) {
                const uint cs = segStrides[seg].y;
                const uint base = segInfo[seg].x + n * segStrides[seg].x + (c0 - segInfo[seg].y) * cs +
                                  (inside ? uint(iy) * segStrides[seg].z + uint(ix) * segStrides[seg].w : 0);
                [unroll] for (uint j = 0; j < 16; ++j) tileA[tid * 16 + j] = inside ? arenaIn[base + j * cs] : float16_t(0);
            } else {
                uint s2 = seg;
                [unroll] for (uint j = 0; j < 16; ++j) {
                    const uint c = c0 + j;
                    float v = 0.0;
                    if (c < channels) {
                        while (c >= segInfo[s2].z) ++s2;
                        if (inside)
                            v = loadAt(segInfo[s2].w, segInfo[s2].x + n * segStrides[s2].x + (c - segInfo[s2].y) * segStrides[s2].y +
                                                      uint(iy) * segStrides[s2].z + uint(ix) * segStrides[s2].w);
                    }
                    tileA[tid * 16 + j] = float16_t(v);
                }
            }
            GroupMemoryBarrierWithGroupSync();
            const uint block = (og * 2 * kk + t) * cBlocks + cb;   // ocTile16 = og * 2
            const MatB b0 = MatB::Load<vk::CooperativeMatrixLayoutRowMajorKHR>(weightsH, weightOffset4 + block * 256, 16);
            const MatB b1 = MatB::Load<vk::CooperativeMatrixLayoutRowMajorKHR>(weightsH, weightOffset4 + (block + kk * cBlocks) * 256, 16);
            MMA(0) MMA(1) MMA(2) MMA(3)
            GroupMemoryBarrierWithGroupSync();
        }
    }
    STORE(0, 0); STORE(0, 1); STORE(1, 0); STORE(1, 1); STORE(2, 0); STORE(2, 1); STORE(3, 0); STORE(3, 1);
    GroupMemoryBarrierWithGroupSync();
    if (!active) return;
    for (uint j = 0; j < 32; ++j) {
        const uint m = og * 32 + j;
        if (m >= outChannels) break;
        store(n, m, y, x, tileC[tid * 32 + j]);
    }
}
