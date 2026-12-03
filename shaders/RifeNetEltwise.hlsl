// SPDX-License-Identifier: GPL-3.0-only
// RIFE on Vulkan (linux/fg/RifeVk.cpp): element-wise steps of the planned
// network over 4-D strided views (linux/fg/RifePlan.h EltwiseCode): copy,
// broadcast binary ops, unary activations and depth-to-space.

#include "RifeNet.hlsli"

cbuffer Constants : register(b0)
{
    uint4 outDims;
    uint4 outStrides;
    uint4 aStrides;
    uint4 bStrides;
    uint aOffset;
    uint bOffset;
    uint outOffset;
    uint total;
    uint aSpace;
    uint bSpace;
    uint outSpace;
    uint code;
    uint blocksize;
    uint groupsX;
    float alpha;
    uint pad0;
    uint4 cStrides;
    uint4 kStrides;      // second output: scale view (dims = output dims)
    uint cOffset;
    uint cSpace;
    uint second;         // 1: also write out2 = result * scale
    uint out2Offset;
    uint out2Space;
    uint kOffset;
    uint kSpace;
    uint pad1;
};

// Dispatch: x = ceil(W / 64) groups of 64 columns, y = H / 4 groups of 4 rows, z = N * C.
[numthreads(64, 4, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    const uint x = id.x, y = id.y;
    if (x >= outDims.w || y >= outDims.z) return;
    const uint c = id.z % outDims.y;
    const uint n = id.z / outDims.y;
    const uint o = outOffset + n * outStrides.x + c * outStrides.y + y * outStrides.z + x * outStrides.w;
    if (code == 10 || code == 11) {
        const uint bs = blocksize, i0 = y % bs, j0 = x % bs;
        const uint src = code == 10 ? (c * bs + i0) * bs + j0 : (i0 * bs + j0) * outDims.y + c;
        storeAt(outSpace, o, loadAt(aSpace, aOffset + n * aStrides.x + src * aStrides.y + (y / bs) * aStrides.z + (x / bs) * aStrides.w));
        return;
    }
    const uint ai = aOffset + n * aStrides.x + c * aStrides.y + y * aStrides.z + x * aStrides.w;
    const float va = aSpace == RIFE_ARENA ? float(arenaIn[ai]) : loadAt(aSpace, ai);
    float r = va;
    if (code >= 1 && code <= 4) {
        const uint bi = bOffset + n * bStrides.x + c * bStrides.y + y * bStrides.z + x * bStrides.w;
        const float vb = bSpace == RIFE_ARENA ? float(arenaIn[bi]) : loadAt(bSpace, bi);
        r = code == 1 ? va + vb : code == 2 ? va - vb : code == 3 ? va * vb : va / vb;
    }
    else if (code == 12) {
        const uint bi = bOffset + n * bStrides.x + c * bStrides.y + y * bStrides.z + x * bStrides.w;
        const uint ci = cOffset + n * cStrides.x + c * cStrides.y + y * cStrides.z + x * cStrides.w;
        r = va * loadAt(bSpace, bi) + (cSpace == RIFE_ARENA ? float(arenaIn[ci]) : loadAt(cSpace, ci));
    }
    else if (code == 5) r = -va;
    else if (code == 6) r = 1.0 / va;
    else if (code == 7) r = 1.0 / (1.0 + exp(-va));
    else if (code == 8) r = va >= 0.0 ? va : va * alpha;
    else if (code == 9) r = max(va, 0.0);
    if (outSpace == RIFE_ARENA) arenaOut[o] = float16_t(clamp(r, -65504.0, 65504.0));
    else storeAt(outSpace, o, r);
    if (second != 0) {
        const float k = loadAt(kSpace, kOffset + n * kStrides.x + c * kStrides.y + y * kStrides.z + x * kStrides.w);
        storeAt(out2Space, out2Offset + ((n * outDims.y + c) * outDims.z + y) * outDims.w + x, r * k);
    }
}
