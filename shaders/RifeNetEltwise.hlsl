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
};

[numthreads(256, 1, 1)]
void main(uint3 group : SV_GroupID, uint tid : SV_GroupIndex)
{
    const uint i = (group.y * groupsX + group.x) * 256 + tid;
    if (i >= total) return;
    const uint x = i % outDims.w;
    uint t = i / outDims.w;
    const uint y = t % outDims.z;
    t /= outDims.z;
    const uint c = t % outDims.y;
    const uint n = t / outDims.y;
    const uint o = outOffset + n * outStrides.x + c * outStrides.y + y * outStrides.z + x * outStrides.w;
    if (code >= 10) {
        const uint bs = blocksize, i0 = y % bs, j0 = x % bs;
        const uint src = code == 10 ? (c * bs + i0) * bs + j0 : (i0 * bs + j0) * outDims.y + c;
        storeAt(outSpace, o, loadAt(aSpace, aOffset + n * aStrides.x + src * aStrides.y + (y / bs) * aStrides.z + (x / bs) * aStrides.w));
        return;
    }
    const float va = loadAt(aSpace, aOffset + n * aStrides.x + c * aStrides.y + y * aStrides.z + x * aStrides.w);
    float r = va;
    if (code >= 1 && code <= 4) {
        const float vb = loadAt(bSpace, bOffset + n * bStrides.x + c * bStrides.y + y * bStrides.z + x * bStrides.w);
        r = code == 1 ? va + vb : code == 2 ? va - vb : code == 3 ? va * vb : va / vb;
    }
    else if (code == 5) r = -va;
    else if (code == 6) r = 1.0 / va;
    else if (code == 7) r = 1.0 / (1.0 + exp(-va));
    else if (code == 8) r = va >= 0.0 ? va : va * alpha;
    else if (code == 9) r = max(va, 0.0);
    storeAt(outSpace, o, r);
}
