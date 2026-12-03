// SPDX-License-Identifier: GPL-3.0-only
// RIFE on Vulkan (linux/fg/RifeVk.cpp): ONNX Resize, linear, half_pixel (or
// align_corners) over the last two axes, source position clamped to the
// picture like ONNX Runtime. The input is an operand (RifeNet.hlsli); the
// output is dense [N, C, outH, outW].

#include "RifeNet.hlsli"

cbuffer Constants : register(b0)
{
    uint4 segInfo[RIFE_MAX_SEGMENTS];
    uint4 segStrides[RIFE_MAX_SEGMENTS];
    uint4 inDims;
    uint outOffset;
    uint outSpace;
    uint outH;
    uint outW;
    float scaleY;        // ONNX scales (out / in)
    float scaleX;
    uint alignCorners;
    uint groupsX;
    uint total;
    uint segments;
    uint pad0, pad1;
};

float source(uint o, float scale, uint inLen, uint outLen)
{
    float s = alignCorners != 0 ? (outLen > 1 ? float(o) * float(inLen - 1) / float(outLen - 1) : 0.0)
                                : (float(o) + 0.5) / scale - 0.5;
    return clamp(s, 0.0, float(inLen - 1));
}

[numthreads(256, 1, 1)]
void main(uint3 group : SV_GroupID, uint tid : SV_GroupIndex)
{
    const uint i = (group.y * groupsX + group.x) * 256 + tid;
    if (i >= total) return;
    const uint x = i % outW;
    uint t = i / outW;
    const uint y = t % outH;
    t /= outH;
    const uint c = t % inDims.y;
    const uint n = t / inDims.y;
    uint seg = 0;
    while (seg + 1 < segments && c >= segInfo[seg].z) ++seg;
    const uint space = segInfo[seg].w, sy = segStrides[seg].z, sx = segStrides[seg].w;
    const uint base = segInfo[seg].x + n * segStrides[seg].x + (c - segInfo[seg].y) * segStrides[seg].y;
    const float fy0 = source(y, scaleY, inDims.z, outH), fx0 = source(x, scaleX, inDims.w, outW);
    const uint y0 = uint(fy0), x0 = uint(fx0);
    const uint y1 = min(y0 + 1, inDims.z - 1), x1 = min(x0 + 1, inDims.w - 1);
    const float fy = fy0 - float(y0), fx = fx0 - float(x0);
    const float top = lerp(loadAt(space, base + y0 * sy + x0 * sx), loadAt(space, base + y0 * sy + x1 * sx), fx);
    const float bot = lerp(loadAt(space, base + y1 * sy + x0 * sx), loadAt(space, base + y1 * sy + x1 * sx), fx);
    storeAt(outSpace, outOffset + i, lerp(top, bot, fy));
}
