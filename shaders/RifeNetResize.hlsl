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

// One thread per output pixel, looping over the channels (the sample position is
// computed once). Dispatch: x = ceil(outW / 64), y = ceil(outH / 4), z = N.
[numthreads(64, 4, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    const uint x = id.x, y = id.y, n = id.z;
    if (x >= outW || y >= outH) return;
    const float fy0 = source(y, scaleY, inDims.z, outH), fx0 = source(x, scaleX, inDims.w, outW);
    const uint y0 = uint(fy0), x0 = uint(fx0);
    const uint y1 = min(y0 + 1, inDims.z - 1), x1 = min(x0 + 1, inDims.w - 1);
    const float fy = fy0 - float(y0), fx = fx0 - float(x0);
    const float w00 = (1 - fx) * (1 - fy), w01 = fx * (1 - fy), w10 = (1 - fx) * fy, w11 = fx * fy;
    const uint plane = outH * outW;
    uint o = outOffset + n * inDims.y * plane + y * outW + x;
    for (uint seg = 0; seg < segments; ++seg) {
        const uint space = segInfo[seg].w, sy = segStrides[seg].z, sx = segStrides[seg].w;
        const uint a = y0 * sy + x0 * sx, b = y0 * sy + x1 * sx, c = y1 * sy + x0 * sx, d = y1 * sy + x1 * sx;
        uint base = segInfo[seg].x + n * segStrides[seg].x;
        for (uint ch = segInfo[seg].y; ch < segInfo[seg].z; ++ch, base += segStrides[seg].y, o += plane) {
            float v;
            [branch] if (space == RIFE_ARENA)
                v = w00 * float(arenaIn[base + a]) + w01 * float(arenaIn[base + b]) + w10 * float(arenaIn[base + c]) + w11 * float(arenaIn[base + d]);
            else
                v = w00 * loadAt(space, base + a) + w01 * loadAt(space, base + b) + w10 * loadAt(space, base + c) + w11 * loadAt(space, base + d);
            storeAt(outSpace, o, v);
        }
    }
}
