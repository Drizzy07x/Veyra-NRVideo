// SPDX-License-Identifier: GPL-3.0-only
// RIFE on Vulkan (linux/fg/RifeVk.cpp): ONNX GridSample, bilinear, border or
// zeros padding, align_corners 0/1. The sampled tensor is an operand
// (RifeNet.hlsli). The grid is either a strided view [N, Ho, Wo, 2], or (flow
// mode) the normalised base grid + flow [N, 2, Ho, Wo] * (scaleX, scaleY),
// computed here in fp32 so the grid never round-trips through fp16.
// One thread per output pixel, looping over the channels.

#include "RifeNet.hlsli"

cbuffer Constants : register(b0)
{
    uint4 segInfo[RIFE_MAX_SEGMENTS];
    uint4 segStrides[RIFE_MAX_SEGMENTS];
    uint4 inDims;
    uint4 gridStrides;   // grid view [N, Ho, Wo, 2], or flow view [N, 2, Ho, Wo]
    uint gridOffset;
    uint gridSpace;
    uint outOffset;      // dense [N, C, outH, outW]
    uint outSpace;
    uint outH;
    uint outW;
    uint alignCorners;
    uint border;
    uint groupsX;
    uint flowGrid;
    float scaleX;
    float scaleY;
};

[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint tid : SV_GroupIndex)
{
    const uint pixel = (group.y * groupsX + group.x) * 64 + tid;
    const uint n = group.z;
    if (pixel >= outH * outW) return;
    const uint y = pixel / outW, x = pixel % outW;
    float gx, gy;
    if (flowGrid != 0) {
        const uint f = gridOffset + n * gridStrides.x + y * gridStrides.z + x * gridStrides.w;
        const float bx = alignCorners != 0 ? (outW > 1 ? -1.0 + 2.0 * float(x) / float(outW - 1) : 0.0) : (2.0 * float(x) + 1.0) / float(outW) - 1.0;
        const float by = alignCorners != 0 ? (outH > 1 ? -1.0 + 2.0 * float(y) / float(outH - 1) : 0.0) : (2.0 * float(y) + 1.0) / float(outH) - 1.0;
        gx = bx + loadAt(gridSpace, f) * scaleX;
        gy = by + loadAt(gridSpace, f + gridStrides.y) * scaleY;
    } else {
        const uint g = gridOffset + n * gridStrides.x + y * gridStrides.y + x * gridStrides.z;
        gx = loadAt(gridSpace, g);
        gy = loadAt(gridSpace, g + gridStrides.w);
    }
    const float w = float(inDims.w), h = float(inDims.z);
    float sx = alignCorners != 0 ? (gx + 1.0) * 0.5 * (w - 1.0) : ((gx + 1.0) * w - 1.0) * 0.5;
    float sy = alignCorners != 0 ? (gy + 1.0) * 0.5 * (h - 1.0) : ((gy + 1.0) * h - 1.0) * 0.5;
    if (border != 0) {
        sx = clamp(sx, 0.0, w - 1.0);
        sy = clamp(sy, 0.0, h - 1.0);
    }
    const float fx0 = floor(sx), fy0 = floor(sy);
    const int x0 = int(fx0), y0 = int(fy0);
    const float fx = sx - fx0, fy = sy - fy0;
    const bool c0 = x0 >= 0 && x0 < int(inDims.w), c1 = x0 + 1 >= 0 && x0 + 1 < int(inDims.w);
    const bool r0 = y0 >= 0 && y0 < int(inDims.z), r1 = y0 + 1 >= 0 && y0 + 1 < int(inDims.z);
    const float w00 = (1 - fx) * (1 - fy), w01 = fx * (1 - fy), w10 = (1 - fx) * fy, w11 = fx * fy;
    const uint plane = outH * outW;
    // Clamped tap coordinates; a tap outside the picture has weight zero (zeros padding)
    // or does not occur (border padding clamps the position first).
    const uint xa = uint(clamp(x0, 0, int(inDims.w) - 1)), xb = uint(clamp(x0 + 1, 0, int(inDims.w) - 1));
    const uint ya = uint(clamp(y0, 0, int(inDims.z) - 1)), yb = uint(clamp(y0 + 1, 0, int(inDims.z) - 1));
    const float k00 = r0 && c0 ? w00 : 0.0, k01 = r0 && c1 ? w01 : 0.0, k10 = r1 && c0 ? w10 : 0.0, k11 = r1 && c1 ? w11 : 0.0;
    uint o = outOffset + n * inDims.y * plane + pixel;
    for (uint seg = 0; seg < RIFE_MAX_SEGMENTS && segInfo[seg].y < segInfo[seg].z; ++seg) {
        const uint space = segInfo[seg].w, ssy = segStrides[seg].z, ssx = segStrides[seg].w;
        const uint t00 = ya * ssy + xa * ssx, t01 = ya * ssy + xb * ssx, t10 = yb * ssy + xa * ssx, t11 = yb * ssy + xb * ssx;
        uint base = segInfo[seg].x + n * segStrides[seg].x;
        for (uint ch = segInfo[seg].y; ch < segInfo[seg].z; ++ch, base += segStrides[seg].y, o += plane) {
            float v;
            [branch] if (space == RIFE_ARENA)
                v = k00 * float(arenaIn[base + t00]) + k01 * float(arenaIn[base + t01]) + k10 * float(arenaIn[base + t10]) + k11 * float(arenaIn[base + t11]);
            else
                v = k00 * loadAt(space, base + t00) + k01 * loadAt(space, base + t01) + k10 * loadAt(space, base + t10) + k11 * loadAt(space, base + t11);
            storeAt(outSpace, o, v);
        }
    }
}
