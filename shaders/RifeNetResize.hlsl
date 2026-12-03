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
    // Folded flow-grid GridSample (parts in space 4): its source operand, flow and settings.
    uint4 warpInfo[4];      // like segInfo, for the warp source
    uint4 warpStrides[4];
    uint4 warpDims;         // N, C, H, W of the warp source
    uint4 flowStrides;      // flow view [N, 2, H, W]
    uint flowOffset;
    uint flowSpace;
    uint warpAlign;
    uint warpBorder;
    float warpScaleX;
    float warpScaleY;
    uint pad2, pad3;
    // Folded upsampling Resize (parts in space 5): its low-resolution source and scales.
    uint4 upInfo[4];
    uint4 upStrides[4];
    uint4 upDims;           // N, C, H, W of the low-resolution source
    float upScaleX;
    float upScaleY;
    uint pad4, pad5;
};

#define RIFE_UPSAMPLE 5

// Channel c of the folded upsample at full-resolution pixel (py, px): half_pixel bilinear.
float upValue(uint c, uint py, uint px)
{
    uint s = 0;
    while (s + 1 < 4 && c >= upInfo[s].z) ++s;
    const uint base = upInfo[s].x + (c - upInfo[s].y) * upStrides[s].y;
    const uint sy = upStrides[s].z, sx = upStrides[s].w, space = upInfo[s].w;
    const float fy0 = clamp((float(py) + 0.5) / upScaleY - 0.5, 0.0, float(upDims.z - 1));
    const float fx0 = clamp((float(px) + 0.5) / upScaleX - 0.5, 0.0, float(upDims.w - 1));
    const uint y0 = uint(fy0), x0 = uint(fx0);
    const uint y1 = min(y0 + 1, upDims.z - 1), x1 = min(x0 + 1, upDims.w - 1);
    const float fy = fy0 - float(y0), fx = fx0 - float(x0);
    const float top = lerp(loadAt(space, base + y0 * sy + x0 * sx), loadAt(space, base + y0 * sy + x1 * sx), fx);
    const float bot = lerp(loadAt(space, base + y1 * sy + x0 * sx), loadAt(space, base + y1 * sy + x1 * sx), fx);
    return lerp(top, bot, fy);
}

#define RIFE_WARP 4

// One GridSample tap of the folded warp at grid pixel (gy, gx) of batch n: four source
// coordinates and their weights (zero for taps outside the picture with zeros padding).
void warpTap(uint n, uint gy, uint gx, out uint4 xs, out uint4 ys, out float4 k)
{
    const uint f = flowOffset + n * flowStrides.x + gy * flowStrides.z + gx * flowStrides.w;
    const float gw = float(inDims.w), gh = float(inDims.z);   // grid size = the resize input size
    const float bx = warpAlign != 0 ? (gw > 1 ? -1.0 + 2.0 * float(gx) / (gw - 1.0) : 0.0) : (2.0 * float(gx) + 1.0) / gw - 1.0;
    const float by = warpAlign != 0 ? (gh > 1 ? -1.0 + 2.0 * float(gy) / (gh - 1.0) : 0.0) : (2.0 * float(gy) + 1.0) / gh - 1.0;
    const float gxv = bx + loadAt(flowSpace, f) * warpScaleX, gyv = by + loadAt(flowSpace, f + flowStrides.y) * warpScaleY;
    const float w = float(warpDims.w), h = float(warpDims.z);
    float sx = warpAlign != 0 ? (gxv + 1.0) * 0.5 * (w - 1.0) : ((gxv + 1.0) * w - 1.0) * 0.5;
    float sy = warpAlign != 0 ? (gyv + 1.0) * 0.5 * (h - 1.0) : ((gyv + 1.0) * h - 1.0) * 0.5;
    if (warpBorder != 0) { sx = clamp(sx, 0.0, w - 1.0); sy = clamp(sy, 0.0, h - 1.0); }
    const float fx0 = floor(sx), fy0 = floor(sy);
    const int x0 = int(fx0), y0 = int(fy0);
    const float fx = sx - fx0, fy = sy - fy0;
    const bool c0 = x0 >= 0 && x0 < int(warpDims.w), c1 = x0 + 1 >= 0 && x0 + 1 < int(warpDims.w);
    const bool r0 = y0 >= 0 && y0 < int(warpDims.z), r1 = y0 + 1 >= 0 && y0 + 1 < int(warpDims.z);
    const uint xa = uint(clamp(x0, 0, int(warpDims.w) - 1)), xb = uint(clamp(x0 + 1, 0, int(warpDims.w) - 1));
    const uint ya = uint(clamp(y0, 0, int(warpDims.z) - 1)), yb = uint(clamp(y0 + 1, 0, int(warpDims.z) - 1));
    xs = uint4(xa, xb, xa, xb);
    ys = uint4(ya, ya, yb, yb);
    k = float4(r0 && c0 ? (1 - fx) * (1 - fy) : 0.0, r0 && c1 ? fx * (1 - fy) : 0.0, r1 && c0 ? (1 - fx) * fy : 0.0, r1 && c1 ? fx * fy : 0.0);
}

// Warp source channel c of batch n at the four coordinates, weighted.
float warpValue(uint n, uint c, uint4 xs, uint4 ys, float4 k)
{
    uint s = 0;
    while (s + 1 < 4 && c >= warpInfo[s].z) ++s;
    const uint base = warpInfo[s].x + n * warpStrides[s].x + (c - warpInfo[s].y) * warpStrides[s].y;
    const uint sy = warpStrides[s].z, sx = warpStrides[s].w, space = warpInfo[s].w;
    float v = 0.0;
    [unroll] for (uint t = 0; t < 4; ++t)
        if (k[t] != 0.0) v += k[t] * loadAt(space, base + ys[t] * sy + xs[t] * sx);
    return v;
}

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
        if (space == RIFE_UPSAMPLE) {
            const uint uc = segInfo[seg].x;
            for (uint ch = segInfo[seg].y; ch < segInfo[seg].z; ++ch, o += plane) {
                const uint c = uc + (ch - segInfo[seg].y);
                storeAt(outSpace, o, w00 * upValue(c, y0, x0) + w01 * upValue(c, y0, x1) + w10 * upValue(c, y1, x0) + w11 * upValue(c, y1, x1));
            }
            continue;
        }
        if (space == RIFE_WARP) {
            // The four resize taps, each a warp of the source at that grid pixel.
            const uint wn = segInfo[seg].x >> 16, wc = segInfo[seg].x & 0xffff;
            uint4 xs[4], ys[4];
            float4 k[4];
            warpTap(wn, y0, x0, xs[0], ys[0], k[0]);
            warpTap(wn, y0, x1, xs[1], ys[1], k[1]);
            warpTap(wn, y1, x0, xs[2], ys[2], k[2]);
            warpTap(wn, y1, x1, xs[3], ys[3], k[3]);
            for (uint ch = segInfo[seg].y; ch < segInfo[seg].z; ++ch, o += plane) {
                const uint c = wc + (ch - segInfo[seg].y);
                const float v = w00 * warpValue(wn, c, xs[0], ys[0], k[0]) + w01 * warpValue(wn, c, xs[1], ys[1], k[1]) +
                                w10 * warpValue(wn, c, xs[2], ys[2], k[2]) + w11 * warpValue(wn, c, xs[3], ys[3], k[3]);
                storeAt(outSpace, o, v);
            }
            continue;
        }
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
