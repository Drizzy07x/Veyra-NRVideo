// SPDX-License-Identifier: GPL-3.0-only
// Linux frame generation, screen-edge repair (linux/fg/BorderGuard.cpp), ported from the
// Windows BorderGuardSplat.hlsl: content only in the earlier picture (leaving the screen)
// or only in the newer one (entering) is forward-splatted from the border strips to the
// generated time t; the fastest motion wins each target pixel (InterlockedMax on a packed key).

RWStructuredBuffer<float4> uCurTex : register(u0);    // newer picture's flow: B->A, work px + conf
RWStructuredBuffer<float4> uPrevTex : register(u1);   // earlier picture's flow: A->A_prev
RWStructuredBuffer<float4> edgeVelTex : register(u2); // [4][maxDim]: extrapolated B->A along the edges
RWByteAddressBuffer cutFlags : register(u3);          // RifeShotChange flags of the pair: cut at 0
RWByteAddressBuffer splatTex : register(u4);          // workW x workH uint

cbuffer Constants : register(b0) {
    uint workW;
    uint workH;
    uint bandOriginX;
    uint bandOriginY;
    uint bandW;
    uint bandH;
    uint bandId;     // 0=Left, 1=Right, 2=Top, 3=Bottom
    uint fullBandW;
    uint fullBandH;
    uint flags;      // bit0=prevValid, bit1=check the cut flag
    float interpT;
    uint flowW;
    uint flowH;
    uint maxDim;
    uint pad1;
    uint pad2;
};

float4 LdCur(int2 q) { return uCurTex[q.y * flowW + q.x]; }
float4 LdPrev(int2 q) { return uPrevTex[q.y * flowW + q.x]; }
float4 LdEdge(int2 q) { return edgeVelTex[q.y * maxDim + q.x]; }

static const float kConfMin = 0.5;
static const float kSpeedMin = 2.0;

bool outsideFrame(float2 pt) {
    return pt.x < -0.5 || pt.x > (float(workW) - 0.5) ||
           pt.y < -0.5 || pt.y > (float(workH) - 0.5);
}

bool inResolvedBand(uint2 iq) {
    return iq.x < fullBandW || iq.x >= (workW - fullBandW) ||
           iq.y < fullBandH || iq.y >= (workH - fullBandH);
}

int3 flowCoord(float2 wp) {
    const int2 fc = clamp(
        int2((wp + 0.5) * float2(flowW, flowH) / float2(workW, workH)),
        int2(0, 0), int2(int(flowW) - 1, int(flowH) - 1));
    return int3(fc, 0);
}

uint packEntry(float speed, uint srcBit, uint2 coord) {
    // 8-bit speed key (1..255) | 1-bit src (0=A, 1=B) | 2-bit side | 13-bit along (up to 8191) | 8-bit depth (0..255)
    const uint speedKey = clamp(uint(round(speed * 2.0)), 1u, 255u);
    uint along = 0u;
    uint depth = 0u;
    if (bandId == 0u) { along = coord.y; depth = coord.x; }
    else if (bandId == 1u) { along = coord.y; depth = (workW - 1u) - coord.x; }
    else if (bandId == 2u) { along = coord.x; depth = coord.y; }
    else { along = coord.x; depth = (workH - 1u) - coord.y; }
    return (speedKey << 24u) | ((srcBit & 1u) << 23u) | ((bandId & 3u) << 21u) |
           ((along & 0x1FFFu) << 8u) | (depth & 0xFFu);
}

[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= bandW || id.y >= bandH) return;
    if ((flags & 2u) != 0u && cutFlags.Load(0u) != 0u) return;

    const uint2 p = uint2(bandOriginX + id.x, bandOriginY + id.y);
    if (p.x >= workW || p.y >= workH) return;
    const float2 fp = float2(p);
    const int3 fc = flowCoord(fp);

    // (a) Exiting content: present only in frame A (extrapolated via uPrev = A->A_prev).
    if ((flags & 1u) != 0u) {
        const float4 prev = LdPrev((fc).xy);
        if (prev.z >= kConfMin && all(isfinite(prev.xy))) {
            float2 vel = -prev.xy;
            // Second-order spatial acceleration correction for radial zoom / forward
            // camera perspective: uPrev(p) measures velocity from p_back -> p, so when
            // speed grows outward (e.g. driving forward), extrapolate vel from p -> p_next.
            const float2 backPt = fp + prev.xy;
            if (!outsideFrame(backPt)) {
                const float2 clampedBack = clamp(round(backPt), float2(0.0, 0.0), float2(float(workW) - 1.0, float(workH) - 1.0));
                const float4 prevBack = LdPrev((flowCoord(clampedBack)).xy);
                if (prevBack.z >= kConfMin && all(isfinite(prevBack.xy))) {
                    const float2 velBack = -prevBack.xy;
                    const float2 dv = vel - velBack;
                    const float spd = length(vel);
                    if (spd > 1e-3 && dot(dv, vel) > 0.0 && length(dv) <= 0.35 * spd) {
                        vel += dv;
                    }
                }
            }
            const float speed = length(vel);
            if (speed >= kSpeedMin && outsideFrame(fp + vel)) {
                const float2 q = fp + interpT * vel;
                if (q.x >= -0.5 && q.x < float(workW) - 0.5 && q.y >= -0.5 && q.y < float(workH) - 0.5) {
                    const uint2 iq = uint2(round(q));
                    if (iq.x < workW && iq.y < workH && inResolvedBand(iq)) {
                        splatTex.InterlockedMax((iq.y * workW + iq.x) * 4u, packEntry(speed, 0u, p));
                    }
                }
            }
        }
    }

    // (b) Entering content: present only in frame B (from uCur or inner-strip extrapolated edgeVel).
    const float4 cur = LdCur((fc).xy);
    float2 velB = float2(0.0, 0.0);
    bool validB = false;
    if (cur.z >= kConfMin && all(isfinite(cur.xy))) {
        velB = -cur.xy;
        validB = true;
    } else {
        const uint edgeIdx = (bandId < 2u) ? p.y : p.x;
        const float4 ev = LdEdge(int2(edgeIdx, bandId));
        if (ev.z > 0.5 && all(isfinite(ev.xy))) {
            velB = -ev.xy;
            validB = true;
        }
    }
    if (validB) {
        const float speedB = length(velB);
        if (speedB >= kSpeedMin && outsideFrame(fp - velB)) {
            const float2 q = fp - (1.0 - interpT) * velB;
            if (q.x >= -0.5 && q.x < float(workW) - 0.5 && q.y >= -0.5 && q.y < float(workH) - 0.5) {
                const uint2 iq = uint2(round(q));
                if (iq.x < workW && iq.y < workH && inResolvedBand(iq)) {
                    splatTex.InterlockedMax((iq.y * workW + iq.x) * 4u, packEntry(speedB, 1u, p));
                }
            }
        }
    }
}
