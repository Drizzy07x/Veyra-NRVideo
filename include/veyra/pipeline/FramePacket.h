#pragma once

// Pipeline FramePacket - the product-grade frame contract (Playbook R2).
// Fixes over the veyra::core draft: exact rational timestamps that can express
// negative and unknown PTS, full color description with assumed flags, ten
// frame event flags, and GPU textures that carry their own lifetime contract
// (owner slot, expected state, ready fence value, extent, format).
#include <cstdint>
#include <d3d12.h>

#include "veyra/pipeline/FrameDescription.h"
#include <dxgiformat.h>

struct AVFrame;   // Custom (P5): FFmpeg frame, borrowed for the EL; not owned here

namespace veyra::pipeline {

// GPU texture with an explicit lifetime contract. The packet never owns the
// resource; it names who owns the transition (command slot), the state the
// content is in, and the fence value after which it is safe to consume.
struct GpuTextureHandle {
    ID3D12Resource* resource = nullptr;
    D3D12_RESOURCE_STATES expectedState = D3D12_RESOURCE_STATE_COMMON;
    uint32_t ownerSlot = 0;           // command slot responsible for writes/transitions
    uint64_t readyFenceValue = 0;     // content ready at this fence value (0 = CPU/CPU-visible)
    uint32_t width = 0;
    uint32_t height = 0;
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;

    bool present() const {
        return resource != nullptr && width > 0 && height > 0
            && format != DXGI_FORMAT_UNKNOWN;
    }
};

// Decoded hardware surface for the graph ingress, filled by sources whose
// decoder owns the surface outside FFmpeg's AVFrame (today: the D3D11VA HEVC
// path, whose textures are shared to D3D12 as NT handles). The view is borrowed.
// An asynchronous source retains the texture and fence through its matching
// AVFrame. The graph issues one GPU-side queue wait on
// `waitFence`/`waitValue` and then samples the texture by texel index inside
// the visible extent, so decoder allocation padding is never read.
struct HardwareSurfaceInput {
    ID3D12Resource* texture = nullptr;
    uint32_t subresourceIndex = 0;
    ID3D12Fence* waitFence = nullptr;
    uint64_t waitValue = 0;
    uint32_t textureWidth = 0;        // includes decoder padding
    uint32_t textureHeight = 0;

    bool present() const { return texture != nullptr; }
};

// Dolby Vision per-frame brightness metadata (RPU level 1).
//
// Purely additive: `valid` stays false for every source that does not
// carry a Dolby Vision RPU, so nothing downstream changes unless a caller
// opts in. Values are normalised to 0..1 PQ (raw 12-bit / 4095), matching
// libplacebo's pl_hdr_metadata.max_pq_y / avg_pq_y.
// Dynamic brightness metadata for the current frame, whichever format supplied it.
// The curve follow only needs a peak and an average, so HDR10+ scene metadata is
// carried here as well instead of threading a second structure through the graph;
// `profile == kHdr10PlusProfile` marks the provenance, and 0 means "none".
struct DoviFrameInfo {
    bool valid=false;
    uint8_t profile=0;
    float minPq=0.0f, maxPq=0.0f, avgPq=0.0f;
};

// Sentinel for DoviFrameInfo::profile when the values came from an HDR10+
// (SMPTE ST 2094-40) SEI rather than a Dolby RPU. No Dolby profile uses 100.
inline constexpr uint8_t kHdr10PlusProfile = 100;

// Custom (P5): the decoded Dolby Vision Profile 7 enhancement layer for this
// frame, when the source produced one. Borrowed for the lifetime of the next
// read (the source keeps it alive); null for every other source and for the base
// frames that carry no EL, which the reconstruction treats as zero residual.
// (::AVFrame is declared before the namespace below; a declaration in here would
// create an unrelated veyra::pipeline::AVFrame.)

struct FramePacket {
    DoviFrameInfo dovi{};   // Dolby Vision L1; invalid unless the source carries an RPU
    const AVFrame* doviEl = nullptr; // Profile 7 enhancement layer, borrowed (see above)
    // Custom (P5): reconstruction parameters for this frame; ready only when the
    // RPU is one this path can express exactly.
    DoviP7Constants doviP7{};
    uint64_t sequence = 0;        // monotonic per source (0 reserved as invalid)
    Rational pts;
    Rational duration=Rational::unknown();
    SourceKind sourceKind = SourceKind::Unknown;
    FrameFlags flags = 0;
    ColorDescription colorInfo;
    uint64_t sourceEpoch = 1;     // ResetCoordinator epoch at frame boundary
    int64_t arrivalHost100ns = 0; // capture callback steady_clock; 0 when unavailable
    int64_t decodedHost100ns = 0; // actual remote decoder output; same local clock

    GpuTextureHandle color;       // canonical linear RGBA16F working texture
    HardwareSurfaceInput hardwareSurface; // decoded NV12/P010 surface when the
                                          // codec path does not expose it through
                                          // the AVFrame (see the struct comment)

    bool valid() const {
        return sequence > 0 && color.present() && !pts.isUnknown();
    }
};

} // namespace veyra::pipeline
