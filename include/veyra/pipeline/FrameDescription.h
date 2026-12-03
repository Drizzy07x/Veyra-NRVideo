#pragma once

// Platform-neutral part of the frame contract: exact rational timestamps, the
// full colour description and frame event flags. Split out of FramePacket.h so
// the Linux/Vulkan path shares the same definitions; FramePacket.h adds the
// D3D12 texture handles on top.
#include <cstdint>

#include "veyra/pipeline/DoviP7Constants.h"

namespace veyra::pipeline {

// Exact rational timestamp. den > 0. known=false means the container/source
// did not provide a timestamp (never fabricate one; downstream must handle).
struct Rational {
    int64_t num = 0;
    int32_t den = 1;
    bool known = true;

    static Rational unknown() { return Rational{0, 1, false}; }
    bool isUnknown() const { return !known; }
    bool isNegative() const { return known && num < 0; }
    double toDouble() const { return den == 0 ? 0.0 : static_cast<double>(num) / den; }
    // Rounded conversion to 100 ns units for logging/interop.
    int64_t to100ns() const {
        if (den == 0) { return 0; }
        return static_cast<int64_t>(static_cast<long double>(num) * 10000000.0L
            / static_cast<long double>(den) + (num >= 0 ? 0.5L : -0.5L));
    }
    bool equals(const Rational& o) const {
        if (known != o.known) { return false; }
        if (!known) { return true; }
        // Cross-multiply to avoid requiring a canonical form.
        return static_cast<long double>(num) * o.den == static_cast<long double>(o.num) * den;
    }
};

enum class SourceKind : uint8_t {
    Unknown = 0,
    File,         // FFmpeg demux/decode (player, export)
    CaptureCard,  // physical DirectShow/UVC capture
    RemotePlay,   // PS5 Remote Play stream (Chiaki transport)
    Image,        // WIC single image
    TestPattern,  // synthetic harness input
    ScreenCapture,
    Moonlight,    // Sunshine / GameStream host stream (moonlight-common-c transport)
    Xbox,         // Xbox home streaming (WebRTC, unofficial)
};

inline const char* sourceKindName(SourceKind k) {
    switch (k) {
    case SourceKind::File: return "File";
    case SourceKind::CaptureCard: return "CaptureCard";
    case SourceKind::RemotePlay: return "RemotePlay";
    case SourceKind::Image: return "Image";
    case SourceKind::TestPattern: return "TestPattern";
    case SourceKind::ScreenCapture: return "ScreenCapture";
    case SourceKind::Moonlight: return "Moonlight";
    case SourceKind::Xbox: return "Xbox";
    default: return "Unknown";
    }
}

enum class SourcePixelFormat : uint8_t {
    Unknown = 0,
    NV12,      // SDR limited 8-bit planar
    P010,      // 10-bit HDR path - V1 must fail closed, not misread as SDR
    Yuv420P,   // software decode planar
    Yuy2,      // packed capture format
    Bgra8,     // 8-bit BGRA
    Rgba16F,   // canonical linear working format
    P016,      // 16-bit capture storage; does not imply HDR transfer
    // N1 packed capture formats: the driver's bytes reach the GPU 1:1 and the
    // upload shader unpacks them (see EnhanceGraphDesc::packedInput).
    Bgr24,     // RGB24 DIB, BGR byte order
    Rgb555,    // 16-bit 5:5:5 DIB
    Rgb565,    // 16-bit 5:6:5 DIB
    Uyvy,      // UYVY 4:2:2
    Yvyu,      // YVYU 4:2:2
    V210,      // DeckLink 10-bit 4:2:2, four LE words per six pixels
    Rgb10xLE,  // DeckLink R10l: R bits 31..22, G 21..12, B 11..2
    Y210,      // packed 10-bit 4:2:2, Y0 U Y1 V in 16-bit words
    P210,      // semiplanar 10-bit 4:2:2, UV at full luma height
};
// Value carried in EnhanceGraphDesc::packedInput; 0 means "not a packed input".
constexpr uint32_t packedInputCode(SourcePixelFormat format) {
    switch (format) {
    case SourcePixelFormat::Bgr24: return 1;
    case SourcePixelFormat::Rgb555: return 2;
    case SourcePixelFormat::Rgb565: return 3;
    case SourcePixelFormat::Uyvy: return 4;
    case SourcePixelFormat::Yvyu: return 5;
    case SourcePixelFormat::V210: return 6;
    case SourcePixelFormat::Rgb10xLE: return 7;
    case SourcePixelFormat::Y210: return 8;
    default: break;
    }
    return 0;
}

enum class ColorRange : uint8_t { Unknown = 0, Limited, Full };
enum class YuvMatrix : uint8_t { Unknown = 0, BT601, BT709, BT2020NCL, BT2020CL };
enum class TransferFunction : uint8_t { Unknown = 0, SRGB, BT709, BT2020_10, Linear, PQ, HLG };
enum class ColorPrimaries : uint8_t { Unknown = 0, BT601_525, BT601_625, BT709, BT2020 };
enum class ChromaLocation : uint8_t { Unknown = 0, Left, Center, TopLeft, Top, BottomLeft, Bottom };

struct SampleAspectRatio {
    uint32_t num = 1;
    uint32_t den = 1;
};

// Dolby Vision profile 5 ("IPT-PQ-C2"): the base layer is not BT.2020 YCbCr, so
// the usual matrix/transfer tags cannot describe it and treating it as HDR10
// renders a green picture. Only the RPU states how to reach display colour, so
// the values below are carried per frame from AV_FRAME_DATA_DOVI_METADATA and
// applied by YuvToLinearRgb.hlsl before the normal PQ pipeline takes over.
// Built by include/veyra/source/DolbyVisionRpu.h, packed by DolbyVisionP5.h.
struct DolbyVisionP5 {
    // False leaves every other path byte-identical to the upstream player.
    bool active = false;
    // ycc_to_rgb: RPU matrix turning base-layer Y/Cb/Cr (chroma centred on 0.5,
    // full range) into the PQ-domain RGB that the profile-5 pipeline expects.
    float yccToRgb[9] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    // The RPU's rgb_to_lms crosstalk matrix composed with the fixed
    // Hunt-Pointer-Estevez LMS -> BT.2020 RGB matrix. Both are linear and
    // adjacent (nothing non-linear sits between them), so one matrix carries
    // the pair and the shader needs a single multiply.
    float lmsToRgb[9] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    // Per-component RPU reshaping curve, projected onto the basis
    // {1, sqrt(x), x}: curve[c][k] with x the normalised full-range code value.
    // {0,0,1} is the identity, i.e. "no reshaping".
    float curve[3][3] = {{0, 0, 1}, {0, 0, 1}, {0, 0, 1}};
};

// Full ingress color metadata. Assumed flags must be set when a value was
// derived from a documented default (SD->601, HD SDR->709) rather than the
// container; the UI surfaces these.
struct ColorDescription {
    SourcePixelFormat pixelFormat = SourcePixelFormat::Unknown;
    ColorRange range = ColorRange::Unknown;
    YuvMatrix matrix = YuvMatrix::Unknown;
    TransferFunction transfer = TransferFunction::Unknown;
    ColorPrimaries primaries = ColorPrimaries::Unknown;
    uint16_t rotationDegrees = 0;       // 0 / 90 / 180 / 270
    SampleAspectRatio sar;

    // Reference-display BT.709 intent is separate from source VUI. It selects
    // BT.1886 working decode only when reversible SDR code preservation is off.
    bool displayReferred709 = false;
    // Desktop SDR media uses a reversible sRGB working representation so
    // no-effects output retains the post-matrix RGB code values. This is a
    // display policy, not a rewrite of the source transfer metadata. Keep
    // reference-display intent separate from desktop/console passthrough.
    bool preserveSdrCodeValues = false;
    bool rangeAssumed = false;
    bool matrixAssumed = false;
    bool transferAssumed = false;
    bool primariesAssumed = false;
    // PS5 opt-in reconstruction; legacy file/capture/export sampling is unchanged.
    ChromaLocation chromaLocation = ChromaLocation::Unknown;
    bool reconstructChroma = false;
    // Static HDR metadata in cd/m2; zero means absent/unspecified. These are
    // declarations, not measured frame peaks or dynamic Dolby Vision metadata.
    float hdrMaxCllNits = 0, hdrMaxFallNits = 0, hdrMasteringPeakNits = 0;
    bool scRgb = false; // Explicit WGC FP16 linear BT.709, 1.0 = 80 nits.
    // Active only for Dolby Vision profile 5 base layers; see DolbyVisionP5.
    DolbyVisionP5 dolbyVisionP5;
    // Limited-range luma with full-range chroma: Elgato cards other than the
    // 4K60 Pro MK.2 encode HDR P010 this way (Nitlink, measured against the
    // console on the TV). Decoding that chroma as limited over-saturates it.
    bool fullRangeChroma = false;
    bool dolbyVisionP84 = false; // Declared HLG-compatible HEVC base layer.

    bool isHdrPath() const {
        return scRgb || transfer == TransferFunction::PQ || transfer == TransferFunction::HLG;
    }
};

enum class FrameFlagBits : uint32_t {
    None            = 0,
    Open            = 1u << 0,   // first frame after open/start
    Seek            = 1u << 1,
    Cut             = 1u << 2,   // detected scene cut
    Drop            = 1u << 3,   // capture mailbox dropped stale frame(s)
    Duplicate       = 1u << 4,   // repeated source frame
    Resize          = 1u << 5,   // extent change
    Discontinuity   = 1u << 6,   // PTS jump / sequence gap
    PauseResume     = 1u << 7,
    DeviceLost      = 1u << 8,
    Eos             = 1u << 9,
};
using FrameFlags = uint32_t;

constexpr bool hasFrameFlag(FrameFlags flags, FrameFlagBits bit) {
    return (flags & static_cast<uint32_t>(bit)) != 0;
}
// Any flag that invalidates temporal history (consumers must reset).
constexpr FrameFlags historyBreakingFlags() {
    return static_cast<uint32_t>(FrameFlagBits::Seek)
        | static_cast<uint32_t>(FrameFlagBits::Cut)
        | static_cast<uint32_t>(FrameFlagBits::Drop)
        | static_cast<uint32_t>(FrameFlagBits::Resize)
        | static_cast<uint32_t>(FrameFlagBits::Discontinuity)
        | static_cast<uint32_t>(FrameFlagBits::PauseResume)
        | static_cast<uint32_t>(FrameFlagBits::DeviceLost);
}
constexpr bool breaksHistory(FrameFlags flags) {
    return (flags & historyBreakingFlags()) != 0;
}

} // namespace veyra::pipeline
