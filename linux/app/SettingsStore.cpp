#include "app/SettingsStore.h"

#include "common/Log.h"

#include <QSettings>

#include <sstream>

namespace veyra::lnx::app {
namespace {

QSettings store()
{
    return QSettings(QSettings::IniFormat, QSettings::UserScope, "Veyra", "veyra-linux");
}

// Colour sliders the Linux panel exposes, by their ColorSettings member.
struct ColorField {
    const char* key;
    float veyra::engine::ColorSettings::*member;
};
constexpr ColorField kColorFields[] = {
    {"temperature", &veyra::engine::ColorSettings::temperature},
    {"tint", &veyra::engine::ColorSettings::tint},
    {"exposure", &veyra::engine::ColorSettings::exposure},
    {"contrast", &veyra::engine::ColorSettings::contrast},
    {"highlights", &veyra::engine::ColorSettings::highlights},
    {"shadows", &veyra::engine::ColorSettings::shadows},
    {"whites", &veyra::engine::ColorSettings::whites},
    {"blacks", &veyra::engine::ColorSettings::blacks},
    {"texture", &veyra::engine::ColorSettings::texture},
    {"clarity", &veyra::engine::ColorSettings::clarity},
    {"dehaze", &veyra::engine::ColorSettings::dehaze},
    {"vibrance", &veyra::engine::ColorSettings::vibrance},
    {"saturation", &veyra::engine::ColorSettings::saturation},
};

} // namespace

engine::EffectSettings loadEffectSettings()
{
    engine::EffectSettings s;
    QSettings q = store();
    s.denoiseEnabled = q.value("denoise/enabled", s.denoiseEnabled).toBool();
    s.denoise.luma = q.value("denoise/luma", s.denoise.luma).toFloat();
    s.denoise.chroma = q.value("denoise/chroma", s.denoise.chroma).toFloat();
    s.color.enabled = q.value("color/enabled", s.color.enabled).toBool();
    for (const auto& f : kColorFields) s.color.*f.member = q.value(QString("color/") + f.key, s.color.*f.member).toFloat();
    s.color.setLutName(q.value("color/lut", QString()).toString().toStdWString());
    s.color.lutStrength = q.value("color/lutStrength", s.color.lutStrength).toFloat();
    s.color.lutInputSpace = q.value("color/lutInputSpace", s.color.lutInputSpace).toInt();
    {
        std::istringstream beauty(q.value("beauty/settings", QString()).toString().toStdString());
        veyra::engine::BeautySettings b;
        if (veyra::engine::readBeauty(beauty, b)) s.beauty = b;
        std::istringstream detection(q.value("beauty/detection", QString()).toString().toStdString());
        veyra::engine::BeautyDetection d;
        if (veyra::engine::readBeautyDetection(detection, d)) s.beautyDetection = d;
    }
    s.antiAlias.enabled = q.value("antialias/enabled", s.antiAlias.enabled).toBool();
    s.antiAlias.method = veyra::engine::AntiAliasMethod(q.value("antialias/method", int(s.antiAlias.method)).toInt());
    s.antiAlias.quality = uint8_t(q.value("antialias/quality", s.antiAlias.quality).toInt());
    s.antiAlias.temporal = veyra::engine::AntiAliasTemporal(q.value("antialias/temporal", int(s.antiAlias.temporal)).toInt());
    s.antiAlias.mlaaThreshold = q.value("antialias/mlaaThreshold", s.antiAlias.mlaaThreshold).toFloat();
    s.antiAlias.mlaaStrength = q.value("antialias/mlaaStrength", s.antiAlias.mlaaStrength).toFloat();
    s.upscaler = engine::Upscaler(q.value("upscale/method", int(s.upscaler)).toInt());
    s.nisSharpness = q.value("upscale/nisSharpness", s.nisSharpness).toFloat();
    if (auto e = s.validate(); !e.empty()) {
        log::warn("settings", "stored effect settings invalid (" + e + "), using defaults: " + q.fileName().toStdString());
        return {};
    }
    return s;
}

void saveEffectSettings(const engine::EffectSettings& s)
{
    QSettings q = store();
    q.setValue("denoise/enabled", s.denoiseEnabled);
    q.setValue("denoise/luma", s.denoise.luma);
    q.setValue("denoise/chroma", s.denoise.chroma);
    q.setValue("color/enabled", s.color.enabled);
    for (const auto& f : kColorFields) q.setValue(QString("color/") + f.key, s.color.*f.member);
    q.setValue("color/lut", QString::fromStdWString(s.color.lutNameString()));
    q.setValue("color/lutStrength", s.color.lutStrength);
    q.setValue("color/lutInputSpace", s.color.lutInputSpace);
    {
        std::ostringstream beauty, detection;
        veyra::engine::writeBeauty(beauty, s.beauty);
        veyra::engine::writeBeautyDetection(detection, s.beautyDetection);
        q.setValue("beauty/settings", QString::fromStdString(beauty.str())); // the Windows preset block format
        q.setValue("beauty/detection", QString::fromStdString(detection.str()));
    }
    q.setValue("antialias/enabled", s.antiAlias.enabled);
    q.setValue("antialias/method", int(s.antiAlias.method));
    q.setValue("antialias/quality", int(s.antiAlias.quality));
    q.setValue("antialias/temporal", int(s.antiAlias.temporal));
    q.setValue("antialias/mlaaThreshold", s.antiAlias.mlaaThreshold);
    q.setValue("antialias/mlaaStrength", s.antiAlias.mlaaStrength);
    q.setValue("upscale/method", int(s.upscaler));
    q.setValue("upscale/nisSharpness", s.nisSharpness);
}

FgSettings loadFgSettings()
{
    QSettings q = store();
    FgSettings s;
    const uint32_t m = q.value("fg/multiplier", 1).toUInt();
    const float scale = q.value("fg/scale", 0.0).toFloat();
    s.multiplier = m == 2 || m == 3 ? m : 1;
    s.scale = scale == 1.0f || scale == 0.5f || scale == 0.25f ? scale : 0.0f;
    s.edgeRepair = q.value("fg/edgeRepair", false).toBool();
    return s;
}

void saveFgSettings(const FgSettings& s)
{
    QSettings q = store();
    q.setValue("fg/multiplier", s.multiplier);
    q.setValue("fg/scale", double(s.scale));
}

} // namespace veyra::lnx::app
