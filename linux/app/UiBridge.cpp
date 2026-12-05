#include "app/UiBridge.h"

#include <QDBusInterface>
#include <QDBusReply>
#include "engine/LutLibrary.h"

#include "app/Exporter.h"
#include "app/PlaybackEngine.h"
#include "media/V4l2Capture.h"
#include "app/SettingsStore.h"
#include "common/Log.h"
#include "engine/EffectChain.h"

#include <QDir>
#include <QGuiApplication>
#include <QStandardPaths>
#include <QQuickWindow>

#include <algorithm>
#include <filesystem>
#include <format>
#include <functional>
#include <map>

namespace veyra::lnx::app {
namespace {
constexpr const char* kComponent = "ui";

using veyra::engine::AntiAliasMethod;
using veyra::engine::AntiAliasTemporal;
using veyra::engine::ColorSettings;

// Effect fields reachable from QML, by key. Each entry reads and writes one
// value of EffectSettings; range checks stay in EffectSettings::validate().
struct Field {
    std::function<QVariant(const engine::EffectSettings&)> get;
    std::function<void(engine::EffectSettings&, const QVariant&)> set;
};

Field colorField(float ColorSettings::*member)
{
    return {[member](const engine::EffectSettings& s) { return QVariant(double(s.color.*member)); },
        [member](engine::EffectSettings& s, const QVariant& v) { s.color.*member = v.toFloat(); }};
}

const std::map<QString, Field>& fields()
{
    static const std::map<QString, Field> table = [] {
        std::map<QString, Field> t;
        t["denoise.enabled"] = {[](const auto& s) { return QVariant(s.denoiseEnabled); },
            [](auto& s, const QVariant& v) { s.denoiseEnabled = v.toBool(); }};
        t["denoise.luma"] = {[](const auto& s) { return QVariant(double(s.denoise.luma)); },
            [](auto& s, const QVariant& v) { s.denoise.luma = v.toFloat(); }};
        t["denoise.chroma"] = {[](const auto& s) { return QVariant(double(s.denoise.chroma)); },
            [](auto& s, const QVariant& v) { s.denoise.chroma = v.toFloat(); }};
        t["color.enabled"] = {[](const auto& s) { return QVariant(s.color.enabled); },
            [](auto& s, const QVariant& v) { s.color.enabled = v.toBool(); }};
        t["color.temperature"] = colorField(&ColorSettings::temperature);
        t["color.tint"] = colorField(&ColorSettings::tint);
        t["color.exposure"] = colorField(&ColorSettings::exposure);
        t["color.contrast"] = colorField(&ColorSettings::contrast);
        t["color.highlights"] = colorField(&ColorSettings::highlights);
        t["color.shadows"] = colorField(&ColorSettings::shadows);
        t["color.whites"] = colorField(&ColorSettings::whites);
        t["color.blacks"] = colorField(&ColorSettings::blacks);
        t["color.texture"] = colorField(&ColorSettings::texture);
        t["color.clarity"] = colorField(&ColorSettings::clarity);
        t["color.dehaze"] = colorField(&ColorSettings::dehaze);
        t["color.vibrance"] = colorField(&ColorSettings::vibrance);
        t["color.saturation"] = colorField(&ColorSettings::saturation);
        const auto beautyFloat = [](float veyra::engine::BeautySettings::*member) {
            return Field{[member](const engine::EffectSettings& s) { return QVariant(double(s.beauty.*member)); },
                [member](engine::EffectSettings& s, const QVariant& v) { s.beauty.*member = v.toFloat(); }};
        };
        const auto beautyBool = [](bool veyra::engine::BeautySettings::*member) {
            return Field{[member](const engine::EffectSettings& s) { return QVariant(s.beauty.*member); },
                [member](engine::EffectSettings& s, const QVariant& v) { s.beauty.*member = v.toBool(); }};
        };
        t["beauty.enabled"] = beautyBool(&veyra::engine::BeautySettings::enabled);
        t["beauty.restore"] = beautyBool(&veyra::engine::BeautySettings::restore);
        t["beauty.smooth"] = beautyBool(&veyra::engine::BeautySettings::smooth);
        t["beauty.showMask"] = beautyBool(&veyra::engine::BeautySettings::showMask);
        t["beauty.restoreStrength"] = beautyFloat(&veyra::engine::BeautySettings::restoreStrength);
        t["beauty.smoothAmount"] = beautyFloat(&veyra::engine::BeautySettings::smoothAmount);
        t["beauty.radius"] = beautyFloat(&veyra::engine::BeautySettings::radius);
        t["beauty.detail"] = beautyFloat(&veyra::engine::BeautySettings::detail);
        t["beauty.texture"] = beautyFloat(&veyra::engine::BeautySettings::texture);
        t["beauty.brighten"] = beautyFloat(&veyra::engine::BeautySettings::brighten);
        // 0 faces only, 1 every skin-coloured pixel
        t["beauty.scope"] = {[](const auto& s) { return QVariant(int(s.beauty.scope)); },
            [](auto& s, const QVariant& v) { s.beauty.scope = veyra::engine::BeautyScope(std::clamp(v.toInt(), 0, 1)); }};
        // 0 performance (320 px), 1 balanced (512 px), 2 fine (640 px)
        t["beauty.quality"] = {[](const auto& s) { return QVariant(int(s.beautyDetection.quality)); },
            [](auto& s, const QVariant& v) { s.beautyDetection.quality = uint8_t(std::clamp(v.toInt(), 0, 2)); }};
        t["color.lut"] = {[](const auto& s) { return QVariant(QString::fromStdWString(s.color.lutNameString())); },
            [](auto& s, const QVariant& v) {
                const auto name = v.toString().toStdWString();
                if (name.empty()) s.color.clearLut();
                else s.color.setLutName(name);
            }};
        t["color.lutStrength"] = colorField(&ColorSettings::lutStrength);
        t["color.lutInputSpace"] = {[](const auto& s) { return QVariant(s.color.lutInputSpace); },
            [](auto& s, const QVariant& v) { s.color.lutInputSpace = v.toInt(); }};
        // 0 off, 1 FXAA, 2 SMAA, 3 MLAA
        t["aa.method"] = {[](const auto& s) {
                              return QVariant(!s.antiAlias.enabled ? 0 : s.antiAlias.method == AntiAliasMethod::Fxaa ? 1
                                                                       : s.antiAlias.method == AntiAliasMethod::Smaa ? 2 : 3);
                          },
            [](auto& s, const QVariant& v) {
                const int m = v.toInt();
                s.antiAlias.enabled = m != 0;
                if (m == 1) { s.antiAlias.method = AntiAliasMethod::Fxaa; s.antiAlias.quality = std::min<uint8_t>(s.antiAlias.quality, 2); }
                if (m == 2) s.antiAlias.method = AntiAliasMethod::Smaa;
                if (m == 3) { s.antiAlias.method = AntiAliasMethod::Mlaa; s.antiAlias.quality = 0; }
                if (m != 2) s.antiAlias.temporal = AntiAliasTemporal::Off;
            }};
        t["aa.quality"] = {[](const auto& s) { return QVariant(int(s.antiAlias.quality)); },
            [](auto& s, const QVariant& v) { s.antiAlias.quality = uint8_t(v.toInt()); }};
        t["aa.temporal"] = {[](const auto& s) { return QVariant(int(s.antiAlias.temporal)); },
            [](auto& s, const QVariant& v) { s.antiAlias.temporal = AntiAliasTemporal(v.toInt()); }};
        t["aa.mlaaThreshold"] = {[](const auto& s) { return QVariant(double(s.antiAlias.mlaaThreshold)); },
            [](auto& s, const QVariant& v) { s.antiAlias.mlaaThreshold = v.toFloat(); }};
        t["aa.mlaaStrength"] = {[](const auto& s) { return QVariant(double(s.antiAlias.mlaaStrength)); },
            [](auto& s, const QVariant& v) { s.antiAlias.mlaaStrength = v.toFloat(); }};
        t["nis.enabled"] = {[](const auto& s) { return QVariant(s.upscaler == engine::Upscaler::Nis); },
            [](auto& s, const QVariant& v) { s.upscaler = v.toBool() ? engine::Upscaler::Nis : engine::Upscaler::Bilinear; }};
        t["nis.sharpness"] = {[](const auto& s) { return QVariant(double(s.nisSharpness)); },
            [](auto& s, const QVariant& v) { s.nisSharpness = v.toFloat(); }};
        return t;
    }();
    return table;
}
} // namespace

UiBridge::UiBridge(PlaybackEngine& engine, bool persist, QObject* parent) : QObject(parent), player_(engine), persist_(persist)
{
    status_.setInterval(250);
    connect(&status_, &QTimer::timeout, this, [this] {
        emit statusChanged();
        updateInhibit();
    });
    status_.start();
    hide_.setSingleShot(true);
    hide_.setInterval(2500);
    connect(&hide_, &QTimer::timeout, this, [this] {
        if (!hovering_ && !panelOpen_ && player_.hasMedia() && !player_.paused() && !player_.ended()) setControlsVisible(false);
    });
    player_.mediaChanged = [this] {
        emit mediaChanged();
        pointerActivity();
    };
}

UiBridge::~UiBridge()
{
    exportCancel_ = true;
    if (exportThread_.joinable()) exportThread_.join();
    // The engine outlives the bridge: drop every path back into it.
    player_.mediaChanged = nullptr;
    player_.effectsChanged = nullptr;
    player_.fullscreenToggleRequested = nullptr;
    player_.quitRequested = nullptr;
}

void UiBridge::setWindow(QQuickWindow* window)
{
    window_ = window;
    connect(window, &QWindow::visibilityChanged, this, [this] { emit statusChanged(); });
    player_.fullscreenToggleRequested = [this] { toggleFullscreen(); };
    player_.quitRequested = [this] { quit(); };
    player_.effectsChanged = [this](const engine::EffectSettings&) { effectsEdited(); };
    hide_.start();
}

void UiBridge::exportTo(const QUrl& url)
{
    if (exporting_ || !player_.hasMedia()) return;
    if (exportThread_.joinable()) exportThread_.join();
    ExportOptions e;
    e.input = player_.mediaPath();
    e.output = (url.isLocalFile() ? url.toLocalFile() : url.toString()).toStdString();
    e.shaderDir = shaderDir_;
    e.effects = player_.effects();
    e.fgMultiplier = player_.frameGeneration();
    e.fgScale = player_.frameGenerationScale() > 0 ? player_.frameGenerationScale() : 1.0f;
    e.fgEdgeRepair = loadFgSettings().edgeRepair;
    exportCancel_ = false;
    e.cancel = &exportCancel_;
    // Progress arrives on the export thread; hop to the GUI thread.
    e.progress = [this](double fraction, double fps) {
        QMetaObject::invokeMethod(this, [this, fraction, fps] {
            exportProgress_ = fraction;
            exportStatus_ = QString("%1% · %2 fps").arg(int(fraction * 100)).arg(fps, 0, 'f', 1);
            emit exportChanged();
        }, Qt::QueuedConnection);
    };
    exporting_ = true;
    exportProgress_ = 0;
    exportStatus_ = tr("Starting export…");
    emit exportChanged();
    log::info(kComponent, "export -> " + e.output + " effects: " + engine::describeEffects(e.effects));
    exportThread_ = std::thread([this, e] {
        std::string error;
        const bool ok = runExport(e, error);
        const QString name = QString::fromStdString(std::filesystem::path(e.output).filename().string());
        QMetaObject::invokeMethod(this, [this, ok, error, name] {
            exporting_ = false;
            exportStatus_ = ok ? tr("Exported %1").arg(name) : tr("Export failed: %1").arg(QString::fromStdString(error));
            emit exportChanged();
        }, Qt::QueuedConnection);
    });
}

QVariantList UiBridge::captureDevices() const
{
    QVariantList list;
    for (const auto& d : media::listV4l2Devices()) {
        QVariantMap m;
        m["path"] = QString::fromStdString(d.path);
        m["label"] = QString::fromStdString(d.card + "  (" + d.path + ")");
        m["formats"] = QString::fromStdString([&] { std::string s; for (auto& f : d.formats) s += (s.empty() ? "" : ", ") + f; return s; }());
        list.push_back(m);
    }
    return list;
}

void UiBridge::openCapture(const QString& path)
{
    openUrl(QUrl(path));
}

void UiBridge::cancelExport()
{
    exportCancel_ = true;
}

void UiBridge::quit()
{
    if (window_) window_->close();
    QGuiApplication::quit();
}

void UiBridge::setControlsVisible(bool visible)
{
    if (visible == controlsVisible_) return;
    controlsVisible_ = visible;
    emit layoutChanged();
}

void UiBridge::setPanelOpen(bool open)
{
    if (open == panelOpen_) return;
    panelOpen_ = open;
    emit layoutChanged();
}

void UiBridge::pointerActivity()
{
    setControlsVisible(true);
    hide_.start();
}

void UiBridge::activity() { pointerActivity(); }

void UiBridge::hoverControls(bool inside)
{
    hovering_ = inside;
    pointerActivity();
}

bool UiBridge::hasMedia() const { return player_.hasMedia(); }

QString UiBridge::title() const
{
    return player_.hasMedia() ? QString::fromStdString(std::filesystem::path(player_.mediaPath()).filename().string())
                              : QString();
}

QString UiBridge::mediaInfo() const { return QString::fromStdString(player_.mediaDescription()); }
double UiBridge::duration() const { return player_.duration(); }
double UiBridge::position() const { return player_.position(); }
void UiBridge::updateInhibit()
{
    const bool want = player_.hasMedia() && !player_.paused() && !player_.ended();
    if (want == (inhibitCookie_ != 0)) return;
    // No screen saver service, or it refused: retry every 30 s, not every status tick (each try
    // is a blocking D-Bus round trip on the GUI thread).
    const auto now = std::chrono::steady_clock::now();
    if (want && now < inhibitRetry_) return;
    QDBusInterface saver(QStringLiteral("org.freedesktop.ScreenSaver"), QStringLiteral("/org/freedesktop/ScreenSaver"),
        QStringLiteral("org.freedesktop.ScreenSaver"));
    if (!saver.isValid()) {
        if (want) inhibitRetry_ = now + std::chrono::seconds(30);
        else inhibitCookie_ = 0;   // the service went away: its inhibition went with it
        return;
    }
    if (want) {
        const QDBusReply<uint> reply = saver.call(QStringLiteral("Inhibit"), QStringLiteral("Veyra"), QStringLiteral("Playing video"));
        if (reply.isValid() && reply.value()) {
            inhibitCookie_ = reply.value();
            log::info(kComponent, "screen saver inhibited while playing");
        } else {
            inhibitRetry_ = now + std::chrono::seconds(30);   // refused: not again at every tick
        }
    } else {
        saver.call(QStringLiteral("UnInhibit"), inhibitCookie_);
        inhibitCookie_ = 0;
    }
}

bool UiBridge::paused() const { return player_.paused(); }

bool UiBridge::live() const { return player_.isLive(); }
double UiBridge::volume() const { return player_.volume(); }
bool UiBridge::muted() const { return player_.muted(); }
bool UiBridge::fullscreen() const { return window_ && window_->visibility() == QWindow::FullScreen; }
QString UiBridge::stats() const { return QString::fromStdString(player_.statsLine()); }
QString UiBridge::version() const { return QString(VEYRA_DISPLAY_VERSION); }

QString UiBridge::effectChain() const
{
    return QString::fromStdString(engine::describeEffects(player_.effects()));
}

void UiBridge::togglePause()
{
    player_.setPaused(!player_.paused());
    emit statusChanged();
}

void UiBridge::seek(double seconds)
{
    player_.seekTo(seconds);
    emit statusChanged();
}

void UiBridge::setVolume(double volume)
{
    player_.setVolume(float(volume));
    emit statusChanged();
}

void UiBridge::toggleMute()
{
    player_.setMuted(!player_.muted());
    emit statusChanged();
}

void UiBridge::toggleFullscreen()
{
    if (!window_) return;
    if (window_->visibility() == QWindow::FullScreen) window_->showNormal();
    else window_->showFullScreen();
    emit statusChanged();
}

void UiBridge::openUrl(const QUrl& url)
{
    const QString path = url.isLocalFile() ? url.toLocalFile() : url.toString();
    std::string error;
    if (!player_.openMedia(path.toStdString(), error)) {
        log::error(kComponent, "open failed: " + error);
        emit openFailed(QString::fromStdString(error));
    }
    emit mediaChanged();
    emit statusChanged();
}

bool UiBridge::key(int key)
{
    if (key == Qt::Key_R) {
        toggleRecording();
        return true;
    }
    if (key == Qt::Key_V) {
        toggleVirtualCamera();
        return true;
    }
    if (key == Qt::Key_G) { // frame generation off -> 2X -> 3X, stored like the panel's choice
        setEffect("fg.mode", (effect("fg.mode").toInt() + 1) % 3);
        return true;
    }
    if (key == Qt::Key_Escape) {
        if (fullscreen()) toggleFullscreen();
        else quit();
        return true;
    }
    // Effect keys report their edit through player_.effectsChanged (saved once there).
    const bool handled = player_.handleKey(key);
    emit statusChanged();
    return handled;
}

QString UiBridge::frameGenerationStatus() const { return QString::fromStdString(player_.frameGenerationStatus()); }

QVariant UiBridge::effect(const QString& key) const
{
    // Frame generation lives outside the effect settings (it is not part of the chain).
    if (key == "fg.mode") return int(player_.frameGeneration()) - 1;   // 0 off, 1 2X, 2 3X
    if (key == "fg.scale") {
        const float s = player_.frameGenerationScale();
        return s == 1.0f ? 1 : s == 0.5f ? 2 : s == 0.25f ? 3 : 0;      // 0 automatic
    }
    const auto it = fields().find(key);
    if (it == fields().end()) {
        log::warn(kComponent, "unknown effect key " + key.toStdString());
        return {};
    }
    return it->second.get(player_.effects());
}

bool UiBridge::setEffect(const QString& key, const QVariant& value)
{
    if (key == "fg.mode" || key == "fg.scale") {
        bool ok = true;
        if (key == "fg.mode") {
            std::string error;
            ok = player_.setFrameGeneration(uint32_t(std::clamp(value.toInt(), 0, 2) + 1), error);
            if (!ok) log::warn(kComponent, "frame generation: " + error);
        } else {
            const float scales[4] = {0.0f, 1.0f, 0.5f, 0.25f};
            player_.setFrameGenerationScale(scales[std::clamp(value.toInt(), 0, 3)]);
        }
        ++revision_;
        if (persist_) saveFgSettings({player_.frameGeneration(), player_.frameGenerationScale()});
        emit effectsChanged();
        emit statusChanged();
        return ok;
    }
    const auto it = fields().find(key);
    if (it == fields().end()) return false;
    auto settings = player_.effects();
    it->second.set(settings, value);
    if (settings == player_.effects()) return true;
    if (!player_.setEffects(settings)) {
        emit effectsChanged(); // snap the control back to the accepted value
        return false;
    }
    effectsEdited();
    return true;
}

void UiBridge::resetColor()
{
    auto settings = player_.effects();
    const bool enabled = settings.color.enabled;
    settings.color = {};
    settings.color.enabled = enabled;
    apply(settings);
}

void UiBridge::resetAll() { apply({}); }

bool UiBridge::recording() const { return player_.recording(); }

QString UiBridge::recordingDirectory() const
{
    QString base = QStandardPaths::writableLocation(QStandardPaths::MoviesLocation);
    if (base.isEmpty()) base = QDir::homePath();
    return QDir(base).filePath("Veyra");
}

void UiBridge::toggleRecording()
{
    if (player_.recording()) {
        player_.stopRecording();
    } else {
        RecordingOptions options;
        options.directory = recordingDirectory().toStdString();
        std::string error;
        if (!player_.startRecording(options, error)) log::error(kComponent, "recording: " + error);
    }
    emit statusChanged();
}

QString UiBridge::recordingStatus() const
{
    const auto s = player_.recordingStatus();
    const QString file = QString::fromStdString(std::filesystem::path(s.path).filename().string());
    if (s.failed) return tr("Recording failed: %1").arg(QString::fromStdString(s.error));
    if (s.active) {
        const int t = int(s.seconds);
        QString text = tr("REC %1:%2  %3").arg(t / 60).arg(t % 60, 2, 10, QChar('0')).arg(file);
        if (s.dropped) text += tr("  (%1 skipped)").arg(s.dropped);
        return text;
    }
    if (s.finishing) return tr("Finishing %1…").arg(file);
    if (!s.path.empty()) return tr("Saved %1 (%2 frames)").arg(file).arg(s.frames);
    return {};
}

bool UiBridge::virtualCamera() const { return player_.virtualCameraActive(); }

void UiBridge::toggleVirtualCamera()
{
    cameraError_.clear();
    if (player_.virtualCameraActive()) {
        player_.stopVirtualCamera();
    } else {
        std::string error;
        if (!player_.startVirtualCamera({}, error)) {
            log::error(kComponent, "virtual camera: " + error);
            cameraError_ = QString::fromStdString(error);
        }
    }
    emit statusChanged();
}

QString UiBridge::beautyStatus() const
{
    const auto& notice = player_.beautyNotice();
    if (!player_.effects().beauty.enabled) return notice.empty() ? QString() : QString::fromStdString(notice);
    QString text = tr("%n face(s) tracked", "", int(player_.beautyFaceCount()));
    if (!notice.empty()) text += " · " + QString::fromStdString(notice);
    return text;
}

QString UiBridge::virtualCameraStatus() const
{
    if (!cameraError_.isEmpty()) return cameraError_;
    const auto s = player_.virtualCameraStatus();
    if (s.failed) return tr("Virtual camera stopped: %1").arg(QString::fromStdString(s.error));
    if (s.active)
        return s.width ? tr("On: %1, %2×%3, %4 frames").arg(QString::fromStdString(s.device)).arg(s.width).arg(s.height).arg(s.frames)
                       : tr("On: %1, waiting for a picture").arg(QString::fromStdString(s.device));
    return tr("Off. Needs the v4l2loopback module (sudo modprobe v4l2loopback exclusive_caps=1).");
}

QStringList UiBridge::luts() const
{
    QStringList out;
    for (const auto& name : engine::lutStore().list()) out << QString::fromStdWString(name);
    return out;
}

QString UiBridge::importLut(const QUrl& url)
{
    const QString path = url.isLocalFile() ? url.toLocalFile() : url.toString();
    std::wstring name;
    std::string error;
    if (!engine::lutStore().importFile(std::filesystem::path(path.toStdString()), name, error)) {
        log::warn("ui", "LUT import failed: " + error);
        return QString::fromStdString(error);
    }
    auto settings = player_.effects();
    settings.color.enabled = true;
    settings.color.setLutName(name);
    player_.reloadLut();
    apply(settings);
    return {};
}

void UiBridge::apply(const engine::EffectSettings& settings)
{
    if (player_.setEffects(settings)) effectsEdited();
}

void UiBridge::effectsEdited()
{
    ++revision_;
    if (persist_) saveEffectSettings(player_.effects());
    emit effectsChanged();
}

} // namespace veyra::lnx::app
