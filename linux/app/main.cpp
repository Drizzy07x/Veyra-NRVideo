// Veyra for Linux - entry point.
//
//   veyra [options] <file|url>     play with the Vulkan pipeline
//   veyra --selftest               GPU correctness test of the YUV ingest
//   veyra --bench <file> [frames]  headless decode + GPU ingest throughput

#include "app/Exporter.h"
#include "media/V4l2Capture.h"
#include "app/PlaybackEngine.h"
#include "engine/LutLibrary.h"
#include "app/VideoView.h"
#include "app/SelfTest.h"
#include "app/Probe.h"
#include "app/SettingsStore.h"
#include "app/UiBridge.h"
#include "common/Log.h"

#include <QGuiApplication>
#include <QQmlContext>
#include <QQuickGraphicsDevice>
#include <QQuickView>
#include <QQuickWindow>
#include <QTimer>
#include <QImage>
#include <QVulkanInstance>

#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cctype>
#include <cstring>
#include <functional>
#include <memory>
#include <vector>
#include <filesystem>
#include <format>
#include <string_view>
#include <string>
#include <unistd.h>

namespace {

using namespace veyra::lnx;

void usage()
{
    std::printf(
        "Veyra %s (Linux)\n"
        "usage: veyra [options] [file|url|/dev/videoN]   (no input: open one from the window)\n"
        "       veyra --selftest\n"
        "       veyra --bench <file> [frames]\n"
        "       veyra --probe <file>           streams, packets, time span, audio level\n"
        "       veyra --list-capture             capture devices and formats (does not stream)\n"
        "       veyra <input> --export <output> [--encoder name] [--quality q] [--size WxH] [effect flags]\n\n"
        "options:\n"
        "  --fullscreen          start fullscreen (F / F11 toggles)\n"
        "  --no-vsync            present without waiting for vblank (swap interval 0; default for\n"
        "                        capture devices on Wayland, where the compositor still paces frames)\n"
        "  --vsync               always wait for vblank (FIFO), also for capture on Wayland\n"
        "  --loop                restart at the end of the stream\n"
        "  --exit-at-end         quit when the stream ends\n"
        "  --exit-after <sec>    close after a fixed wall time (smoke tests)\n"
        "  --start <sec>         start playback at this position\n"
        "  --validation          enable VK_LAYER_KHRONOS_validation\n"
        "  --log <path>          also write the log to a file\n"
        "  --                    end of options (the next argument is the input, even if it starts with -)\n"
        "  --verbose             trace-level log lines\n"
        "  --panel               start with the effects panel open (Tab toggles)\n"
        "  capture: /dev/videoN[?width=1920&height=1080&fps=60&format=nv12|yuyv|mjpeg]\n"
        "  --export <file>       render <input> with the effects into <file> (no window)\n"
        "  --encoder <name>      av1_vaapi, libsvtav1, libopenh264, libvpx-vp9, ffv1 (default: first that works)\n"
        "  --quality <q>         encoder CRF / QP (default per encoder)\n"
        "  --size <WxH>          export size (NIS scales when --nis is on, else bilinear)\n"
        "  --fg <1|2|3>          frame generation (RIFE): 2 or 3 pictures per source frame, 1 off (export and\n"
        "                        file playback; G cycles off/2X/3X while playing)\n"
        "  --fg-model <file>     RIFE model (default rife_v4.26.onnx for 2X, rife_v4.22_lite.onnx for 3X)\n"
        "  --fg-scale <1|0.5|0.25> RIFE flow scale (export default 1; playback: 0.5 above 720 lines)\n"
        "  --record <dir>        record the presented picture and sound into <dir> (R toggles)\n"
        "  --record-encoder <n>  av1_vaapi, libsvtav1, libopenh264, libvpx-vp9 (default: first that works)\n"
        "  --virtual-camera [dev] feed the presented picture to a v4l2loopback camera (V toggles)\n"
        "  --grab <png> <sec>    save the window (video + controls) after <sec> seconds (tests)\n"
        "  --no-ui               hide the on-screen controls (keyboard only)\n"
        "  --no-audio            video only\n"
        "  --volume <0-150>      initial volume in percent\n"
        "  --no-effects          start with every effect off (stored settings untouched)\n"
        "  --denoise             enable video denoise for this run\n"
        "  --aa <fxaa|smaa|smaa-t2x|mlaa>  anti-aliasing for this run\n"
        "  --nis [sharpness]     NIS upscaling to the window for this run\n"
        "  --grade <exposure>    colour grade with this exposure (stops) for this run\n"
        "  --beauty [restore]    skin smoothing (and face restore) for this run; needs the models,\n"
        "                        see docs/LINUX.md\n"
        "  --lut <file|name> [strength]  apply a .cube LUT for this run (a file is imported into\n"
        "                        $VEYRA_DATA_DIR or ~/.local/share/Veyra/luts first)\n\n"
        "keys: Space pause, Left/Right -/+5 s, Down/Up -/+60 s, F fullscreen, Esc/Q quit\n"
        "      M mute, 9/0 or -/+ volume\n"
        "      D denoise, C colour, A anti-aliasing (cycle), N NIS, [ ] NIS sharpness\n"
        "settings: ~/.config/Veyra/veyra-linux.conf\n"
        "env:  VEYRA_VK_DEVICE=<index> picks the Vulkan device, VEYRA_SHADER_DIR overrides shaders\n",
        VEYRA_DISPLAY_VERSION);
}

std::string exeDir()
{
    char buffer[4096];
    const ssize_t n = readlink("/proc/self/exe", buffer, sizeof(buffer) - 1);
    if (n <= 0) return ".";
    buffer[n] = 0;
    return std::filesystem::path(buffer).parent_path().string();
}

// VEYRA_SHADER_DIR, then the build tree, then <prefix>/share/veyra/shaders.
std::string shaderDir()
{
    namespace fs = std::filesystem;
    if (const char* env = std::getenv("VEYRA_SHADER_DIR"); env && *env) return env;
    const fs::path installed = fs::path(exeDir()) / ".." / "share" / "veyra" / "shaders";
    if (fs::exists(installed / "YuvToLinearRgb.spv")) return fs::weakly_canonical(installed).string();
    return VEYRA_BUILD_SHADER_DIR;
}

// Qt (QML errors, platform warnings) goes to the same log as everything else;
// Qt would otherwise send it to journald when stderr is not a terminal.
void qtMessage(QtMsgType type, const QMessageLogContext& context, const QString& message)
{
    const log::Level level = type == QtDebugMsg || type == QtInfoMsg ? log::Level::Info
        : type == QtWarningMsg ? log::Level::Warn : log::Level::Error;
    log::write(level, context.category && *context.category && std::string_view(context.category) != "default" ? context.category : "qt",
        message.toStdString());
}

} // namespace

int main(int argc, char** argv)
{
    app::PlayerOptions options;
    bool selftest = false, bench = false;
    uint64_t benchFrames = 600;
    std::string logPath;
    bool noEffects = false, persist = true, noUi = false, openPanel = false, vsync = true, vsyncForced = false;
    std::string grabPath, exportPath, exportEncoder, fgModel;
    uint32_t fgMultiplier = 1;
    float fgScale = 0.0f;   // 0: export 1, playback automatic
    int exportQuality = -1;
    unsigned exportW = 0, exportH = 0;
    double grabAt = 0;
    std::vector<std::function<void(engine::EffectSettings&)>> overrides;
    bool fgGiven = false, fgScaleGiven = false, endOfOptions = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        // An optional number after an option: only a whole number in range, so a file name
        // that starts with a digit (2024-trip.mkv) stays the input.
        auto optionalNumber = [&](float lo, float hi, float& out) {
            if (i + 1 >= argc) return;
            char* end = nullptr;
            const float v = std::strtof(argv[i + 1], &end);
            if (end == argv[i + 1] || *end != '\0' || !(v >= lo && v <= hi)) return;
            out = v;
            ++i;
        };
        if (endOfOptions) {
            if (options.path.empty()) options.path = a;
            else if (bench) benchFrames = std::strtoull(a.c_str(), nullptr, 10);
            continue;
        }
        if (a == "--") { endOfOptions = true; continue; }
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(64); }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") { usage(); return 0; }
        else if (a == "--version") { std::printf("%s\n", VEYRA_DISPLAY_VERSION); return 0; }
        else if (a == "--selftest") selftest = true;
        else if (a == "--list-capture") {
            const auto devices = media::listV4l2Devices();
            if (devices.empty()) std::printf("no V4L2 capture devices\n");
            for (const auto& d : devices) {
                std::printf("%s  %s [%s]\n", d.path.c_str(), d.card.c_str(), d.driver.c_str());
                for (const auto& f : d.formats) std::printf("    %s\n", f.c_str());
            }
            const auto loopbacks = app::listLoopbackDevices();
            std::printf("%s\n", loopbacks.empty() ? "no v4l2loopback (virtual camera) devices" : "virtual camera outputs:");
            for (const auto& d : loopbacks) std::printf("%s  %s\n", d.path.c_str(), d.card.c_str());
            return 0;
        }
        else if (a == "--bench") bench = true;
        else if (a == "--probe") return app::runProbe(value());
        else if (a == "--fullscreen") options.fullscreen = true;
        else if (a == "--no-vsync") { vsync = false; vsyncForced = true; }
        else if (a == "--vsync") { vsync = true; vsyncForced = true; }
        else if (a == "--loop") options.loop = true;
        else if (a == "--exit-at-end") options.exitAtEnd = true;
        else if (a == "--exit-after") options.exitAfterSeconds = std::atof(value().c_str());
        else if (a == "--start") options.startSeconds = std::atof(value().c_str());
        else if (a == "--validation") options.validation = true;
        else if (a == "--log") logPath = value();
        else if (a == "--verbose") log::setVerbose(true);
        else if (a == "--no-audio") options.audio = false;
        else if (a == "--no-ui") noUi = true;
        else if (a == "--panel") openPanel = true;
        else if (a == "--export") exportPath = value();
        else if (a == "--encoder") exportEncoder = value();
        else if (a == "--fg") {
            fgMultiplier = uint32_t(std::atoi(value().c_str()));
            if (fgMultiplier < 1 || fgMultiplier > 3) { std::fprintf(stderr, "--fg wants 1 (off), 2 or 3\n"); return 64; }
            fgGiven = true;
        }
        else if (a == "--fg-model") fgModel = value();
        else if (a == "--fg-scale") {
            fgScale = float(std::atof(value().c_str()));
            if (fgScale != 1.0f && fgScale != 0.5f && fgScale != 0.25f) { std::fprintf(stderr, "--fg-scale wants 1, 0.5 or 0.25\n"); return 64; }
            fgScaleGiven = true;
        }
        else if (a == "--quality") exportQuality = std::atoi(value().c_str());
        else if (a == "--size") {
            const std::string v = value();
            if (std::sscanf(v.c_str(), "%ux%u", &exportW, &exportH) != 2) { std::fprintf(stderr, "--size wants WxH\n"); return 64; }
        }
        else if (a == "--record") options.recordDirectory = value();
        else if (a == "--record-encoder") options.recordEncoder = value();
        else if (a == "--virtual-camera") {
            options.virtualCamera = true;
            if (i + 1 < argc && std::string_view(argv[i + 1]).rfind("/dev/", 0) == 0) options.virtualCameraDevice = argv[++i];
        }
        else if (a == "--grab") { grabPath = value(); grabAt = std::atof(value().c_str()); }
        else if (a == "--volume") options.volume = std::clamp(float(std::atof(value().c_str())) / 100.0f, 0.0f, 1.5f);
        else if (a == "--no-effects") { noEffects = true; persist = false; }
        else if (a == "--denoise") { persist = false; overrides.push_back([](engine::EffectSettings& s) { s.denoiseEnabled = true; }); }
        else if (a == "--grade") {
            const float ev = float(std::atof(value().c_str()));
            persist = false;
            overrides.push_back([ev](engine::EffectSettings& s) { s.color.enabled = true; s.color.exposure = ev; });
        }
        else if (a == "--beauty") {
            const bool restore = i + 1 < argc && std::string_view(argv[i + 1]) == "restore";
            if (restore) ++i;
            persist = false;
            overrides.push_back([restore](engine::EffectSettings& s) {
                s.beauty.enabled = true;
                s.beauty.smooth = true;
                s.beauty.restore = restore;
            });
        }
        else if (a == "--lut") {
            std::string lut = value();
            float strength = 100;
            optionalNumber(0.0f, 100.0f, strength);
            std::error_code ec;
            if (std::filesystem::is_regular_file(lut, ec)) {
                std::wstring name;
                std::string error;
                if (!engine::lutStore().importFile(lut, name, error)) {
                    std::fprintf(stderr, "--lut: %s: %s\n", lut.c_str(), error.c_str());
                    return 64;
                }
                lut = std::filesystem::path(name).string();
            }
            persist = false;
            overrides.push_back([lut, strength](engine::EffectSettings& s) {
                s.color.enabled = true;
                s.color.setLutName(std::filesystem::path(lut).wstring());
                s.color.lutStrength = strength;
            });
        }
        else if (a == "--aa") {
            using veyra::engine::AntiAliasMethod;
            const std::string m = value();
            persist = false;
            overrides.push_back([m](engine::EffectSettings& s) {
                s.antiAlias.enabled = true;
                s.antiAlias.temporal = veyra::engine::AntiAliasTemporal::Off;
                if (m == "fxaa") { s.antiAlias.method = AntiAliasMethod::Fxaa; s.antiAlias.quality = 1; }
                else if (m == "mlaa") { s.antiAlias.method = AntiAliasMethod::Mlaa; s.antiAlias.quality = 0; }
                else {
                    s.antiAlias.method = AntiAliasMethod::Smaa; s.antiAlias.quality = 2;
                    if (m == "smaa-t2x") s.antiAlias.temporal = veyra::engine::AntiAliasTemporal::T2x;
                }
            });
        }
        else if (a == "--nis") {
            float sharp = 0.25f;
            optionalNumber(0.0f, 1.0f, sharp);
            persist = false;
            overrides.push_back([sharp](engine::EffectSettings& s) { s.upscaler = engine::Upscaler::Nis; s.nisSharpness = sharp; });
        }
        else if (!a.empty() && a[0] == '-' && a != "-") { std::fprintf(stderr, "unknown option %s\n", a.c_str()); usage(); return 64; }
        else if (options.path.empty()) options.path = a;
        else if (bench) benchFrames = std::strtoull(a.c_str(), nullptr, 10);
    }
    if (!logPath.empty()) log::openFile(logPath);
    options.shaderDir = shaderDir();
    options.fgMultiplier = fgMultiplier;
    options.fgScale = fgScale;
    // Stored frame generation fills in what the command line did not give (per field, so
    // --fg-scale alone keeps the stored multiplier and --fg 1 really turns it off). FG flags,
    // like the effect flags, are for this run only: edits in it are not saved.
    if (fgGiven || fgScaleGiven) persist = false;
    options.fgEdgeRepair = app::loadFgSettings().edgeRepair;
    if (exportPath.empty() || (!fgGiven && !fgScaleGiven && persist)) {
        const auto stored = app::loadFgSettings();
        if (!fgGiven) options.fgMultiplier = stored.multiplier;
        if (!fgScaleGiven) options.fgScale = stored.scale;
    }
    log::info("app", std::string("Veyra ") + VEYRA_DISPLAY_VERSION + " linux shaders=" + options.shaderDir);

    if (selftest) return app::runSelfTest(options.shaderDir, options.validation);
    if (options.path.empty() && (bench || !exportPath.empty())) { usage(); return 64; }
    if (bench) return app::runBench(options.shaderDir, options.path, benchFrames, options.validation);
    if (!exportPath.empty()) {
        app::ExportOptions e;
        e.input = options.path;
        e.output = exportPath;
        e.encoder = exportEncoder;
        e.quality = exportQuality;
        e.width = exportW;
        e.height = exportH;
        e.shaderDir = options.shaderDir;
        e.validation = options.validation;
        e.audio = options.audio;
        e.fgEdgeRepair = options.fgEdgeRepair;
        e.fgMultiplier = fgMultiplier;   // the command line only: stored playback choices do not apply to --export
        e.fgModel = fgModel;
        e.fgScale = fgScale > 0 ? fgScale : 1.0f;
        e.effects = noEffects ? engine::EffectSettings{} : app::loadEffectSettings();
        for (auto& o : overrides) o(e.effects);
        std::string error;
        if (!app::runExport(e, error)) {
            log::error("app", "export failed: " + error);
            return 1;
        }
        return 0;
    }

    qInstallMessageHandler(qtMessage);
    // Qt Quick renders on Veyra's VkDevice and queue. The basic render loop
    // keeps all queue use on the GUI thread (see VideoView.h).
    // Forced: another loop would record on the render thread while the GUI thread changes the
    // engine, and submit to the shared queue from two threads.
    if (qgetenv("QSG_RENDER_LOOP") != "basic") qputenv("QSG_RENDER_LOOP", "basic");
    QQuickWindow::setGraphicsApi(QSGRendererInterface::Vulkan);
    QGuiApplication application(argc, argv);
    QGuiApplication::setApplicationName("Veyra");
    QGuiApplication::setApplicationVersion(VEYRA_DISPLAY_VERSION);
    QGuiApplication::setDesktopFileName("io.github.veyra.Veyra");

    QVulkanInstance instance;
    instance.setApiVersion(QVersionNumber(1, 3));
    if (options.validation) instance.setLayers({"VK_LAYER_KHRONOS_validation"});
    // Qt Quick may pick a surface format whose colour space comes from this extension.
    if (instance.supportedExtensions().contains("VK_EXT_swapchain_colorspace"))
        instance.setExtensions({"VK_EXT_swapchain_colorspace"});
    if (!instance.create()) {
        log::error("app", "QVulkanInstance::create failed: " + std::to_string(instance.errorCode()));
        return 2;
    }
    int code = 0;
    {
        gfx::VulkanContext gpu;
        gfx::ContextDesc desc;
        desc.externalInstance = instance.vkInstance();
        desc.presentation = true;
        desc.validation = options.validation;
        desc.commandSlotCount = uint32_t(app::VideoView::kUploadSlots);
        std::string error;
        if (!gpu.initialize(desc, error)) {
            log::error("app", "GPU init failed: " + error);
            return 2;
        }
        const std::string path = options.path;
        app::PlaybackEngine engine(options);
        engine::EffectSettings effects = noEffects ? engine::EffectSettings{} : app::loadEffectSettings();
        for (auto& o : overrides) o(effects);
        if (!engine.setEffects(effects) || !engine.initGpu(gpu, error)) {
            log::error("app", error.empty() ? "invalid effect settings" : error);
            return 2;
        }
        // Command-line effect flags are for this run only; edits then persist
        // only when the run started from the stored settings.
        app::UiBridge bridge(engine, persist);
        bridge.setShaderDir(options.shaderDir);
        app::VideoView::s_engine = &engine;
        app::VideoView::s_gpu = &gpu;
        qmlRegisterType<app::VideoView>("Veyra", 1, 0, "VideoView");

        QQuickView view;
        view.setVulkanInstance(&instance);
        view.setGraphicsDevice(QQuickGraphicsDevice::fromDeviceObjects(gpu.physicalDevice(), gpu.device(),
            int(gpu.queueFamily()), 0));
        // Capture on Wayland: present in mailbox mode. The compositor never tears and still
        // throttles Qt Quick to the refresh, but a finished frame replaces a queued one instead
        // of waiting behind it (measured ~2 ms less from arrival to recording at 120 Hz).
        if (!vsyncForced && media::isCaptureDevice(options.path) && QGuiApplication::platformName().startsWith("wayland")) {
            vsync = false;
            log::info("app", "capture on Wayland: presenting without vsync wait (--vsync to keep FIFO)");
        }
        if (!vsync) {
            QSurfaceFormat format = view.format();
            format.setSwapInterval(0);
            view.setFormat(format);
        }
        view.setColor(Qt::black);
        view.setResizeMode(QQuickView::SizeRootObjectToView);
        view.setMinimumSize(QSize(320, 180));
        view.resize(1280, 720);
        view.rootContext()->setContextProperty("veyra", &bridge);
        view.rootContext()->setContextProperty("veyraControls", !noUi);
        view.setSource(QUrl("qrc:/veyra/qml/Main.qml"));
        if (view.status() != QQuickView::Ready) {
            for (const auto& e : view.errors()) log::error("app", e.toString().toStdString());
            return 2;
        }
        bridge.setWindow(&view);
        if (openPanel) bridge.setPanelOpen(true);
        auto updateTitle = [&] {
            view.setTitle(engine.hasMedia() ? QString("%1 - Veyra").arg(bridge.title()) : QString("Veyra"));
        };
        QObject::connect(&bridge, &app::UiBridge::mediaChanged, &view, updateTitle);
        updateTitle();
        if (!path.empty() && !engine.openMedia(path, error)) {
            log::error("app", "open failed: " + error);
            if (noUi) return 1;
        }
        if (engine.startFullscreen()) view.showFullScreen();
        else view.show();
        if (!grabPath.empty()) {
            QTimer::singleShot(int(grabAt * 1000), &view, [&] {
                const QImage image = view.grabWindow();
                const bool saved = !image.isNull() && image.save(QString::fromStdString(grabPath));
                log::write(saved ? log::Level::Info : log::Level::Error, "app",
                    std::format("grab {}x{} -> {} {}", image.width(), image.height(), grabPath, saved ? "saved" : "FAILED"));
            });
        }
        code = application.exec();
        engine.setPaused(true);
        engine.silence();
    }
    log::info("app", "exit code=" + std::to_string(code));
    return code;
}
