#include "app/VideoView.h"

#include "app/PlaybackEngine.h"
#include "common/Log.h"

#include <QQuickWindow>
#include <QScreen>
#include <QSGSimpleTextureNode>
#include <QSGTexture>

#include <cmath>
#include <cstdlib>
#include <format>

namespace veyra::lnx::app {
namespace {
constexpr const char* kComponent = "video-view";
}

PlaybackEngine* VideoView::s_engine = nullptr;
gfx::VulkanContext* VideoView::s_gpu = nullptr;

VideoView::VideoView()
{
    setFlag(ItemHasContents, true);
    tick_.setSingleShot(true);
    tick_.setTimerType(Qt::PreciseTimer);
    connect(&tick_, &QTimer::timeout, this, &VideoView::onTick);
    if (s_engine) s_engine->renderRequested = [this] { wake(); };
    if (s_engine)
        s_engine->setFrameQueued([this] {
            if (!wakePending_.exchange(true))
                QMetaObject::invokeMethod(this, [this] {
                    wakePending_ = false;
                    wake();
                }, Qt::QueuedConnection);
        });
}

VideoView::~VideoView()
{
    if (s_engine) {
        s_engine->renderRequested = nullptr;
        s_engine->setFrameQueued(nullptr);
    }
    releaseDisplay();
}

void VideoView::wake()
{
    tick_.start(0);
}

void VideoView::updateRefreshRate(QQuickWindow* w)
{
    // The same screen can change its mode (refresh rate) too.
    disconnect(refreshChanged_);
    if (w->screen()) refreshChanged_ = connect(w->screen(), &QScreen::refreshRateChanged, this, [this, w] { updateRefreshRate(w); });
    if (!s_engine || !w->screen()) return;
    // VEYRA_REFRESH_HZ: tests in a headless compositor stand in for a faster display.
    const char* forced = std::getenv("VEYRA_REFRESH_HZ");
    const double hz = forced && std::atof(forced) > 1 ? std::atof(forced) : w->screen()->refreshRate();
    s_engine->setRefreshRate(hz);
    log::info(kComponent, std::format("screen refresh {:.1f} Hz", hz));
}

void VideoView::itemChange(ItemChange change, const ItemChangeData& value)
{
    if (change == ItemSceneChange) {
        disconnect(beforeRendering_);
        disconnect(frameSwapped_);
        disconnect(screenChanged_);
        disconnect(refreshChanged_);
        if (QQuickWindow* w = value.window) {
            // Direct: with the basic render loop these run on the GUI thread, inside the frame.
            beforeRendering_ = connect(w, &QQuickWindow::beforeRendering, this, &VideoView::onBeforeRendering,
                Qt::DirectConnection);
            frameSwapped_ = connect(w, &QQuickWindow::frameSwapped, this, &VideoView::onFrameSwapped, Qt::DirectConnection);
            // The window can move to (or go fullscreen on) a screen with another refresh rate.
            screenChanged_ = connect(w, &QWindow::screenChanged, this, [this, w] { updateRefreshRate(w); });
            updateRefreshRate(w);
            wake();
        }
    }
    QQuickItem::itemChange(change, value);
}

void VideoView::geometryChange(const QRectF& newGeometry, const QRectF& oldGeometry)
{
    QQuickItem::geometryChange(newGeometry, oldGeometry);
    update();
}

void VideoView::onTick()
{
    if (!s_engine) return;
    int waitMs = 20;
    const bool render = s_engine->tick(PlaybackEngine::Clock::now(), waitMs);
    if (render) update();
    tick_.start(waitMs);
}

void VideoView::onFrameSwapped()
{
    if (recordedThisFrame_ && s_engine) s_engine->framePresented();
    recordedThisFrame_ = false;
    // Re-evaluate right after a frame went out: the next one may already be due.
    if (!tick_.isActive() || tick_.remainingTime() > 1) tick_.start(0);
}

QSGNode* VideoView::updatePaintNode(QSGNode* old, UpdatePaintNodeData*)
{
    auto* node = static_cast<QSGSimpleTextureNode*>(old);
    if (!s_engine || !s_gpu || !window() || width() <= 0 || height() <= 0) {
        delete node;
        return nullptr;
    }
    // Letterbox rectangle (SAR-corrected aspect) in item and in device pixels.
    const double aspect = s_engine->frameAspect();
    double w = width(), h = w / aspect;
    if (h > height()) {
        h = height();
        w = h * aspect;
    }
    videoRect_ = QRectF((width() - w) / 2, (height() - h) / 2, w, h);
    const qreal dpr = window()->effectiveDevicePixelRatio();
    const uint32_t pw = std::max<uint32_t>(1, uint32_t(std::lround(w * dpr)));
    const uint32_t ph = std::max<uint32_t>(1, uint32_t(std::lround(h * dpr)));

    if (!display_.valid() || display_.width != pw || display_.height != ph) {
        releaseDisplay();
        if (!s_gpu->createImage2D(pw, ph, VK_FORMAT_R8G8B8A8_UNORM,
                VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, display_,
                "display-rgba8")) {
            delete node;
            return nullptr;
        }
        // The engine fills and transitions it in beforeRendering of this frame,
        // before Qt Quick samples it in the render pass.
        texture_ = QNativeInterface::QSGVulkanTexture::fromNative(display_.image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            window(), QSize(int(pw), int(ph)));
        s_engine->setDisplaySize(pw, ph);
        log::info(kComponent, std::format("display {}x{} px (dpr {:.2f})", pw, ph, dpr));
    }
    if (!node) {
        node = new QSGSimpleTextureNode;
        node->setFiltering(QSGTexture::Linear);
    }
    node->setTexture(texture_); // not owned by the node; replaced on resize
    node->setRect(videoRect_);
    return node;
}

void VideoView::onBeforeRendering()
{
    // Every Qt Quick frame advances the upload-ring slot, recorded or not: Qt
    // waits for frame K-2 before it starts frame K (2 frames in flight on
    // Vulkan), so slot K % kUploadSlots (4) was last used by a finished frame.
    const uint32_t slot = uint32_t(frameCounter_++ % kUploadSlots);
    if (!s_engine || !s_gpu || !display_.valid() || !s_engine->needsRecord()) return;
    QQuickWindow* w = window();
    QSGRendererInterface* rif = w ? w->rendererInterface() : nullptr;
    auto* cbPtr = rif ? static_cast<VkCommandBuffer*>(rif->getResource(w, QSGRendererInterface::CommandListResource))
                      : nullptr;
    if (!cbPtr || !*cbPtr) {
        if (!loggedPath_) log::error(kComponent, "Qt Quick did not expose its Vulkan command buffer; video not drawn");
        loggedPath_ = true;
        return;
    }
    if (!loggedPath_) {
        log::info(kComponent, std::format("recording into Qt Quick's frame command buffer ({} upload slots)", kUploadSlots));
        loggedPath_ = true;
    }
    w->beginExternalCommands();
    gfx::CommandFrame frame;
    s_gpu->beginExternalFrame(slot, *cbPtr, frame);
    s_engine->record(frame, display_);
    w->endExternalCommands();
    recordedThisFrame_ = true;
}

void VideoView::releaseDisplay()
{
    if (!s_gpu) return;
    if (display_.valid()) {
        s_gpu->waitIdle(); // Qt Quick may still sample it in a frame in flight
        s_gpu->destroyImage(display_);
    }
    delete texture_;
    texture_ = nullptr;
}

void VideoView::releaseResources()
{
    releaseDisplay();
    QQuickItem::releaseResources();
}

} // namespace veyra::lnx::app
