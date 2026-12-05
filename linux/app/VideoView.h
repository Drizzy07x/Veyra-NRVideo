#pragma once

#include <atomic>

// The video inside the Qt Quick scene. Qt Quick renders on Veyra's VkDevice
// (QQuickGraphicsDevice::fromDeviceObjects) with the basic (GUI-thread) render
// loop, so the one queue is never used from two threads. Every frame that has
// new work, the engine records its ingest/effects/encode commands into Qt
// Quick's own frame command buffer in beforeRendering(), ahead of the main
// render pass, and the scene samples the resulting RGBA8 image like any other
// texture. No pixel leaves the GPU and no extra submit or fence is involved.

#include "gfx/VulkanContext.h"

#include <QQuickItem>
#include <QTimer>

class QSGTexture;

namespace veyra::lnx::app {

class PlaybackEngine;

class VideoView : public QQuickItem {
    Q_OBJECT
public:
    // Set before the QML scene is created.
    static PlaybackEngine* s_engine;
    static gfx::VulkanContext* s_gpu;
    static constexpr uint64_t kUploadSlots = 4; // VulkanContext command slots (ContextDesc::commandSlotCount)

    VideoView();
    ~VideoView() override;

    Q_INVOKABLE void wake(); // re-evaluate now (seek, pause, effects)

protected:
    QSGNode* updatePaintNode(QSGNode* old, UpdatePaintNodeData*) override;
    void itemChange(ItemChange change, const ItemChangeData& value) override;
    void geometryChange(const QRectF& newGeometry, const QRectF& oldGeometry) override;
    void releaseResources() override;

private:
    void onTick();
    void onBeforeRendering();
    void onFrameSwapped();
    void releaseDisplay();

    QTimer tick_;
    std::atomic<bool> wakePending_{false};
    QMetaObject::Connection beforeRendering_, frameSwapped_, screenChanged_, refreshChanged_;
    void updateRefreshRate(QQuickWindow* window);
    gfx::Image display_;
    QSGTexture* texture_ = nullptr;
    QRectF videoRect_;
    uint64_t frameCounter_ = 0;
    bool recordedThisFrame_ = false;
    bool loggedPath_ = false;
};

} // namespace veyra::lnx::app
