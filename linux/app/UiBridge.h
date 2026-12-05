#pragma once

// QML side of the Linux player. Main.qml holds the video (VideoView) and the
// controls (Overlay.qml) in one Qt Quick scene; this object exposes playback
// state and the effect settings to it. Status refreshes every 250 ms
// (the Windows UI's status cadence). Effect values are addressed by key
// ("color.exposure", "aa.method", ...) so the panel needs no per-slider
// property boilerplate; every edit is validated by the shared settings structs
// and persisted.

#include "engine/EffectSettings.h"

#include <chrono>
#include <QObject>
#include <QTimer>
#include <QUrl>
#include <QVariant>

#include <atomic>
#include <string>
#include <thread>

class QQuickWindow;

namespace veyra::lnx::app {

class PlaybackEngine;

class UiBridge : public QObject {
    Q_OBJECT
    Q_PROPERTY(bool hasMedia READ hasMedia NOTIFY mediaChanged)
    Q_PROPERTY(QString title READ title NOTIFY mediaChanged)
    Q_PROPERTY(QString mediaInfo READ mediaInfo NOTIFY mediaChanged)
    Q_PROPERTY(double duration READ duration NOTIFY mediaChanged)
    Q_PROPERTY(double position READ position NOTIFY statusChanged)
    Q_PROPERTY(bool paused READ paused NOTIFY statusChanged)
    Q_PROPERTY(bool live READ live NOTIFY mediaChanged)
    Q_PROPERTY(double volume READ volume NOTIFY statusChanged)
    Q_PROPERTY(bool muted READ muted NOTIFY statusChanged)
    Q_PROPERTY(bool fullscreen READ fullscreen NOTIFY statusChanged)
    Q_PROPERTY(QString stats READ stats NOTIFY statusChanged)
    Q_PROPERTY(QString effectChain READ effectChain NOTIFY effectsChanged)
    Q_PROPERTY(int effectsRevision READ effectsRevision NOTIFY effectsChanged)
    Q_PROPERTY(bool panelOpen READ panelOpen WRITE setPanelOpen NOTIFY layoutChanged)
    Q_PROPERTY(bool controlsVisible READ controlsVisible NOTIFY layoutChanged)
    Q_PROPERTY(int barHeight READ barHeight CONSTANT)
    Q_PROPERTY(int panelWidth READ panelWidth CONSTANT)
    Q_PROPERTY(QString version READ version CONSTANT)
    Q_PROPERTY(bool exporting READ exporting NOTIFY exportChanged)
    Q_PROPERTY(double exportProgress READ exportProgress NOTIFY exportChanged)
    Q_PROPERTY(QString exportStatus READ exportStatus NOTIFY exportChanged)
    Q_PROPERTY(bool recording READ recording NOTIFY statusChanged)
    Q_PROPERTY(QString recordingStatus READ recordingStatus NOTIFY statusChanged)
    Q_PROPERTY(QString recordingDirectory READ recordingDirectory CONSTANT)
    Q_PROPERTY(QString beautyStatus READ beautyStatus NOTIFY statusChanged)
    Q_PROPERTY(bool virtualCamera READ virtualCamera NOTIFY statusChanged)
    Q_PROPERTY(QString frameGenerationStatus READ frameGenerationStatus NOTIFY statusChanged)
    Q_PROPERTY(QString virtualCameraStatus READ virtualCameraStatus NOTIFY statusChanged)

public:
    UiBridge(PlaybackEngine& engine, bool persist, QObject* parent = nullptr);
    ~UiBridge() override;

    void setWindow(QQuickWindow* window);

    bool hasMedia() const;
    QString title() const;
    QString mediaInfo() const;
    double duration() const;
    double position() const;
    bool paused() const;
    bool live() const;   // a capture source: no pause, no seeking
    double volume() const;
    bool muted() const;
    bool fullscreen() const;
    QString stats() const;
    QString effectChain() const;
    int effectsRevision() const { return revision_; }
    bool panelOpen() const { return panelOpen_; }
    void setPanelOpen(bool open);
    bool controlsVisible() const { return controlsVisible_; }
    int barHeight() const { return 76; }
    int panelWidth() const { return 360; }
    QString version() const;

    Q_INVOKABLE void togglePause();
    Q_INVOKABLE void seek(double seconds);
    Q_INVOKABLE void setVolume(double volume);
    Q_INVOKABLE void toggleMute();
    Q_INVOKABLE void toggleFullscreen();
    Q_INVOKABLE void openUrl(const QUrl& url);
    Q_INVOKABLE bool key(int key);     // forwarded keyboard shortcuts
    Q_INVOKABLE void activity();       // pointer moved over the overlay: keep controls up
    Q_INVOKABLE void hoverControls(bool inside);
    Q_INVOKABLE void quit();
    // Renders the open file with the current effects into `url` (container by extension).
    Q_INVOKABLE void exportTo(const QUrl& url);
    Q_INVOKABLE void cancelExport();
    // Live recording of the presented picture + sound into recordingDirectory.
    Q_INVOKABLE void toggleRecording();
    bool recording() const;
    QString recordingStatus() const;
    QString recordingDirectory() const;
    Q_INVOKABLE void toggleVirtualCamera();
    QString beautyStatus() const;
    bool virtualCamera() const;
    QString virtualCameraStatus() const;
    // [{path, label}] of V4L2 capture devices (queried, not opened for streaming).
    Q_INVOKABLE QVariantList captureDevices() const;
    Q_INVOKABLE void openCapture(const QString& path);
    bool exporting() const { return exporting_; }
    double exportProgress() const { return exportProgress_; }
    QString exportStatus() const { return exportStatus_; }
    void setShaderDir(const std::string& dir) { shaderDir_ = dir; }

    QString frameGenerationStatus() const;
    Q_INVOKABLE QVariant effect(const QString& key) const;
    Q_INVOKABLE bool setEffect(const QString& key, const QVariant& value);
    Q_INVOKABLE void resetColor();
    // Imported .cube files (names) and import of a new one; returns "" or the error.
    Q_INVOKABLE QStringList luts() const;
    Q_INVOKABLE QString importLut(const QUrl& url);
    Q_INVOKABLE void resetAll();

    void pointerActivity();
    // Called on any external effect edit (keyboard) so the panel follows.
    void effectsEdited();

signals:
    void mediaChanged();
    void statusChanged();
    void effectsChanged();
    void layoutChanged();
    void openFailed(const QString& message);
    void exportChanged();

private:
    void apply(const engine::EffectSettings& settings);
    void setControlsVisible(bool visible);

    PlaybackEngine& player_;
    bool persist_ = true;
    QQuickWindow* window_ = nullptr;
    QTimer status_;
    // org.freedesktop.ScreenSaver inhibition while something plays (capture gameplay gives the
    // desktop no input, so it would blank the screen); 0 = not held.
    uint32_t inhibitCookie_ = 0;
    std::chrono::steady_clock::time_point inhibitRetry_{};
    void updateInhibit();
    QTimer hide_;
    int revision_ = 0;
    bool panelOpen_ = false;
    bool controlsVisible_ = true;
    bool hovering_ = false;
    std::string shaderDir_;
    std::thread exportThread_;
    std::atomic<bool> exportCancel_{false};
    bool exporting_ = false;
    double exportProgress_ = 0;
    QString exportStatus_;
    QString cameraError_;
};

} // namespace veyra::lnx::app
