// Veyra for Linux: controls drawn over the Vulkan video window.
// Colours follow qml/Veyra/Theme.qml (dark theme, orange accent).
import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Dialogs
import QtQuick.Layouts

Item {
    id: root
    focus: true
    property bool controlsEnabled: true

    readonly property color card: "#131317"
    readonly property color card2: "#19191E"
    readonly property color card3: "#24242A"
    readonly property color stroke: Qt.rgba(1, 1, 1, 0.07)
    readonly property color t1: "#F3F3F5"
    readonly property color t2: Qt.rgba(0.953, 0.953, 0.961, 0.62)
    readonly property color t3: Qt.rgba(0.953, 0.953, 0.961, 0.38)
    readonly property color accent: "#FF8A3D"
    readonly property color accentInk: "#1B0E04"

    function clock(seconds) {
        if (!(seconds >= 0)) seconds = 0
        const s = Math.floor(seconds % 60), m = Math.floor(seconds / 60) % 60, h = Math.floor(seconds / 3600)
        const two = n => (n < 10 ? "0" : "") + n
        return (h > 0 ? h + ":" + two(m) : m) + ":" + two(s)
    }

    Keys.onPressed: event => {
        if (event.key === Qt.Key_Tab) { veyra.panelOpen = !veyra.panelOpen; event.accepted = true; return }
        if (event.key === Qt.Key_O && (event.modifiers & Qt.ControlModifier)) { fileDialog.open(); event.accepted = true; return }
        event.accepted = veyra.key(event.key)
    }

    // Pointer over the video: show the controls, hide the cursor with them.
    MouseArea {
        anchors.fill: parent
        hoverEnabled: true
        cursorShape: veyra.controlsVisible || !veyra.hasMedia ? Qt.ArrowCursor : Qt.BlankCursor
        onPositionChanged: veyra.activity()
        onPressed: { root.forceActiveFocus(); veyra.activity() }
        onDoubleClicked: veyra.toggleFullscreen()
        onWheel: wheel => veyra.setVolume(Math.max(0, Math.min(1.5, veyra.volume + (wheel.angleDelta.y > 0 ? 0.05 : -0.05))))
    }

    FileDialog {
        id: fileDialog
        title: qsTr("Open video")
        nameFilters: [qsTr("Video files") + " (*.mkv *.mp4 *.m4v *.mov *.webm *.avi *.ts *.m2ts *.mts *.flv *.wmv *.mpg *.mpeg *.y4m)",
                      qsTr("All files") + " (*)"]
        onAccepted: veyra.openUrl(selectedFile)
    }

    FileDialog {
        id: exportDialog
        title: qsTr("Export video with effects")
        fileMode: FileDialog.SaveFile
        defaultSuffix: "mkv"
        nameFilters: ["Matroska (*.mkv)", "MP4 (*.mp4)", "WebM (*.webm)"]
        onAccepted: veyra.exportTo(selectedFile)
    }

    FileDialog {
        id: lutDialog
        title: qsTr("Import LUT")
        nameFilters: [qsTr("Cube LUT") + " (*.cube)"]
        onAccepted: lutStatus.text = veyra.importLut(selectedFile)
    }

    Menu {
        id: lutMenu
        property var names: []
        onAboutToShow: names = veyra.luts()
        MenuItem { text: qsTr("No LUT"); onTriggered: veyra.setEffect("color.lut", "") }
        Repeater {
            model: lutMenu.names
            delegate: MenuItem {
                required property string modelData
                text: modelData
                onTriggered: { veyra.setEffect("color.enabled", true); veyra.setEffect("color.lut", modelData) }
            }
        }
        MenuSeparator {}
        MenuItem { text: qsTr("Import .cube…"); onTriggered: lutDialog.open() }
    }

    Menu {
        id: captureMenu
        property var devices: []
        onAboutToShow: devices = veyra.captureDevices()
        Repeater {
            model: captureMenu.devices
            delegate: MenuItem {
                required property var modelData
                text: modelData.label
                onTriggered: veyra.openCapture(modelData.path)
            }
        }
        MenuItem { text: qsTr("No capture devices found"); enabled: false; visible: captureMenu.devices.length === 0; height: visible ? implicitHeight : 0 }
    }

    Connections {
        target: veyra
        function onOpenFailed(message) { errorText.text = qsTr("Could not open: ") + message; errorTimer.restart() }
    }

    // ---------------------------------------------------------------- empty state
    Rectangle {
        anchors.fill: parent
        visible: !veyra.hasMedia
        color: "#070709"
        MouseArea { anchors.fill: parent; onDoubleClicked: veyra.toggleFullscreen() }
        DropArea {
            anchors.fill: parent
            onDropped: drop => { if (drop.hasUrls) veyra.openUrl(drop.urls[0]) }
        }
        ColumnLayout {
            anchors.centerIn: parent
            spacing: 14
            Text { text: "Veyra"; color: root.t1; font.pixelSize: 34; font.weight: Font.DemiBold; Layout.alignment: Qt.AlignHCenter }
            Text { text: qsTr("Native Linux player · Vulkan"); color: root.t3; font.pixelSize: 13; Layout.alignment: Qt.AlignHCenter }
            AccentButton { text: qsTr("Open video…"); Layout.alignment: Qt.AlignHCenter; Layout.topMargin: 10; onClicked: fileDialog.open() }
            FlatButton { text: qsTr("Capture device…"); Layout.alignment: Qt.AlignHCenter; onClicked: captureMenu.popup() }
            Text { text: qsTr("or drop a file here · Ctrl+O"); color: root.t3; font.pixelSize: 12; Layout.alignment: Qt.AlignHCenter }
        }
    }

    Text {
        id: errorText
        anchors.horizontalCenter: parent.horizontalCenter
        anchors.top: parent.top
        anchors.topMargin: 18
        color: "#FF8080"
        visible: errorTimer.running
        font.pixelSize: 13
        Timer { id: errorTimer; interval: 5000 }
    }

    // ---------------------------------------------------------------- effects panel
    Rectangle {
        id: panel
        visible: root.controlsEnabled && veyra.hasMedia && veyra.controlsVisible && veyra.panelOpen
        width: veyra.panelWidth
        anchors.right: parent.right
        anchors.top: parent.top
        anchors.bottom: bar.top
        color: Qt.rgba(0.075, 0.075, 0.09, 0.94)
        border.color: root.stroke
        HoverHandler { onHoveredChanged: veyra.hoverControls(hovered) }

        ScrollView {
            id: scroll
            anchors.fill: parent
            anchors.margins: 14
            contentWidth: availableWidth
            clip: true

            ColumnLayout {
                width: scroll.availableWidth
                spacing: 6
                // Re-read every value when settings change from anywhere (keys, reset).
                property int rev: veyra.effectsRevision

                RowLayout {
                    Layout.fillWidth: true
                    Text { text: qsTr("Effects"); color: root.t1; font.pixelSize: 17; font.weight: Font.DemiBold; Layout.fillWidth: true }
                    FlatButton { text: qsTr("Reset all"); onClicked: veyra.resetAll() }
                }
                Text {
                    text: veyra.effectChain
                    color: root.t3; font.pixelSize: 11; wrapMode: Text.Wrap; Layout.fillWidth: true
                }

                SectionTitle { text: qsTr("Frame generation (RIFE)") }
                ChoiceRow {
                    model: [qsTr("Off"), "2X", "3X"]
                    key: "fg.mode"
                }
                Text {
                    visible: { veyra.effectsRevision; return veyra.effect("fg.mode") > 0 }
                    text: qsTr("Flow resolution")
                    color: root.t2; font.pixelSize: 11; Layout.fillWidth: true
                }
                ChoiceRow {
                    visible: { veyra.effectsRevision; return veyra.effect("fg.mode") > 0 }
                    model: [qsTr("Auto"), qsTr("Full"), "1/2", "1/4"]
                    key: "fg.scale"
                }
                Text {
                    text: veyra.frameGenerationStatus
                    visible: text !== ""
                    color: root.t3; font.pixelSize: 11; wrapMode: Text.Wrap; Layout.fillWidth: true
                }

                Section { title: qsTr("Video denoise"); key: "denoise.enabled" }
                EffectSlider { label: qsTr("Luma"); key: "denoise.luma"; from: 0; to: 1; step: 0.01 }
                EffectSlider { label: qsTr("Chroma"); key: "denoise.chroma"; from: 0; to: 1; step: 0.01 }

                Section { title: qsTr("Colour"); key: "color.enabled" }
                EffectSlider { label: qsTr("Exposure"); key: "color.exposure"; from: -5; to: 5; step: 0.05 }
                EffectSlider { label: qsTr("Contrast"); key: "color.contrast" }
                EffectSlider { label: qsTr("Highlights"); key: "color.highlights" }
                EffectSlider { label: qsTr("Shadows"); key: "color.shadows" }
                EffectSlider { label: qsTr("Whites"); key: "color.whites" }
                EffectSlider { label: qsTr("Blacks"); key: "color.blacks" }
                EffectSlider { label: qsTr("Temperature"); key: "color.temperature" }
                EffectSlider { label: qsTr("Tint"); key: "color.tint" }
                EffectSlider { label: qsTr("Vibrance"); key: "color.vibrance" }
                EffectSlider { label: qsTr("Saturation"); key: "color.saturation" }
                EffectSlider { label: qsTr("Texture"); key: "color.texture" }
                EffectSlider { label: qsTr("Clarity"); key: "color.clarity" }
                EffectSlider { label: qsTr("Dehaze"); key: "color.dehaze" }
                RowLayout {
                    Layout.fillWidth: true
                    Layout.topMargin: 6
                    Text { text: qsTr("LUT"); color: root.t2; font.pixelSize: 12 }
                    FlatButton {
                        Layout.fillWidth: true
                        text: { veyra.effectsRevision; const n = veyra.effect("color.lut"); return n === "" ? qsTr("None") : n }
                        onClicked: lutMenu.popup()
                    }
                }
                Text { id: lutStatus; visible: text !== ""; color: root.t2; font.pixelSize: 11; wrapMode: Text.Wrap; Layout.fillWidth: true }
                EffectSlider {
                    visible: { veyra.effectsRevision; return veyra.effect("color.lut") !== "" }
                    label: qsTr("LUT strength"); key: "color.lutStrength"; from: 0; to: 100; step: 1
                }
                ChoiceRow {
                    visible: { veyra.effectsRevision; return veyra.effect("color.lut") !== "" }
                    model: ["Cineon log", "sRGB", "PQ"]
                    key: "color.lutInputSpace"
                }
                FlatButton { text: qsTr("Reset colour"); onClicked: veyra.resetColor() }

                Section { title: qsTr("Beauty"); key: "beauty.enabled" }
                Text {
                    text: veyra.beautyStatus; visible: text !== ""
                    color: root.t3; font.pixelSize: 11; wrapMode: Text.Wrap; Layout.fillWidth: true
                }
                ColumnLayout {
                    visible: { veyra.effectsRevision; return veyra.effect("beauty.enabled") === true }
                    Layout.fillWidth: true
                    spacing: 2
                    SwitchRow { label: qsTr("Skin smoothing"); key: "beauty.smooth" }
                    EffectSlider { label: qsTr("Amount"); key: "beauty.smoothAmount"; from: 0; to: 1; step: 0.01 }
                    EffectSlider { label: qsTr("Radius"); key: "beauty.radius"; from: 0; to: 12; step: 0.1 }
                    EffectSlider { label: qsTr("Detail protection"); key: "beauty.detail"; from: 0; to: 1; step: 0.01 }
                    EffectSlider { label: qsTr("Texture"); key: "beauty.texture"; from: 0; to: 1; step: 0.01 }
                    EffectSlider { label: qsTr("Brighten"); key: "beauty.brighten"; from: 0; to: 1; step: 0.01 }
                    ChoiceRow { model: [qsTr("Faces"), qsTr("All skin")]; key: "beauty.scope" }
                    SwitchRow { label: qsTr("Face restore (original detail)"); key: "beauty.restore" }
                    EffectSlider { label: qsTr("Restore strength"); key: "beauty.restoreStrength"; from: 0; to: 1; step: 0.01 }
                    Text { text: qsTr("Detection"); color: root.t2; font.pixelSize: 12; Layout.topMargin: 4 }
                    ChoiceRow { model: [qsTr("Fast"), qsTr("Balanced"), qsTr("Fine")]; key: "beauty.quality" }
                    SwitchRow { label: qsTr("Show mask"); key: "beauty.showMask" }
                }

                SectionTitle { text: qsTr("Anti-aliasing") }
                ChoiceRow {
                    model: [qsTr("Off"), "FXAA", "SMAA", "MLAA"]
                    key: "aa.method"
                }
                ChoiceRow {
                    visible: { veyra.effectsRevision; return veyra.effect("aa.method") === 1 }
                    model: [qsTr("Medium"), qsTr("High"), qsTr("Ultra")]
                    key: "aa.quality"
                }
                ChoiceRow {
                    visible: { veyra.effectsRevision; return veyra.effect("aa.method") === 2 }
                    model: [qsTr("Low"), qsTr("Medium"), qsTr("High"), qsTr("Ultra")]
                    key: "aa.quality"
                }
                ChoiceRow {
                    visible: { veyra.effectsRevision; return veyra.effect("aa.method") === 2 }
                    model: [qsTr("No temporal"), "T2x", "4x"]
                    key: "aa.temporal"
                }
                EffectSlider {
                    visible: { veyra.effectsRevision; return veyra.effect("aa.method") === 3 }
                    label: qsTr("MLAA threshold"); key: "aa.mlaaThreshold"; from: 0.02; to: 0.30; step: 0.01
                }
                EffectSlider {
                    visible: { veyra.effectsRevision; return veyra.effect("aa.method") === 3 }
                    label: qsTr("MLAA strength"); key: "aa.mlaaStrength"; from: 0; to: 1; step: 0.01
                }

                Section { title: qsTr("NIS upscaling"); key: "nis.enabled" }
                EffectSlider { label: qsTr("Sharpness"); key: "nis.sharpness"; from: 0; to: 1; step: 0.01 }

                RowLayout {
                    Layout.fillWidth: true
                    Layout.topMargin: 12
                    Text { text: qsTr("Virtual camera"); color: root.t1; font.pixelSize: 13; font.weight: Font.DemiBold; Layout.fillWidth: true }
                    ThemeSwitch { checked: veyra.virtualCamera; onToggled: veyra.toggleVirtualCamera() }
                }
                Text { text: veyra.virtualCameraStatus; color: root.t3; font.pixelSize: 11; wrapMode: Text.Wrap; Layout.fillWidth: true }

                SectionTitle { text: qsTr("Export") }
                Text {
                    text: qsTr("Renders this file with the effects above (AV1 via VA-API when available, else SVT-AV1 / OpenH264). Audio is copied.")
                    color: root.t3; font.pixelSize: 11; wrapMode: Text.Wrap; Layout.fillWidth: true
                }
                RowLayout {
                    Layout.fillWidth: true
                    FlatButton { text: qsTr("Export…"); visible: !veyra.exporting; onClicked: exportDialog.open() }
                    FlatButton { text: qsTr("Cancel"); visible: veyra.exporting; onClicked: veyra.cancelExport() }
                    ProgressBar {
                        visible: veyra.exporting
                        value: veyra.exportProgress
                        Layout.fillWidth: true
                        background: Rectangle { implicitHeight: 4; radius: 2; color: root.card3 }
                        contentItem: Item {
                            Rectangle { width: parent.parent.visualPosition * parent.width; height: 4; radius: 2; color: root.accent }
                        }
                    }
                }
                Text { text: veyra.exportStatus; visible: text !== ""; color: root.t2; font.pixelSize: 11; wrapMode: Text.Wrap; Layout.fillWidth: true }

                SectionTitle { text: qsTr("Information") }
                Text { text: veyra.mediaInfo; color: root.t2; font.pixelSize: 11; wrapMode: Text.Wrap; Layout.fillWidth: true }
                Text { text: veyra.stats; color: root.t3; font.pixelSize: 11; wrapMode: Text.Wrap; Layout.fillWidth: true }
                Text {
                    text: qsTr("Recordings (R) go to %1.").arg(veyra.recordingDirectory) + "\n" + qsTr("Not on Linux yet: AI denoise / super resolution (NVIDIA, AMD, Intel), HDR output.")
                    color: root.t3; font.pixelSize: 11; wrapMode: Text.Wrap; Layout.fillWidth: true; Layout.topMargin: 6
                }
            }
        }
    }

    // Recording indicator (drawn by Qt Quick over the video, not part of the recording).
    Rectangle {
        visible: root.controlsEnabled && veyra.recordingStatus !== ""
        anchors.top: parent.top; anchors.left: parent.left; anchors.margins: 12
        radius: 6; color: Qt.rgba(0, 0, 0, 0.55)
        width: recText.implicitWidth + 28; height: 26
        Rectangle {
            width: 8; height: 8; radius: 4; color: "#E5484D"
            anchors.left: parent.left; anchors.leftMargin: 10; anchors.verticalCenter: parent.verticalCenter
            visible: veyra.recording
        }
        Text {
            id: recText
            text: veyra.recordingStatus
            color: root.t1; font.pixelSize: 12
            anchors.left: parent.left; anchors.leftMargin: 22; anchors.verticalCenter: parent.verticalCenter
        }
    }

    // ---------------------------------------------------------------- control bar
    Rectangle {
        id: bar
        visible: root.controlsEnabled && veyra.hasMedia && veyra.controlsVisible
        height: veyra.barHeight
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        gradient: Gradient {
            GradientStop { position: 0; color: Qt.rgba(0.03, 0.03, 0.04, 0.80) }
            GradientStop { position: 1; color: Qt.rgba(0.03, 0.03, 0.04, 0.96) }
        }
        HoverHandler { onHoveredChanged: veyra.hoverControls(hovered) }

        ColumnLayout {
            anchors.fill: parent
            anchors.leftMargin: 16
            anchors.rightMargin: 16
            anchors.topMargin: 6
            anchors.bottomMargin: 8
            spacing: 2

            ThemeSlider {
                id: seekBar
                Layout.fillWidth: true
                from: 0
                to: Math.max(veyra.duration, 0.001)
                value: pressed ? value : veyra.position
                onPressedChanged: if (!pressed) veyra.seek(value)
            }

            RowLayout {
                Layout.fillWidth: true
                spacing: 10
                IconButton { glyph: veyra.paused ? "▶" : "❚❚"; visible: !veyra.live; onClicked: veyra.togglePause() }
                Text {
                    text: root.clock(seekBar.pressed ? seekBar.value : veyra.position) + " / " + root.clock(veyra.duration)
                    color: root.t2; font.pixelSize: 12; font.family: "monospace"
                }
                Text {
                    text: veyra.title
                    color: root.t1; font.pixelSize: 13; elide: Text.ElideMiddle
                    Layout.fillWidth: true; Layout.leftMargin: 8
                }
                IconButton { glyph: veyra.muted || veyra.volume === 0 ? "🔇" : "🔊"; onClicked: veyra.toggleMute() }
                ThemeSlider {
                    id: volumeSlider
                    Layout.preferredWidth: 96
                    from: 0; to: 1.5
                    value: pressed ? value : veyra.volume
                    onMoved: veyra.setVolume(value)
                }
                FlatButton { text: qsTr("Effects"); active: veyra.panelOpen; onClicked: veyra.panelOpen = !veyra.panelOpen }
                FlatButton { text: qsTr("Open"); onClicked: fileDialog.open() }
                FlatButton { text: qsTr("Capture"); onClicked: captureMenu.popup() }
                FlatButton {
                    text: veyra.recording ? qsTr("● Stop") : qsTr("● Record")
                    active: veyra.recording
                    onClicked: veyra.toggleRecording()
                }
                IconButton { glyph: veyra.fullscreen ? "⤓" : "⛶"; onClicked: veyra.toggleFullscreen() }
            }
        }
    }

    // ---------------------------------------------------------------- components
    component SectionTitle: Text {
        color: root.t1; font.pixelSize: 13; font.weight: Font.DemiBold
        Layout.topMargin: 12
    }

    component Section: RowLayout {
        property string title
        property string key
        Layout.fillWidth: true
        Layout.topMargin: 12
        Text { text: title; color: root.t1; font.pixelSize: 13; font.weight: Font.DemiBold; Layout.fillWidth: true }
        ThemeSwitch {
            checked: { veyra.effectsRevision; return veyra.effect(key) === true }
            onToggled: veyra.setEffect(key, checked)
        }
    }

    component SwitchRow: RowLayout {
        property string label
        property string key
        Layout.fillWidth: true
        Text { text: label; color: root.t2; font.pixelSize: 12; Layout.fillWidth: true }
        ThemeSwitch {
            checked: { veyra.effectsRevision; return veyra.effect(key) === true }
            onToggled: veyra.setEffect(key, checked)
        }
    }

    component EffectSlider: ColumnLayout {
        property string label
        property string key
        property real from: -100
        property real to: 100
        property real step: 1
        Layout.fillWidth: true
        spacing: 0
        RowLayout {
            Layout.fillWidth: true
            Text { text: label; color: root.t2; font.pixelSize: 12; Layout.fillWidth: true }
            Text {
                text: { veyra.effectsRevision; const v = veyra.effect(key); return step < 1 ? Number(v).toFixed(2) : Math.round(v) }
                color: root.t3; font.pixelSize: 12; font.family: "monospace"
            }
        }
        ThemeSlider {
            id: s
            Layout.fillWidth: true
            from: parent.from; to: parent.to; stepSize: parent.step
            value: { veyra.effectsRevision; return veyra.effect(key) }
            onMoved: veyra.setEffect(key, value)
            // Double-click a slider to return it to neutral (0, or the struct default via reset).
            TapHandler { onDoubleTapped: veyra.setEffect(key, Math.max(s.from, Math.min(s.to, 0))) }
        }
    }

    component ChoiceRow: RowLayout {
        property var model
        property string key
        Layout.fillWidth: true
        spacing: 4
        Repeater {
            model: parent.model
            delegate: FlatButton {
                required property int index
                required property string modelData
                text: modelData
                Layout.fillWidth: true
                active: { veyra.effectsRevision; return veyra.effect(key) === index }
                onClicked: veyra.setEffect(key, index)
            }
        }
    }

    component ThemeSlider: Slider {
        // Clicks must not take keyboard focus: the shortcuts (Space, arrows, Tab) belong to
        // the window, and a focused button would eat Space as another click.
        focusPolicy: Qt.NoFocus
        id: ts
        implicitHeight: 22
        background: Rectangle {
            x: ts.leftPadding; y: ts.topPadding + ts.availableHeight / 2 - height / 2
            width: ts.availableWidth; height: 4; radius: 2; color: root.card3
            Rectangle { width: ts.visualPosition * parent.width; height: parent.height; radius: 2; color: root.accent }
        }
        handle: Rectangle {
            x: ts.leftPadding + ts.visualPosition * (ts.availableWidth - width)
            y: ts.topPadding + ts.availableHeight / 2 - height / 2
            width: 14; height: 14; radius: 7
            color: ts.pressed ? root.accent : root.t1
        }
    }

    component ThemeSwitch: Switch {
        // Clicks must not take keyboard focus: the shortcuts (Space, arrows, Tab) belong to
        // the window, and a focused button would eat Space as another click.
        focusPolicy: Qt.NoFocus
        id: sw
        indicator: Rectangle {
            implicitWidth: 38; implicitHeight: 20; radius: 10
            x: sw.leftPadding; y: sw.height / 2 - height / 2
            color: sw.checked ? root.accent : root.card3
            border.color: root.stroke
            Rectangle {
                x: sw.checked ? parent.width - width - 3 : 3
                anchors.verticalCenter: parent.verticalCenter
                width: 14; height: 14; radius: 7
                color: sw.checked ? root.accentInk : root.t2
                Behavior on x { NumberAnimation { duration: 90 } }
            }
        }
    }

    component FlatButton: Button {
        // Clicks must not take keyboard focus: the shortcuts (Space, arrows, Tab) belong to
        // the window, and a focused button would eat Space as another click.
        focusPolicy: Qt.NoFocus
        id: fb
        property bool active: false
        contentItem: Text {
            text: fb.text; color: fb.active ? root.accentInk : root.t1; font.pixelSize: 12
            horizontalAlignment: Text.AlignHCenter; verticalAlignment: Text.AlignVCenter
        }
        background: Rectangle {
            implicitHeight: 28; implicitWidth: 64; radius: 6
            color: fb.active ? root.accent : fb.hovered ? root.card3 : root.card2
            border.color: root.stroke
        }
    }

    component AccentButton: Button {
        // Clicks must not take keyboard focus: the shortcuts (Space, arrows, Tab) belong to
        // the window, and a focused button would eat Space as another click.
        focusPolicy: Qt.NoFocus
        id: ab
        contentItem: Text {
            text: ab.text; color: root.accentInk; font.pixelSize: 14; font.weight: Font.DemiBold
            horizontalAlignment: Text.AlignHCenter; verticalAlignment: Text.AlignVCenter
        }
        background: Rectangle { implicitHeight: 40; implicitWidth: 180; radius: 10; color: ab.hovered ? Qt.lighter(root.accent, 1.08) : root.accent }
    }

    component IconButton: Button {
        // Clicks must not take keyboard focus: the shortcuts (Space, arrows, Tab) belong to
        // the window, and a focused button would eat Space as another click.
        focusPolicy: Qt.NoFocus
        id: ib
        property string glyph
        contentItem: Text {
            text: ib.glyph; color: root.t1; font.pixelSize: 16
            horizontalAlignment: Text.AlignHCenter; verticalAlignment: Text.AlignVCenter
        }
        background: Rectangle { implicitWidth: 36; implicitHeight: 32; radius: 8; color: ib.hovered ? root.card3 : "transparent" }
    }
}
