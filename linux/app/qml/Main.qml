// Scene root: the video (rendered by Veyra's Vulkan engine into a texture)
// with the controls drawn over it in the same Qt Quick scene.
import QtQuick
import Veyra

Item {
    id: main
    VideoView { id: video; anchors.fill: parent }
    Overlay { anchors.fill: parent; focus: true; controlsEnabled: veyraControls }
}
