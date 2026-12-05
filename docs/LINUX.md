# Veyra on Linux

Native Linux player built on Vulkan and Qt Quick. It shares the
platform-neutral pipeline headers, settings structs and the **unmodified HLSL
shaders** with the Windows build; DXC compiles them to SPIR-V instead of DXIL.
The Windows build is untouched: the root `CMakeLists.txt` enters `linux/` only
on non-Windows hosts.

Status (2026-12-03): playback, the vendor-neutral effects (with .cube LUTs and
beauty),
audio, the UI, export, live recording, a v4l2loopback virtual camera, hardware
decode and V4L2 capture are ported; frame generation (RIFE on Vulkan) works
for export and file playback. The vendor AI features of the Windows app
are not (see below). Everything listed was tested on one machine except where
the table at the end says otherwise.

## What works

```
FFmpeg demux/decode (VA-API or software)  or  V4L2 capture
  -> bounded queue -> upload NV12/P010 planes -> YuvToLinearRgb (RGBA16F linear)
  -> VideoDenoise -> ColorGradePass (+ texture/clarity/dehaze) -> FXAA/SMAA/MLAA -> NIS
  -> ScaleBlit sRGB encode at the display size -> Qt Quick scene (controls drawn over it)
```

- **Playback**: files and URLs, PTS-paced with audio as master clock, late
  frames dropped and counted, accurate seek, pause, loop, fullscreen, drag and
  drop. Colour resolved per frame with the shared `resolveFrameColor` /
  `workingTransferCode`; HDR10/HLG tone-mapped to SDR by the shader's BT.2390
  path; Dolby Vision P5 through the shared packer.
- **Effects** (same shaders, constants and tier thresholds as Windows; the
  settings are the shared `engine/*Settings.h` structs):
  video denoise; colour grade (exposure, contrast, highlights, shadows, whites,
  blacks, temperature, tint, vibrance, saturation, texture, clarity, dehaze);
  anti-aliasing FXAA (3 tiers), SMAA (4 tiers, optional T2x/4x temporal),
  MLAA; NIS scaling + sharpening to the window. `.cube` LUTs (1D/3D, the
  shared Windows parser) with strength and input space (Cineon log / sRGB /
  PQ), sampled tetrahedrally by the same shader; imported files live in
  `~/.local/share/Veyra/luts` (`$VEYRA_DATA_DIR` overrides) with the same
  manifest as Windows, so export resolves the same names.
- **Beauty** (face restore + skin smoothing, after the colour grade at source
  size): the YuNet face detector, the MediaPipe 468-point face mesh, the GPU
  face tracking and the node passes, all as the unmodified Windows shaders.
  The networks are planned from the model files exactly like on Windows (the
  plan code is copied from `src/beauty/*Gpu.cpp`; the ONNX/TFLite readers are
  shared). The model files are not in the repository: put
  `face_detection_yunet_2023mar.onnx` (OpenCV Zoo `47534e27`, MIT) and
  `face_landmark.tflite` (MediaPipe v0.8.9, Apache-2.0) in
  `~/.local/share/Veyra/models` (or `$VEYRA_MODEL_DIR`,
  `<prefix>/share/veyra/models`; a development tree also finds them under
  `deps/models/*`). SHA-256 values are in THIRD_PARTY_NOTICES.md. Without the
  detector the stage is skipped and the panel says why; without the mesh,
  faces use the oval from their box.
- **Audio**: PipeWire stream (float stereo, surround downmixed), 350 ms
  bounded queue, mute/volume.
- **UI**: Qt Quick renders on Veyra's own `VkDevice`
  (`QQuickGraphicsDevice::fromDeviceObjects`, basic render loop). Each frame
  with new work, the engine records its commands into Qt Quick's frame command
  buffer before the main render pass and the scene samples the result as a
  texture. No second window or subsurface, so the controls overlay the video
  on Wayland and X11 alike. Control bar, effects panel (Tab), open dialog,
  capture device menu, export. Settings persist in
  `~/.config/Veyra/veyra-linux.conf`.
- **Export** (`--export`, or Effects panel -> Export): decode -> effects ->
  sRGB encode -> `RgbToNv12` -> readback (export only, never on the playback
  path) -> encoder -> mux; audio is stream-copied when the container accepts
  it. Encoder order: `av1_vaapi` (sizes that are multiples of 16, see below),
  `libsvtav1`, `libopenh264`, `libvpx-vp9`, `ffv1`.
- **Live recording** (R, the ● Record button, or `--record <dir>`): the
  presented picture (effects included, controls not) at the shown size plus
  the sound PipeWire plays (before volume/mute), into a fragmented MP4
  (`~/Videos/Veyra/Veyra-<date>-<time>.mp4`). One RgbToNv12 pass per frame and
  a copy into the command slot's host buffer, read when the slot comes round
  again, so the render thread never waits; readback only exists while
  recording. Variable frame rate on the presentation clock, AAC 48 kHz with
  silence for gaps; a size change continues in `-2`, `-3`... Encoders:
  `av1_vaapi` (multiples of 16), `libsvtav1` (realtime preset), `libopenh264`,
  `libvpx-vp9`; a full encoder queue skips and counts frames.
- **Virtual camera** (V, Effects panel, or `--virtual-camera [/dev/videoN]`):
  the presented picture as NV12 (height 1080, picture aspect) written to a
  v4l2loopback device, which browsers, call apps and OBS see as a webcam. Same
  bounded readback as recording; the newest frame wins when the writer is
  behind. Needs the module: `sudo modprobe v4l2loopback exclusive_caps=1
  card_label="Veyra Virtual Camera"`.
- **Hardware decode**: VA-API whenever FFmpeg has a VA-API-capable decoder for
  the codec and a device opens (frames are downloaded as NV12/P010 into the
  normal upload path); `VEYRA_HWDEC=0` forces software.
- **Capture**: native V4L2 (mmap streaming), NV12 direct, YUYV via swscale,
  MJPEG via libavcodec, colorimetry from the driver. Live mode shows the
  newest frame and drops the oldest when the queue is full.
- **Frame generation (RIFE)** for export and file playback, see below.

## Frame generation

Practical-RIFE (hzwer, MIT) between consecutive pictures of the effect chain,
the same models the Windows RIFE backend uses, run natively on Vulkan compute
(no ONNX Runtime):

```
fg/OnnxEval     CPU evaluator of the RIFE export op set: folds what does not
                depend on the pictures (shapes, backwarp grid) and is the
                reference for the GPU kernels
fg/RifePlan     the graph planned for one input size: fp16 activation arena
                with lifetime-based reuse, reshape/split/transpose/channel
                concat as views, Conv+beta+residual+LeakyRelu and
                ConvTranspose+DepthToSpace fused, GridSample grid computed
                from the flow in fp32, dead steps dropped
fg/RifeVk       the kernels: shaders/RifeNet*.hlsl
fg/FrameInterpolator  sRGB packing (RIFE is trained on display-referred
                pictures; the chain is linear), the Windows motion-compensated
                shot-change test (a cut shows the later picture), a slot ring
```

**Models** (not in the repository): the vs-mlrt "v2" ONNX exports from
[AmusementClub/vs-mlrt, release external-models](https://github.com/AmusementClub/vs-mlrt/releases/tag/external-models):
`rife_v4.26.7z` (2X default) and `rife_v4.22_lite.7z` (3X default, like
Windows). Put the files from the archives' `rife_v2/` folders,
`rife_v4.26.onnx` and `rife_v4.22_lite.onnx`, in
`~/.local/share/Veyra/models/rife` (or any model folder of the Beauty search
order, or `--fg-model <file>`). The `rife/` folders of the same archives hold
another layout (input grid outside the graph) and are not supported.

**Export**: `veyra in.mkv --export out.mkv --fg 2|3` writes 1 or 2 generated
pictures between source frames at 2x / 3x the frame rate.

**Flow scale** (`--fg-scale 1|0.5|0.25`, Practical-RIFE's `scale`,
fg/RifeScale): the flow blocks run at a fraction of their usual resolution;
the graph's resize and flow factors are rewritten and the last block gets the
resizes the export left out. Export defaults to 1; playback uses 0.5 above 720
picture lines. The network input becomes a multiple of 64 / scale.

**Playback** (Effects panel -> Frame generation, `--fg 2|3`, G cycles
off/2X/3X; the choice and the flow resolution are stored in
veyra-linux.conf): source pictures go through the effects up to three frames
ahead of their time; each RIFE run is spread over several display refreshes
(budget: refresh interval minus 1.5 ms, and in frames that take a new source
picture also minus that picture's measured GPU time for ingest, effects and
packing; calibrated continuously against GPU timestamps) because one run costs more than a refresh and shares the queue
with Qt Quick. A picture that cannot be ready in time is not computed, one that
is not ready when the next is due is skipped (the panel status counts them);
source frames never wait. At most one picture per display refresh is
generated: 30 fps at 3X on 60 Hz computes the middle picture only, 60 fps on
60 Hz none (the status shows the effective multiplier).

**Live capture**: a live source has no frame ahead of the shown one, so frame
generation shows it on a delayed timeline: a picture's time is the driver's
capture timestamp (shifted to the arrival clock), and the display follows
that clock minus a delay. The delay is how far behind its source time each
in-between picture can be shown: predicted when its job is admitted (the
network's steps fill the rest of that frame and then whole refreshes, and
the picture is shown in the recording of the frame that runs its last step)
and measured when it is ready, tracked as mean + 3 deviations + 2 ms. The
phase between capture and display drifts slowly, so the delay follows it
(20-27 ms at 1080p60 on 120 Hz, a sawtooth of about a minute) instead of
always covering the worst phase with a whole refresh; it never goes below
half an interval plus a refresh, or 20 ms (lower floors dropped pictures when
the phase wraps), nor above 100 ms. That
delay is added latency; the panel status shows it, and the log prints a
`live latency` line every second (driver timestamp -> dequeued -> queued ->
recorded, plus the display delay). Frames whose successor is already due are
dropped before frame generation, so a backlog never builds up.
`VEYRA_SIMULATE_LIVE=1` plays a file as a live source (frames released at
their time) for tests without a capture device; `VEYRA_REFRESH_HZ` overrides
the detected refresh rate (a headless KWin only draws at 60 Hz).

Measured with a USB3 capture card (1080p60 YUYV) on a 120 Hz display, RX 7700,
rife_v4.26 at scale 0.5: 60 in-between pictures per second, display delay
23.4 ms on average over 4 minutes (29 ms with the earlier fixed formula), 2
late pictures after startup. About 16 ms between the driver's frame-start timestamp
and the dequeue is the USB transfer of one frame (MJPEG measured 19 ms, so
YUYV stays the default); YUYV becomes NV12 in one pass in the capture reader
(about 0.8 ms). With the GPU in its default power profile the RX 7700 runs
this load at 1.5-1.8 GHz and the network takes 10-11 ms instead of 8.5 ms,
enough to fall behind in motion; `power_dpm_force_performance_level=high`
keeps it at full clock. Fullscreen 1080p (NIS on, network 1920x1152 at scale
0.5, 9.6 ms per picture): 60 in-between pictures per second over 3 minutes,
display delay 29 ms, GPU about 66% busy; the source work (ingest, denoise,
SMAA T2x, NIS, pack) measured 1.2 ms of GPU per source picture.

On Wayland a capture source presents without the vsync wait by default
(mailbox: the compositor never tears and still paces Qt Quick to the refresh,
but a finished frame replaces a queued one instead of waiting behind it);
`--vsync` keeps FIFO. A capture stream that delivers nothing for 2 s (a
console in rest mode, a card that stopped sending) is restarted, then every
6 s until frames come back, so the picture returns when the source wakes
without reopening Veyra. A device error restarts it at once; while the node
is gone (a reset or re-plug) the open is retried twice a second, and a stream
that stalls within its first 120 frames (a card just reset often sends a
frame or two, then nothing) is restarted after 0.6 s of silence. Measured
with an xHCI rebind of the card's controller: picture back 1.4 s after the
rebind and steady after 3.5 s (before: 6-8 s).

Repeated pictures of a capture source are dropped (like the Windows app's
"remove duplicate frames", automatic mode): a game locked to 30 fps behind a
60 Hz capture sends every picture twice, so frame generation interpolated
between two equal pictures and then across a doubled step (moving content
advanced on 30 uneven beats a second). The decoder compares each sample with
the last kept picture on the CPU (the first plane: YUYV whole, or luma); a
sample with at most 16 components off by more than 2 is a repeat. On the
UltraSemi card with 30 fps PS5 games, repeats never differed by more than 2.
A nearly still scene with a small, slow animation changed only 7 components
by more than 3 (max 4) but always 397 or more by more than 2; the first
threshold (1/40000 of the components above 4) took those pictures for repeats
and the animation shook (content measured 22.5 instead of 30 fps). A noisier
card keeps every picture.
A repeat later than 60 ms after the kept picture is kept, so stills keep
refreshing. Kept pictures keep their capture time, so pairs span the real
33 ms and 2X shows 60 distinct, evenly spaced pictures a second (measured:
30 source + 30 generated per second, late 1 in 4000). The display delay rises
by half a content period with frame generation (22 -> 33 ms at 30 fps: the
in-between picture needs the next real one). `VEYRA_CAPTURE_DEDUP=0` keeps
repeats. Filling 120 Hz from 30 fps (4X, 90 generated pictures a second) does
not fit an RX 7700 at 1080p: rife_v4.26 9.5 ms and rife_v4.22_lite 9.8 ms per
picture at flow scale 0.5, 7.5 ms at 0.25.

Even cadence: the log line `fg ... held 1/2/3/4+=` counts, per second, how many
refreshes each new picture stayed on screen (from the swap times). With 2X of
a 30 fps game on 120 Hz every picture should hold 2. It measured 1 and 3
alternately (27/6/27) for long stretches although nothing was late: the
pictures were due right at a refresh boundary, and the record time (about a
millisecond of jitter) and the slowly moving display delay put them
alternately on either side. Pictures are now picked against a steady grid
locked to the refresh period (`PlaybackEngine::frameGrid`), and a picture
stays up at least its spacing minus half a refresh (`FgPlayback::present`).
Measured over 2 minutes of a 30 fps game: 98.4% of the pictures held exactly
2 refreshes (before: about half alternated 1/3), display delay unchanged
(about 32 ms).

Screen-edge repair (`fg/BorderGuard`, the Windows app's "画面边缘修补",
off by default there too): content entering or leaving the screen exists in
only one source picture, so the network smears the borders. A small
coarse-to-fine block matcher estimates motion in the border strips of each
source picture against the one before it (640x360, coarse 160x90, with a
forward-backward check), and one-sided content is forward-splatted to the
generated time and written into the 4 border bands (8% of the size); the
interior is never touched (verified bit-identical). Shaders FgBorder*.hlsl,
ported to storage buffers. Cost on the RX 7700 at 1080p: 0.2 ms per source
picture. Measured against ground truth (the middle picture of three): on a
30 fps PS5 capture the border bands went 40.66 -> 40.64 dB; on a synthetic
pan (12 px per picture) 37.63 -> 37.71 dB. The top edge, where content left,
improved from MSE 63 to 10 in its first rows, but the network's errors reach
about 40 px into the border while only the strip that leaves within one
picture can be rebuilt. So it stays off: `edgeRepair=true` under `[fg]` in
~/.config/Veyra/veyra-linux.ini turns it on for playback, and
`VEYRA_FG_BORDER=1` / `0` forces it for any run, including export.

Sound of a capture device: a USB capture card exposes its HDMI audio as a
separate sound card on the same USB device. Veyra finds it through sysfs (the
video node's USB device, its sound card, the PipeWire source of that card)
and forwards it to its playback stream with ~5 ms PipeWire quanta, so volume,
mute and recording apply to it. The sound is queued as long as the picture
takes to reach the screen (USB transfer, half a refresh, the frame
generation delay, one refresh to present, minus ~10 ms of sound path), so the
two stay in step; older samples are dropped above that and silence fills
below it, with 10 ms of tolerance. When no sound arrives for 1 s (the card was
reset or re-plugged: its PipeWire source is a new node), the stream
reconnects to the card's new source, retried every second; measured 0.6 s
after the picture came back.

Without `width`/`height` in the spec (opening a device from the panel), the
mode is chosen from the device's list: highest frame rate first, then exactly
1920x1080, then the largest 16:9 mode up to 1080p. The UltraSemi card's
driver default is 2560x1600 at 30 fps, which rescaled and stretched a 1080p60
console to 16:10 at half the rate with twice the transfer time (34 ms).

The same card's firmware sometimes stops answering (UVC probe control
queries time out with -110, then VIDIOC_S_FMT fails with EIO) until it is
replugged; rebinding its xHCI controller revives it.
`tools/linux/capture-card-watchdog.sh` does that automatically when the
kernel reports the hang (install it with the .service next to it, as root;
`CARD=vendor:product` selects the card, at most one reset a minute); Veyra
then picks the picture and the sound up again by itself.

A UltraSemi USB3 card (345f:2131) that the kernel had autosuspended after a
night without signal no longer answered at all (descriptor reads timed out,
port power cycling did not help); rebinding its xHCI controller brought it
back. Keeping the card out of autosuspend avoids that:
`ACTION=="add", SUBSYSTEM=="usb", ATTR{idVendor}=="345f", ATTR{idProduct}=="2131", ATTR{power/control}="on"`
in a udev rule.

Static pixels keep the sources: the network warps with a flow computed at
reduced resolution (scale 0.5 at 1080p), which erodes thin static detail, so
on a 120 Hz display static text alternated sharp/eroded and trembled. Where
the earlier and newer source pictures agree within capture noise (mean change
over a 9x9 area below 1.5/255, fully generated above 3/255), the in-between
picture is their blend at the timestep (RifeFrameUnpack.hlsl). Measured on a
lossless PS5 menu capture: frame-to-frame change on static text 11.7-18.8 ->
0.3-0.4 (the raw capture: 0.6-0.8); on the moving known-answer clip quality
is unchanged (23.83 dB at scale 0.5, 29.87 dB at scale 1). SMAA T2x (temporal)
also makes static text on captured video shimmer (4-6 against 0.8 for SMAA
alone): the capture has no camera jitter to accumulate.

`VEYRA_FG_ASYNC=1` runs the network whole on an async compute queue (a
compute-only queue family, buffers shared by both families) instead of in
slices inside Qt Quick's frames; results are picked up by the next frame
after they complete. It stays opt-in: measured on the 120 Hz display it
needed 16.4 ms from submission to a usable picture (the result is seen two
frames later) against 12 ms for the slices, so a 31-33 ms delay instead of 29.

While something plays, Veyra holds an org.freedesktop.ScreenSaver inhibition:
capture gameplay gives the desktop no input, which would otherwise blank the
screen.

Cost on an RX 7700 (RADV), rife_v4.26 per picture, GPU busy (runs back to
back; an idle GPU lowers its clocks and measures 20-30% slower): 13.9 ms at
1920x1088 with scale 1, 8.5 ms at 1920x1152 with scale 0.5, 7.8 ms for the
next pair of a sequence and 7.0 ms for another timestep of the same pair.
In a headless KWin at 60 Hz a 1080p 30 fps file (and the same file as a
simulated live source) shows a new picture every refresh at 2X and 3X
(scale 0.5). 1080p60 at 2X needs a 120 Hz or faster display; at 120 Hz each
pair has about 11.7 ms of budget for 7.8 ms of network (not measured on a
real display here). Quality on the known-answer clip below: 42.2 dB at
scale 1, 41.4 dB at 0.5, 39.8 dB at 0.25 (blending 31.6 dB).

Kernels and fusions that got there (same session, rife_v4.26, scale 1):
2 or 4 output pixels per thread in the 3x3 convolutions (15.8 -> 10.3 ms of
convolution), element-wise and resize kernels without per-element index
division (3.1 + 3.9 -> 1.7 + 1.1 ms), sub-pixel deconvolution for the
deep low-resolution layers, grid sample by operand part, the flow
accumulation (Mul -> Add -> Mul) as one step with two outputs, the
per-block warps and the upsampled mask/features folded into the next
block's downscaling resize (sampled where it reads them instead of written
at full resolution), and encoder reuse: the planner tags the steps whose batch n depends only on
picture n; for the next pair of a sequence the later picture's features
move to batch 0 and only the new picture is encoded, for another timestep
of the same pair nothing is (`--selftest` checks both are bit-identical to
full runs). Packed fp16 arithmetic and 32 output channels per thread were
tried and gained nothing.

An experimental cooperative-matrix convolution (`VEYRA_FG_COOP=1`,
shaders/RifeNetConvCoop.hlsl) is correct but slower on this GPU.

Checks: `--selftest` compares the GPU network with the CPU reference at
512x256 (max difference 7.5e-4) and times 1920x1088;
`tools/rife_models/check_cpu_eval.py` checks the CPU reference against ONNX
Runtime (7e-7); `tools/rife_models/check_interpolation.py` exports a 30 fps
panning clip with a known answer back to 60 fps: 42.2 dB luma PSNR against the
dropped frames (blend 31.6 dB, repeat 26.4 dB), better than blending in every
pair.

## Not ported

| Feature | Why not (yet) |
| --- | --- |
| NVIDIA NGX (DLSS SR/RR, RTX Video, DLSS-G) | Windows D3D12 runtime; NVIDIA ships no RTX Video for Linux. Not testable here (AMD GPU). |
| AMD AI denoise (ZLUDA + NGX worker), AMF video SR, XeSS SR/FG, FSR FG, VFG | Windows-only DLLs/APIs. Frame generation on Linux is RIFE on Vulkan (above). |
| HUD / subtitle protection (HudProtect, HudLock, SubtitleHold) | They protect generated frames from game/console capture; not ported yet. |
| HDR output | Qt Quick can request an HDR swapchain (`QSG_RHI_HDR`), but the monitor here reports "HDR: incapable", so it cannot be verified; HDR sources are tone-mapped to SDR. |
| Live translation | Needs sherpa-onnx for Linux and its models (downloads) plus an audio tap; the UI side is Qt. |
| Moonlight, PS5 Remote Play (Chiaki), Xbox streaming | Network sources that need the user's host/console to test; not started. |

## Build

Dependencies (openSUSE Tumbleweed names; other distributions have the same
libraries):

```sh
sudo zypper install cmake ninja gcc-c++ qt6-base-devel qt6-declarative-devel \
  vulkan-devel vulkan-headers vulkan-validationlayers pipewire-devel \
  ffmpeg-8-libavcodec-devel ffmpeg-8-libavformat-devel ffmpeg-8-libavutil-devel \
  ffmpeg-8-libswscale-devel ffmpeg-8-libswresample-devel
```

DXC is not packaged by most distributions. Unpack the official Linux release
of [microsoft/DirectXShaderCompiler](https://github.com/microsoft/DirectXShaderCompiler/releases)
into `deps/dxc` (git-ignored) or pass `-DVEYRA_DXC=/path/to/dxc`. CI pins
`linux_dxc_2026_09_28.x86_x64.tar.gz` (v1.9.2609) by SHA-256.

```sh
cmake -S . -B build/linux -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build/linux
ctest --test-dir build/linux --output-on-failure
build/linux/linux/veyra video.mkv
sudo cmake --install build/linux          # bin/veyra, share/veyra/shaders, .desktop, icon
```

Options: `-DVEYRA_LINUX_APP=OFF` builds only the OBS filter;
`-DVEYRA_LINUX_OBS_FILTER=OFF` skips it (skipped automatically when libobs is
not installed). See [OBS_FILTER.md](OBS_FILTER.md) for the filter.

## Run

```
veyra [file|url|/dev/videoN]              no input: open one from the window
veyra in.mkv --export out.mkv [--encoder libsvtav1] [--quality 30] [--size 1280x720]
veyra --list-capture                      capture devices/formats and v4l2loopback outputs (does not stream)
veyra --probe <file>                      streams, packets, time span, audio level (checks exports/recordings)
veyra --selftest                          GPU correctness tests (ingest + effects)
veyra --bench <file> [frames]             headless decode + ingest throughput
```

Effect flags for one run (stored settings untouched): `--no-effects`,
`--denoise`, `--grade <exposure>`, `--aa fxaa|smaa|smaa-t2x|mlaa`,
`--nis [sharpness]`, `--lut <file.cube|name> [strength]`, `--beauty [restore]`. Recording / camera:
`--record <dir>`, `--record-encoder <name>`, `--virtual-camera [/dev/videoN]`.
Other options: `--fullscreen`, `--loop`, `--start <sec>`,
`--volume <0-150>`, `--no-audio`, `--no-vsync`, `--vsync`, `--panel`, `--` (end of options), `--no-ui`,
`--validation`, `--log <file>`, `--verbose`; `veyra --help` lists all.
Capture options: `/dev/video0?width=1920&height=1080&fps=60&format=nv12`.

Keys: Space pause, ←/→ ∓5 s, ↓/↑ ∓60 s, F / F11 / double-click fullscreen,
Esc leave fullscreen / quit, M mute, 9/0 volume, Tab effects panel, Ctrl+O
open, D denoise, C colour, A anti-aliasing (cycle), N NIS, [ ] NIS sharpness,
R record, V virtual camera.
`VEYRA_VK_DEVICE=<index>` selects the Vulkan device, `VEYRA_SHADER_DIR`
overrides the shader location, `VEYRA_HWDEC=0` disables hardware decode.

## Verification (2026-12-02, this machine)

openSUSE Tumbleweed 20261130, KDE Wayland, AMD Radeon RX 7700 (RADV, Mesa
26.2.8), Qt 6.12.1, FFmpeg 8 (libavcodec 62), PipeWire 1.6, DXC v1.9.2609.

| Check | Result |
| --- | --- |
| `--selftest --validation`, RADV and lavapipe | ingest 6/6 (max error 4.9e-4) + effects 20/20 (incl. LUT identity / channel swap / missing file), no validation messages |
| `--lut` export (9³ .cube) | LUT resolved from the store, manifest SHA-256 equals `sha256sum` of the file |
| Live recording in the headless KWin, validation on | 1280×720 av1_vaapi: 300/300 frames, 0 skipped; AAC track decodes at −18.6 dBFS RMS vs −18.4 for the source (played at volume 0: the tap is before volume). libsvtav1 realtime: 0 skipped. With every effect + LUT + `--grab`: no validation messages |
| Beauty networks vs a CPU evaluation of the same model files (`--selftest`, RADV and lavapipe) | YuNet: input preparation exact, the three heads within 4.5e-6 relative; face mesh: 1404 landmarks + face flag on two crops within 1.7e-5 relative; no validation messages |
| Beauty stage | a frame without faces is bit-identical; "all skin" smoothing on a noisy skin-tone frame lowers the variance 2.8e-4 → 1.5e-6; playback with beauty + SMAA at 60 fps in the headless KWin, validation on; export 1080p → 720p ffv1 75 fps |
| Loop playback | 60 fps through each wrap (fixed here: libopenh264 rejected packets after the end-of-stream flush, so a drained decoder is re-opened) |
| Window in a private headless `kwin_wayland --virtual`, all effects + `--start 2`, validation on | no validation messages, 60 fps steady; `--grab` screenshots show video, controls and panel |
| Effects at 1080p | ~0.2 ms CPU record per frame; GPU time not measured separately |
| Audio | PipeWire stream plays; A/V offset logged ±tens of ms (presented frames, not measured at the speaker) |
| Export promo 1080p60 | av1_vaapi 86 fps, libopenh264 (720p + NIS) 71.5 fps, libsvtav1 75 fps; untouched export vs source luma PSNR 44.3 dB, mean Y 84.93 → 85.03 |
| VA-API AV1 decode | 255 fps (+0.13 ms upload); dav1d ~370 fps on this CPU |
| `--list-capture` | lists the USB capture card (YUYV/MJPEG); no v4l2loopback device present |

Known issues found here: `av1_vaapi` (Mesa 26, RADV NAVI32) writes a
1920×1082 stream for a 1920×1080 export (two extra rows in every decoder);
sizes that are multiples of 16 are exact, so auto mode only uses it there.
openSUSE's FFmpeg has no H.264/HEVC decoders of its own (H.264 goes to
single-threaded `libopenh264`, HEVC is missing), so those cannot use VA-API;
Packman's FFmpeg or another distribution's has them.

Not verified: NVIDIA and Intel GPUs, X11 sessions, pacing on the real screen
(the monitor was in DPMS off during these runs, which also explains an
earlier ~20 Hz FIFO reading), HDR sources on real content, 4K, long playback,
actual V4L2 streaming (the capture card on this machine was not opened, by
project rule), the UI export and capture flows by clicking. The virtual camera
writer was not run: v4l2loopback is not installed here (only the "no device"
path was checked). Recording: a window resize mid-recording (new file),
A/V offset at the speaker, and long recordings were not measured. Beauty on real
faces: no picture with faces is available on this machine (the user's own
pictures were not used), so detection, tracking and the masks on real faces
were not seen here; the networks themselves are checked against the CPU
reference.
