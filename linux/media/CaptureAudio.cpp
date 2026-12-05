// SPDX-License-Identifier: GPL-3.0-only
#include "media/CaptureAudio.h"

#include "common/Log.h"
#include "media/AudioOutput.h"

#include <pipewire/pipewire.h>
#include <spa/param/audio/format-utils.h>
#include <spa/utils/result.h>

#include <filesystem>
#include <fstream>
#include <format>
#include <mutex>

namespace veyra::lnx::media {
namespace {
constexpr const char* kComponent = "capture-audio";
std::once_flag gInit;

void onProcess(void* data) { static_cast<CaptureAudio*>(data)->process(); }

void onStateChanged(void*, pw_stream_state, pw_stream_state state, const char* error)
{
    if (state == PW_STREAM_STATE_ERROR) log::error(kComponent, std::string("stream error: ") + (error ? error : "?"));
    else log::trace(kComponent, std::string("stream state ") + pw_stream_state_as_string(state));
}

const pw_stream_events kEvents = [] {
    pw_stream_events e{};
    e.version = PW_VERSION_STREAM_EVENTS;
    e.state_changed = onStateChanged;
    e.process = onProcess;
    return e;
}();

// /dev/videoN -> the ALSA card number of a sound card on the same USB device, or -1; `id`
// receives the card's ALSA id (/sys/class/sound/cardN/id, e.g. "Video").
int soundCardOfUnchecked(const std::string& spec, std::string& id)
{
    namespace fs = std::filesystem;
    std::string path = spec.substr(0, spec.find('?'));
    if (path.rfind("v4l2://", 0) == 0) path = path.substr(7);
    std::error_code ec;
    const fs::path node = fs::path("/sys/class/video4linux") / fs::path(path).filename() / "device";
    const fs::path usbInterface = fs::canonical(node, ec);
    if (ec) return -1;
    const fs::path usbDevice = usbInterface.parent_path();
    for (const auto& iface : fs::directory_iterator(usbDevice, ec)) {
        const fs::path sound = iface.path() / "sound";
        if (!fs::is_directory(sound, ec)) continue;
        for (const auto& card : fs::directory_iterator(sound, ec)) {
            const std::string name = card.path().filename().string();
            if (name.rfind("card", 0) != 0 || name.size() <= 4) continue;
            std::ifstream in(card.path() / "id");
            std::getline(in, id);
            return std::atoi(name.c_str() + 4);
        }
    }
    return -1;
}

// The card's sysfs directories vanish while it drops off the bus, exactly when this runs: an
// iterator step can throw then (only the iterators' construction takes the error_code).
int soundCardOf(const std::string& spec, std::string& id)
{
    try {
        return soundCardOfUnchecked(spec, id);
    } catch (const std::filesystem::filesystem_error&) {
        return -1;
    }
}

// The node.name of the PipeWire audio source for ALSA card `card` (a registry round trip).
struct SourceLookup {
    int card = -1;
    std::string cardId;
    std::string nodeName;
    std::string description;
    bool done = false;
    int seq = 0;
    pw_thread_loop* loop = nullptr;
};

void onGlobal(void* data, uint32_t, uint32_t, const char* type, uint32_t, const spa_dict* props)
{
    auto* l = static_cast<SourceLookup*>(data);
    if (!props || std::string(type) != PW_TYPE_INTERFACE_Node || !l->nodeName.empty()) return;
    const char* mediaClass = spa_dict_lookup(props, PW_KEY_MEDIA_CLASS);
    const char* name = spa_dict_lookup(props, PW_KEY_NODE_NAME);
    if (!mediaClass || !name || std::string(mediaClass) != "Audio/Source") return;
    // Registry globals carry only some properties: the card is known from object.path
    // ("alsa:acp:<card id>:..." from the ACP profiles, "alsa:pcm:<card>:..." otherwise), or
    // from api.alsa.card when present.
    const char* path = spa_dict_lookup(props, PW_KEY_OBJECT_PATH);
    const char* card = spa_dict_lookup(props, "api.alsa.card");
    const std::string objectPath = path ? path : "";
    const bool match = (card && std::atoi(card) == l->card) ||
        (!l->cardId.empty() && objectPath.rfind("alsa:acp:" + l->cardId + ":", 0) == 0) ||
        objectPath.rfind(std::format("alsa:pcm:{}:", l->card), 0) == 0;
    if (!match) return;
    l->nodeName = name;
    const char* desc = spa_dict_lookup(props, PW_KEY_NODE_DESCRIPTION);
    l->description = desc ? desc : name;
}

void onCoreDone(void* data, uint32_t id, int seq)
{
    auto* l = static_cast<SourceLookup*>(data);
    if (id == PW_ID_CORE && seq == l->seq) {
        l->done = true;
        pw_thread_loop_signal(l->loop, false);
    }
}

bool findSource(pw_thread_loop* loop, SourceLookup& lookup)
{
    lookup.loop = loop;
    pw_thread_loop_lock(loop);
    pw_context* context = pw_context_new(pw_thread_loop_get_loop(loop), nullptr, 0);
    pw_core* core = context ? pw_context_connect(context, nullptr, 0) : nullptr;
    bool ok = false;
    if (core) {
        pw_registry* registry = pw_core_get_registry(core, PW_VERSION_REGISTRY, 0);
        pw_registry_events registryEvents{};
        registryEvents.version = PW_VERSION_REGISTRY_EVENTS;
        registryEvents.global = onGlobal;
        pw_core_events coreEvents{};
        coreEvents.version = PW_VERSION_CORE_EVENTS;
        coreEvents.done = onCoreDone;
        spa_hook registryListener{}, coreListener{};
        pw_registry_add_listener(registry, &registryListener, &registryEvents, &lookup);
        pw_core_add_listener(core, &coreListener, &coreEvents, &lookup);
        lookup.seq = pw_core_sync(core, PW_ID_CORE, 0);
        while (!lookup.done) {
            if (pw_thread_loop_timed_wait(loop, 2) != 0) break;   // 2 s without an answer
        }
        ok = lookup.done;
        spa_hook_remove(&coreListener);
        spa_hook_remove(&registryListener);
        pw_proxy_destroy(reinterpret_cast<pw_proxy*>(registry));
        pw_core_disconnect(core);
    }
    if (context) pw_context_destroy(context);
    pw_thread_loop_unlock(loop);
    return ok;
}
} // namespace

CaptureAudio::~CaptureAudio() { close(); }

bool CaptureAudio::open(const std::string& videoDevice, AudioOutput& output, std::string& error)
{
    close();
    error.clear();
    device_ = videoDevice;
    output_ = &output;
    if (!connect(error)) {
        output_ = nullptr;
        return false;
    }
    wanted_ = true;
    maintainStop_ = false;
    maintainer_ = std::thread([this] { maintainLoop(); });
    return true;
}

void CaptureAudio::close()
{
    wanted_ = false;
    if (maintainer_.joinable()) {
        {
            std::lock_guard lock(maintainMutex_);
            maintainStop_ = true;
        }
        maintainWake_.notify_all();
        maintainer_.join();
    }
    disconnect();
    output_ = nullptr;
}

void CaptureAudio::maintainLoop()
{
    std::unique_lock lock(maintainMutex_);
    while (!maintainWake_.wait_for(lock, std::chrono::milliseconds(250), [this] { return maintainStop_; })) {
        lock.unlock();
        if (output_) output_->maintain();   // PipeWire restarted under the output stream
        maintain();
        lock.lock();
    }
}

std::string CaptureAudio::description() const
{
    std::lock_guard lock(descriptionMutex_);
    return description_;
}

void CaptureAudio::maintain()
{
    if (!wanted_.load(std::memory_order_relaxed)) return;
    const auto now = std::chrono::steady_clock::now();
    const auto last = std::chrono::steady_clock::time_point(std::chrono::steady_clock::duration(lastData_.load(std::memory_order_relaxed)));
    if (stream_ && now - last < std::chrono::seconds(1)) return;
    if (now - lastAttempt_ < std::chrono::seconds(1)) return;
    lastAttempt_ = now;
    if (!lostLogged_) log::warn(kComponent, "no sound from the capture card for 1 s; reconnecting");
    lostLogged_ = true;
    disconnect();
    std::string error;
    if (connect(error)) lostLogged_ = false;
    else log::trace(kComponent, "reconnect: " + (error.empty() ? std::string("no sound card yet") : error));
}

bool CaptureAudio::connect(std::string& error)
{
    std::string cardId;
    const int card = soundCardOf(device_, cardId);
    if (card < 0) return false;   // no sound card on that USB device
    std::call_once(gInit, [] { pw_init(nullptr, nullptr); });
    loop_ = pw_thread_loop_new("veyra-capture-audio", nullptr);
    if (!loop_ || pw_thread_loop_start(loop_) < 0) {
        error = "pw_thread_loop failed";
        disconnect();
        return false;
    }
    SourceLookup lookup;
    lookup.card = card;
    lookup.cardId = cardId;
    if (!findSource(loop_, lookup) || lookup.nodeName.empty()) {
        error = std::format("no PipeWire source for ALSA card {} (is PipeWire running?)", card);
        disconnect();
        return false;
    }
    pw_properties* props = pw_properties_new(PW_KEY_MEDIA_TYPE, "Audio", PW_KEY_MEDIA_CATEGORY, "Capture",
        PW_KEY_MEDIA_ROLE, "Game", PW_KEY_APP_NAME, "Veyra", PW_KEY_APP_ICON_NAME, "io.github.veyra.Veyra",
        PW_KEY_TARGET_OBJECT, lookup.nodeName.c_str(), "node.dont-reconnect", "true", nullptr);
    pw_properties_setf(props, PW_KEY_NODE_LATENCY, "256/%u", kRate);   // ~5 ms
    pw_thread_loop_lock(loop_);
    stream_ = pw_stream_new_simple(pw_thread_loop_get_loop(loop_), "Veyra capture sound", props, &kEvents, this);
    if (!stream_) {
        pw_thread_loop_unlock(loop_);
        error = "pw_stream_new_simple failed";
        disconnect();
        return false;
    }
    uint8_t buffer[1024];
    spa_pod_builder builder = SPA_POD_BUILDER_INIT(buffer, sizeof(buffer));
    spa_audio_info_raw info{};
    info.format = SPA_AUDIO_FORMAT_F32;
    info.rate = kRate;
    info.channels = kChannels;
    info.position[0] = SPA_AUDIO_CHANNEL_FL;
    info.position[1] = SPA_AUDIO_CHANNEL_FR;
    const spa_pod* params[1] = {spa_format_audio_raw_build(&builder, SPA_PARAM_EnumFormat, &info)};
    const int r = pw_stream_connect(stream_, PW_DIRECTION_INPUT, PW_ID_ANY,
        pw_stream_flags(PW_STREAM_FLAG_AUTOCONNECT | PW_STREAM_FLAG_MAP_BUFFERS | PW_STREAM_FLAG_RT_PROCESS), params, 1);
    pw_thread_loop_unlock(loop_);
    if (r < 0) {
        error = std::format("pw_stream_connect: {}", spa_strerror(r));
        disconnect();
        return false;
    }
    lastData_.store(std::chrono::steady_clock::now().time_since_epoch().count(), std::memory_order_relaxed);
    {
        std::lock_guard lock(descriptionMutex_);
        description_ = lookup.description;
    }
    log::info(kComponent, std::format("{} (ALSA card {}) -> playback, {} Hz x{}", description_, card, kRate, kChannels));
    return true;
}

void CaptureAudio::disconnect()
{
    if (loop_) pw_thread_loop_stop(loop_);
    if (stream_) pw_stream_destroy(stream_);
    if (loop_) pw_thread_loop_destroy(loop_);
    stream_ = nullptr;
    loop_ = nullptr;
}

void CaptureAudio::process()
{
    pw_buffer* b = pw_stream_dequeue_buffer(stream_);
    if (!b) return;
    const spa_data& d = b->buffer->datas[0];
    if (d.data && d.chunk && output_) {
        const uint32_t offset = std::min(d.chunk->offset, d.maxsize);
        const uint32_t size = std::min(d.chunk->size, d.maxsize - offset);
        const size_t frames = size / (sizeof(float) * kChannels);
        if (frames) {
            lastData_.store(std::chrono::steady_clock::now().time_since_epoch().count(), std::memory_order_relaxed);
            output_->pushLive(reinterpret_cast<const float*>(static_cast<const uint8_t*>(d.data) + offset), frames,
                delay_.load(std::memory_order_relaxed));
        }
    }
    pw_stream_queue_buffer(stream_, b);
}

} // namespace veyra::lnx::media
