#pragma once

// Vulkan counterpart of veyra::gfx::D3D12DeviceContext (Playbook 6.1/6.2):
// one physical device, one universal (graphics+compute) queue, one timeline
// semaphore and a rotating command-slot ring. The ring is the only owner of
// timeline signal values, the same rule the D3D12 fence follows.
//
// Each command slot also owns a host-visible upload buffer that is reset when
// the slot is reacquired, so per-frame constants and staging copies need no
// extra synchronisation: the slot wait already proves the GPU is done with it.

#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace veyra::lnx::gfx {

struct AdapterInfo {
    std::string name;
    std::string driverName;
    std::string driverInfo;
    uint32_t vendorId = 0;
    uint32_t deviceId = 0;
    uint32_t apiVersion = 0;
    VkPhysicalDeviceType type = VK_PHYSICAL_DEVICE_TYPE_OTHER;
    uint64_t deviceLocalBytes = 0;
    std::array<uint8_t, VK_UUID_SIZE> uuid{};

    bool isNvidia() const { return vendorId == 0x10DE; }
    bool isAmd() const { return vendorId == 0x1002; }
    bool isIntel() const { return vendorId == 0x8086; }
    bool isSoftware() const { return type == VK_PHYSICAL_DEVICE_TYPE_CPU; }
};

struct ContextDesc {
    bool validation = false;          // VK_LAYER_KHRONOS_validation when installed
    uint32_t commandSlotCount = 3;
    uint32_t requiredVendorId = 0;    // 0: best hardware device
    int deviceIndex = -1;             // explicit pick; VEYRA_VK_DEVICE overrides when set
    bool presentation = false;        // enable VK_KHR_swapchain
    // Adopted instance (e.g. created by QVulkanInstance with the surface
    // extensions). Not destroyed by shutdown().
    VkInstance externalInstance = VK_NULL_HANDLE;
    VkDeviceSize uploadBytesPerSlot = 32ull << 20; // grows on demand
};

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t layers = 1;
    // Tracked state for the next barrier (single-queue use).
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkPipelineStageFlags2 stage = VK_PIPELINE_STAGE_2_NONE;
    VkAccessFlags2 access = VK_ACCESS_2_NONE;

    bool valid() const { return image != VK_NULL_HANDLE; }
};

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
};

struct UploadAlloc {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    void* cpu = nullptr;
};

struct CommandFrame {
    uint32_t slot = 0;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    bool async = false;   // recorded for the async compute queue (its own slots and upload rings)
};

class VulkanContext {
public:
    VulkanContext() = default;
    ~VulkanContext();
    VulkanContext(const VulkanContext&) = delete;
    VulkanContext& operator=(const VulkanContext&) = delete;

    // Order: instance (or adopt) -> physical device -> device + queue ->
    // timeline semaphore -> command slots. Every step logs its real result.
    bool initialize(const ContextDesc& desc, std::string& error);
    void shutdown(); // reverse order; waits for the device first

    bool initialized() const { return device_ != VK_NULL_HANDLE; }
    VkInstance instance() const { return instance_; }
    VkPhysicalDevice physicalDevice() const { return physical_; }
    VkDevice device() const { return device_; }
    VkQueue queue() const { return queue_; }
    uint32_t queueFamily() const { return queueFamily_; }
    VkSemaphore timeline() const { return timeline_; }
    const AdapterInfo& adapter() const { return adapter_; }
    // shaderFloat16 + storageBuffer16BitAccess enabled (fp16 storage buffers in shaders).
    bool float16Storage() const { return float16Storage_; }
    // VK_KHR_cooperative_matrix 16x16x16 fp16 -> fp32 enabled, with 64-lane compute subgroups.
    bool cooperativeMatrix64() const { return coopMatrix64_; }
    uint32_t commandSlotCount() const { return uint32_t(slots_.size()); }
    // VK_KHR_push_descriptor: passes bind per dispatch without descriptor pools.
    PFN_vkCmdPushDescriptorSetKHR pushDescriptorSet = nullptr;

    // Waits until the slot's previous submission retired, resets its pool and
    // upload cursor, and begins its command buffer.
    bool beginFrame(CommandFrame& frame);
    // Ends and submits. Optional binary semaphores serve the swapchain
    // (acquire wait / present signal). `signalled` receives the timeline value.
    // Records into a command buffer someone else owns and submits (Qt Quick's
    // frame). `slot` must only be reused once the GPU finished that frame
    // (Qt's currentFrameSlot() guarantees this); it selects the upload ring.
    void beginExternalFrame(uint32_t slot, VkCommandBuffer cmd, CommandFrame& frame);
    bool submitFrame(const CommandFrame& frame, VkSemaphore waitBinary,
        VkPipelineStageFlags2 waitStage, VkSemaphore signalBinary, uint64_t& signalled);
    bool waitValue(uint64_t value, uint64_t timeoutNs = 10'000'000'000ull);
    uint64_t completedValue() const;
    bool waitIdle();

    // Bump allocation from the frame's slot upload buffer (host coherent).
    bool allocUpload(const CommandFrame& frame, VkDeviceSize size, VkDeviceSize alignment,
        UploadAlloc& out);

    bool createImage2D(uint32_t width, uint32_t height, VkFormat format,
        VkImageUsageFlags usage, Image& out, const char* debugName = nullptr);
    // 1D / 2D / 3D (and single-layer arrays) for LUTs and pass dummies.
    bool createImage(VkImageViewType viewType, uint32_t width, uint32_t height, uint32_t depth, VkFormat format,
        VkImageUsageFlags usage, Image& out, const char* debugName = nullptr);
    void destroyImage(Image& image);
    bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, bool hostVisible,
        Buffer& out, const char* debugName = nullptr);
    void destroyBuffer(Buffer& buffer);

    // synchronization2 image barrier from the tracked state.
    static void transition(VkCommandBuffer cmd, Image& image, VkImageLayout layout,
        VkPipelineStageFlags2 stage, VkAccessFlags2 access);

    bool formatSupports(VkFormat format, VkFormatFeatureFlags2 features) const;

    // Async compute: a second queue from a compute-only family (none: false), so long compute
    // work (frame generation) runs beside Qt Quick's frames instead of inside them. Buffers are
    // created shared by both families; images stay exclusive to the graphics queue.
    // VEYRA_ASYNC_COMPUTE=0 turns it off.
    bool hasAsyncCompute() const { return asyncQueue_ != VK_NULL_HANDLE; }
    // Reset timestamp queries from the host, so a result reads as unavailable until the GPU
    // wrote it (a reset recorded in a command buffer that has not run yet leaves the old or,
    // for a new pool, undefined values readable). Command-buffer reset otherwise.
    void resetQueries(VkCommandBuffer cmd, VkQueryPool pool, uint32_t first, uint32_t count) const
    {
        if (hostQueryReset_) vkResetQueryPool(device_, pool, first, count);
        else vkCmdResetQueryPool(cmd, pool, first, count);
    }
    // Waits for the slot's previous submission, then begins its command buffer.
    bool beginAsyncFrame(CommandFrame& frame);
    // Submits after the graphics timeline reached `waitGraphics` (0: no wait); `signalled`
    // receives the async timeline value.
    bool submitAsync(const CommandFrame& frame, uint64_t waitGraphics, uint64_t& signalled);
    uint64_t asyncCompletedValue() const;
    bool waitAsync(uint64_t value, uint64_t timeoutNs = 1'000'000'000ull);
    // An empty graphics-queue submission that signals the graphics timeline once every command
    // submitted before it completed (e.g. Qt Quick's frame, which Veyra does not submit).
    bool signalGraphics(uint64_t& signalled);
    // An empty graphics-queue submission that waits for the async timeline to reach `value`:
    // the memory dependency that makes async compute results visible to graphics work
    // submitted after it (a host-observed counter alone does not).
    bool waitAsyncOnGraphics(uint64_t value);

private:
    struct Slot {
        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        uint64_t retireValue = 0;
        Buffer upload;
        VkDeviceSize uploadCursor = 0;
    };

    bool createInstance(const ContextDesc& desc, std::string& error);
    bool pickPhysicalDevice(const ContextDesc& desc, std::string& error);
    bool createDevice(const ContextDesc& desc, std::string& error);
    bool createSlots(const ContextDesc& desc, std::string& error);
    uint32_t findMemoryType(uint32_t bits, VkMemoryPropertyFlags props) const;
    void setName(VkObjectType type, uint64_t handle, const char* name) const;

    VkInstance instance_ = VK_NULL_HANDLE;
    bool ownsInstance_ = false;
    VkDebugUtilsMessengerEXT messenger_ = VK_NULL_HANDLE;
    PFN_vkSetDebugUtilsObjectNameEXT setObjectName_ = nullptr;
    VkPhysicalDevice physical_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties memoryProps_{};
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    bool float16Storage_ = false;
    bool coopMatrix64_ = false;
    uint32_t queueFamily_ = 0;
    VkSemaphore timeline_ = VK_NULL_HANDLE;
    uint64_t nextValue_ = 0;
    uint32_t nextSlot_ = 0;
    std::vector<Slot> slots_;
    uint32_t asyncFamily_ = UINT32_MAX;
    VkQueue asyncQueue_ = VK_NULL_HANDLE;
    bool hostQueryReset_ = false;
    VkSemaphore asyncTimeline_ = VK_NULL_HANDLE;
    uint64_t asyncNextValue_ = 0;
    uint32_t asyncNextSlot_ = 0;
    std::vector<Slot> asyncSlots_;
    AdapterInfo adapter_{};
};

const char* vkResultName(VkResult result);

} // namespace veyra::lnx::gfx
