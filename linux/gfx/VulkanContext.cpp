#include "gfx/VulkanContext.h"

#include "common/Log.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <format>

namespace veyra::lnx::gfx {
namespace {

constexpr const char* kComponent = "vk";

bool hasLayer(const char* name)
{
    uint32_t count = 0;
    vkEnumerateInstanceLayerProperties(&count, nullptr);
    std::vector<VkLayerProperties> layers(count);
    vkEnumerateInstanceLayerProperties(&count, layers.data());
    return std::any_of(layers.begin(), layers.end(),
        [&](const VkLayerProperties& l) { return std::strcmp(l.layerName, name) == 0; });
}

bool hasInstanceExtension(const char* name)
{
    uint32_t count = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> exts(count);
    vkEnumerateInstanceExtensionProperties(nullptr, &count, exts.data());
    return std::any_of(exts.begin(), exts.end(),
        [&](const VkExtensionProperties& e) { return std::strcmp(e.extensionName, name) == 0; });
}

bool hasDeviceExtension(VkPhysicalDevice device, const char* name)
{
    uint32_t count = 0;
    vkEnumerateDeviceExtensionProperties(device, nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> exts(count);
    vkEnumerateDeviceExtensionProperties(device, nullptr, &count, exts.data());
    return std::any_of(exts.begin(), exts.end(),
        [&](const VkExtensionProperties& e) { return std::strcmp(e.extensionName, name) == 0; });
}

VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT, const VkDebugUtilsMessengerCallbackDataEXT* data, void*)
{
    const std::string message = data && data->pMessage ? data->pMessage : "(null)";
    if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) log::error("vk-validation", message);
    else if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) log::warn("vk-validation", message);
    return VK_FALSE;
}

std::string versionString(uint32_t v)
{
    return std::format("{}.{}.{}", VK_API_VERSION_MAJOR(v), VK_API_VERSION_MINOR(v), VK_API_VERSION_PATCH(v));
}

const char* typeName(VkPhysicalDeviceType type)
{
    switch (type) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return "discrete";
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "integrated";
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return "virtual";
    case VK_PHYSICAL_DEVICE_TYPE_CPU: return "cpu";
    default: return "other";
    }
}

} // namespace

const char* vkResultName(VkResult r)
{
    switch (r) {
    case VK_SUCCESS: return "VK_SUCCESS";
    case VK_NOT_READY: return "VK_NOT_READY";
    case VK_TIMEOUT: return "VK_TIMEOUT";
    case VK_SUBOPTIMAL_KHR: return "VK_SUBOPTIMAL_KHR";
    case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
    case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
    case VK_ERROR_INITIALIZATION_FAILED: return "VK_ERROR_INITIALIZATION_FAILED";
    case VK_ERROR_DEVICE_LOST: return "VK_ERROR_DEVICE_LOST";
    case VK_ERROR_LAYER_NOT_PRESENT: return "VK_ERROR_LAYER_NOT_PRESENT";
    case VK_ERROR_EXTENSION_NOT_PRESENT: return "VK_ERROR_EXTENSION_NOT_PRESENT";
    case VK_ERROR_FEATURE_NOT_PRESENT: return "VK_ERROR_FEATURE_NOT_PRESENT";
    case VK_ERROR_INCOMPATIBLE_DRIVER: return "VK_ERROR_INCOMPATIBLE_DRIVER";
    case VK_ERROR_FORMAT_NOT_SUPPORTED: return "VK_ERROR_FORMAT_NOT_SUPPORTED";
    case VK_ERROR_SURFACE_LOST_KHR: return "VK_ERROR_SURFACE_LOST_KHR";
    case VK_ERROR_OUT_OF_DATE_KHR: return "VK_ERROR_OUT_OF_DATE_KHR";
    default: return "VK_ERROR_(other)";
    }
}

VulkanContext::~VulkanContext() { shutdown(); }

bool VulkanContext::initialize(const ContextDesc& desc, std::string& error)
{
    shutdown();
    if (!createInstance(desc, error) || !pickPhysicalDevice(desc, error) ||
        !createDevice(desc, error) || !createSlots(desc, error)) {
        log::error(kComponent, "initialize failed: " + error);
        shutdown();
        return false;
    }
    return true;
}

bool VulkanContext::createInstance(const ContextDesc& desc, std::string& error)
{
    if (desc.externalInstance != VK_NULL_HANDLE) {
        instance_ = desc.externalInstance;
        ownsInstance_ = false;
        log::info(kComponent, "instance adopted (presentation surface owner)");
        return true;
    }
    uint32_t loaderVersion = VK_API_VERSION_1_0;
    vkEnumerateInstanceVersion(&loaderVersion);
    if (loaderVersion < VK_API_VERSION_1_3) {
        error = "Vulkan loader " + versionString(loaderVersion) + " < 1.3";
        return false;
    }
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "Veyra";
    app.applicationVersion = VK_MAKE_API_VERSION(0, 2, 2, 2);
    app.pEngineName = "Veyra";
    app.apiVersion = VK_API_VERSION_1_3;

    std::vector<const char*> layers, extensions;
    const bool validation = desc.validation && hasLayer("VK_LAYER_KHRONOS_validation");
    if (desc.validation && !validation) log::warn(kComponent, "validation requested but VK_LAYER_KHRONOS_validation is not installed");
    if (validation) layers.push_back("VK_LAYER_KHRONOS_validation");
    const bool debugUtils = hasInstanceExtension(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    if (debugUtils) extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);

    VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    info.pApplicationInfo = &app;
    info.enabledLayerCount = uint32_t(layers.size());
    info.ppEnabledLayerNames = layers.data();
    info.enabledExtensionCount = uint32_t(extensions.size());
    info.ppEnabledExtensionNames = extensions.data();
    const VkResult r = vkCreateInstance(&info, nullptr, &instance_);
    if (r != VK_SUCCESS) {
        error = std::string("vkCreateInstance ") + vkResultName(r);
        return false;
    }
    ownsInstance_ = true;
    if (debugUtils) {
        setObjectName_ = reinterpret_cast<PFN_vkSetDebugUtilsObjectNameEXT>(
            vkGetInstanceProcAddr(instance_, "vkSetDebugUtilsObjectNameEXT"));
        if (validation) {
            auto create = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
                vkGetInstanceProcAddr(instance_, "vkCreateDebugUtilsMessengerEXT"));
            VkDebugUtilsMessengerCreateInfoEXT m{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
            m.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
            m.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
            m.pfnUserCallback = debugCallback;
            if (create) create(instance_, &m, nullptr, &messenger_);
        }
    }
    log::info(kComponent, std::format("instance created loader={} validation={}", versionString(loaderVersion), validation ? 1 : 0));
    return true;
}

bool VulkanContext::pickPhysicalDevice(const ContextDesc& desc, std::string& error)
{
    uint32_t count = 0;
    vkEnumeratePhysicalDevices(instance_, &count, nullptr);
    std::vector<VkPhysicalDevice> devices(count);
    vkEnumeratePhysicalDevices(instance_, &count, devices.data());
    if (devices.empty()) {
        error = "no Vulkan physical device";
        return false;
    }
    int forced = desc.deviceIndex;
    if (const char* env = std::getenv("VEYRA_VK_DEVICE"); env && *env) forced = std::atoi(env);

    auto score = [&](VkPhysicalDevice d, uint32_t index, std::string& why) -> int {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(d, &p);
        if (p.apiVersion < VK_API_VERSION_1_3) { why = "api < 1.3"; return -1; }
        if (!hasDeviceExtension(d, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME)) { why = "no VK_KHR_push_descriptor"; return -1; }
        if (desc.presentation && !hasDeviceExtension(d, VK_KHR_SWAPCHAIN_EXTENSION_NAME)) { why = "no VK_KHR_swapchain"; return -1; }
        if (desc.requiredVendorId && p.vendorID != desc.requiredVendorId) { why = "vendor filter"; return -1; }
        if (forced >= 0) return int(index) == forced ? 1000 : -1;
        switch (p.deviceType) {
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return 400;
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 300;
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return 200;
        case VK_PHYSICAL_DEVICE_TYPE_CPU: return 10; // lavapipe: tests / headless CI only
        default: return 100;
        }
    };

    int best = -1;
    for (uint32_t i = 0; i < count; ++i) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(devices[i], &p);
        std::string why;
        const int s = score(devices[i], i, why);
        log::info(kComponent, std::format("device[{}] {} vendor=0x{:04X} type={} api={} score={}{}", i, p.deviceName,
            p.vendorID, typeName(p.deviceType), versionString(p.apiVersion), s, why.empty() ? "" : " (" + why + ")"));
        if (s > best) {
            best = s;
            physical_ = devices[i];
        }
    }
    if (best < 0) {
        error = forced >= 0 ? std::format("VEYRA_VK_DEVICE={} is not a usable device", forced) : "no device supports Vulkan 1.3 + push descriptors";
        physical_ = VK_NULL_HANDLE;
        return false;
    }

    VkPhysicalDeviceDriverProperties driver{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    id.pNext = &driver;
    VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    props.pNext = &id;
    vkGetPhysicalDeviceProperties2(physical_, &props);
    vkGetPhysicalDeviceMemoryProperties(physical_, &memoryProps_);
    adapter_ = {};
    adapter_.name = props.properties.deviceName;
    adapter_.driverName = driver.driverName;
    adapter_.driverInfo = driver.driverInfo;
    adapter_.vendorId = props.properties.vendorID;
    adapter_.deviceId = props.properties.deviceID;
    adapter_.apiVersion = props.properties.apiVersion;
    adapter_.type = props.properties.deviceType;
    std::copy(std::begin(id.deviceUUID), std::end(id.deviceUUID), adapter_.uuid.begin());
    for (uint32_t i = 0; i < memoryProps_.memoryHeapCount; ++i)
        if (memoryProps_.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
            adapter_.deviceLocalBytes += memoryProps_.memoryHeaps[i].size;
    log::info(kComponent, std::format("selected {} vendor=0x{:04X} device=0x{:04X} driver=\"{} {}\" local={}MiB",
        adapter_.name, adapter_.vendorId, adapter_.deviceId, adapter_.driverName, adapter_.driverInfo,
        adapter_.deviceLocalBytes >> 20));
    return true;
}

bool VulkanContext::createDevice(const ContextDesc& desc, std::string& error)
{
    uint32_t familyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical_, &familyCount, nullptr);
    std::vector<VkQueueFamilyProperties> families(familyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(physical_, &familyCount, families.data());
    bool found = false;
    for (uint32_t i = 0; i < familyCount; ++i) {
        const auto need = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
        if ((families[i].queueFlags & need) == need) {
            queueFamily_ = i;
            found = true;
            break;
        }
    }
    if (!found) {
        error = "no graphics+compute queue family";
        return false;
    }
    asyncFamily_ = UINT32_MAX;
    const char* asyncEnv = std::getenv("VEYRA_ASYNC_COMPUTE");
    if (!(asyncEnv && asyncEnv[0] == '0'))
        for (uint32_t i = 0; i < familyCount; ++i)
            if ((families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) &&
                families[i].queueCount > 0 && families[i].timestampValidBits > 0) {
                asyncFamily_ = i;
                break;
            }

    VkPhysicalDeviceFeatures2 supported{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    VkPhysicalDeviceVulkan11Features s11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features s12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features s13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    supported.pNext = &s11;
    s11.pNext = &s12;
    s12.pNext = &s13;
    vkGetPhysicalDeviceFeatures2(physical_, &supported);
    if (!s12.timelineSemaphore || !s13.synchronization2) {
        error = "device lacks timelineSemaphore or synchronization2";
        return false;
    }
    if (!supported.features.shaderStorageImageWriteWithoutFormat) {
        error = "device lacks shaderStorageImageWriteWithoutFormat (RWTexture2D without format)";
        return false;
    }

    VkPhysicalDeviceFeatures2 enable{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    VkPhysicalDeviceVulkan11Features e11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features e12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features e13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    enable.pNext = &e11;
    e11.pNext = &e12;
    e12.pNext = &e13;
    // 16-bit storage buffers: the frame-generation network keeps its activations in fp16.
    e11.storageBuffer16BitAccess = s11.storageBuffer16BitAccess;
    e12.hostQueryReset = s12.hostQueryReset;
    hostQueryReset_ = s12.hostQueryReset == VK_TRUE;
    enable.features.shaderStorageImageWriteWithoutFormat = VK_TRUE;
    enable.features.shaderStorageImageReadWithoutFormat = supported.features.shaderStorageImageReadWithoutFormat;
    enable.features.shaderInt16 = supported.features.shaderInt16;
    e12.timelineSemaphore = VK_TRUE;
    e12.shaderFloat16 = s12.shaderFloat16;
    e13.synchronization2 = VK_TRUE;
    e13.dynamicRendering = s13.dynamicRendering;

    std::vector<const char*> extensions{VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME};
    if (desc.presentation) extensions.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);

    // Cooperative matrices (frame generation convolutions): 16x16x16 fp16 x fp16 -> fp32 per
    // subgroup of 64 lanes, with a compute subgroup size that can be required.
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    {
        uint32_t count = 0;
        vkEnumerateDeviceExtensionProperties(physical_, nullptr, &count, nullptr);
        std::vector<VkExtensionProperties> available(count);
        vkEnumerateDeviceExtensionProperties(physical_, nullptr, &count, available.data());
        bool hasCoop = false;
        for (const auto& e : available) hasCoop |= std::strcmp(e.extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0;
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR supportedCoop{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        query.pNext = &supportedCoop;
        if (hasCoop) vkGetPhysicalDeviceFeatures2(physical_, &query);
        VkPhysicalDeviceSubgroupSizeControlProperties sizes{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
        VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        props.pNext = &sizes;
        vkGetPhysicalDeviceProperties2(physical_, &props);
        bool f16x16 = false;
        auto listCoop = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
            vkGetInstanceProcAddr(instance_, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
        if (hasCoop && supportedCoop.cooperativeMatrix && listCoop) {
            uint32_t n = 0;
            listCoop(physical_, &n, nullptr);
            std::vector<VkCooperativeMatrixPropertiesKHR> configs(n, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
            listCoop(physical_, &n, configs.data());
            for (const auto& c : configs)
                f16x16 |= c.MSize == 16 && c.NSize == 16 && c.KSize == 16 && c.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                          c.BType == VK_COMPONENT_TYPE_FLOAT16_KHR && c.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                          c.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR && c.scope == VK_SCOPE_SUBGROUP_KHR;
        }
        const bool wave64 = s13.subgroupSizeControl && s13.computeFullSubgroups && sizes.maxSubgroupSize >= 64 &&
                            sizes.minSubgroupSize <= 64 && (sizes.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT);
        if (f16x16 && wave64 && s12.vulkanMemoryModel && s12.vulkanMemoryModelDeviceScope && e12.shaderFloat16 &&
            e11.storageBuffer16BitAccess) {
            extensions.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
            coop.cooperativeMatrix = VK_TRUE;
            coop.pNext = enable.pNext;
            enable.pNext = &coop;
            e12.vulkanMemoryModel = VK_TRUE;
            e12.vulkanMemoryModelDeviceScope = s12.vulkanMemoryModelDeviceScope;
            e13.subgroupSizeControl = VK_TRUE;
            e13.computeFullSubgroups = VK_TRUE;
            coopMatrix64_ = true;
        }
    }

    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queueInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queueInfo.queueFamilyIndex = queueFamily_;
    queueInfo.queueCount = 1;
    queueInfo.pQueuePriorities = &priority;
    VkDeviceQueueCreateInfo queueInfos[2] = {queueInfo, queueInfo};
    queueInfos[1].queueFamilyIndex = asyncFamily_;
    VkDeviceCreateInfo info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    info.pNext = &enable;
    info.queueCreateInfoCount = asyncFamily_ != UINT32_MAX ? 2 : 1;
    info.pQueueCreateInfos = queueInfos;
    info.enabledExtensionCount = uint32_t(extensions.size());
    info.ppEnabledExtensionNames = extensions.data();
    VkResult r = vkCreateDevice(physical_, &info, nullptr, &device_);
    if (r != VK_SUCCESS) {
        error = std::string("vkCreateDevice ") + vkResultName(r);
        device_ = VK_NULL_HANDLE;
        return false;
    }
    vkGetDeviceQueue(device_, queueFamily_, 0, &queue_);
    if (asyncFamily_ != UINT32_MAX) vkGetDeviceQueue(device_, asyncFamily_, 0, &asyncQueue_);
    pushDescriptorSet = reinterpret_cast<PFN_vkCmdPushDescriptorSetKHR>(
        vkGetDeviceProcAddr(device_, "vkCmdPushDescriptorSetKHR"));
    if (!pushDescriptorSet) {
        error = "vkCmdPushDescriptorSetKHR not exported";
        return false;
    }

    VkSemaphoreTypeCreateInfo type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    type.initialValue = 0;
    VkSemaphoreCreateInfo semInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    semInfo.pNext = &type;
    r = vkCreateSemaphore(device_, &semInfo, nullptr, &timeline_);
    if (r != VK_SUCCESS) {
        error = std::string("timeline semaphore ") + vkResultName(r);
        return false;
    }
    if (asyncQueue_ && vkCreateSemaphore(device_, &semInfo, nullptr, &asyncTimeline_) != VK_SUCCESS) {
        asyncQueue_ = VK_NULL_HANDLE;
        asyncFamily_ = UINT32_MAX;
        asyncTimeline_ = VK_NULL_HANDLE;
    }
    asyncNextValue_ = 0;
    nextValue_ = 0;
    float16Storage_ = e12.shaderFloat16 && e11.storageBuffer16BitAccess;
    log::info(kComponent, std::format("device created queueFamily={} presentation={} storageReadWithoutFormat={} float16={} storage16={} "
        "coopMatrix64={} asyncCompute={}", queueFamily_, desc.presentation ? 1 : 0, enable.features.shaderStorageImageReadWithoutFormat ? 1 : 0,
        e12.shaderFloat16 ? 1 : 0, e11.storageBuffer16BitAccess ? 1 : 0, coopMatrix64_ ? 1 : 0,
        asyncQueue_ ? std::format("family {}", asyncFamily_) : std::string("off")));
    return true;
}

bool VulkanContext::createSlots(const ContextDesc& desc, std::string& error)
{
    slots_.resize(std::max(2u, desc.commandSlotCount));
    asyncSlots_.resize(asyncQueue_ ? 4 : 0);
    const size_t total = slots_.size() + asyncSlots_.size();
    for (size_t i = 0; i < total; ++i) {
        const bool async = i >= slots_.size();
        Slot& slot = async ? asyncSlots_[i - slots_.size()] : slots_[i];
        VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        poolInfo.queueFamilyIndex = async ? asyncFamily_ : queueFamily_;
        VkResult r = vkCreateCommandPool(device_, &poolInfo, nullptr, &slot.pool);
        if (r != VK_SUCCESS) {
            error = std::string("vkCreateCommandPool ") + vkResultName(r);
            return false;
        }
        VkCommandBufferAllocateInfo alloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        alloc.commandPool = slot.pool;
        alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        alloc.commandBufferCount = 1;
        r = vkAllocateCommandBuffers(device_, &alloc, &slot.cmd);
        if (r != VK_SUCCESS) {
            error = std::string("vkAllocateCommandBuffers ") + vkResultName(r);
            return false;
        }
        const std::string name = async ? std::format("upload-async{}", i - slots_.size()) : std::format("upload-slot{}", i);
        if (!createBuffer(desc.uploadBytesPerSlot, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, slot.upload, name.c_str())) {
            error = "upload buffer allocation failed";
            return false;
        }
    }
    log::info(kComponent, std::format("command slots={} upload={}MiB/slot", slots_.size(), desc.uploadBytesPerSlot >> 20));
    return true;
}

void VulkanContext::shutdown()
{
    if (device_ != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device_);
        for (auto* list : {&slots_, &asyncSlots_})
            for (Slot& slot : *list) {
                destroyBuffer(slot.upload);
                if (slot.pool) vkDestroyCommandPool(device_, slot.pool, nullptr);
            }
        slots_.clear();
        asyncSlots_.clear();
        nextSlot_ = asyncNextSlot_ = 0;   // a re-initialised context may have fewer slots
        if (timeline_) vkDestroySemaphore(device_, timeline_, nullptr);
        timeline_ = VK_NULL_HANDLE;
        if (asyncTimeline_) vkDestroySemaphore(device_, asyncTimeline_, nullptr);
        asyncTimeline_ = VK_NULL_HANDLE;
        asyncQueue_ = VK_NULL_HANDLE;
        asyncFamily_ = UINT32_MAX;
        vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
        log::info(kComponent, "device destroyed");
    }
    slots_.clear();
    physical_ = VK_NULL_HANDLE;
    queue_ = VK_NULL_HANDLE;
    pushDescriptorSet = nullptr;
    if (instance_ != VK_NULL_HANDLE && ownsInstance_) {
        if (messenger_) {
            auto destroy = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
                vkGetInstanceProcAddr(instance_, "vkDestroyDebugUtilsMessengerEXT"));
            if (destroy) destroy(instance_, messenger_, nullptr);
        }
        vkDestroyInstance(instance_, nullptr);
    }
    messenger_ = VK_NULL_HANDLE;
    setObjectName_ = nullptr;
    instance_ = VK_NULL_HANDLE;
    ownsInstance_ = false;
}

bool VulkanContext::beginFrame(CommandFrame& frame)
{
    const uint32_t index = nextSlot_;
    Slot& slot = slots_[index];
    if (slot.retireValue && !waitValue(slot.retireValue)) {
        log::error(kComponent, std::format("slot {} wait for value {} failed", index, slot.retireValue));
        return false;
    }
    nextSlot_ = (nextSlot_ + 1) % uint32_t(slots_.size());
    vkResetCommandPool(device_, slot.pool, 0);
    slot.uploadCursor = 0;
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    const VkResult r = vkBeginCommandBuffer(slot.cmd, &begin);
    if (r != VK_SUCCESS) {
        log::error(kComponent, std::string("vkBeginCommandBuffer ") + vkResultName(r));
        return false;
    }
    frame.slot = index;
    frame.cmd = slot.cmd;
    return true;
}

void VulkanContext::beginExternalFrame(uint32_t slot, VkCommandBuffer cmd, CommandFrame& frame)
{
    frame.slot = slot % uint32_t(slots_.size());
    frame.cmd = cmd;
    slots_[frame.slot].uploadCursor = 0;
}

bool VulkanContext::submitFrame(const CommandFrame& frame, VkSemaphore waitBinary,
    VkPipelineStageFlags2 waitStage, VkSemaphore signalBinary, uint64_t& signalled)
{
    VkResult r = vkEndCommandBuffer(frame.cmd);
    if (r != VK_SUCCESS) {
        log::error(kComponent, std::string("vkEndCommandBuffer ") + vkResultName(r));
        return false;
    }
    const uint64_t value = ++nextValue_;
    VkSemaphoreSubmitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    wait.semaphore = waitBinary;
    wait.stageMask = waitStage;
    VkSemaphoreSubmitInfo signals[2]{{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO}, {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO}};
    signals[0].semaphore = timeline_;
    signals[0].value = value;
    signals[0].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    signals[1].semaphore = signalBinary;
    signals[1].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkCommandBufferSubmitInfo cmd{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cmd.commandBuffer = frame.cmd;
    VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    submit.waitSemaphoreInfoCount = waitBinary ? 1 : 0;
    submit.pWaitSemaphoreInfos = &wait;
    submit.commandBufferInfoCount = 1;
    submit.pCommandBufferInfos = &cmd;
    submit.signalSemaphoreInfoCount = signalBinary ? 2 : 1;
    submit.pSignalSemaphoreInfos = signals;
    r = vkQueueSubmit2(queue_, 1, &submit, VK_NULL_HANDLE);
    if (r != VK_SUCCESS) {
        log::error(kComponent, std::format("vkQueueSubmit2 {} value={}", vkResultName(r), value));
        return false;
    }
    slots_[frame.slot].retireValue = value;
    signalled = value;
    return true;
}

bool VulkanContext::waitValue(uint64_t value, uint64_t timeoutNs)
{
    VkSemaphoreWaitInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    info.semaphoreCount = 1;
    info.pSemaphores = &timeline_;
    info.pValues = &value;
    const VkResult r = vkWaitSemaphores(device_, &info, timeoutNs);
    if (r != VK_SUCCESS) {
        log::error(kComponent, std::format("vkWaitSemaphores value={} {}", value, vkResultName(r)));
        return false;
    }
    return true;
}

uint64_t VulkanContext::completedValue() const
{
    uint64_t value = 0;
    vkGetSemaphoreCounterValue(device_, timeline_, &value);
    return value;
}

bool VulkanContext::waitIdle()
{
    return device_ == VK_NULL_HANDLE || vkDeviceWaitIdle(device_) == VK_SUCCESS;
}

bool VulkanContext::beginAsyncFrame(CommandFrame& frame)
{
    if (!asyncQueue_) return false;
    const uint32_t index = asyncNextSlot_;
    Slot& slot = asyncSlots_[index];
    if (slot.retireValue) {
        VkSemaphoreWaitInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
        info.semaphoreCount = 1;
        info.pSemaphores = &asyncTimeline_;
        info.pValues = &slot.retireValue;
        if (vkWaitSemaphores(device_, &info, 10'000'000'000ull) != VK_SUCCESS) {
            log::error(kComponent, std::format("async slot {} wait for value {} failed", index, slot.retireValue));
            return false;
        }
    }
    asyncNextSlot_ = (asyncNextSlot_ + 1) % uint32_t(asyncSlots_.size());
    vkResetCommandPool(device_, slot.pool, 0);
    slot.uploadCursor = 0;
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(slot.cmd, &begin) != VK_SUCCESS) return false;
    frame.slot = index;
    frame.cmd = slot.cmd;
    frame.async = true;
    return true;
}

bool VulkanContext::submitAsync(const CommandFrame& frame, uint64_t waitGraphics, uint64_t& signalled)
{
    if (!asyncQueue_ || !frame.async || vkEndCommandBuffer(frame.cmd) != VK_SUCCESS) return false;
    const uint64_t value = ++asyncNextValue_;
    VkSemaphoreSubmitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    wait.semaphore = timeline_;
    wait.value = waitGraphics;
    wait.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkSemaphoreSubmitInfo signal{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    signal.semaphore = asyncTimeline_;
    signal.value = value;
    signal.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkCommandBufferSubmitInfo cmd{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cmd.commandBuffer = frame.cmd;
    VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    submit.waitSemaphoreInfoCount = waitGraphics ? 1 : 0;
    submit.pWaitSemaphoreInfos = &wait;
    submit.commandBufferInfoCount = 1;
    submit.pCommandBufferInfos = &cmd;
    submit.signalSemaphoreInfoCount = 1;
    submit.pSignalSemaphoreInfos = &signal;
    const VkResult r = vkQueueSubmit2(asyncQueue_, 1, &submit, VK_NULL_HANDLE);
    if (r != VK_SUCCESS) {
        log::error(kComponent, std::format("async vkQueueSubmit2 {} value={}", vkResultName(r), value));
        return false;
    }
    asyncSlots_[frame.slot].retireValue = value;
    signalled = value;
    return true;
}

uint64_t VulkanContext::asyncCompletedValue() const
{
    uint64_t value = 0;
    if (asyncTimeline_) vkGetSemaphoreCounterValue(device_, asyncTimeline_, &value);
    return value;
}

bool VulkanContext::waitAsync(uint64_t value, uint64_t timeoutNs)
{
    if (!asyncTimeline_ || value == 0) return true;
    VkSemaphoreWaitInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    info.semaphoreCount = 1;
    info.pSemaphores = &asyncTimeline_;
    info.pValues = &value;
    return vkWaitSemaphores(device_, &info, timeoutNs) == VK_SUCCESS;
}

bool VulkanContext::signalGraphics(uint64_t& signalled)
{
    const uint64_t value = ++nextValue_;
    VkSemaphoreSubmitInfo signal{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    signal.semaphore = timeline_;
    signal.value = value;
    signal.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    submit.signalSemaphoreInfoCount = 1;
    submit.pSignalSemaphoreInfos = &signal;
    const VkResult r = vkQueueSubmit2(queue_, 1, &submit, VK_NULL_HANDLE);
    if (r != VK_SUCCESS) {
        log::error(kComponent, std::format("graphics signal {} value={}", vkResultName(r), value));
        return false;
    }
    signalled = value;
    return true;
}

bool VulkanContext::waitAsyncOnGraphics(uint64_t value)
{
    if (!asyncTimeline_ || value == 0) return true;
    VkSemaphoreSubmitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    wait.semaphore = asyncTimeline_;
    wait.value = value;
    wait.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    submit.waitSemaphoreInfoCount = 1;
    submit.pWaitSemaphoreInfos = &wait;
    const VkResult r = vkQueueSubmit2(queue_, 1, &submit, VK_NULL_HANDLE);
    if (r != VK_SUCCESS) {
        log::error(kComponent, std::format("graphics wait for async {} value={}", vkResultName(r), value));
        return false;
    }
    return true;
}

bool VulkanContext::allocUpload(const CommandFrame& frame, VkDeviceSize size, VkDeviceSize alignment, UploadAlloc& out)
{
    Slot& slot = frame.async ? asyncSlots_[frame.slot] : slots_[frame.slot];
    alignment = std::max<VkDeviceSize>(alignment, 16);
    VkDeviceSize offset = (slot.uploadCursor + alignment - 1) / alignment * alignment;
    if (offset + size > slot.upload.size) {
        // Only safe before anything in this slot references the buffer, i.e.
        // the first allocation of the frame. Later overflow is a sizing bug.
        if (slot.uploadCursor != 0) {
            log::error(kComponent, std::format("upload overflow slot={} need={} cursor={} size={}", frame.slot, size,
                slot.uploadCursor, slot.upload.size));
            return false;
        }
        destroyBuffer(slot.upload);
        const VkDeviceSize grown = std::max<VkDeviceSize>(size * 2, 32ull << 20);
        if (!createBuffer(grown, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, slot.upload, "upload-slot-grown"))
            return false;
        log::info(kComponent, std::format("upload slot {} grown to {}MiB", frame.slot, grown >> 20));
        offset = 0;
    }
    out.buffer = slot.upload.buffer;
    out.offset = offset;
    out.cpu = static_cast<uint8_t*>(slot.upload.mapped) + offset;
    slot.uploadCursor = offset + size;
    return true;
}

uint32_t VulkanContext::findMemoryType(uint32_t bits, VkMemoryPropertyFlags props) const
{
    for (uint32_t i = 0; i < memoryProps_.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (memoryProps_.memoryTypes[i].propertyFlags & props) == props) return i;
    return UINT32_MAX;
}

void VulkanContext::setName(VkObjectType type, uint64_t handle, const char* name) const
{
    if (!setObjectName_ || !name) return;
    VkDebugUtilsObjectNameInfoEXT info{VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT};
    info.objectType = type;
    info.objectHandle = handle;
    info.pObjectName = name;
    setObjectName_(device_, &info);
}

bool VulkanContext::createImage2D(uint32_t width, uint32_t height, VkFormat format, VkImageUsageFlags usage,
    Image& out, const char* debugName)
{
    return createImage(VK_IMAGE_VIEW_TYPE_2D, width, height, 1, format, usage, out, debugName);
}

bool VulkanContext::createImage(VkImageViewType viewType, uint32_t width, uint32_t height, uint32_t depth,
    VkFormat format, VkImageUsageFlags usage, Image& out, const char* debugName)
{
    destroyImage(out);
    const bool is1d = viewType == VK_IMAGE_VIEW_TYPE_1D || viewType == VK_IMAGE_VIEW_TYPE_1D_ARRAY;
    const bool is3d = viewType == VK_IMAGE_VIEW_TYPE_3D;
    const bool cube = viewType == VK_IMAGE_VIEW_TYPE_CUBE || viewType == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.imageType = is1d ? VK_IMAGE_TYPE_1D : is3d ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
    info.flags = cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0;
    info.format = format;
    info.extent = {width, is1d ? 1 : height, is3d ? depth : 1};
    info.mipLevels = 1;
    info.arrayLayers = cube ? 6 : 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkResult r = vkCreateImage(device_, &info, nullptr, &out.image);
    if (r != VK_SUCCESS) {
        log::error(kComponent, std::format("vkCreateImage {}x{}x{} format={} {}", width, height, depth, int(format), vkResultName(r)));
        out = {};
        return false;
    }
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(device_, out.image, &req);
    VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    alloc.allocationSize = req.size;
    alloc.memoryTypeIndex = findMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (alloc.memoryTypeIndex == UINT32_MAX) alloc.memoryTypeIndex = findMemoryType(req.memoryTypeBits, 0);
    r = vkAllocateMemory(device_, &alloc, nullptr, &out.memory);
    if (r != VK_SUCCESS) {
        log::error(kComponent, std::format("image memory {} bytes {}", req.size, vkResultName(r)));
        destroyImage(out);
        return false;
    }
    vkBindImageMemory(device_, out.image, out.memory, 0);
    VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view.image = out.image;
    view.viewType = viewType;
    view.format = format;
    view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, cube ? 6u : 1u};
    r = vkCreateImageView(device_, &view, nullptr, &out.view);
    if (r != VK_SUCCESS) {
        log::error(kComponent, std::string("vkCreateImageView ") + vkResultName(r));
        destroyImage(out);
        return false;
    }
    out.format = format;
    out.width = width;
    out.height = height;
    out.layers = cube ? 6 : 1;
    out.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    out.stage = VK_PIPELINE_STAGE_2_NONE;
    out.access = VK_ACCESS_2_NONE;
    setName(VK_OBJECT_TYPE_IMAGE, uint64_t(out.image), debugName);
    return true;
}

void VulkanContext::destroyImage(Image& image)
{
    if (device_ != VK_NULL_HANDLE) {
        if (image.view) vkDestroyImageView(device_, image.view, nullptr);
        if (image.image) vkDestroyImage(device_, image.image, nullptr);
        if (image.memory) vkFreeMemory(device_, image.memory, nullptr);
    }
    image = {};
}

bool VulkanContext::createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, bool hostVisible, Buffer& out,
    const char* debugName)
{
    destroyBuffer(out);
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size;
    info.usage = usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    const uint32_t families[2] = {queueFamily_, asyncFamily_};
    if (asyncFamily_ != UINT32_MAX) {
        // Shared with the async compute queue (no ownership transfers; buffers lose nothing).
        info.sharingMode = VK_SHARING_MODE_CONCURRENT;
        info.queueFamilyIndexCount = 2;
        info.pQueueFamilyIndices = families;
    }
    VkResult r = vkCreateBuffer(device_, &info, nullptr, &out.buffer);
    if (r != VK_SUCCESS) {
        log::error(kComponent, std::string("vkCreateBuffer ") + vkResultName(r));
        out = {};
        return false;
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device_, out.buffer, &req);
    const VkMemoryPropertyFlags props = hostVisible
        ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
        : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    alloc.allocationSize = req.size;
    alloc.memoryTypeIndex = UINT32_MAX;
    // GPU -> CPU readback (TRANSFER_DST only): cached host memory reads at
    // memory speed; write-combined memory would make the CPU read crawl.
    if (hostVisible && usage == VK_BUFFER_USAGE_TRANSFER_DST_BIT)
        alloc.memoryTypeIndex = findMemoryType(req.memoryTypeBits, props | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (alloc.memoryTypeIndex == UINT32_MAX) alloc.memoryTypeIndex = findMemoryType(req.memoryTypeBits, props);
    if (alloc.memoryTypeIndex == UINT32_MAX) {
        log::error(kComponent, "no memory type for buffer");
        destroyBuffer(out);
        return false;
    }
    r = vkAllocateMemory(device_, &alloc, nullptr, &out.memory);
    if (r != VK_SUCCESS) {
        log::error(kComponent, std::format("buffer memory {} bytes {}", req.size, vkResultName(r)));
        destroyBuffer(out);
        return false;
    }
    vkBindBufferMemory(device_, out.buffer, out.memory, 0);
    if (hostVisible && vkMapMemory(device_, out.memory, 0, VK_WHOLE_SIZE, 0, &out.mapped) != VK_SUCCESS) {
        destroyBuffer(out);
        return false;
    }
    out.size = size;
    setName(VK_OBJECT_TYPE_BUFFER, uint64_t(out.buffer), debugName);
    return true;
}

void VulkanContext::destroyBuffer(Buffer& buffer)
{
    if (device_ != VK_NULL_HANDLE) {
        if (buffer.buffer) vkDestroyBuffer(device_, buffer.buffer, nullptr);
        if (buffer.memory) vkFreeMemory(device_, buffer.memory, nullptr); // unmaps implicitly
    }
    buffer = {};
}

void VulkanContext::transition(VkCommandBuffer cmd, Image& image, VkImageLayout layout,
    VkPipelineStageFlags2 stage, VkAccessFlags2 access)
{
    VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    barrier.srcStageMask = image.stage == VK_PIPELINE_STAGE_2_NONE ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT : image.stage;
    barrier.srcAccessMask = image.access;
    barrier.dstStageMask = stage;
    barrier.dstAccessMask = access;
    barrier.oldLayout = image.layout;
    barrier.newLayout = layout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image.image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, std::max(1u, image.layers)};
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dep);
    image.layout = layout;
    image.stage = stage;
    image.access = access;
}

bool VulkanContext::formatSupports(VkFormat format, VkFormatFeatureFlags2 features) const
{
    VkFormatProperties3 p3{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
    VkFormatProperties2 p2{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2};
    p2.pNext = &p3;
    vkGetPhysicalDeviceFormatProperties2(physical_, format, &p2);
    return (p3.optimalTilingFeatures & features) == features;
}

} // namespace veyra::lnx::gfx
