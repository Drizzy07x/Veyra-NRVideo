#include "gfx/ComputePass.h"

#include "common/Log.h"

#include <array>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>

namespace veyra::lnx::gfx {
namespace {

constexpr const char* kComponent = "vk-pass";

uint32_t bindingFor(PassResource::Kind kind, uint32_t reg)
{
    switch (kind) {
    case PassResource::Kind::Cbv: return reg;
    case PassResource::Kind::Srv: return 16 + reg;
    case PassResource::Kind::Sampler: return 48 + reg;
    case PassResource::Kind::Uav: return 64 + reg;
    }
    return reg;
}

bool readWords(const std::string& path, std::vector<uint32_t>& words)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) return false;
    const auto size = static_cast<size_t>(file.tellg());
    if (size == 0 || size % 4) return false;
    words.resize(size / 4);
    file.seekg(0);
    return bool(file.read(reinterpret_cast<char*>(words.data()), std::streamsize(size)));
}

} // namespace

bool ComputePass::create(VulkanContext& context, const std::string& spirvPath, std::string& error, uint32_t requiredSubgroupSize)
{
    destroy();
    context_ = &context;
    name_ = std::filesystem::path(spirvPath).stem().string();
    std::vector<uint32_t> words;
    if (!readWords(spirvPath, words)) {
        error = "cannot read " + spirvPath;
        return false;
    }
    if (!reflectSpirv(words, reflection_, error)) {
        error = name_ + ": " + error;
        return false;
    }
    VkDevice device = context.device();

    VkShaderModuleCreateInfo moduleInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    moduleInfo.codeSize = words.size() * 4;
    moduleInfo.pCode = words.data();
    VkResult r = vkCreateShaderModule(device, &moduleInfo, nullptr, &module_);
    if (r != VK_SUCCESS) {
        error = std::format("{}: vkCreateShaderModule {}", name_, vkResultName(r));
        return false;
    }

    std::vector<VkDescriptorSetLayoutBinding> bindings;
    std::string layoutLog;
    for (const auto& b : reflection_.bindings) {
        VkDescriptorSetLayoutBinding l{};
        l.binding = b.binding;
        l.descriptorType = b.type;
        l.descriptorCount = 1;
        l.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bindings.push_back(l);
        layoutLog += " " + registerName(b.binding) + (b.name.empty() ? "" : "(" + b.name + ")");
    }
    VkDescriptorSetLayoutCreateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    setInfo.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    setInfo.bindingCount = uint32_t(bindings.size());
    setInfo.pBindings = bindings.data();
    r = vkCreateDescriptorSetLayout(device, &setInfo, nullptr, &setLayout_);
    if (r != VK_SUCCESS) {
        error = std::format("{}: descriptor set layout {}", name_, vkResultName(r));
        return false;
    }
    VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layoutInfo.setLayoutCount = 1;
    layoutInfo.pSetLayouts = &setLayout_;
    r = vkCreatePipelineLayout(device, &layoutInfo, nullptr, &layout_);
    if (r != VK_SUCCESS) {
        error = std::format("{}: pipeline layout {}", name_, vkResultName(r));
        return false;
    }
    VkComputePipelineCreateInfo pipeInfo{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pipeInfo.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    pipeInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipeInfo.stage.module = module_;
    pipeInfo.stage.pName = "main";
    pipeInfo.layout = layout_;
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
    if (requiredSubgroupSize) {
        subgroup.requiredSubgroupSize = requiredSubgroupSize;
        pipeInfo.stage.pNext = &subgroup;
        pipeInfo.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    }
    r = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipeInfo, nullptr, &pipeline_);
    if (r != VK_SUCCESS) {
        error = std::format("{}: vkCreateComputePipelines {}", name_, vkResultName(r));
        pipeline_ = VK_NULL_HANDLE;
        return false;
    }
    if (!createDummies(error)) return false;
    log::info(kComponent, std::format("{} ready group={}x{}x{} bindings:{}", name_, reflection_.localSize[0],
        reflection_.localSize[1], reflection_.localSize[2], layoutLog));
    return true;
}

const Image* ComputePass::dummyFor(SampledKind kind, VkImageViewType viewType) const
{
    for (const Dummy& d : dummies_)
        if (d.kind == kind && d.viewType == viewType) return &d.image;
    return nullptr;
}

bool ComputePass::createDummies(std::string& error)
{
    // 1x1(x1) black texel of the declared numeric type and dimension, usable as
    // both SRV and UAV in GENERAL layout (the D3D12 null-descriptor counterpart).
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    for (const auto& b : reflection_.bindings) {
        if (b.type != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && b.type != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) continue;
        if (dummyFor(b.sampled, b.viewType)) continue;
        const VkFormat format = b.sampled == SampledKind::Uint ? VK_FORMAT_R32G32B32A32_UINT
            : b.sampled == SampledKind::Sint ? VK_FORMAT_R32G32B32A32_SINT : VK_FORMAT_R32G32B32A32_SFLOAT;
        Dummy d{b.sampled, b.viewType, {}};
        if (!context_->createImage(b.viewType, 1, 1, 1, format, usage, d.image, "pass-dummy")) {
            error = std::format("{}: dummy image for {}", name_, registerName(b.binding));
            return false;
        }
        dummies_.push_back(std::move(d));
    }
    for (const auto& b : reflection_.bindings) {
        if (b.type != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER || dummyBuffer_.buffer) continue;
        if (!context_->createBuffer(256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, dummyBuffer_, "pass-dummy-buffer")) {
            error = name_ + ": dummy buffer";
            return false;
        }
        std::memset(dummyBuffer_.mapped, 0, 256);
    }
    VkSamplerCreateInfo s{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    s.magFilter = s.minFilter = VK_FILTER_LINEAR;
    s.addressModeU = s.addressModeV = s.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (vkCreateSampler(context_->device(), &s, nullptr, &dummySampler_) != VK_SUCCESS) {
        error = name_ + ": dummy sampler";
        return false;
    }
    dummiesReady_ = false;
    return true;
}

void ComputePass::destroy()
{
    if (!context_ || !context_->device()) {
        context_ = nullptr;
        return;
    }
    VkDevice device = context_->device();
    if (pipeline_) vkDestroyPipeline(device, pipeline_, nullptr);
    if (layout_) vkDestroyPipelineLayout(device, layout_, nullptr);
    if (setLayout_) vkDestroyDescriptorSetLayout(device, setLayout_, nullptr);
    if (module_) vkDestroyShaderModule(device, module_, nullptr);
    if (dummySampler_) vkDestroySampler(device, dummySampler_, nullptr);
    for (Dummy& d : dummies_) context_->destroyImage(d.image);
    dummies_.clear();
    context_->destroyBuffer(dummyBuffer_);
    pipeline_ = VK_NULL_HANDLE;
    layout_ = VK_NULL_HANDLE;
    setLayout_ = VK_NULL_HANDLE;
    module_ = VK_NULL_HANDLE;
    dummySampler_ = VK_NULL_HANDLE;
    dummiesReady_ = false;
    context_ = nullptr;
}

bool ComputePass::dispatch(const CommandFrame& frame, std::span<const PassResource> resources,
    const void* constants, size_t constantBytes, uint32_t groupsX, uint32_t groupsY, uint32_t groupsZ)
{
    if (!bind(frame, resources, constants, constantBytes)) return false;
    vkCmdDispatch(frame.cmd, groupsX, groupsY, groupsZ);
    return true;
}

bool ComputePass::dispatchIndirect(const CommandFrame& frame, std::span<const PassResource> resources,
    const void* constants, size_t constantBytes, VkBuffer args, VkDeviceSize offset)
{
    if (!args || (offset & 3) || !bind(frame, resources, constants, constantBytes)) return false;
    vkCmdDispatchIndirect(frame.cmd, args, offset);
    return true;
}

bool ComputePass::bind(const CommandFrame& frame, std::span<const PassResource> resources,
    const void* constants, size_t constantBytes)
{
    if (!valid()) return false;
    VkCommandBuffer cmd = frame.cmd;
    if (!dummiesReady_) {
        // Cleared once so a shader that reads an unbound slot sees zeros, not garbage.
        const VkClearColorValue zero{};
        const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, VK_REMAINING_ARRAY_LAYERS};
        for (Dummy& d : dummies_) {
            VulkanContext::transition(cmd, d.image, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_CLEAR_BIT,
                VK_ACCESS_2_TRANSFER_WRITE_BIT);
            vkCmdClearColorImage(cmd, d.image.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
            VulkanContext::transition(cmd, d.image, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        }
        dummiesReady_ = true;
    }

    // Fixed storage: this runs for every dispatch (hundreds per generated picture).
    constexpr size_t kMaxBindings = 32;
    const size_t count = reflection_.bindings.size();
    if (count > kMaxBindings) {
        log::error(kComponent, std::format("{}: {} bindings (at most {})", name_, count, kMaxBindings));
        return false;
    }
    std::array<VkWriteDescriptorSet, kMaxBindings> writes;
    std::array<VkDescriptorImageInfo, kMaxBindings> images{};
    std::array<VkDescriptorBufferInfo, kMaxBindings> buffers{};
    for (size_t i = 0; i < count; ++i) {
        const ReflectedBinding& b = reflection_.bindings[i];
        VkWriteDescriptorSet& w = writes[i];
        w = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstBinding = b.binding;
        w.descriptorCount = 1;
        w.descriptorType = b.type;

        const PassResource* bound = nullptr;
        for (const PassResource& r : resources)
            if (bindingFor(r.kind, r.reg) == b.binding) bound = &r;

        switch (b.type) {
        case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
        case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: {
            const Image* dummy = dummyFor(b.sampled, b.viewType);
            images[i].imageView = bound ? bound->view : dummy->view;
            images[i].imageLayout = bound ? bound->layout : VK_IMAGE_LAYOUT_GENERAL;
            w.pImageInfo = &images[i];
            break;
        }
        case VK_DESCRIPTOR_TYPE_SAMPLER:
            images[i].sampler = bound ? bound->sampler : dummySampler_;
            w.pImageInfo = &images[i];
            break;
        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: {
            if (bound && bound->buffer) {
                buffers[i] = {bound->buffer, bound->offset, bound->range ? bound->range : VK_WHOLE_SIZE};
            } else {
                // b0 = root constants; any other cbuffer reads zeros.
                const size_t declared = std::max<size_t>(b.uniformBytes, 16);
                const size_t bytes = std::max(declared, b.binding == 0 ? constantBytes : size_t(0));
                UploadAlloc alloc;
                if (!context_->allocUpload(frame, bytes, 256, alloc)) return false;
                std::memset(alloc.cpu, 0, bytes);
                if (b.binding == 0 && constants && constantBytes) std::memcpy(alloc.cpu, constants, constantBytes);
                buffers[i] = {alloc.buffer, alloc.offset, bytes};
            }
            w.pBufferInfo = &buffers[i];
            break;
        }
        case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
            if (bound && bound->buffer) buffers[i] = {bound->buffer, bound->offset, bound->range ? bound->range : VK_WHOLE_SIZE};
            else buffers[i] = {dummyBuffer_.buffer, 0, VK_WHOLE_SIZE};
            w.pBufferInfo = &buffers[i];
            break;
        default:
            log::error(kComponent, std::format("{}: binding {} type {} not supported by dispatch", name_,
                registerName(b.binding), int(b.type)));
            return false;
        }
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
    context_->pushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, uint32_t(count), writes.data());
    return true;
}

} // namespace veyra::lnx::gfx
