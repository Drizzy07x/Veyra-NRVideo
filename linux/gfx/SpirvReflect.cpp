#include "gfx/SpirvReflect.h"

#include <algorithm>
#include <cstring>
#include <format>
#include <unordered_map>

namespace veyra::lnx::gfx {
namespace {

// Opcodes and enums used below (SPIR-V 1.6 unified spec).
enum : uint32_t {
    OpName = 5,
    OpExecutionMode = 16,
    OpTypeInt = 21,
    OpTypeFloat = 22,
    OpTypeVector = 23,
    OpTypeImage = 25,
    OpTypeSampler = 26,
    OpTypeSampledImage = 27,
    OpTypeArray = 28,
    OpTypeRuntimeArray = 29,
    OpTypeStruct = 30,
    OpTypePointer = 32,
    OpConstant = 43,
    OpVariable = 59,
    OpDecorate = 71,
    OpMemberDecorate = 72,
    ExecutionModeLocalSize = 17,
    DecorationBlock = 2,
    DecorationBufferBlock = 3,
    DecorationBinding = 33,
    DecorationDescriptorSet = 34,
    DecorationOffset = 35,
    StorageUniformConstant = 0,
    StorageUniform = 2,
    StorageStorageBuffer = 12,
    DimBuffer = 5,
};

struct TypeInfo {
    uint32_t op = 0;
    std::vector<uint32_t> operands; // words after the result id
};

} // namespace

std::string registerName(uint32_t binding)
{
    if (binding >= 64) return std::format("u{}", binding - 64);
    if (binding >= 48) return std::format("s{}", binding - 48);
    if (binding >= 16) return std::format("t{}", binding - 16);
    return std::format("b{}", binding);
}

bool reflectSpirv(const std::vector<uint32_t>& words, ReflectedShader& out, std::string& error)
{
    out = {};
    if (words.size() < 5 || words[0] != 0x07230203u) {
        error = "not a SPIR-V module";
        return false;
    }
    std::unordered_map<uint32_t, TypeInfo> types;
    std::unordered_map<uint32_t, std::string> names;
    std::unordered_map<uint32_t, uint32_t> bindingOf, setOf, constants;
    std::unordered_map<uint32_t, uint32_t> blockKind; // struct id -> Block/BufferBlock
    std::unordered_map<uint32_t, uint32_t> structSize; // max member offset + 16 (approx, cbuffers are float4 rows)
    struct Var { uint32_t id, pointerType, storage; };
    std::vector<Var> variables;

    for (size_t i = 5; i < words.size();) {
        const uint32_t count = words[i] >> 16, op = words[i] & 0xFFFFu;
        if (count == 0 || i + count > words.size()) {
            error = "truncated instruction";
            return false;
        }
        const uint32_t* w = &words[i];
        switch (op) {
        case OpName: {
            const char* s = reinterpret_cast<const char*>(w + 2);
            names[w[1]] = std::string(s, strnlen(s, (count - 2) * 4));
            break;
        }
        case OpExecutionMode:
            if (count >= 6 && w[2] == ExecutionModeLocalSize) out.localSize = {w[3], w[4], w[5]};
            break;
        case OpDecorate:
            if (count >= 4 && w[2] == DecorationBinding) bindingOf[w[1]] = w[3];
            else if (count >= 4 && w[2] == DecorationDescriptorSet) setOf[w[1]] = w[3];
            else if (count >= 3 && (w[2] == DecorationBlock || w[2] == DecorationBufferBlock)) blockKind[w[1]] = w[2];
            break;
        case OpMemberDecorate:
            if (count >= 5 && w[3] == DecorationOffset)
                structSize[w[1]] = std::max(structSize[w[1]], w[4] + 16);
            break;
        case OpConstant:
            if (count >= 4) constants[w[2]] = w[3];
            break;
        case OpTypeInt: case OpTypeFloat: case OpTypeVector: case OpTypeImage: case OpTypeSampler:
        case OpTypeSampledImage: case OpTypeArray: case OpTypeRuntimeArray: case OpTypeStruct: case OpTypePointer: {
            TypeInfo t;
            t.op = op;
            t.operands.assign(w + 2, w + count);
            types[w[1]] = std::move(t);
            break;
        }
        case OpVariable:
            if (count >= 4) variables.push_back({w[2], w[1], w[3]});
            break;
        default: break;
        }
        i += count;
    }

    auto sampledKind = [&](uint32_t typeId) {
        const auto it = types.find(typeId);
        if (it != types.end() && it->second.op == OpTypeInt)
            return it->second.operands.size() >= 2 && it->second.operands[1] ? SampledKind::Sint : SampledKind::Uint;
        return SampledKind::Float;
    };

    for (const Var& v : variables) {
        if (v.storage != StorageUniformConstant && v.storage != StorageUniform && v.storage != StorageStorageBuffer) continue;
        if (!bindingOf.count(v.id)) continue;
        const auto ptr = types.find(v.pointerType);
        if (ptr == types.end() || ptr->second.op != OpTypePointer || ptr->second.operands.size() < 2) continue;
        uint32_t pointee = ptr->second.operands[1];
        // Unwrap arrays (descriptor arrays are not used by the ported passes,
        // but keep the element type so a future one fails loudly below).
        while (types.count(pointee) && (types[pointee].op == OpTypeArray || types[pointee].op == OpTypeRuntimeArray))
            pointee = types[pointee].operands[0];
        const auto t = types.find(pointee);
        if (t == types.end()) continue;

        ReflectedBinding b;
        b.binding = bindingOf[v.id];
        b.set = setOf.count(v.id) ? setOf[v.id] : 0;
        b.name = names.count(v.id) ? names[v.id] : "";
        switch (t->second.op) {
        case OpTypeImage: {
            // operands: sampledType, dim, depth, arrayed, ms, sampled, format
            const auto& o = t->second.operands;
            const bool storage = o.size() >= 6 && o[5] == 2;
            const bool buffer = o.size() >= 2 && o[1] == DimBuffer;
            b.type = buffer ? (storage ? VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER : VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER)
                            : (storage ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
            b.sampled = sampledKind(o.empty() ? 0 : o[0]);
            const bool arrayed = o.size() >= 4 && o[3] != 0;
            switch (o.size() >= 2 ? o[1] : 1) {
            case 0: b.viewType = arrayed ? VK_IMAGE_VIEW_TYPE_1D_ARRAY : VK_IMAGE_VIEW_TYPE_1D; break;
            case 2: b.viewType = VK_IMAGE_VIEW_TYPE_3D; break;
            case 3: b.viewType = arrayed ? VK_IMAGE_VIEW_TYPE_CUBE_ARRAY : VK_IMAGE_VIEW_TYPE_CUBE; break;
            default: b.viewType = arrayed ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D; break;
            }
            break;
        }
        case OpTypeSampler: b.type = VK_DESCRIPTOR_TYPE_SAMPLER; break;
        case OpTypeSampledImage: b.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; break;
        case OpTypeStruct:
            if (v.storage == StorageStorageBuffer || blockKind[pointee] == DecorationBufferBlock)
                b.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            else
                b.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            b.uniformBytes = structSize[pointee];
            break;
        default:
            error = std::format("unsupported resource type op={} at binding {}", t->second.op, b.binding);
            return false;
        }
        out.bindings.push_back(std::move(b));
    }
    std::sort(out.bindings.begin(), out.bindings.end(), [](const auto& a, const auto& b) {
        return a.set != b.set ? a.set < b.set : a.binding < b.binding;
    });
    for (const auto& b : out.bindings) {
        if (b.set != 0) {
            error = std::format("binding {} uses set {}; the Linux path expects one push-descriptor set", b.binding, b.set);
            return false;
        }
    }
    return true;
}

} // namespace veyra::lnx::gfx
