#include "npu_runtime.hpp"

#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>

namespace npu_direct {

namespace {

std::vector<uint8_t> loadBinaryFile(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) return {};
    std::streamsize size = file.tellg();
    if (size <= 0) return {};
    file.seekg(0, std::ios::beg);
    std::vector<uint8_t> buffer(static_cast<size_t>(size));
    if (!file.read(reinterpret_cast<char*>(buffer.data()), size)) return {};
    return buffer;
}

bool checkZe(ze_result_t res, const char* expr, int line) {
    if (res == ZE_RESULT_SUCCESS) return true;
    std::cerr << "[ERROR] " << expr << " failed at line " << line
              << " (ze_result_t=0x" << std::hex << res << std::dec << ")\n";
    return false;
}

} // namespace

#define ZE_CHECK_RET(call) \
    if (!checkZe((call), #call, __LINE__)) return false

size_t precisionBytes(ze_graph_argument_precision_t prec) {
    switch (prec) {
        case ZE_GRAPH_ARGUMENT_PRECISION_FP32:
        case ZE_GRAPH_ARGUMENT_PRECISION_INT32:
        case ZE_GRAPH_ARGUMENT_PRECISION_UINT32:
            return 4;
        case ZE_GRAPH_ARGUMENT_PRECISION_FP16:
        case ZE_GRAPH_ARGUMENT_PRECISION_BF16:
        case ZE_GRAPH_ARGUMENT_PRECISION_INT16:
        case ZE_GRAPH_ARGUMENT_PRECISION_UINT16:
            return 2;
        case ZE_GRAPH_ARGUMENT_PRECISION_INT8:
        case ZE_GRAPH_ARGUMENT_PRECISION_UINT8:
        case ZE_GRAPH_ARGUMENT_PRECISION_BIN:
            return 1;
        default:
            return 2;
    }
}

float fp16ToFp32(uint16_t h) {
    uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

uint16_t fp32ToFp16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t  exp  = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;

    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        return static_cast<uint16_t>(sign | (mant >> shift));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

NpuGraphRunner::~NpuGraphRunner() {
    release();
}

void NpuGraphRunner::release() {
    if (hContext_) {
        for (auto& b : bindings_) {
            if (b.hostPtr) {
                zeMemFree(hContext_, b.hostPtr);
                b.hostPtr = nullptr;
            }
        }
    }
    bindings_.clear();

    if (hGraph_ && graphDdi_ && graphDdi_->pfnDestroy) {
        graphDdi_->pfnDestroy(hGraph_);
        hGraph_ = nullptr;
    }
    if (hCmdList_) {
        zeCommandListDestroy(hCmdList_);
        hCmdList_ = nullptr;
    }
    if (hQueue_) {
        zeCommandQueueDestroy(hQueue_);
        hQueue_ = nullptr;
    }
    if (hContext_) {
        zeContextDestroy(hContext_);
        hContext_ = nullptr;
    }
    cmdListRecorded_ = false;
}

bool NpuGraphRunner::init(const std::string& blobPath) {
    release();

    // 1. Initialize Level Zero (VPU/NPU only)
    ZE_CHECK_RET(zeInit(ZE_INIT_FLAG_VPU_ONLY));

    // 2. Discover Intel NPU device
    uint32_t driverCount = 0;
    ZE_CHECK_RET(zeDriverGet(&driverCount, nullptr));
    std::vector<ze_driver_handle_t> drivers(driverCount);
    ZE_CHECK_RET(zeDriverGet(&driverCount, drivers.data()));

    for (auto drv : drivers) {
        uint32_t devCount = 0;
        if (zeDeviceGet(drv, &devCount, nullptr) != ZE_RESULT_SUCCESS || devCount == 0)
            continue;
        std::vector<ze_device_handle_t> devices(devCount);
        ZE_CHECK_RET(zeDeviceGet(drv, &devCount, devices.data()));
        for (auto dev : devices) {
            ze_device_properties_t props = {ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES};
            ZE_CHECK_RET(zeDeviceGetProperties(dev, &props));
            if (props.type == ZE_DEVICE_TYPE_VPU) {
                hDriver_ = drv;
                hDevice_ = dev;
                deviceName_ = props.name;
                break;
            }
        }
        if (hDevice_) break;
    }
    if (!hDevice_) {
        std::cerr << "[ERROR] No Intel NPU device found.\n";
        return false;
    }

    // 3. Query ZE_extension_graph* DDI table
    uint32_t extCount = 0;
    ZE_CHECK_RET(zeDriverGetExtensionProperties(hDriver_, &extCount, nullptr));
    std::vector<ze_driver_extension_properties_t> exts(extCount);
    ZE_CHECK_RET(zeDriverGetExtensionProperties(hDriver_, &extCount, exts.data()));

    for (const auto& ext : exts) {
        if (std::strncmp(ext.name, "ZE_extension_graph", 18) == 0) {
            graphExtName_ = ext.name;
        }
    }
    if (graphExtName_.empty()) {
        std::cerr << "[ERROR] ZE_extension_graph not supported by NPU driver.\n";
        return false;
    }

    ZE_CHECK_RET(zeDriverGetExtensionFunctionAddress(
        hDriver_, graphExtName_.c_str(), reinterpret_cast<void**>(&graphDdi_)));

    // 4. Create Context, CommandQueue, CommandList
    ze_context_desc_t ctxDesc = {ZE_STRUCTURE_TYPE_CONTEXT_DESC};
    ZE_CHECK_RET(zeContextCreate(hDriver_, &ctxDesc, &hContext_));

    ze_command_queue_desc_t queueDesc = {ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC};
    queueDesc.ordinal = 0;
    queueDesc.index = 0;
    queueDesc.mode = ZE_COMMAND_QUEUE_MODE_DEFAULT;
    queueDesc.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
    ZE_CHECK_RET(zeCommandQueueCreate(hContext_, hDevice_, &queueDesc, &hQueue_));

    ze_command_list_desc_t listDesc = {ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};
    listDesc.commandQueueGroupOrdinal = 0;
    ZE_CHECK_RET(zeCommandListCreate(hContext_, hDevice_, &listDesc, &hCmdList_));

    if (!loadBlobAndInitGraph(blobPath)) return false;
    if (!allocateAndBindArgs()) return false;

    return true;
}

bool NpuGraphRunner::loadBlobAndInitGraph(const std::string& blobPath) {
    auto blob = loadBinaryFile(blobPath);
    if (blob.empty()) {
        std::cerr << "[ERROR] Failed to read blob file: " << blobPath << "\n";
        return false;
    }

    ze_graph_desc_t graphDesc = {ZE_STRUCTURE_TYPE_GRAPH_DESC_PROPERTIES};
    graphDesc.format = ZE_GRAPH_FORMAT_NATIVE;
    graphDesc.inputSize = blob.size();
    graphDesc.pInput = blob.data();
    graphDesc.pBuildFlags = nullptr;

    ZE_CHECK_RET(graphDdi_->pfnCreate(hContext_, hDevice_, &graphDesc, &hGraph_));

    ZE_CHECK_RET(graphDdi_->pfnAppendGraphInitialize(hCmdList_, hGraph_, nullptr, 0, nullptr));
    ZE_CHECK_RET(zeCommandListClose(hCmdList_));
    ZE_CHECK_RET(zeCommandQueueExecuteCommandLists(hQueue_, 1, &hCmdList_, nullptr));
    ZE_CHECK_RET(zeCommandQueueSynchronize(hQueue_, UINT64_MAX));
    ZE_CHECK_RET(zeCommandListReset(hCmdList_));
    return true;
}

bool NpuGraphRunner::allocateAndBindArgs() {
    ze_graph_properties_t graphProps = {ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES};
    ZE_CHECK_RET(graphDdi_->pfnGetProperties(hGraph_, &graphProps));

    ze_host_mem_alloc_desc_t hostDesc = {ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC};

    for (uint32_t i = 0; i < graphProps.numGraphArgs; ++i) {
        ze_graph_argument_properties_t argProps = {
            ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES
        };
        ZE_CHECK_RET(graphDdi_->pfnGetArgumentProperties(hGraph_, i, &argProps));

        TensorBinding binding;
        binding.index = i;
        binding.name = argProps.name;
        binding.type = argProps.type;
        binding.precision = argProps.devicePrecision;

        size_t elemCount = 1;
        for (uint32_t d = 0; d < ZE_MAX_GRAPH_TENSOR_REF_DIMS; ++d) {
            if (argProps.dims[d] == 0) break;
            binding.dims.push_back(argProps.dims[d]);
            elemCount *= argProps.dims[d];
        }
        binding.byteSize = elemCount * precisionBytes(binding.precision);

        ZE_CHECK_RET(zeMemAllocHost(hContext_, &hostDesc, binding.byteSize, 4096, &binding.hostPtr));
        std::memset(binding.hostPtr, 0, binding.byteSize);
        ZE_CHECK_RET(graphDdi_->pfnSetArgumentValue(hGraph_, i, binding.hostPtr));

        bindings_.push_back(std::move(binding));
    }
    return true;
}

double NpuGraphRunner::run(int iterations) {
    if (iterations <= 0) return -1.0;

    if (!cmdListRecorded_) {
        if (!checkZe(graphDdi_->pfnAppendGraphExecute(
                         hCmdList_, hGraph_, nullptr, nullptr, 0, nullptr),
                     "pfnAppendGraphExecute", __LINE__)) {
            return -1.0;
        }
        if (!checkZe(zeCommandListClose(hCmdList_), "zeCommandListClose", __LINE__)) {
            return -1.0;
        }
        cmdListRecorded_ = true;
    }

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iterations; ++i) {
        if (!checkZe(zeCommandQueueExecuteCommandLists(hQueue_, 1, &hCmdList_, nullptr),
                     "zeCommandQueueExecuteCommandLists", __LINE__)) {
            return -1.0;
        }
        if (!checkZe(zeCommandQueueSynchronize(hQueue_, UINT64_MAX),
                     "zeCommandQueueSynchronize", __LINE__)) {
            return -1.0;
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / iterations;
}

std::vector<TensorBinding*> NpuGraphRunner::inputs() {
    std::vector<TensorBinding*> res;
    for (auto& b : bindings_) {
        if (b.type == ZE_GRAPH_ARGUMENT_TYPE_INPUT) res.push_back(&b);
    }
    return res;
}

std::vector<TensorBinding*> NpuGraphRunner::outputs() {
    std::vector<TensorBinding*> res;
    for (auto& b : bindings_) {
        if (b.type == ZE_GRAPH_ARGUMENT_TYPE_OUTPUT) res.push_back(&b);
    }
    return res;
}

} // namespace npu_direct
