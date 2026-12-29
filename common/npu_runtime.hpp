#pragma once

#include <ze_api.h>
#include <ze_graph_ext.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace npu_direct {

struct TensorBinding {
    uint32_t index = 0;
    std::string name;
    ze_graph_argument_type_t type = ZE_GRAPH_ARGUMENT_TYPE_INPUT;
    ze_graph_argument_precision_t precision = ZE_GRAPH_ARGUMENT_PRECISION_FP16;
    std::vector<uint32_t> dims;
    size_t byteSize = 0;
    void* hostPtr = nullptr;
};

// FP16 <-> FP32 conversion helpers
float fp16ToFp32(uint16_t h);
uint16_t fp32ToFp16(float f);
size_t precisionBytes(ze_graph_argument_precision_t prec);

// Reusable Intel NPU Level Zero Graph runner (Windows & Linux)
class NpuGraphRunner {
public:
    NpuGraphRunner() = default;
    ~NpuGraphRunner();

    NpuGraphRunner(const NpuGraphRunner&) = delete;
    NpuGraphRunner& operator=(const NpuGraphRunner&) = delete;

    // Initialize Level Zero, discover Intel NPU, load native vpux-elf blob,
    // allocate 4KB-aligned host DMA buffers, and bind all arguments.
    bool init(const std::string& blobPath);

    // Execute the compiled graph synchronously for `iterations` times.
    // Returns average latency in milliseconds, or negative value on failure.
    double run(int iterations = 1);

    const std::string& deviceName() const { return deviceName_; }
    const std::string& extensionName() const { return graphExtName_; }
    const std::vector<TensorBinding>& bindings() const { return bindings_; }

    std::vector<TensorBinding*> inputs();
    std::vector<TensorBinding*> outputs();

    void release();

private:
    bool loadBlobAndInitGraph(const std::string& blobPath);
    bool allocateAndBindArgs();

    ze_driver_handle_t hDriver_ = nullptr;
    ze_device_handle_t hDevice_ = nullptr;
    ze_context_handle_t hContext_ = nullptr;
    ze_command_queue_handle_t hQueue_ = nullptr;
    ze_command_list_handle_t hCmdList_ = nullptr;
    ze_graph_dditable_ext_t* graphDdi_ = nullptr;
    ze_graph_handle_t hGraph_ = nullptr;

    std::string deviceName_;
    std::string graphExtName_;
    std::vector<TensorBinding> bindings_;
    bool cmdListRecorded_ = false;
};

} // namespace npu_direct
