#include "npu_runtime.hpp"

#include <cmath>
#include <iostream>
#include <string>

static void printBindings(const npu_direct::NpuGraphRunner& runner) {
    std::cout << "Device    : " << runner.deviceName() << "\n"
              << "Extension : " << runner.extensionName() << "\n"
              << "Arguments : " << runner.bindings().size() << "\n";
    for (const auto& b : runner.bindings()) {
        std::cout << "  [" << b.index << "] " << b.name << " ("
                  << (b.type == ZE_GRAPH_ARGUMENT_TYPE_INPUT ? "INPUT" : "OUTPUT")
                  << ") shape=[";
        for (size_t i = 0; i < b.dims.size(); ++i) {
            if (i > 0) std::cout << "x";
            std::cout << b.dims[i];
        }
        std::cout << "], bytes=" << b.byteSize << "\n";
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cout << "Usage: " << argv[0] << " <matmul.blob> [iterations=50]\n";
        return 0;
    }
    const std::string blobPath = argv[1];
    const int iterations = (argc >= 3) ? std::stoi(argv[2]) : 50;

    npu_direct::NpuGraphRunner runner;
    if (!runner.init(blobPath)) {
        return -1;
    }
    printBindings(runner);

    // Fill all FP16 inputs (A: 1x64x64, B: 1x64x64) with 1.0 (0x3C00)
    const uint16_t oneFp16 = npu_direct::fp32ToFp16(1.0f);
    for (auto* in : runner.inputs()) {
        auto* p = static_cast<uint16_t*>(in->hostPtr);
        size_t count = in->byteSize / sizeof(uint16_t);
        for (size_t i = 0; i < count; ++i) {
            p[i] = oneFp16;
        }
    }

    double avgMs = runner.run(iterations);
    if (avgMs < 0.0) {
        return -1;
    }
    std::cout << "[MatMul] Executed " << iterations << " iterations, avg latency = "
              << avgMs << " ms\n";

    // Verify output: 64x64 all-ones MatMul -> every element should equal 64.0
    const float expected = 64.0f;
    size_t mismatches = 0;
    for (auto* out : runner.outputs()) {
        auto* p = static_cast<uint16_t*>(out->hostPtr);
        size_t count = out->byteSize / sizeof(uint16_t);
        for (size_t i = 0; i < count; ++i) {
            float val = npu_direct::fp16ToFp32(p[i]);
            if (std::fabs(val - expected) > 1e-1f) {
                ++mismatches;
            }
        }
        std::cout << "Output [" << out->name << "] sample[0..3]: ";
        for (size_t i = 0; i < 4 && i < count; ++i) {
            std::cout << npu_direct::fp16ToFp32(p[i]) << " ";
        }
        std::cout << "| mismatches=" << mismatches << "/" << count << "\n";
    }

    return (mismatches == 0) ? 0 : 1;
}
