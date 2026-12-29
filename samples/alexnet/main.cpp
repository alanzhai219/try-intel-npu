#include "npu_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#ifdef USE_STB_IMAGE
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#endif

namespace {

struct RgbImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb; // H * W * 3, RGB order
};

// Zero-dependency loader for binary PPM (P6) images
bool loadPpm(const std::string& path, RgbImage& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::string magic;
    f >> magic;
    if (magic != "P6") return false;

    auto skipComments = [&f]() {
        while (f >> std::ws && f.peek() == '#') {
            std::string dummy;
            std::getline(f, dummy);
        }
    };

    int maxVal = 0;
    skipComments(); f >> out.width;
    skipComments(); f >> out.height;
    skipComments(); f >> maxVal;
    f.get(); // consume single whitespace byte after header
    if (out.width <= 0 || out.height <= 0 || maxVal != 255) return false;

    out.rgb.resize(static_cast<size_t>(out.width) * out.height * 3);
    f.read(reinterpret_cast<char*>(out.rgb.data()), static_cast<std::streamsize>(out.rgb.size()));
    return f.good() || f.gcount() == static_cast<std::streamsize>(out.rgb.size());
}

// Load image via stb_image (JPG/PNG/BMP if USE_STB_IMAGE) or built-in PPM (P6)
bool loadImage(const std::string& path, RgbImage& out) {
#ifdef USE_STB_IMAGE
    int ch = 0;
    unsigned char* data = stbi_load(path.c_str(), &out.width, &out.height, &ch, 3);
    if (data) {
        out.rgb.assign(data, data + static_cast<size_t>(out.width) * out.height * 3);
        stbi_image_free(data);
        return true;
    }
#endif
    return loadPpm(path, out);
}

// Bilinear resize to 224x224 + ImageNet RGB normalization -> NCHW float buffer
std::vector<float> preprocessImageNet(const RgbImage& img, int dstW = 224, int dstH = 224) {
    constexpr float mean[3] = {0.485f, 0.456f, 0.406f};
    constexpr float stdv[3] = {0.229f, 0.224f, 0.225f};

    std::vector<float> nchw(static_cast<size_t>(3) * dstH * dstW);
    const size_t plane = static_cast<size_t>(dstH) * dstW;

    for (int y = 0; y < dstH; ++y) {
        float srcY = (dstH == img.height) ? static_cast<float>(y)
                                          : (y + 0.5f) * img.height / dstH - 0.5f;
        int y0 = std::clamp(static_cast<int>(std::floor(srcY)), 0, img.height - 1);
        int y1 = std::min(y0 + 1, img.height - 1);
        float dy = std::clamp(srcY - y0, 0.0f, 1.0f);

        for (int x = 0; x < dstW; ++x) {
            float srcX = (dstW == img.width) ? static_cast<float>(x)
                                             : (x + 0.5f) * img.width / dstW - 0.5f;
            int x0 = std::clamp(static_cast<int>(std::floor(srcX)), 0, img.width - 1);
            int x1 = std::min(x0 + 1, img.width - 1);
            float dx = std::clamp(srcX - x0, 0.0f, 1.0f);

            for (int c = 0; c < 3; ++c) {
                auto at = [&](int yy, int xx) -> float {
                    return img.rgb[(static_cast<size_t>(yy) * img.width + xx) * 3 + c] / 255.0f;
                };
                float v00 = at(y0, x0), v01 = at(y0, x1);
                float v10 = at(y1, x0), v11 = at(y1, x1);
                float val = (v00 * (1.0f - dx) + v01 * dx) * (1.0f - dy) +
                            (v10 * (1.0f - dx) + v11 * dx) * dy;
                nchw[c * plane + static_cast<size_t>(y) * dstW + x] = (val - mean[c]) / stdv[c];
            }
        }
    }
    return nchw;
}

std::vector<std::string> loadLabels(const std::string& path) {
    std::vector<std::string> labels;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        labels.push_back(line);
    }
    return labels;
}

void printBindings(const npu_direct::NpuGraphRunner& runner) {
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

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cout << "Usage: " << argv[0]
                  << " <alexnet.blob> [image.ppm|jpg|-] [imagenet_classes.txt|-] [iterations=10]\n";
        return 0;
    }

    const std::string blobPath   = argv[1];
    const std::string imagePath  = (argc >= 3) ? argv[2] : "-";
    const std::string labelsPath = (argc >= 4) ? argv[3] : "-";
    const int iterations         = (argc >= 5) ? std::stoi(argv[4]) : 10;

    npu_direct::NpuGraphRunner runner;
    if (!runner.init(blobPath)) {
        return -1;
    }
    printBindings(runner);

    // Prepare input tensor (real image if provided, otherwise synthetic data)
    std::vector<float> inputNchw;
    if (imagePath != "-") {
        RgbImage img;
        if (!loadImage(imagePath, img)) {
            std::cerr << "[ERROR] Failed to load image: " << imagePath
                      << " (built-in supports P6 PPM; drop stb_image.h for JPG/PNG)\n";
            return -1;
        }
        std::cout << "Loaded image: " << imagePath << " (" << img.width << "x" << img.height << ")\n";
        inputNchw = preprocessImageNet(img, 224, 224);
    } else {
        std::cout << "No image provided; using synthetic [1,3,224,224] benchmark input.\n";
        inputNchw.resize(3 * 224 * 224);
        for (size_t i = 0; i < inputNchw.size(); ++i) {
            inputNchw[i] = std::sin(static_cast<float>(i % 224) * 0.05f);
        }
    }

    for (auto* in : runner.inputs()) {
        if (in->precision == ZE_GRAPH_ARGUMENT_PRECISION_FP16) {
            auto* p = static_cast<uint16_t*>(in->hostPtr);
            size_t count = std::min(inputNchw.size(), in->byteSize / sizeof(uint16_t));
            for (size_t i = 0; i < count; ++i) {
                p[i] = npu_direct::fp32ToFp16(inputNchw[i]);
            }
        } else if (in->precision == ZE_GRAPH_ARGUMENT_PRECISION_FP32) {
            auto* p = static_cast<float*>(in->hostPtr);
            size_t count = std::min(inputNchw.size(), in->byteSize / sizeof(float));
            std::copy(inputNchw.begin(), inputNchw.begin() + count, p);
        }
    }

    // Warmup + timed run
    if (runner.run(1) < 0.0) return -1;
    double avgMs = runner.run(iterations);
    if (avgMs < 0.0) return -1;

    double fps = (avgMs > 0.0) ? (1000.0 / avgMs) : 0.0;
    std::cout << "[AlexNet] Executed " << iterations << " iterations, avg latency = "
              << avgMs << " ms (" << fps << " FPS)\n";

    std::vector<std::string> labels;
    if (labelsPath != "-") {
        labels = loadLabels(labelsPath);
    }

    // Print Top-5 predictions
    for (auto* out : runner.outputs()) {
        std::vector<float> probs;
        if (out->precision == ZE_GRAPH_ARGUMENT_PRECISION_FP16) {
            auto* p = static_cast<uint16_t*>(out->hostPtr);
            size_t count = out->byteSize / sizeof(uint16_t);
            probs.resize(count);
            for (size_t i = 0; i < count; ++i) {
                probs[i] = npu_direct::fp16ToFp32(p[i]);
            }
        } else if (out->precision == ZE_GRAPH_ARGUMENT_PRECISION_FP32) {
            auto* p = static_cast<float*>(out->hostPtr);
            size_t count = out->byteSize / sizeof(float);
            probs.assign(p, p + count);
        }

        std::vector<size_t> indices(probs.size());
        std::iota(indices.begin(), indices.end(), 0);
        size_t topK = std::min<size_t>(5, indices.size());
        std::partial_sort(indices.begin(), indices.begin() + topK, indices.end(),
                          [&probs](size_t a, size_t b) { return probs[a] > probs[b]; });

        std::cout << "Output [" << out->name << "] Top-" << topK << ":\n";
        for (size_t k = 0; k < topK; ++k) {
            size_t cls = indices[k];
            std::string label = (cls < labels.size()) ? (" (" + labels[cls] + ")") : "";
            std::cout << "  #" << (k + 1) << " class=" << cls << label
                      << " prob=" << probs[cls] << "\n";
        }
    }

    return 0;
}
