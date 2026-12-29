# Intel NPU Direct Programming Samples (Level Zero + MLIR, No OpenVINO Runtime)

本项目演示如何在 **Windows** 和 **Linux** 上彻底绕过 OpenVINO Runtime，通过公共的 **oneAPI Level Zero NPU Graph 扩展（`ze_graph_ext.h`）** 运行时封装，直接加载并执行由 MLIR 编译生成的原生 `vpux-elf` 二进制 blob。

目前包含两个独立示例：
- **`samples/matmul`**：手写 FP16 `1x64x64` 矩阵乘算子与数值正确性校验
- **`samples/alexnet`**：完整 FP16 **AlexNet** 端到端卷积网络（5 层 Conv + 3 层 MaxPool + 3 层 FC + SoftMax）与吞吐/Top-5 推理示例

---

## 目录结构

```text
intel_npu_direct_sample/
├── CMakeLists.txt                  # 根 CMake：构建 npu_common 库与所有 samples
├── common/
│   ├── npu_runtime.hpp             # 公共 Level Zero NPU 运行时封装（NpuGraphRunner + FP16 工具）
│   └── npu_runtime.cpp             # 设备发现、扩展加载、零拷贝 DMA 分配、参数绑定与执行
├── samples/
│   ├── matmul/
│   │   ├── CMakeLists.txt          # 构建 sample_matmul
│   │   ├── main.cpp                # 填充全 1.0 FP16 矩阵并校验输出 == 64.0
│   │   └── matmul_fp16.mlir        # 1x64x64 FP16 MatMul MLIR
│   └── alexnet/
│       ├── CMakeLists.txt          # 构建 sample_alexnet（自动检测可选 stb_image.h）
│       ├── main.cpp                # 支持真实图片分类（PPM/JPG/PNG）+ ImageNet 归一化 + Top-5 标签输出
│       ├── alexnet_fp16.mlir       # 占位权重 AlexNet FP16 MLIR（纯性能/结构测试）
│       ├── gen_alexnet_mlir.py     # 从 alexnet-owt-7be5be79.pth 直接生成带真实权重与 Bias 的 MLIR
│       └── assets/
│           ├── dog.jpg             # PyTorch Hub 官方 ImageNet 测试原图（Samoyed）
│           └── dog.ppm             # 预处理好的 224x224 P6 PPM 测试图（C++ 零依赖直接加载）
├── scripts/
│   ├── build_blob.ps1              # Windows：通用 MLIR -> vpux-elf blob 编译脚本
│   └── build_blob.sh               # Linux：通用 MLIR -> vpux-elf blob 编译脚本
└── README.md
```

---

## 环境组件安装指南

运行本项目需要准备 **4 类组件**：NPU 驱动、Level Zero SDK、NPU Graph 扩展头文件、以及离线 MLIR 编译器（`vpux-opt` / `vpux-translate`）。下面按 **Windows** 和 **Linux** 分别给出完整安装步骤。

### 1. Windows 环境准备（Windows 11 + Core Ultra）

#### 1.1 基础构建工具
- 安装 **Visual Studio 2022**（勾选 *使用 C++ 的桌面开发*）
- 安装 **CMake >= 3.16**、**Git**、**Ninja**（可选，加速编译）：
  ```powershell
  winget install Kitware.CMake Git.Git Ninja-build.Ninja
  ```

#### 1.2 安装 Intel NPU 驱动
1. 从 Intel 官网下载并安装最新版 **Intel® NPU Driver - Windows**（搜索 `Intel NPU Driver Windows`）。
2. 验证驱动生效：
   - 打开 **设备管理器 -> 神经处理器（Neural processors）**，应看到 `Intel(R) AI Boost` 且无黄色感叹号。
   - 打开 **任务管理器 -> 性能**，左侧应出现 **NPU** 标签页。
   - 驱动安装后，系统 `C:\Windows\System32\` 下会自动具备 `ze_loader.dll` 与 `ze_intel_npu.dll`。

#### 1.3 安装 oneAPI Level Zero SDK（获取 `ze_api.h` 与 `ze_loader.lib`）
```powershell
mkdir C:\libs
cd C:\libs
git clone https://github.com/oneapi-src/level-zero.git
cd level-zero
cmake -S . -B build -DCMAKE_INSTALL_PREFIX=C:/libs/level-zero-sdk
cmake --build build --config Release --target install
```
安装完成后，`C:\libs\level-zero-sdk` 下会包含 `include\level_zero\ze_api.h` 和 `lib\ze_loader.lib`（后续 CMake 传 `-DLEVEL_ZERO_DIR="C:/libs/level-zero-sdk"`）。

#### 1.4 获取 NPU Graph 扩展头文件（`ze_graph_ext.h`）
```powershell
cd C:\libs
git clone https://github.com/intel/level-zero-npu-extensions.git
```
仓库根目录即包含 `ze_graph_ext.h`（后续 CMake 传 `-DNPU_EXT_DIR="C:/libs/level-zero-npu-extensions"`）。

#### 1.5 编译离线 MLIR 编译器（获取 `vpux-opt.exe` 与 `vpux-translate.exe`）
> 如果你已有预编译好的 `.blob` 文件，可跳过此步；如需自己编译 `.mlir` 文件，则按以下步骤构建：

```powershell
cd C:\libs
git clone --recursive https://github.com/openvinotoolkit/npu_compiler.git
cd npu_compiler
cmake -S . -B build -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DENABLE_MLIR_COMPILER=ON
cmake --build build --target vpux-opt vpux-translate
```
编译产物位于 `C:\libs\npu_compiler\build\bin\`（`vpux-opt.exe`、`vpux-translate.exe`）。

---

### 2. Linux 环境准备（Ubuntu 22.04 / 24.04 + Core Ultra）

#### 2.1 基础构建工具与内核检查
```bash
sudo apt update
sudo apt install -y build-essential cmake ninja-build git pkg-config

# 确认内核 >= 6.6 且已加载 intel_vpu 模块
uname -r
lsmod | grep intel_vpu
```

#### 2.2 安装 Intel Linux NPU 驱动与 Level Zero 开发包
1. 前往 [intel/linux-npu-driver Releases](https://github.com/intel/linux-npu-driver/releases) 下载对应 Ubuntu 版本的压缩包（包含 `intel-driver-compiler-npu_*.deb`、`intel-fw-npu_*.deb`、`intel-level-zero-npu_*.deb`）以及配套的 `level-zero` / `level-zero-devel` deb 包：
   ```bash
   sudo dpkg -i intel-fw-npu_*.deb intel-level-zero-npu_*.deb intel-driver-compiler-npu_*.deb
   sudo dpkg -i level-zero_*.deb level-zero-devel_*.deb
   sudo apt -f install -y
   ```
2. 配置设备访问权限并验证：
   ```bash
   sudo usermod -aG render $USER
   # 重新登录后检查设备节点与固件加载状态
   ls -l /dev/accel/accel0
   dmesg | grep -i ivpu
   ```
   正常情况下 `level-zero-devel` 会将 `ze_api.h` 安装到 `/usr/include/level_zero/`，将 `libze_loader.so` 安装到 `/usr/lib/x86_64-linux-gnu/`（后续 CMake 传 `-DLEVEL_ZERO_DIR="/usr"`）。

#### 2.3 获取 NPU Graph 扩展头文件（`ze_graph_ext.h`）
```bash
mkdir -p ~/libs && cd ~/libs
git clone https://github.com/intel/level-zero-npu-extensions.git
```

#### 2.4 编译离线 MLIR 编译器（获取 `vpux-opt` 与 `vpux-translate`）
```bash
cd ~/libs
git clone --recursive https://github.com/openvinotoolkit/npu_compiler.git
cd npu_compiler
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_MLIR_COMPILER=ON
cmake --build build --target vpux-opt vpux-translate -j$(nproc)
```
编译产物位于 `~/libs/npu_compiler/build/bin/`。

> **版本匹配提示**：建议将 `npu_compiler` 切换到与你所安装 NPU 驱动发布时间相近的 tag/commit，避免运行时出现 `MAPPED_INFERENCE_VERSION` 不兼容报错。

---

## 一、编译 C++ 运行时与两个 Sample

### Windows (MSVC + CMake)

前置：安装最新版 Intel NPU Driver for Windows。

```powershell
cmake -S . -B build `
  -DLEVEL_ZERO_DIR="C:/libs/level-zero-sdk" `
  -DNPU_EXT_DIR="C:/libs/level-zero-npu-extensions"
cmake --build build --config Release
```

编译产物：`build/samples/matmul/Release/sample_matmul.exe`、`build/samples/alexnet/Release/sample_alexnet.exe`。

### Linux (Ubuntu 22.04 / 24.04)

前置：内核 >= 6.6（已加载 `intel_vpu` 驱动）、已安装 `intel/linux-npu-driver` 的 `intel-fw-npu` / `intel-level-zero-npu` / `level-zero-devel`，且当前用户在 `render` 组。

```bash
cmake -S . -B build \
  -DLEVEL_ZERO_DIR="/usr" \
  -DNPU_EXT_DIR="/path/to/level-zero-npu-extensions"
cmake --build build -j
```

编译产物：`build/samples/matmul/sample_matmul`、`build/samples/alexnet/sample_alexnet`。

---

## 二、编译 MLIR 为原生 `.blob` 并运行

架构参数：Meteor Lake 用 `NPU37XX`（旧版为 `3720`）；Lunar Lake / Arrow Lake 用 `NPU40XX`（旧版为 `4000`）。

### Sample 1：MatMul（FP16 `1x64x64`）

**Windows (PowerShell)：**
```powershell
.\scripts\build_blob.ps1 -InputMlir .\samples\matmul\matmul_fp16.mlir -OutputBlob .\matmul.blob -VpuxBinDir "C:\path\to\npu_compiler\bin" -Arch "NPU40XX"
.\build\samples\matmul\Release\sample_matmul.exe .\matmul.blob 100
```

**Linux (Bash)：**
```bash
chmod +x ./scripts/build_blob.sh
./scripts/build_blob.sh ./samples/matmul/matmul_fp16.mlir ./matmul.blob /path/to/npu_compiler/bin NPU40XX
./build/samples/matmul/sample_matmul ./matmul.blob 100
```

预期输出中所有元素应为 `64`，`mismatches=0/4096`。

---

### Sample 2：AlexNet（真实图片分类 & 性能测试）

#### 模式 A：真实图片分类（使用 PyTorch 预训练权重 `alexnet-owt-7be5be79.pth`）

1. **生成带真实权重和 Bias 的 MLIR（并下载 ImageNet 标签表）**：
   ```powershell
   # 依赖：pip install torch numpy pillow
   python .\samples\alexnet\gen_alexnet_mlir.py `
     --weights https://download.pytorch.org/models/alexnet-owt-7be5be79.pth `
     --output .\alexnet_real.mlir `
     --download-labels
   ```
   *(若已提前下载 `.pth` 到本地，可将 `--weights` 直接指向本地路径。)*

2. **将 `alexnet_real.mlir` 编译为原生 `alexnet_real.blob`**：
   ```powershell
   # Windows
   .\scripts\build_blob.ps1 -InputMlir .\alexnet_real.mlir -OutputBlob .\alexnet_real.blob -VpuxBinDir "C:\path\to\npu_compiler\bin" -Arch "NPU40XX"
   ```
   ```bash
   # Linux
   ./scripts/build_blob.sh ./alexnet_real.mlir ./alexnet_real.blob /path/to/npu_compiler/bin NPU40XX
   ```

3. **运行真实图片分类（已内置 `samples/alexnet/assets/dog.ppm`）**：
   - `sample_alexnet` 内置零依赖二进制 **PPM (P6)** 读取与双线性缩放/ImageNet 归一化（也可把单头文件 `stb_image.h` 放到 `samples/alexnet/` 后重新 CMake 编译，即可直接传 `.jpg`/`.png`）。
   - 直接使用仓库自带的测试图 `samples/alexnet/assets/dog.ppm` 推理（如需测试自己的 JPG/PNG，可用 `python .\samples\alexnet\gen_alexnet_mlir.py --prepare-image your.jpg your.ppm` 转换）：
   ```powershell
   # Windows
   .\build\samples\alexnet\Release\sample_alexnet.exe .\alexnet_real.blob .\samples\alexnet\assets\dog.ppm .\imagenet_classes.txt 10
   ```
   ```bash
   # Linux
   ./build/samples/alexnet/sample_alexnet ./alexnet_real.blob ./samples/alexnet/assets/dog.ppm ./imagenet_classes.txt 10
   ```
   运行后会输出延迟（ms / FPS）以及真实类别名称的 Top-5 概率结果（`dog.ppm` 预期 Top-1 为 `#1 class=258 (Samoyed)`）。

#### 模式 B：无权重快速吞吐测试（占位权重 `alexnet_fp16.mlir`）

```powershell
# Windows
.\scripts\build_blob.ps1 -InputMlir .\samples\alexnet\alexnet_fp16.mlir -OutputBlob .\alexnet.blob -VpuxBinDir "C:\path\to\npu_compiler\bin" -Arch "NPU40XX"
.\build\samples\alexnet\Release\sample_alexnet.exe .\alexnet.blob - - 50
```
```bash
# Linux
./scripts/build_blob.sh ./samples/alexnet/alexnet_fp16.mlir ./alexnet.blob /path/to/npu_compiler/bin NPU40XX
./build/samples/alexnet/sample_alexnet ./alexnet.blob - - 50
```

---

## 常见问题排查

1. **`MAPPED_INFERENCE_VERSION is NOT compatible with the ELF`**
   - 说明编译 `.blob` 的 `npu_compiler` 版本与当前系统安装的 NPU 驱动/固件版本不一致，请对齐二者的发布版本。
2. **`pfnAppendGraphExecute` 参数个数编译报错**
   - 不同版本 `ze_graph_ext.h` 中 `hProfilingQuery` 参数位置可能略有差异，请以本地 `ze_graph_ext.h` 声明为准微调 `common/npu_runtime.cpp` 中的调用。
3. **Linux 设备权限不足**
   - 检查 `ls -l /dev/accel/accel0` 与 `dmesg | grep ivpu`，并确认执行过 `sudo usermod -aG render $USER` 后重新登录。
