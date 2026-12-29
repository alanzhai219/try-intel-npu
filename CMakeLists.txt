cmake_minimum_required(VERSION 3.16)
project(intel_npu_direct_samples LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Pass -DLEVEL_ZERO_DIR=... and -DNPU_EXT_DIR=... at configure time
set(LEVEL_ZERO_DIR "" CACHE PATH "Path to oneAPI Level Zero SDK root (containing include/ and lib/)")
set(NPU_EXT_DIR "" CACHE PATH "Path to level-zero-npu-extensions (containing ze_graph_ext.h)")

if (WIN32)
    find_library(ZE_LOADER_LIB NAMES ze_loader PATHS "${LEVEL_ZERO_DIR}/lib" REQUIRED)
else()
    find_library(ZE_LOADER_LIB NAMES ze_loader PATHS "${LEVEL_ZERO_DIR}/lib" /usr/lib /usr/lib/x86_64-linux-gnu REQUIRED)
endif()

# Shared Level Zero NPU runtime library
add_library(npu_common STATIC
    common/npu_runtime.cpp
)
target_include_directories(npu_common PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/common"
    "${LEVEL_ZERO_DIR}/include"
    "${LEVEL_ZERO_DIR}/include/level_zero"
    "${NPU_EXT_DIR}"
)
target_link_libraries(npu_common PUBLIC "${ZE_LOADER_LIB}")

# Samples
add_subdirectory(samples/matmul)
add_subdirectory(samples/alexnet)
