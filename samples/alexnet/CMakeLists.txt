add_executable(sample_alexnet main.cpp)
target_link_libraries(sample_alexnet PRIVATE npu_common)

# Optional: if stb_image.h is placed in this directory, enable native JPG/PNG loading
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/stb_image.h")
    target_compile_definitions(sample_alexnet PRIVATE USE_STB_IMAGE)
    target_include_directories(sample_alexnet PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
endif()
