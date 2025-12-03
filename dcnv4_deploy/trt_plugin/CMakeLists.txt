cmake_minimum_required(VERSION 3.18)
project(dcnv4_trt_plugin LANGUAGES CXX CUDA)

# You should set TENSORRT_DIR in your environment, e.g. /usr/lib/x86_64-linux-gnu
find_path(TENSORRT_INCLUDE_DIR NvInfer.h
          PATHS $ENV{TENSORRT_DIR}/include /usr/include/x86_64-linux-gnu)
find_library(TENSORRT_LIB nvinfer
             PATHS $ENV{TENSORRT_DIR}/lib /usr/lib/x86_64-linux-gnu)
find_library(TENSORRT_PLUGIN_LIB nvinfer_plugin
             PATHS $ENV{TENSORRT_DIR}/lib /usr/lib/x86_64-linux-gnu)

if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_LIB OR NOT TENSORRT_PLUGIN_LIB)
    message(FATAL_ERROR "TensorRT not found, set TENSORRT_DIR or install dev packages.")
endif()

enable_language(CUDA)

add_library(dcnv4_plugin SHARED
    dcnv4_plugin.cpp
    plugin.cpp
    dcnv4_cuda.cu          # from DCNv4_op/src/cuda
)

target_include_directories(dcnv4_plugin PRIVATE
    ${TENSORRT_INCLUDE_DIR}
    ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(dcnv4_plugin PRIVATE
    ${TENSORRT_LIB}
    ${TENSORRT_PLUGIN_LIB}
    cuda
    cudart
)

# Support A100 (80), RTX A6000 (86), L40S (89)
set_target_properties(dcnv4_plugin PROPERTIES
    CUDA_ARCHITECTURES "80;86;89"
    CXX_STANDARD 14
    POSITION_INDEPENDENT_CODE ON
)
