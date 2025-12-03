cmake_minimum_required(VERSION 3.16)
project(dcnv4_ort_customop LANGUAGES CXX)

# Either provide a FindONNXRuntime.cmake or just set include/lib dirs manually:
set(ONNXRUNTIME_INCLUDE_DIRS $ENV{ONNXRUNTIME_DIR}/include)
set(ONNXRUNTIME_LIBRARIES    $ENV{ONNXRUNTIME_DIR}/lib/libonnxruntime.so)

add_library(dcnv4_ort SHARED
  dcnv4_ort.cc
  register.cc
)

target_include_directories(dcnv4_ort PRIVATE
  ${ONNXRUNTIME_INCLUDE_DIRS}
)

target_link_libraries(dcnv4_ort PRIVATE
  ${ONNXRUNTIME_LIBRARIES}
)

set_target_properties(dcnv4_ort PROPERTIES
  CXX_STANDARD 14
  POSITION_INDEPENDENT_CODE ON
)
