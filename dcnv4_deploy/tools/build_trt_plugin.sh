#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../trt_plugin"

: "${TENSORRT_DIR:?Set TENSORRT_DIR to your TensorRT root (with include/lib)}"

mkdir -p build && cd build
cmake -DTENSORRT_DIR="${TENSORRT_DIR}" ..
make -j"$(nproc)"

echo "Built TensorRT plugin at: $(pwd)/libdcnv4_plugin.so"
