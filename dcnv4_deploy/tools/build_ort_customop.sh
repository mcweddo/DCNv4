#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../ort_custom_op"

: "${ONNXRUNTIME_DIR:?Set ONNXRUNTIME_DIR to your ORT install}"

mkdir -p build && cd build
cmake -DONNXRUNTIME_DIR="${ONNXRUNTIME_DIR}" ..
make -j"$(nproc)"

echo "Built ORT custom op at: $(pwd)/libdcnv4_ort.so"
