#!/usr/bin/env bash
set -euo pipefail

ONNX=${1:-model_simpl.onnx}
PLUG=${2:-$(dirname "$0")/../trt_plugin/build/libdcnv4_plugin.so}
ENGINE=${3:-flashinternimage_fp16.plan}

trtexec \
  --onnx="${ONNX}" \
  --saveEngine="${ENGINE}" \
  --plugins="${PLUG}" \
  --fp16 \
  --workspace=2048 \
  --minShapes=input:1x3x480x832 \
  --optShapes=input:1x3x800x1344 \
  --maxShapes=input:1x3x800x1344
