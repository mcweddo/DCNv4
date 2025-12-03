#pragma once
#include <onnxruntime_cxx_api.h>
#include <vector>

struct DCNv4CPU : Ort::CustomOpBase<DCNv4CPU, struct DCNv4Kernel> {
  void* CreateKernel(Ort::CustomOpApi api, const OrtKernelInfo* info) const;
  const char* GetName() const { return "DCNv4"; }  // op_type
  const char* GetExecutionProviderType() const { return "CPUExecutionProvider"; }

  size_t GetInputTypeCount() const { return 2; }
  ONNXTensorElementDataType GetInputType(size_t index) const {
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;  // F32 only for now
  }

  size_t GetOutputTypeCount() const { return 1; }
  ONNXTensorElementDataType GetOutputType(size_t index) const {
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  }
};

struct DCNv4Kernel {
  DCNv4Kernel(Ort::CustomOpApi api, const OrtKernelInfo* info);
  void Compute(OrtKernelContext* ctx);

  Ort::CustomOpApi api;

  // Attributes (names must match ONNX)
  int kernel_h, kernel_w;
  int stride_h, stride_w;
  int pad_h, pad_w;
  int dilation_h, dilation_w;
  int group, group_channels;
  float offset_scale;
  int im2col_step;
  int remove_center;
  int d_stride;
  int block_thread;
  int softmax;
};

void dcnv4_forward_cpu(
    const float* value,      // [B, H, W, C]
    const float* p_offset,   // [B, Hout*Wout, G*K*3]
    float* out,              // [B, Hout, Wout, G*D]
    int B, int H, int W, int C,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int pad_h, int pad_w,
    int dilation_h, int dilation_w,
    int group, int group_channels,
    float offset_scale,
    int remove_center,
    int softmax);
