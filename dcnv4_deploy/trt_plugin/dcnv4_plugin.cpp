#include "dcnv4_plugin.h"
#include "NvInfer.h"
#include "cuda_fp16.h"
#include "cuda_bf16.h"
#include <cuda_runtime_api.h>
#include <cstring>

// Pointer-based DCNv4 CUDA entry, from dcnv4_im2col_cuda.cuh
template <typename scalar_t>
void dcnv4_im2col_cuda(
    cudaStream_t stream,
    const scalar_t* value,
    const scalar_t* p_offset,
    scalar_t* output,
    int kernel_h, int kernel_w, int stride_h, int stride_w,
    int pad_h, int pad_w, int dilation_h, int dilation_w,
    int group, int group_channels, int B,
    int height_in, int width_in,
    int height_out, int width_out,
    float offset_scale, int remove_center,
    int d_stride, int block_thread, bool softmax,
    int padded_offset_dim);

DCNv4Plugin::DCNv4Plugin(const DCNv4Params& p) : params_(p) {}

DCNv4Plugin::DCNv4Plugin(const void* data, size_t length) {
  std::memcpy(&params_, data, sizeof(DCNv4Params));
}

nvinfer1::DimsExprs DCNv4Plugin::getOutputDimensions(
    int index, const nvinfer1::DimsExprs* inputs,
    int nbInputs, nvinfer1::IExprBuilder&) noexcept {

  // Expect input 0: [B, C, H, W]
  // DCNv4 output: [B, C, H_out, W_out] (same channel dim)
  return inputs[0];
}

bool DCNv4Plugin::supportsFormatCombination(
    int pos, const nvinfer1::PluginTensorDesc* io,
    int nbInputs, int nbOutputs) noexcept {

  const auto& d = io[pos];
  if (d.format != nvinfer1::TensorFormat::kLINEAR) return false;
  return (d.type == nvinfer1::DataType::kFLOAT ||
          d.type == nvinfer1::DataType::kHALF  ||
          d.type == nvinfer1::DataType::kBFLOAT16);
}

int DCNv4Plugin::enqueue(
    const nvinfer1::PluginTensorDesc* inputDesc,
    const nvinfer1::PluginTensorDesc* outputDesc,
    const void* const* inputs, void* const* outputs,
    void*, cudaStream_t stream) noexcept {

  const auto& in  = inputDesc[0];
  const auto& off = inputDesc[1];

  int B = in.dims.d[0];
  int C = in.dims.d[1];
  int H = in.dims.d[2];
  int W = in.dims.d[3];

  int Hout = (H + 2 * params_.pad_h
              - (params_.dilation_h * (params_.kernel_h - 1) + 1))
             / params_.stride_h + 1;
  int Wout = (W + 2 * params_.pad_w
              - (params_.dilation_w * (params_.kernel_w - 1) + 1))
             / params_.stride_w + 1;

  int padded_offset_dim = params_.group * params_.kernel_h * params_.kernel_w * 3;

  auto dt = in.type;

  if (dt == nvinfer1::DataType::kFLOAT) {
    const float* value   = static_cast<const float*>(inputs[0]);
    const float* p_off   = static_cast<const float*>(inputs[1]);
    float*       out     = static_cast<float*>(outputs[0]);

    dcnv4_im2col_cuda<float>(
      stream,
      value, p_off, out,
      params_.kernel_h, params_.kernel_w,
      params_.stride_h, params_.stride_w,
      params_.pad_h, params_.pad_w,
      params_.dilation_h, params_.dilation_w,
      params_.group, params_.group_channels,
      B, H, W, Hout, Wout,
      params_.offset_scale,
      params_.remove_center,
      params_.d_stride,
      params_.block_thread,
      static_cast<bool>(params_.softmax),
      padded_offset_dim
    );
  } else if (dt == nvinfer1::DataType::kHALF) {
    const __half* value  = static_cast<const __half*>(inputs[0]);
    const __half* p_off  = static_cast<const __half*>(inputs[1]);
    __half*       out    = static_cast<__half*>(outputs[0]);

    dcnv4_im2col_cuda<__half>(
      stream,
      value, p_off, out,
      params_.kernel_h, params_.kernel_w,
      params_.stride_h, params_.stride_w,
      params_.pad_h, params_.pad_w,
      params_.dilation_h, params_.dilation_w,
      params_.group, params_.group_channels,
      B, H, W, Hout, Wout,
      params_.offset_scale,
      params_.remove_center,
      params_.d_stride,
      params_.block_thread,
      static_cast<bool>(params_.softmax),
      padded_offset_dim
    );
  } else if (dt == nvinfer1::DataType::kBFLOAT16) {
    const __nv_bfloat16* value = static_cast<const __nv_bfloat16*>(inputs[0]);
    const __nv_bfloat16* p_off = static_cast<const __nv_bfloat16*>(inputs[1]);
    __nv_bfloat16*       out   = static_cast<__nv_bfloat16*>(outputs[0]);

    dcnv4_im2col_cuda<__nv_bfloat16>(
      stream,
      value, p_off, out,
      params_.kernel_h, params_.kernel_w,
      params_.stride_h, params_.stride_w,
      params_.pad_h, params_.pad_w,
      params_.dilation_h, params_.dilation_w,
      params_.group, params_.group_channels,
      B, H, W, Hout, Wout,
      params_.offset_scale,
      params_.remove_center,
      params_.d_stride,
      params_.block_thread,
      static_cast<bool>(params_.softmax),
      padded_offset_dim
    );
  } else {
    return 1;
  }

  return cudaGetLastError() != cudaSuccess;
}

size_t DCNv4Plugin::getSerializationSize() const noexcept {
  return sizeof(DCNv4Params);
}

void DCNv4Plugin::serialize(void* buffer) const noexcept {
  std::memcpy(buffer, &params_, sizeof(DCNv4Params));
}

nvinfer1::IPluginV2DynamicExt* DCNv4Plugin::clone() const noexcept {
  auto* plugin = new DCNv4Plugin(params_);
  plugin->setPluginNamespace(mNamespace.c_str());
  return plugin;
}
