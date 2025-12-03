#ifndef DCNV4_PLUGIN_H
#define DCNV4_PLUGIN_H

#include "NvInfer.h"
#include <string>

struct DCNv4Params {
  int   kernel_h, kernel_w;
  int   stride_h, stride_w;
  int   pad_h, pad_w;
  int   dilation_h, dilation_w;
  int   group, group_channels;
  float offset_scale;
  int   im2col_step;
  int   remove_center;
  int   d_stride;
  int   block_thread;
  int   softmax;
};

class DCNv4Plugin : public nvinfer1::IPluginV2DynamicExt {
public:
  DCNv4Plugin(const DCNv4Params& p);
  DCNv4Plugin(const void* data, size_t length);

  // IPluginV2DynamicExt
  int getNbOutputs() const noexcept override { return 1; }

  nvinfer1::DimsExprs getOutputDimensions(
      int index, const nvinfer1::DimsExprs* inputs, int nbInputs,
      nvinfer1::IExprBuilder& exprBuilder) noexcept override;

  bool supportsFormatCombination(
      int pos, const nvinfer1::PluginTensorDesc* inOut,
      int nbInputs, int nbOutputs) noexcept override;

  size_t getWorkspaceSize(
      const nvinfer1::PluginTensorDesc*, int,
      const nvinfer1::PluginTensorDesc*, int) const noexcept override {
    return 0;
  }

  int enqueue(const nvinfer1::PluginTensorDesc* inputDesc,
              const nvinfer1::PluginTensorDesc* outputDesc,
              const void* const* inputs, void* const* outputs,
              void*, cudaStream_t stream) noexcept override;

  // IPluginV2Ext
  nvinfer1::DataType getOutputDataType(
      int, const nvinfer1::DataType* inputTypes,
      int) const noexcept override {
    return inputTypes[0];
  }

  // IPluginV2
  const char* getPluginType() const noexcept override { return "DCNv4"; }
  const char* getPluginVersion() const noexcept override { return "1"; }

  void destroy() noexcept override { delete this; }

  nvinfer1::IPluginV2DynamicExt* clone() const noexcept override;

  void setPluginNamespace(const char* libNamespace) noexcept override {
    mNamespace = libNamespace;
  }

  const char* getPluginNamespace() const noexcept override {
    return mNamespace.c_str();
  }

  void configurePlugin(const nvinfer1::DynamicPluginTensorDesc*, int,
                       const nvinfer1::DynamicPluginTensorDesc*, int) noexcept override {}

  size_t getSerializationSize() const noexcept override;
  void serialize(void* buffer) const noexcept override;

private:
  DCNv4Params params_;
  std::string mNamespace;
};

#endif
