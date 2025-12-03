#include "dcnv4_plugin.h"
#include "NvInferPlugin.h"
#include <cstring>

using namespace nvinfer1;

class DCNv4PluginCreator : public IPluginCreator {
public:
  DCNv4PluginCreator() {
    // list of fields we expect from ONNX attributes
    mFC.nbFields = 0;
    mFC.fields = nullptr; // we parse manually from fc->fields
  }

  const char* getPluginName() const noexcept override { return "DCNv4"; }
  const char* getPluginVersion() const noexcept override { return "1"; }
  const PluginFieldCollection* getFieldNames() noexcept override { return &mFC; }

  IPluginV2* createPlugin(const char* name, const PluginFieldCollection* fc) noexcept override {
    DCNv4Params p{};
    // defaults (in case attributes missing)
    p.kernel_h = 3;  p.kernel_w = 3;
    p.stride_h = 1;  p.stride_w = 1;
    p.pad_h    = 1;  p.pad_w    = 1;
    p.dilation_h = 1; p.dilation_w = 1;
    p.group = 1; p.group_channels = 64;
    p.offset_scale = 1.0f;
    p.im2col_step  = 1;
    p.remove_center = 0;
    p.d_stride = 1;
    p.block_thread = 128;
    p.softmax = 0;

    for (int i = 0; fc && i < fc->nbFields; ++i) {
      const PluginField& f = fc->fields[i];
      if (!strcmp(f.name, "kernel_h_i"))       p.kernel_h = *(const int*)f.data;
      else if (!strcmp(f.name, "kernel_w_i"))  p.kernel_w = *(const int*)f.data;
      else if (!strcmp(f.name, "stride_h_i"))  p.stride_h = *(const int*)f.data;
      else if (!strcmp(f.name, "stride_w_i"))  p.stride_w = *(const int*)f.data;
      else if (!strcmp(f.name, "pad_h_i"))     p.pad_h    = *(const int*)f.data;
      else if (!strcmp(f.name, "pad_w_i"))     p.pad_w    = *(const int*)f.data;
      else if (!strcmp(f.name, "dilation_h_i")) p.dilation_h = *(const int*)f.data;
      else if (!strcmp(f.name, "dilation_w_i")) p.dilation_w = *(const int*)f.data;
      else if (!strcmp(f.name, "group_i"))       p.group = *(const int*)f.data;
      else if (!strcmp(f.name, "group_channels_i")) p.group_channels = *(const int*)f.data;
      else if (!strcmp(f.name, "offset_scale_f"))   p.offset_scale = *(const float*)f.data;
      else if (!strcmp(f.name, "im2col_step_i"))    p.im2col_step  = *(const int*)f.data;
      else if (!strcmp(f.name, "remove_center_i"))  p.remove_center = *(const int*)f.data;
      else if (!strcmp(f.name, "d_stride_i"))       p.d_stride = *(const int*)f.data;
      else if (!strcmp(f.name, "block_thread_i"))   p.block_thread = *(const int*)f.data;
      else if (!strcmp(f.name, "softmax_i"))        p.softmax = *(const int*)f.data;
    }

    auto* plugin = new DCNv4Plugin(p);
    plugin->setPluginNamespace(mNamespace.c_str());
    return plugin;
  }

  IPluginV2* deserializePlugin(const char* name, const void* serialData,
                               size_t serialLength) noexcept override {
    auto* plugin = new DCNv4Plugin(serialData, serialLength);
    plugin->setPluginNamespace(mNamespace.c_str());
    return plugin;
  }

  void setPluginNamespace(const char* libNamespace) noexcept override {
    mNamespace = libNamespace;
  }

  const char* getPluginNamespace() const noexcept override { return mNamespace.c_str(); }

private:
  std::string mNamespace;
  PluginFieldCollection mFC{};
};

REGISTER_TENSORRT_PLUGIN(DCNv4PluginCreator);
