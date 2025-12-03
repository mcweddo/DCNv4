#include "dcnv4_plugin.h"
#include "dcnv4_cuda.h"
#include <cuda_runtime_api.h>
#include <cstring>

DCNv4Plugin::DCNv4Plugin(int kh, int kw,
						 int sh, int sw,
						 int ph, int pw,
						 int dh, int dw,
						 int g,  int gc,
						 float os,
						 int ics,
						 bool rc,
						 int ds, int bt,
						 bool sm)
	: kernel_h_(kh), kernel_w_(kw),
	  stride_h_(sh), stride_w_(sw), 
	  pad_h_(ph), pad_w_(pw),
	  dilation_h_(dh), dilation_w_(dw),
	  groups_(g), group_channels_(gc),
	  offset_scale_(os),
	  im2col_step_(ics),
	  remove_center_(rc),
	  d_stride_(ds),
	  block_thread_(bt),
	  softmax_(sm) {
  
  if (kh <= 0 || kw <= 0 || sh <= 0 || sw <= 0 || 
	  ph < 0 || pw < 0 || dh <= 0 || dw <= 0 ||
	  g <= 0 || gc <= 0 || os <= 0 || ics <= 0 || 
	  ds <= 0 || bt <= 0) {
	throw std::invalid_argument("Invalid DCNv4 parameters");
  }
}

DCNv4Plugin::DCNv4Plugin(const void* data, size_t length) {
  if (length != getSerializationSize()) {
	throw std::runtime_error("Invalid serialization size");
  }
  const char* d = reinterpret_cast<const char*>(data);
  const size_t word_size = sizeof(float);
  
  // Read values in a platform-independent way
  std::memcpy(&kernel_h_, d, sizeof(int));	 d += sizeof(int);
  std::memcpy(&kernel_w_, d, sizeof(int));	 d += sizeof(int);
  std::memcpy(&stride_h_, d, sizeof(int));	 d += sizeof(int);
  std::memcpy(&stride_w_, d, sizeof(int));	 d += sizeof(int);
  std::memcpy(&pad_h_, d, sizeof(int));		d += sizeof(int);
  std::memcpy(&pad_w_, d, sizeof(int));		d += sizeof(int);
  std::memcpy(&dilation_h_, d, sizeof(int));   d += sizeof(int);
  std::memcpy(&dilation_w_, d, sizeof(int));   d += sizeof(int);
  std::memcpy(&groups_, d, sizeof(int));	   d += sizeof(int);
  std::memcpy(&group_channels_, d, sizeof(int));d += sizeof(int);
  std::memcpy(&offset_scale_, d, word_size);   d += word_size;
  std::memcpy(&im2col_step_, d, sizeof(int));  d += sizeof(int);
  std::memcpy(&remove_center_, d, sizeof(bool));d += sizeof(bool);
  std::memcpy(&d_stride_, d, sizeof(int));	 d += sizeof(int);
  std::memcpy(&block_thread_, d, sizeof(int)); d += sizeof(int);
  std::memcpy(&softmax_, d, sizeof(bool));
}

nvinfer1::DimsExprs DCNv4Plugin::getOutputDimensions(int index,
	const nvinfer1::DimsExprs* inputs, int nbInputs, nvinfer1::IExprBuilder& expr) noexcept {
  if (index != 0 || nbInputs != 2) {
	// Invalid number of inputs/outputs
	return nvinfer1::DimsExprs{};
  }
  nvinfer1::DimsExprs out(inputs[0]);
  return out; 
}

bool DCNv4Plugin::supportsFormatCombination(int pos,
	const nvinfer1::PluginTensorDesc* inOut, int nbInputs, int nbOutputs) noexcept {
  if (nbInputs != 2 || nbOutputs != 1 || pos >= (nbInputs + nbOutputs)) {
	return false;
  }
  
  auto const& desc = inOut[pos];
  return desc.format == nvinfer1::TensorFormat::kLINEAR &&
		 (desc.type == nvinfer1::DataType::kFLOAT ||
		  desc.type == nvinfer1::DataType::kHALF);
}

int DCNv4Plugin::enqueue(const nvinfer1::PluginTensorDesc* inputDesc,
	const nvinfer1::PluginTensorDesc* outputDesc,
	const void* const* inputs, void* const* outputs,
	void* workspace, cudaStream_t stream) noexcept {

  if (!inputs || !outputs || !inputDesc || !outputDesc) {
	return 1; // Invalid parameters
  }

  cudaError_t status = cudaSuccess;
  
  const bool is_fp16 = (inputDesc[0].type == nvinfer1::DataType::kHALF);
  
  if (is_fp16) {
	// FP16 path
	const at::Half* value  = reinterpret_cast<const at::Half*>(inputs[0]);
	const at::Half* offset = reinterpret_cast<const at::Half*>(inputs[1]); 
	at::Half* out		 = reinterpret_cast<at::Half*>(outputs[0]);
	
	// TODO: Implement FP16 forward pass
	status = cudaErrorNotSupported;
  } else {
	// FP32 path
	const float* value  = reinterpret_cast<const float*>(inputs[0]);
	const float* offset = reinterpret_cast<const float*>(inputs[1]);
	float* out		 = reinterpret_cast<float*>(outputs[0]);

	status = dcnv4_cuda_forward(
	  value, offset, 
	  kernel_h_, kernel_w_,
	  stride_h_, stride_w_,
	  pad_h_, pad_w_,
	  dilation_h_, dilation_w_,
	  groups_, group_channels_,
	  offset_scale_,
	  im2col_step_,
	  remove_center_ ? 1 : 0,
	  d_stride_, block_thread_,
	  softmax_,
	  out
	);
  }

  return (status == cudaSuccess) ? 0 : 1;
}

size_t DCNv4Plugin::getSerializationSize() const noexcept {
  return sizeof(int) * 12 + sizeof(float) + sizeof(bool) * 2;
}

void DCNv4Plugin::serialize(void* buffer) const noexcept {
  char* d = reinterpret_cast<char*>(buffer);
  const size_t word_size = sizeof(float);
  
  // Write values in a platform-independent way
  std::memcpy(d, &kernel_h_, sizeof(int));	 d += sizeof(int);
  std::memcpy(d, &kernel_w_, sizeof(int));	 d += sizeof(int);
  std::memcpy(d, &stride_h_, sizeof(int));	 d += sizeof(int);
  std::memcpy(d, &stride_w_, sizeof(int));	 d += sizeof(int);
  std::memcpy(d, &pad_h_, sizeof(int));		d += sizeof(int);
  std::memcpy(d, &pad_w_, sizeof(int));		d += sizeof(int);
  std::memcpy(d, &dilation_h_, sizeof(int));   d += sizeof(int);
  std::memcpy(d, &dilation_w_, sizeof(int));   d += sizeof(int);
  std::memcpy(d, &groups_, sizeof(int));	   d += sizeof(int);
  std::memcpy(d, &group_channels_, sizeof(int));d += sizeof(int);
  std::memcpy(d, &offset_scale_, word_size);   d += word_size;
  std::memcpy(d, &im2col_step_, sizeof(int));  d += sizeof(int);
  std::memcpy(d, &remove_center_, sizeof(bool));d += sizeof(bool);
  std::memcpy(d, &d_stride_, sizeof(int));	 d += sizeof(int);
  std::memcpy(d, &block_thread_, sizeof(int)); d += sizeof(int);
  std::memcpy(d, &softmax_, sizeof(bool));
}

nvinfer1::IPluginV2DynamicExt* DCNv4Plugin::clone() const noexcept {
  try {
	auto* p = new DCNv4Plugin(kernel_h_, kernel_w_,
							 stride_h_, stride_w_,
							 pad_h_, pad_w_,
							 dilation_h_, dilation_w_,
							 groups_, group_channels_,
							 offset_scale_,
							 im2col_step_,
							 remove_center_,
							 d_stride_, block_thread_,
							 softmax_);
	p->setPluginNamespace(getPluginNamespace());
	return p;
  } catch (const std::exception& e) {
	return nullptr;
  }
}