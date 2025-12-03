#include "dcnv4_ort.h"
#include <cmath>
#include <algorithm>

// Simple bilinear sampler
static inline float bilinear(const float* img, int H, int W, int C,
                             float y, float x, int c) {
  if (y < 0 || x < 0 || y > H - 1 || x > W - 1) return 0.f;
  int y0 = (int)std::floor(y), x0 = (int)std::floor(x);
  int y1 = std::min(y0 + 1, H - 1), x1 = std::min(x0 + 1, W - 1);
  float ly = y - y0, lx = x - x0;
  float hy = 1.f - ly, hx = 1.f - lx;

  const float* p00 = img + ((y0 * W + x0) * C + c);
  const float* p01 = img + ((y0 * W + x1) * C + c);
  const float* p10 = img + ((y1 * W + x0) * C + c);
  const float* p11 = img + ((y1 * W + x1) * C + c);

  return hy * hx * (*p00) +
         hy * lx * (*p01) +
         ly * hx * (*p10) +
         ly * lx * (*p11);
}

// Naive CPU DCNv4 forward
void dcnv4_forward_cpu(
    const float* value, const float* p_offset, float* out,
    int B, int H, int W, int C,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int pad_h, int pad_w,
    int dilation_h, int dilation_w,
    int group, int group_channels,
    float offset_scale,
    int remove_center,
    int softmax) {

  int Hout = (H + 2 * pad_h - (dilation_h * (kernel_h - 1) + 1)) / stride_h + 1;
  int Wout = (W + 2 * pad_w - (dilation_w * (kernel_w - 1) + 1)) / stride_w + 1;
  int K = kernel_h * kernel_w - (remove_center ? 1 : 0);
  int G = group;
  int D = group_channels;

  for (int b = 0; b < B; ++b) {
    const float* valB = value + b * H * W * C;
    const float* offB = p_offset + b * (Hout * Wout * G * K * 3);
    float* outB = out + b * Hout * Wout * G * D;

    for (int q = 0; q < Hout * Wout; ++q) {
      int oy = q / Wout;
      int ox = q % Wout;
      int base_y = oy * stride_h - pad_h;
      int base_x = ox * stride_w - pad_w;

      for (int g = 0; g < G; ++g) {
        for (int d = 0; d < D; ++d) {
          float acc = 0.f;
          int k_idx = 0;
          int off_base = (q * G + g) * K * 3;

          for (int kw = 0; kw < kernel_w; ++kw) {
            for (int kh = 0; kh < kernel_h; ++kh) {
              if (remove_center && kw == kernel_w / 2 && kh == kernel_h / 2) continue;

              float dx = offB[off_base + k_idx * 3 + 0];
              float dy = offB[off_base + k_idx * 3 + 1];
              float m  = offB[off_base + k_idx * 3 + 2];

              float y = base_y + kh * dilation_h + dy * offset_scale;
              float x = base_x + kw * dilation_w + dx * offset_scale;

              int c = g * D + d;
              float val = bilinear(valB, H, W, C, y, x, c);

              // Softmax behavior: here we just assume mask already includes softmax
              acc += val * m;
              ++k_idx;
            }
          }
          outB[(q * G + g) * D + d] = acc;
        }
      }
    }
  }
}

void* DCNv4CPU::CreateKernel(Ort::CustomOpApi api, const OrtKernelInfo* info) const {
  return new DCNv4Kernel(api, info);
}

DCNv4Kernel::DCNv4Kernel(Ort::CustomOpApi api_, const OrtKernelInfo* info)
    : api(api_) {

  kernel_h = api.KernelInfoGetAttribute<int64_t>(info, "kernel_h_i");
  kernel_w = api.KernelInfoGetAttribute<int64_t>(info, "kernel_w_i");
  stride_h = api.KernelInfoGetAttribute<int64_t>(info, "stride_h_i");
  stride_w = api.KernelInfoGetAttribute<int64_t>(info, "stride_w_i");
  pad_h    = api.KernelInfoGetAttribute<int64_t>(info, "pad_h_i");
  pad_w    = api.KernelInfoGetAttribute<int64_t>(info, "pad_w_i");
  dilation_h = api.KernelInfoGetAttribute<int64_t>(info, "dilation_h_i");
  dilation_w = api.KernelInfoGetAttribute<int64_t>(info, "dilation_w_i");
  group       = api.KernelInfoGetAttribute<int64_t>(info, "group_i");
  group_channels = api.KernelInfoGetAttribute<int64_t>(info, "group_channels_i");
  offset_scale   = api.KernelInfoGetAttribute<float>(info, "offset_scale_f");
  im2col_step    = api.KernelInfoGetAttribute<int64_t>(info, "im2col_step_i");
  remove_center  = api.KernelInfoGetAttribute<int64_t>(info, "remove_center_i");
  d_stride       = api.KernelInfoGetAttribute<int64_t>(info, "d_stride_i");
  block_thread   = api.KernelInfoGetAttribute<int64_t>(info, "block_thread_i");
  softmax        = api.KernelInfoGetAttribute<int64_t>(info, "softmax_i");
}

void DCNv4Kernel::Compute(OrtKernelContext* ctx) {
  const OrtValue* in0 = api.KernelContext_GetInput(ctx, 0); // value
  const OrtValue* in1 = api.KernelContext_GetInput(ctx, 1); // offset

  const float* value = api.GetTensorData<float>(in0);
  const float* p_off = api.GetTensorData<float>(in1);

  OrtTensorTypeAndShapeInfo* info0 = api.GetTensorTypeAndShape(in0);
  std::vector<int64_t> dims0 = api.GetTensorShape(info0);  // [B,H,W,C]
  api.ReleaseTensorTypeAndShapeInfo(info0);

  int64_t B = dims0[0];
  int64_t H = dims0[1];
  int64_t W = dims0[2];
  int64_t C = dims0[3];

  int Hout = (H + 2 * pad_h - (dilation_h * (kernel_h - 1) + 1)) / stride_h + 1;
  int Wout = (W + 2 * pad_w - (dilation_w * (kernel_w - 1) + 1)) / stride_w + 1;

  std::vector<int64_t> out_shape{B, Hout, Wout, group * group_channels};
  OrtValue* outV = api.KernelContext_GetOutput(ctx, 0, out_shape.data(), out_shape.size());
  float* out = api.GetTensorMutableData<float>(outV);

  dcnv4_forward_cpu(
      value, p_off, out,
      (int)B, (int)H, (int)W, (int)C,
      kernel_h, kernel_w,
      stride_h, stride_w,
      pad_h, pad_w,
      dilation_h, dilation_w,
      group, group_channels,
      offset_scale,
      remove_center,
      softmax);
}
