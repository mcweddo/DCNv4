import torch
from torch.onnx import register_custom_op_symbolic

def _symbolic_dcnv4(g, value, p_offset,
                    kernel_h, kernel_w,
                    stride_h, stride_w,
                    pad_h, pad_w,
                    dilation_h, dilation_w,
                    group, group_channels,
                    offset_scale, im2col_step,
                    remove_center, d_stride,
                    block_thread, softmax):

    return g.op(
        "custom_ops::DCNv4",
        value, p_offset,
        kernel_h_i = int(kernel_h),
        kernel_w_i = int(kernel_w),
        stride_h_i = int(stride_h),
        stride_w_i = int(stride_w),
        pad_h_i    = int(pad_h),
        pad_w_i    = int(pad_w),
        dilation_h_i = int(dilation_h),
        dilation_w_i = int(dilation_w),
        group_i       = int(group),
        group_channels_i = int(group_channels),
        offset_scale_f   = float(offset_scale),
        im2col_step_i    = int(im2col_step),
        remove_center_i  = int(remove_center),
        d_stride_i       = int(d_stride),
        block_thread_i   = int(block_thread),
        softmax_i        = int(softmax),
        domain_s         = "custom_ops"  # informational, not required
    )


register_custom_op_symbolic("DCNv4.ext::dcnv4_cuda_forward", _symbolic_dcnv4, 16)
