#!/usr/bin/env python3
import os
import sys
import argparse
from typing import Optional, Tuple

import torch

def _add_paths(repo_root: str):
    """
    Add repo paths so:
      - detection/mmdet_custom can be imported (registers InternImage + Flash backbone)
      - dcnv4_deploy/onnx_symbolic can be imported (registers ONNX symbolic)
      - DCNv4 extension is importable (pip or local)
    """
    repo_root = os.path.abspath(repo_root)
    candidates = [
        os.path.join(repo_root, "detection"),
        os.path.join(repo_root, "dcnv4_deploy", "onnx_symbolic"),
        os.path.join(repo_root, "DCNv4_op", "python"),
    ]
    for p in candidates:
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)

def _infer_hw_from_cfg(cfg) -> Optional[Tuple[int, int]]:
    """
    Best-effort: find img_scale in cfg.data.test.pipeline MultiScaleFlipAug.
    Returns (H, W) or None.
    """
    try:
        pipeline = cfg.data.test.pipeline
        for t in pipeline:
            if isinstance(t, dict) and t.get("type") == "MultiScaleFlipAug":
                img_scale = t.get("img_scale", None)
                if img_scale is None:
                    return None
                # common format: (1333, 800) meaning (W, H)
                if isinstance(img_scale, (tuple, list)) and len(img_scale) == 2 and isinstance(img_scale[0], int):
                    w, h = img_scale
                    return (h, w)
                # sometimes list of scales
                if isinstance(img_scale, (tuple, list)) and len(img_scale) > 0 and isinstance(img_scale[0], (tuple, list)):
                    w, h = img_scale[0]
                    return (h, w)
    except Exception:
        pass
    return None

def _register_dcnv4_symbolic_for_range(domain_module: str, op_name: str, min_opset: int, max_opset: int):
    """
    Import symbolic module and register custom symbolic for a range of ONNX opsets.
    This avoids mismatch if exporter opset changes.
    """
    from torch.onnx import register_custom_op_symbolic

    sym = __import__(domain_module, fromlist=["_symbolic_dcnv4"])
    if not hasattr(sym, "_symbolic_dcnv4"):
        raise RuntimeError(f"{domain_module} must define _symbolic_dcnv4(g, ...)")

    fn = getattr(sym, "_symbolic_dcnv4")

    for opset in range(min_opset, max_opset + 1):
        register_custom_op_symbolic(op_name, fn, opset)

def main():
    parser = argparse.ArgumentParser("Export FlashInternImage/DCNv4 MMDet model to ONNX")
    parser.add_argument("--repo-root", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
                        help="Repo root containing detection/, DCNv4_op/, dcnv4_deploy/")
    parser.add_argument("--config", required=True, help="MMDetection config .py")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint .pth")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--opset", type=int, default=16, help="ai.onnx opset version (e.g. 11-17)")
    parser.add_argument("--output-onnx", default="model.onnx")
    parser.add_argument("--output-names", default="detections",
                        help="Comma-separated ONNX output names (must match export outputs order).")
    parser.add_argument("--input-name", default="input")
    parser.add_argument("--batch-size", type=int, default=1)

    parser.add_argument("--height", type=int, default=None, help="Fallback input height if cfg can't infer")
    parser.add_argument("--width", type=int, default=None, help="Fallback input width if cfg can't infer")
    parser.add_argument("--static-shape", action="store_true", help="Disable dynamic axes entirely")

    parser.add_argument("--fp16", action="store_true", help="Export with FP16 input dummy (model still FP32 unless you convert).")
    parser.add_argument("--simplify", action="store_true", help="Run onnxsim simplify")
    parser.add_argument("--no-constant-folding", action="store_true")
    parser.add_argument("--warmup-iters", type=int, default=1)

    # symbolic wiring
    parser.add_argument("--symbolic-module", default="dcnv4_symbolic",
                        help="Python module under repo_root/dcnv4_deploy/onnx_symbolic providing _symbolic_dcnv4")
    parser.add_argument("--torch-op-name", default="DCNv4.ext::dcnv4_cuda_forward",
                        help="Torch op name to register symbolic for (must match the called op).")
    parser.add_argument("--symbolic-min-opset", type=int, default=11)
    parser.add_argument("--symbolic-max-opset", type=int, default=17)

    args = parser.parse_args()

    _add_paths(args.repo_root)

    # Import after paths
    from mmcv import Config
    from mmdet.apis import init_detector

    # Register symbolic for range (so --opset changes won’t break)
    _register_dcnv4_symbolic_for_range(
        domain_module=args.symbolic_module,
        op_name=args.torch_op_name,
        min_opset=args.symbolic_min_opset,
        max_opset=args.symbolic_max_opset,
    )

    # Ensure custom backbone/registry is loaded
    # (FlashInternImage is registered by importing detection/mmdet_custom)
    try:
        import mmdet_custom  # noqa: F401
    except Exception as e:
        raise RuntimeError(
            "Failed to import mmdet_custom. Ensure repo_root/detection is on PYTHONPATH and "
            "that mmdet_custom/__init__.py registers your backbones."
        ) from e

    # Import DCNv4 extension to ensure op exists
    try:
        import DCNv4.ext  # noqa: F401
    except Exception as e:
        raise RuntimeError(
            "Failed to import DCNv4.ext. Ensure DCNv4 is installed or repo_root/DCNv4_op/python is on PYTHONPATH."
        ) from e

    cfg = Config.fromfile(args.config)

    hw = _infer_hw_from_cfg(cfg)
    if hw is None:
        if args.height is None or args.width is None:
            raise ValueError("Could not infer input size from config; provide --height and --width.")
        H, W = args.height, args.width
    else:
        H, W = hw

    # init model
    model = init_detector(cfg, args.checkpoint, device=args.device)
    model.eval()

    # Dummy input
    dtype = torch.float16 if args.fp16 else torch.float32
    x = torch.randn(args.batch_size, 3, H, W, device=args.device, dtype=dtype)

    # Warmup (helps catch registry/op issues early)
    with torch.no_grad():
        for _ in range(max(0, args.warmup_iters)):
            _ = model(return_loss=False, rescale=True, img=[x], img_metas=[[{
                "img_shape": (H, W, 3),
                "ori_shape": (H, W, 3),
                "pad_shape": (H, W, 3),
                "scale_factor": 1.0,
                "flip": False,
                "batch_input_shape": (H, W),
            }]])

    # NOTE:
    # MMDet detectors are not plain torch.nn.Module(image) forward; the init_detector wrapper uses its
    # own infer API. For ONNX export, we need a simple forward wrapper.
    class ExportWrapper(torch.nn.Module):
        def __init__(self, m, H, W):
            super().__init__()
            self.m = m
            self.H = H
            self.W = W

        def forward(self, img):
            # Build minimal img_metas expected by MMDet
            img_metas = [{
                "img_shape": (self.H, self.W, 3),
                "ori_shape": (self.H, self.W, 3),
                "pad_shape": (self.H, self.W, 3),
                "scale_factor": 1.0,
                "flip": False,
                "batch_input_shape": (self.H, self.W),
            }]
            # MMDet expects list inputs
            out = self.m(return_loss=False, rescale=True, img=[img], img_metas=[img_metas])
            # out format varies by detector/head. We return it as-is; exporter will record actual outputs.
            return out

    wrapper = ExportWrapper(model, H, W).to(args.device).eval()

    input_names = [args.input_name]
    output_names = [s.strip() for s in args.output_names.split(",") if s.strip()]

    dynamic_axes = None
    if not args.static_shape:
        dynamic_axes = {args.input_name: {0: "batch", 2: "height", 3: "width"}}
        for n in output_names:
            dynamic_axes[n] = {0: "batch"}

    # Correct custom domain opset: keep it 1 unless you explicitly version your custom schema
    custom_opsets = {"custom_ops": 1}

    torch.onnx.export(
        wrapper,
        x,
        args.output_onnx,
        opset_version=args.opset,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        do_constant_folding=not args.no_constant_folding,
        custom_opsets=custom_opsets,
        export_params=True,
        verbose=False,
    )

    print(f"Saved ONNX: {args.output_onnx}")

    if args.simplify:
        import onnx
        from onnxsim import simplify

        m = onnx.load(args.output_onnx)
        # onnxsim needs concrete input shapes if dynamic
        input_shapes = {args.input_name: [args.batch_size, 3, H, W]}
        m_s, ok = simplify(m, input_shapes=input_shapes, dynamic_input_shape=(not args.static_shape))
        if not ok:
            raise RuntimeError("onnxsim simplify() reported failure")
        simp_path = os.path.splitext(args.output_onnx)[0] + "_sim.onnx"
        onnx.save(m_s, simp_path)
        print(f"Saved simplified ONNX: {simp_path}")

if __name__ == "__main__":
    main()
