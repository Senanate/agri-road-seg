"""Export trained RoadUNet to static-shape ONNX (opset=11) for Jetson Nano TensorRT FP16 deployment."""
import argparse
import os

import torch
import torch.nn as nn

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models import build_model


class ProbUNet(nn.Module):
    """Wrap RoadUNet with sigmoid so TensorRT outputs road probability p_ij in [0, 1] directly (Proposal Eq. 1)."""

    def __init__(self, core: nn.Module):
        super().__init__()
        self.core = core

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.core(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Path to best.pt")
    ap.add_argument("--out", default="", help="Output .onnx path (defaults to ckpt dir)")
    ap.add_argument("--opset", type=int, default=11, help="ONNX opset (11 is golden for Jetson Nano TensorRT)")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    arch = ck["arch"]
    w, h = ck["img_size"]
    tau = ck.get("best_tau", 0.5)

    core = build_model(arch)
    core.load_state_dict(ck["model"])
    core.eval()
    wrapped = ProbUNet(core).eval()

    out_path = args.out or os.path.join(os.path.dirname(os.path.abspath(args.ckpt)), f"road_unet_{arch}_{w}x{h}.onnx")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    dummy = torch.randn(1, 3, h, w)
    with torch.no_grad():
        ref_out = wrapped(dummy).numpy()

    torch.onnx.export(
        wrapped,
        dummy,
        out_path,
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["road_prob"],
    )
    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"Exported ONNX: {out_path} ({size_mb:.2f} MB) | input=[1,3,{h},{w}] | opset={args.opset} | best_tau={tau}")

    # Optional numeric check if onnxruntime is installed
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
        ort_out = sess.run(["road_prob"], {"image": dummy.numpy()})[0]
        max_diff = float(abs(ref_out - ort_out).max())
        assert max_diff < 1e-4, f"ONNX mismatch too large: {max_diff}"
        print(f"ONNXRuntime check PASSED: max |PyTorch - ONNX| = {max_diff:.2e}")
    except ImportError:
        print("Note: onnxruntime not installed; skipped numeric verification (install onnxruntime to check).")

    print("\nJetson Nano TensorRT FP16 conversion command:")
    print(f"  /usr/src/tensorrt/bin/trtexec --onnx={os.path.basename(out_path)} --saveEngine=road_unet_{arch}_{w}x{h}_fp16.engine --fp16 --workspace=512")


if __name__ == "__main__":
    main()
