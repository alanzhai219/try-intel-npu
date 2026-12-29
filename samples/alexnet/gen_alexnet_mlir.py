#!/usr/bin/env python3
"""
Generate a real-weight AlexNet FP16 MLIR file (Intel NPU IE dialect) directly
from PyTorch's official pretrained weights:
    https://download.pytorch.org/models/alexnet-owt-7be5be79.pth

Zero OpenVINO dependency. Outputs a self-contained .mlir file with FP16 weights
and biases encoded as MLIR little-endian hex literals (dense<"0x...">), ready
for `vpux-opt --default-hw-mode` + `vpux-translate --export-ELF`.

Usage:
    python gen_alexnet_mlir.py --output alexnet_real.mlir
    python gen_alexnet_mlir.py --weights ./alexnet-owt-7be5be79.pth --output alexnet_real.mlir
"""

import argparse
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np

DEFAULT_WEIGHTS_URL = "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth"
DEFAULT_LABELS_URL = (
    "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
)


def download_if_needed(source: str, cache_dir: Path) -> Path:
    if source.startswith("http://") or source.startswith("https://"):
        cache_dir.mkdir(parents=True, exist_ok=True)
        filename = source.rstrip("/").split("/")[-1]
        dst = cache_dir / filename
        if not dst.exists():
            print(f"[INFO] Downloading {source} -> {dst} ...")
            urllib.request.urlretrieve(source, dst)
        else:
            print(f"[INFO] Using cached file: {dst}")
        return dst
    p = Path(source)
    if not p.exists():
        raise FileNotFoundError(f"Weights file not found: {p}")
    return p


def tensor_to_mlir_hex(arr: np.ndarray) -> str:
    """Convert a numpy array to FP16 little-endian MLIR hex string: 0x..."""
    fp16 = np.ascontiguousarray(arr, dtype="<f2")
    return "0x" + fp16.tobytes().hex()


def mlir_shape(shape) -> str:
    return "x".join(str(d) for d in shape) + "xf16"


def write_const_decl(f, var_name: str, arr: np.ndarray) -> None:
    ty = f"tensor<{mlir_shape(arr.shape)}>"
    hex_str = tensor_to_mlir_hex(arr)
    f.write(f'    {var_name} = const.Declare {ty} = dense<"{hex_str}"> : {ty}\n')


def load_pytorch_state_dict(pth_path: Path) -> dict:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required to read .pth files. Install via: pip install torch"
        ) from exc

    try:
        sd = torch.load(str(pth_path), map_location="cpu", weights_only=True)
    except TypeError:
        sd = torch.load(str(pth_path), map_location="cpu")

    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]

    return {k: v.detach().cpu().numpy() for k, v in sd.items()}


def generate_alexnet_mlir(sd: dict, output_path: Path) -> None:
    # Expected keys in torchvision's alexnet-owt-7be5be79.pth:
    #   features.0.{weight,bias}   : (64, 3, 11, 11), (64,)
    #   features.3.{weight,bias}   : (192, 64, 5, 5), (192,)
    #   features.6.{weight,bias}   : (384, 192, 3, 3), (384,)
    #   features.8.{weight,bias}   : (256, 384, 3, 3), (256,)
    #   features.10.{weight,bias}  : (256, 256, 3, 3), (256,)
    #   classifier.1.{weight,bias} : (4096, 9216), (4096,)
    #   classifier.4.{weight,bias} : (4096, 4096), (4096,)
    #   classifier.6.{weight,bias} : (1000, 4096), (1000,)
    required = [
        "features.0.weight", "features.0.bias",
        "features.3.weight", "features.3.bias",
        "features.6.weight", "features.6.bias",
        "features.8.weight", "features.8.bias",
        "features.10.weight", "features.10.bias",
        "classifier.1.weight", "classifier.1.bias",
        "classifier.4.weight", "classifier.4.bias",
        "classifier.6.weight", "classifier.6.bias",
    ]
    missing = [k for k in required if k not in sd]
    if missing:
        raise KeyError(f"Missing keys in state_dict: {missing}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Writing real-weight AlexNet MLIR to {output_path} (~244 MB)...")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("// Real-weight AlexNet FP16 MLIR generated from alexnet-owt-7be5be79.pth\n")
        f.write("module @AlexNetRealFP16 {\n")
        f.write("  IE.CNNNetwork entryPoint : @main inputsInfo : {\n")
        f.write('    DataInfo "input" : tensor<1x3x224x224xf16>\n')
        f.write("  } outputsInfo : {\n")
        f.write('    DataInfo "prob" : tensor<1x1000xf16>\n')
        f.write("  }\n\n")
        f.write("  func.func @main(%input: tensor<1x3x224x224xf16>) -> tensor<1x1000xf16> {\n")

        # --- Stage 1: Conv1 + Bias + ReLU + MaxPool1 ---
        f.write("    // Stage 1: Conv1 (11x11, s=4, p=2) -> Bias -> ReLU -> MaxPool1\n")
        write_const_decl(f, "%w1", sd["features.0.weight"])
        write_const_decl(f, "%b1", sd["features.0.bias"].reshape(1, 64, 1, 1))
        f.write(
            "    %c1 = IE.Convolution(%input, %w1) {\n"
            "      dilations = [1, 1], pads_begin = [2, 2], pads_end = [2, 2], strides = [4, 4]\n"
            "    } : tensor<1x3x224x224xf16>, tensor<64x3x11x11xf16> -> tensor<1x64x55x55xf16>\n"
            "    %c1_b = IE.Add(%c1, %b1) { auto_broadcast = #IE.auto_broadcast_type<NUMPY> }\n"
            "      : tensor<1x64x55x55xf16>, tensor<1x64x1x1xf16> -> tensor<1x64x55x55xf16>\n"
            "    %r1 = IE.ReLU(%c1_b) : tensor<1x64x55x55xf16> -> tensor<1x64x55x55xf16>\n"
            "    %p1 = IE.MaxPool(%r1) {\n"
            "      kernel_size = [3, 3], pads_begin = [0, 0], pads_end = [0, 0],\n"
            "      rounding_type = #IE.rounding_type<FLOOR>, strides = [2, 2]\n"
            "    } : tensor<1x64x55x55xf16> -> tensor<1x64x27x27xf16>\n\n"
        )

        # --- Stage 2: Conv2 + Bias + ReLU + MaxPool2 ---
        f.write("    // Stage 2: Conv2 (5x5, s=1, p=2) -> Bias -> ReLU -> MaxPool2\n")
        write_const_decl(f, "%w2", sd["features.3.weight"])
        write_const_decl(f, "%b2", sd["features.3.bias"].reshape(1, 192, 1, 1))
        f.write(
            "    %c2 = IE.Convolution(%p1, %w2) {\n"
            "      dilations = [1, 1], pads_begin = [2, 2], pads_end = [2, 2], strides = [1, 1]\n"
            "    } : tensor<1x64x27x27xf16>, tensor<192x64x5x5xf16> -> tensor<1x192x27x27xf16>\n"
            "    %c2_b = IE.Add(%c2, %b2) { auto_broadcast = #IE.auto_broadcast_type<NUMPY> }\n"
            "      : tensor<1x192x27x27xf16>, tensor<1x192x1x1xf16> -> tensor<1x192x27x27xf16>\n"
            "    %r2 = IE.ReLU(%c2_b) : tensor<1x192x27x27xf16> -> tensor<1x192x27x27xf16>\n"
            "    %p2 = IE.MaxPool(%r2) {\n"
            "      kernel_size = [3, 3], pads_begin = [0, 0], pads_end = [0, 0],\n"
            "      rounding_type = #IE.rounding_type<FLOOR>, strides = [2, 2]\n"
            "    } : tensor<1x192x27x27xf16> -> tensor<1x192x13x13xf16>\n\n"
        )

        # --- Stage 3: Conv3 + Conv4 + Conv5 + MaxPool3 ---
        f.write("    // Stage 3: Conv3 -> Conv4 -> Conv5 -> MaxPool3\n")
        write_const_decl(f, "%w3", sd["features.6.weight"])
        write_const_decl(f, "%b3", sd["features.6.bias"].reshape(1, 384, 1, 1))
        f.write(
            "    %c3 = IE.Convolution(%p2, %w3) {\n"
            "      dilations = [1, 1], pads_begin = [1, 1], pads_end = [1, 1], strides = [1, 1]\n"
            "    } : tensor<1x192x13x13xf16>, tensor<384x192x3x3xf16> -> tensor<1x384x13x13xf16>\n"
            "    %c3_b = IE.Add(%c3, %b3) { auto_broadcast = #IE.auto_broadcast_type<NUMPY> }\n"
            "      : tensor<1x384x13x13xf16>, tensor<1x384x1x1xf16> -> tensor<1x384x13x13xf16>\n"
            "    %r3 = IE.ReLU(%c3_b) : tensor<1x384x13x13xf16> -> tensor<1x384x13x13xf16>\n\n"
        )

        write_const_decl(f, "%w4", sd["features.8.weight"])
        write_const_decl(f, "%b4", sd["features.8.bias"].reshape(1, 256, 1, 1))
        f.write(
            "    %c4 = IE.Convolution(%r3, %w4) {\n"
            "      dilations = [1, 1], pads_begin = [1, 1], pads_end = [1, 1], strides = [1, 1]\n"
            "    } : tensor<1x384x13x13xf16>, tensor<256x384x3x3xf16> -> tensor<1x256x13x13xf16>\n"
            "    %c4_b = IE.Add(%c4, %b4) { auto_broadcast = #IE.auto_broadcast_type<NUMPY> }\n"
            "      : tensor<1x256x13x13xf16>, tensor<1x256x1x1xf16> -> tensor<1x256x13x13xf16>\n"
            "    %r4 = IE.ReLU(%c4_b) : tensor<1x256x13x13xf16> -> tensor<1x256x13x13xf16>\n\n"
        )

        write_const_decl(f, "%w5", sd["features.10.weight"])
        write_const_decl(f, "%b5", sd["features.10.bias"].reshape(1, 256, 1, 1))
        f.write(
            "    %c5 = IE.Convolution(%r4, %w5) {\n"
            "      dilations = [1, 1], pads_begin = [1, 1], pads_end = [1, 1], strides = [1, 1]\n"
            "    } : tensor<1x256x13x13xf16>, tensor<256x256x3x3xf16> -> tensor<1x256x13x13xf16>\n"
            "    %c5_b = IE.Add(%c5, %b5) { auto_broadcast = #IE.auto_broadcast_type<NUMPY> }\n"
            "      : tensor<1x256x13x13xf16>, tensor<1x256x1x1xf16> -> tensor<1x256x13x13xf16>\n"
            "    %r5 = IE.ReLU(%c5_b) : tensor<1x256x13x13xf16> -> tensor<1x256x13x13xf16>\n"
            "    %p3 = IE.MaxPool(%r5) {\n"
            "      kernel_size = [3, 3], pads_begin = [0, 0], pads_end = [0, 0],\n"
            "      rounding_type = #IE.rounding_type<FLOOR>, strides = [2, 2]\n"
            "    } : tensor<1x256x13x13xf16> -> tensor<1x256x6x6xf16>\n\n"
        )

        # --- Stage 4: Flatten -> FC6 -> ReLU -> FC7 -> ReLU -> FC8 -> SoftMax ---
        f.write("    // Stage 4: Flatten -> FC6 -> ReLU -> FC7 -> ReLU -> FC8 -> SoftMax\n")
        f.write(
            "    %flat = IE.Reshape(%p3) { shape_value = [1, 9216] }\n"
            "      : tensor<1x256x6x6xf16> -> tensor<1x9216xf16>\n\n"
        )

        write_const_decl(f, "%w6", sd["classifier.1.weight"])
        write_const_decl(f, "%b6", sd["classifier.1.bias"].reshape(1, 4096))
        f.write(
            "    %fc6 = IE.MatMul(%flat, %w6) { transpose_a = false, transpose_b = true }\n"
            "      : tensor<1x9216xf16>, tensor<4096x9216xf16> -> tensor<1x4096xf16>\n"
            "    %fc6_b = IE.Add(%fc6, %b6) { auto_broadcast = #IE.auto_broadcast_type<NUMPY> }\n"
            "      : tensor<1x4096xf16>, tensor<1x4096xf16> -> tensor<1x4096xf16>\n"
            "    %r6 = IE.ReLU(%fc6_b) : tensor<1x4096xf16> -> tensor<1x4096xf16>\n\n"
        )

        write_const_decl(f, "%w7", sd["classifier.4.weight"])
        write_const_decl(f, "%b7", sd["classifier.4.bias"].reshape(1, 4096))
        f.write(
            "    %fc7 = IE.MatMul(%r6, %w7) { transpose_a = false, transpose_b = true }\n"
            "      : tensor<1x4096xf16>, tensor<4096x4096xf16> -> tensor<1x4096xf16>\n"
            "    %fc7_b = IE.Add(%fc7, %b7) { auto_broadcast = #IE.auto_broadcast_type<NUMPY> }\n"
            "      : tensor<1x4096xf16>, tensor<1x4096xf16> -> tensor<1x4096xf16>\n"
            "    %r7 = IE.ReLU(%fc7_b) : tensor<1x4096xf16> -> tensor<1x4096xf16>\n\n"
        )

        write_const_decl(f, "%w8", sd["classifier.6.weight"])
        write_const_decl(f, "%b8", sd["classifier.6.bias"].reshape(1, 1000))
        f.write(
            "    %fc8 = IE.MatMul(%r7, %w8) { transpose_a = false, transpose_b = true }\n"
            "      : tensor<1x4096xf16>, tensor<1000x4096xf16> -> tensor<1x1000xf16>\n"
            "    %fc8_b = IE.Add(%fc8, %b8) { auto_broadcast = #IE.auto_broadcast_type<NUMPY> }\n"
            "      : tensor<1x1000xf16>, tensor<1x1000xf16> -> tensor<1x1000xf16>\n\n"
            "    %prob = IE.SoftMax(%fc8_b) { axisInd = 1 : i64 }\n"
            "      : tensor<1x1000xf16> -> tensor<1x1000xf16>\n"
            "    return %prob : tensor<1x1000xf16>\n"
            "  }\n"
            "}\n"
        )

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"[DONE] Generated {output_path} ({size_mb:.1f} MB)")


def prepare_ppm_image(src_image: Path, dst_ppm: Path) -> None:
    """Convert any JPG/PNG/BMP image to 224x224 binary PPM (P6) for zero-dep C++ loading."""
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Pillow is required for --prepare-image: pip install pillow") from exc

    img = Image.open(src_image).convert("RGB")
    # Standard ImageNet preprocessing: resize shorter side to 256, center crop 224x224
    w, h = img.size
    if w < h:
        new_w, new_h = 256, int(round(h * 256 / w))
    else:
        new_w, new_h = int(round(w * 256 / h)), 256
    img = img.resize((new_w, new_h), Image.BILINEAR)
    left = (new_w - 224) // 2
    top = (new_h - 224) // 2
    img = img.crop((left, top, left + 224, top + 224))
    img.save(dst_ppm, format="PPM")
    print(f"[DONE] Saved 224x224 RGB PPM image -> {dst_ppm}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate real-weight AlexNet FP16 MLIR")
    parser.add_argument(
        "--weights",
        default=DEFAULT_WEIGHTS_URL,
        help="Path or URL to alexnet-owt-7be5be79.pth",
    )
    parser.add_argument(
        "--output",
        default="alexnet_real.mlir",
        help="Output .mlir file path",
    )
    parser.add_argument(
        "--download-labels",
        action="store_true",
        help="Also download imagenet_classes.txt alongside the output MLIR",
    )
    parser.add_argument(
        "--prepare-image",
        nargs=2,
        metavar=("SRC_IMG", "DST_PPM"),
        help="Optional: convert any JPG/PNG image to 224x224 P6 PPM for sample_alexnet",
    )
    args = parser.parse_args()

    if args.prepare_image:
        prepare_ppm_image(Path(args.prepare_image[0]), Path(args.prepare_image[1]))
        if args.weights == DEFAULT_WEIGHTS_URL and args.output == "alexnet_real.mlir":
            return 0

    out_path = Path(args.output)
    cache_dir = out_path.parent / ".cache"
    pth_path = download_if_needed(args.weights, cache_dir)
    sd = load_pytorch_state_dict(pth_path)
    generate_alexnet_mlir(sd, out_path)

    if args.download_labels:
        labels_dst = out_path.parent / "imagenet_classes.txt"
        if not labels_dst.exists():
            print(f"[INFO] Downloading ImageNet labels -> {labels_dst}")
            urllib.request.urlretrieve(DEFAULT_LABELS_URL, labels_dst)

    return 0


if __name__ == "__main__":
    sys.exit(main())
