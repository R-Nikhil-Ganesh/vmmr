#!/usr/bin/env python3
"""
Splice the 10-class Run 6 Deep MLP-512x2 color head onto Run 6's 4-output ONNX model
to produce the final 5-output multi-task ONNX model:
  - predictions:           [B, 1593]
  - body_type_predictions: [B, 8]
  - embeddings:            [B, 1280]
  - class_maps:            [B, 1593, 16, 16]
  - color_predictions:     [B, 10]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
MOBILENET_DIR = SCRIPT_DIR.parent.parent.parent
COLOR_DIR = MOBILENET_DIR / "color_distillation"
if str(COLOR_DIR) not in sys.path:
    sys.path.insert(0, str(COLOR_DIR))

from train_color_head import ColorHeadDeepMLP, ColorHeadLinear, ColorHeadMLP, TAP_LAYERS, export_multitask_onnx


def main():
    parser = argparse.ArgumentParser(description="Splice 10-class color head onto Run 6 4-output ONNX -> 5-output ONNX.")
    parser.add_argument(
        "--base-onnx",
        default=str(MOBILENET_DIR / "run6" / "output_run6" / "models" / "mobilenet_v2_best.onnx"),
    )
    parser.add_argument(
        "--color-pt",
        default=str(MOBILENET_DIR / "run6" / "output_run6" / "color_head" / "color_head_best.pt"),
    )
    parser.add_argument(
        "--color-stats",
        default=str(MOBILENET_DIR / "run6" / "output_run6" / "color_head" / "color_norm_stats.npz"),
    )
    parser.add_argument("--num-colors", type=int, default=10)
    parser.add_argument("--tap-layer", choices=list(TAP_LAYERS.keys()), default=None)
    parser.add_argument(
        "--head-type",
        choices=["deep_mlp", "mlp", "linear"],
        default="deep_mlp",
    )
    parser.add_argument(
        "--out-onnx",
        default=str(MOBILENET_DIR / "run6" / "output_run6" / "models" / "mobilenet_v2_multitask_1593_5outputs.onnx"),
    )
    args = parser.parse_args()

    stats = np.load(args.color_stats, allow_pickle=False)
    mean, std = stats["mean"], stats["std"]

    if args.tap_layer is not None:
        tap_onnx_output, tap_channels = TAP_LAYERS[args.tap_layer]
    elif "tap_onnx_output" in stats and "tap_channels" in stats:
        tap_onnx_output = str(stats["tap_onnx_output"].item())
        tap_channels = int(stats["tap_channels"].item())
    else:
        tap_onnx_output, tap_channels = TAP_LAYERS["L16"]

    if args.head_type == "deep_mlp":
        head = ColorHeadDeepMLP(in_features=tap_channels, num_classes=args.num_colors)
    elif args.head_type == "mlp":
        head = ColorHeadMLP(in_features=tap_channels, num_classes=args.num_colors)
    else:
        head = ColorHeadLinear(in_features=tap_channels, num_classes=args.num_colors)

    head.load_state_dict(torch.load(args.color_pt, map_location="cpu", weights_only=True))
    head.eval()

    export_multitask_onnx(
        base_onnx_path=args.base_onnx,
        color_head=head,
        mean=mean,
        std=std,
        out_onnx_path=args.out_onnx,
        head_type=args.head_type,
        num_colors=args.num_colors,
        tap_onnx_output=tap_onnx_output,
        tap_channels=tap_channels,
    )


if __name__ == "__main__":
    main()
