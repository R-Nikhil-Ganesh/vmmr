#!/usr/bin/env python3
"""
Apples-to-Apples 10-Class Color Benchmark: Run 6 vs. Previous Color Heads
=========================================================================
Evaluates all models on identical 10-class color ground truth and preprocessing:
  1. output_mlp512x2 (Previous Qwen-distilled Deep MLP-512x2, 13->10 prob sum)
  2. output_vcorr_mlp (Previous vCorR-trained Deep MLP-512x2, 13->10 prob sum)
  3. Run 6 Stage 3 (Branched L13 MobileNetV2 Color Tail, native 10-class)

Benchmarks:
  A. CompCars CCTV Human GT (`external_metadata_51make.csv`, color_label >= 0)
  B. vCorR Test Split (`colour_dataset/test`, 1,556 images)
  C. Qwen `annotation_run2` Test Split (`split == 'test'`, `color_conf >= 0.75`, 10k sample)
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader, Dataset

SCRIPT_DIR = Path(__file__).resolve().parent
MOBILENET_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(MOBILENET_DIR))
sys.path.insert(0, str(MOBILENET_DIR / "run6" / "train"))
import paths
sys.path.insert(0, str(Path(paths.ARCHIVE_DIR) / "mobilenet_archive" / "annotation"))
from common import resolve_image_path
from train_mobilenet_v2_run6 import COLOR_10_LIST, COLOR_10_TO_IDX, QWEN13_TO_COLOR10, _collect_colour_folder

COLORS_13 = ["white", "black", "silver", "gray", "red", "blue", "green", "yellow", "orange", "brown", "beige", "gold", "other"]
MAP_13_TO_10 = np.zeros((13, 10), dtype=np.float32)
for i13, c13 in enumerate(COLORS_13):
    i10 = COLOR_10_TO_IDX[QWEN13_TO_COLOR10[c13]]
    MAP_13_TO_10[i13, i10] = 1.0

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


class EvalImageDataset(Dataset):
    def __init__(self, items: list[tuple[str, int, float, float]], img_size: int = 512):
        """items: list of (abs_path, label_10, crop_top_pct, crop_bottom_pct)."""
        self.items = items
        self.img_size = img_size

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int):
        p, lbl, top_pct, bot_pct = self.items[idx]
        try:
            img = Image.open(p).convert("RGB")
            w, h = img.size
            if top_pct > 0 or bot_pct > 0:
                t = int(h * top_pct)
                b = max(t + 10, int(h * (1.0 - bot_pct)))
                img = img.crop((0, t, w, b))
            img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
            arr = np.asarray(img, dtype=np.float32) / 255.0
            arr = arr.transpose(2, 0, 1)
            return arr, lbl
        except Exception:
            return np.zeros((3, self.img_size, self.img_size), dtype=np.float32), -1


def eval_model_on_loader(onnx_path: Path, loader: DataLoader) -> dict:
    sess = ort.InferenceSession(str(onnx_path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    out_names = [o.name for o in sess.get_outputs()]
    color_idx = out_names.index("color_predictions")

    y_true, y_pred = [], []
    for x_batch, y_batch in loader:
        y_np = y_batch.numpy()
        valid = y_np >= 0
        if not valid.any():
            continue
        x_np = (x_batch.numpy()[valid] - IMAGENET_MEAN) / IMAGENET_STD
        logits = sess.run([out_names[color_idx]], {inp_name: x_np})[0].astype(np.float32)
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        if probs.shape[1] == 13:
            probs = probs @ MAP_13_TO_10
        y_true.append(y_np[valid])
        y_pred.append(probs.argmax(axis=1))

    yt = np.concatenate(y_true)
    yp = np.concatenate(y_pred)
    return {
        "n": int(len(yt)),
        "top1_acc": float(accuracy_score(yt, yp) * 100.0),
        "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0) * 100.0),
        "weighted_f1": float(f1_score(yt, yp, average="weighted", zero_division=0) * 100.0),
        "per_color": classification_report(yt, yp, labels=list(range(10)), target_names=COLOR_10_LIST, output_dict=True, zero_division=0),
    }


def main():
    annot_dir = Path(paths.ANNOT_OUT_DIR)
    models = {
        "prev_qwen_mlp512x2": annot_dir / "color_distillation" / "output_mlp512x2" / "mobilenet_v2_multitask.onnx",
        "prev_vcorr_mlp": annot_dir / "color_distillation" / "output_vcorr_mlp" / "mobilenet_v2_multitask.onnx",
        "run6_stage3_L13": MOBILENET_DIR / "run6" / "output_run6" / "stage3_multitask" / "models" / "mobilenet_v2_best.onnx",
    }

    # 1. CompCars CCTV Human GT
    arch_ext_root = Path(paths.ECON_ROOT) / "data_archive" / "external"
    if not arch_ext_root.is_dir():
        arch_ext_root = Path("/mnt/HDD_Backup/data_archive/external")
    meta_path = Path(paths.EXT_DATASETS_DIR) / "external_metadata_51make.csv"
    if not meta_path.is_file():
        meta_path = arch_ext_root / "external_metadata_51make.csv"
    meta = pd.read_csv(meta_path)
    cc = meta[meta["color_label"] >= 0].copy()
    ext_file_map = {
        f: os.path.join(r, f)
        for r, _, fs in os.walk(paths.EXT_DATASETS_DIR)
        for f in fs
        if f.endswith((".jpg", ".jpeg", ".png"))
    }
    cc_items = []
    for p, lbl in zip(cc["image_path"], cc["color_label"]):
        fn = Path(str(p)).name
        rel = str(p).split("external_resized_512/", 1)[-1].lstrip("/")
        if fn in ext_file_map:
            cc_items.append((ext_file_map[fn], int(lbl), 0.0, 0.05))
        elif (arch_ext_root / rel).is_file():
            cc_items.append((str(arch_ext_root / rel), int(lbl), 0.0, 0.05))

    # 2. vCorR colour_dataset/test
    cd_raw = _collect_colour_folder(Path(paths.COLOUR_DATASET_DIR) / "test")
    cd_items = [(str(p), lbl, 0.0, 0.0) for p, lbl in cd_raw]

    # 3. Qwen annotation_run2 test split (10,000 stratified/random sample)
    ann = pd.read_csv(annot_dir / "annotation_run2" / "annotations.csv")
    ann_t = ann[(ann["split"] == "test") & (ann["color_conf"] >= 0.75) & (ann["color"].isin(QWEN13_TO_COLOR10))].copy()
    if len(ann_t) > 10000:
        ann_t = ann_t.sample(n=10000, random_state=42)
    q_items = [
        (
            resolve_image_path(p, d),
            COLOR_10_TO_IDX[QWEN13_TO_COLOR10[c]],
            0.15 if d == "platesmania" else 0.0,
            0.0 if d == "platesmania" else 0.05,
        )
        for p, d, c in zip(ann_t["path"], ann_t["domain"], ann_t["color"])
    ]
    q_items = [it for it in q_items if Path(it[0]).is_file()]

    datasets = {
        "compcars_cctv_gt": cc_items,
        "vcorr_test": cd_items,
        "qwen_run2_test_10k": q_items,
    }
    print({k: len(v) for k, v in datasets.items()})

    all_results = {}
    for ds_name, items in datasets.items():
        loader = DataLoader(EvalImageDataset(items), batch_size=128, num_workers=8, shuffle=False, pin_memory=True)
        all_results[ds_name] = {}
        for m_name, m_path in models.items():
            res = eval_model_on_loader(m_path, loader)
            all_results[ds_name][m_name] = res
            print(f"[{ds_name:18s}] {m_name:20s} | N={res['n']:,} | Top-1={res['top1_acc']:.2f}% | Macro F1={res['macro_f1']:.2f}% | Weighted F1={res['weighted_f1']:.2f}%")

    out_path = MOBILENET_DIR / "run6" / "output_run6" / "stage3_multitask" / "reports" / "color_apples_to_apples.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
