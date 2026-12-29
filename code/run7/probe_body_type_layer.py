#!/usr/bin/env python3
"""
Phase T1 / Stage 5: Probe MobileNetV2 layers (L6, L10, L13, L16, L17, L18, Embedding)
from Run 6 Stage 3 (`mobilenet_v2_best.pt`) on per-image 9-class Body Type labels
from `unified_dataset_1235.csv` (`body_conf >= 0.75`).
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset, TensorDataset
import torchvision.io as io

SCRIPT_DIR = Path(__file__).resolve().parent
MOBILENET_DIR = SCRIPT_DIR.parent
if str(MOBILENET_DIR) not in sys.path:
    sys.path.insert(0, str(MOBILENET_DIR))

import paths
from annotations.body_type.class_wise.taxonomy import BODY_TYPES, BODY_TYPE_TO_IDX
from train_common import build_val_transform, load_vmmr_from_pt, resize_uint8

CANDIDATE_TAPS = {"L6": 6, "L10": 10, "L13": 13, "L16": 16, "L17": 17, "L18": 18}


def resolve_path(domain: str, rel_p: str, pm_dir: Path, ext_dir: Path) -> str:
    p = str(rel_p)
    if domain == "platesmania":
        if p.startswith("images/") and not (pm_dir / "images").is_dir():
            p = p[7:]
        full = os.path.join(str(pm_dir), p)
        if not os.path.exists(full):
            parent, fname = os.path.split(full)
            dot_p = os.path.join(parent + ".", fname)
            if os.path.exists(dot_p):
                return dot_p
            if parent.endswith(".") and os.path.exists(os.path.join(parent[:-1], fname)):
                return os.path.join(parent[:-1], fname)
        return full
    if "/external_resized_512/" in p:
        p = p.split("/external_resized_512/", 1)[1].lstrip("/")
    return os.path.join(str(ext_dir), p.lstrip("/"))


class ProbeImageDataset(Dataset):
    def __init__(self, df: pd.DataFrame, pm_dir: Path, ext_dir: Path, img_size: int = 512,
                 pm_crop_top: float = 0.15, ext_crop_bottom: float = 0.05):
        self.paths = [resolve_path(d, p, pm_dir, ext_dir) for d, p in zip(df["domain"], df["path"])]
        self.domains = df["domain"].tolist()
        self.labels = df["body_type"].map(BODY_TYPE_TO_IDX).to_numpy(dtype=np.int64)
        self.img_size = img_size
        self.pm_crop_top = pm_crop_top
        self.ext_crop_bottom = ext_crop_bottom

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx: int):
        try:
            img = io.read_image(self.paths[idx], mode=io.ImageReadMode.RGB)
            _, h, _ = img.shape
            if self.domains[idx] == "platesmania" and self.pm_crop_top > 0:
                img = img[:, int(h * self.pm_crop_top) :, :]
            elif self.domains[idx] == "external" and self.ext_crop_bottom > 0:
                img = img[:, : max(20, int(h * (1.0 - self.ext_crop_bottom))), :]
            return resize_uint8(img, self.img_size), self.labels[idx]
        except Exception:
            return torch.zeros((3, self.img_size, self.img_size), dtype=torch.uint8), -1


def sample_stratified(df: pd.DataFrame, split: str, per_class: int, seed: int = 42) -> pd.DataFrame:
    sub = df[(df["split"] == split) & (df["body_conf"] >= 0.75) & df["body_type"].isin(BODY_TYPE_TO_IDX)]
    parts = []
    for bt in BODY_TYPES:
        g = sub[sub["body_type"] == bt]
        parts.append(g.sample(n=min(per_class, len(g)), random_state=seed))
    return pd.concat(parts, ignore_index=True)


@torch.inference_mode()
def extract_features(model, loader: DataLoader, tf, device: torch.device):
    feats = {k: [] for k in list(CANDIDATE_TAPS.keys()) + ["Embedding"]}
    labels = []
    captured = {}

    hooks = []
    for name, idx in CANDIDATE_TAPS.items():
        def _make_hook(n):
            def _hook(_mod, _inp, out):
                captured[n] = torch.flatten(F.adaptive_avg_pool2d(out.float(), (1, 1)), 1).cpu()
            return _hook
        hooks.append(model.features[idx].register_forward_hook(_make_hook(name)))

    try:
        for imgs, lbls in loader:
            valid = lbls >= 0
            if not bool(valid.any()):
                continue
            imgs = tf(imgs[valid].to(device, non_blocking=True))
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                f_main = model.features(imgs)
                emb = model._pool(f_main).float().cpu()
            for name in CANDIDATE_TAPS:
                feats[name].append(captured[name])
            feats["Embedding"].append(emb)
            labels.append(lbls[valid])
    finally:
        for h in hooks:
            h.remove()

    y = torch.cat(labels, dim=0)
    x_dict = {k: torch.cat(v, dim=0) for k, v in feats.items()}
    return x_dict, y


def fit_probe(x_tr, y_tr, x_va, y_va, mlp: bool, device: torch.device, epochs: int = 35):
    dim = x_tr.shape[1]
    if mlp:
        head = nn.Sequential(nn.Linear(dim, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(256, len(BODY_TYPES))).to(device)
    else:
        head = nn.Linear(dim, len(BODY_TYPES)).to(device)

    opt = torch.optim.AdamW(head.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=512, shuffle=True)

    best_mf1, best_acc, best_per = -1.0, 0.0, {}
    x_va_d = x_va.to(device)
    y_va_np = y_va.numpy()
    for _ in range(epochs):
        head.train()
        for bx, by in loader:
            opt.zero_grad()
            loss = F.cross_entropy(head(bx.to(device)), by.to(device))
            loss.backward()
            opt.step()
        sched.step()

        head.eval()
        with torch.inference_mode():
            preds = head(x_va_d).argmax(1).cpu().numpy()
        acc = accuracy_score(y_va_np, preds) * 100.0
        mf1 = f1_score(y_va_np, preds, average="macro") * 100.0
        if mf1 > best_mf1:
            best_mf1, best_acc = mf1, acc
            pf1 = f1_score(y_va_np, preds, average=None, labels=list(range(len(BODY_TYPES)))) * 100.0
            best_per = {bt: round(float(v), 2) for bt, v in zip(BODY_TYPES, pf1)}
    return best_acc, best_mf1, best_per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unified-csv", default=str(Path(paths.ANNOT_OUT_DIR) / "unified_dataset_1235" / "unified_dataset_1235.csv"))
    ap.add_argument("--pt-path", default=str(MOBILENET_DIR / "run6" / "output_run6" / "stage3_multitask" / "models" / "mobilenet_v2_best.pt"))
    ap.add_argument("--out-dir", default=str(SCRIPT_DIR / "trials" / "body_probe"))
    ap.add_argument("--train-per-class", type=int, default=2000)
    ap.add_argument("--val-per-class", type=int, default=500)
    ap.add_argument("--pm-crop-top", type=float, default=0.15)
    ap.add_argument("--ext-crop-bottom", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=12)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        try:
            _c = nn.Conv2d(3, 3, 3).to(device)
            _ = _c(torch.randn(1, 3, 16, 16, device=device))
        except RuntimeError as e:
            if "CUDNN" in str(e):
                print(f"[WARN] Disabling cuDNN due to library mismatch: {e}")
                torch.backends.cudnn.enabled = False
            else:
                raise

    df = pd.read_csv(args.unified_csv, usecols=["domain", "split", "path", "body_type", "body_conf"], low_memory=False)
    df["body_conf"] = pd.to_numeric(df["body_conf"], errors="coerce").fillna(-1.0)
    tr_df = sample_stratified(df, "train", args.train_per_class, seed=42)
    va_df = sample_stratified(df, "val", args.val_per_class, seed=42)
    print(f"[Probe] Train={len(tr_df):,} | Val={len(va_df):,} (9 classes, body_conf>=0.75)")

    pm_dir, ext_dir = Path(paths.PM_IMG_DIR), Path(paths.EXT_DATASETS_DIR)
    tr_loader = DataLoader(ProbeImageDataset(tr_df, pm_dir, ext_dir, 512, args.pm_crop_top, args.ext_crop_bottom),
                           batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True)
    va_loader = DataLoader(ProbeImageDataset(va_df, pm_dir, ext_dir, 512, args.pm_crop_top, args.ext_crop_bottom),
                           batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True)

    model = load_vmmr_from_pt(args.pt_path, device=device)
    tf = build_val_transform()
    x_tr, y_tr = extract_features(model, tr_loader, tf, device)
    x_va, y_va = extract_features(model, va_loader, tf, device)

    rows = []
    for layer in ["L6", "L10", "L13", "L16", "L17", "L18", "Embedding"]:
        lin_acc, lin_mf1, _ = fit_probe(x_tr[layer], y_tr, x_va[layer], y_va, mlp=False, device=device)
        mlp_acc, mlp_mf1, mlp_per = fit_probe(x_tr[layer], y_tr, x_va[layer], y_va, mlp=True, device=device)
        rows.append({
            "layer": layer,
            "tap_idx": CANDIDATE_TAPS.get(layer, -1),
            "channels": int(x_tr[layer].shape[1]),
            "lin_top1": round(lin_acc, 2),
            "lin_macro_f1": round(lin_mf1, 2),
            "mlp_top1": round(mlp_acc, 2),
            "mlp_macro_f1": round(mlp_mf1, 2),
            "per_class_f1_mlp": json.dumps(mlp_per),
        })
        print(f"  {layer:9s} (ch={x_tr[layer].shape[1]:4d}) | Lin: {lin_acc:5.2f}% / {lin_mf1:5.2f}% | MLP: {mlp_acc:5.2f}% / {mlp_mf1:5.2f}%")

    res_df = pd.DataFrame(rows)
    res_df.to_csv(out_dir / "probe_results.csv", index=False)
    best = max(rows, key=lambda r: r["mlp_macro_f1"])
    (out_dir / "best_body_layer.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
    print(f"[Probe] Best layer: {best['layer']} (tap_idx={best['tap_idx']}, MLP MF1={best['mlp_macro_f1']:.2f}%)")


if __name__ == "__main__":
    main()
