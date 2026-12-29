#!/usr/bin/env python3
"""
In-Depth Diagnostic of Run 6 Stage 3 Color & Domain Shortcomings
================================================================
Profiles the current Run 6 Stage 3 ONNX model across:
  1. CompCars CCTV Human GT (33,310): 10x10 confusion, 13-class raw predictions on weak classes, confidence calibration
  2. vCorR Test (1,556): per-folder (15-class) accuracy and top confusions
  3. PlatesMania Qwen Test (10,000): 13-class & 10-class confusion, confidence calibration
  4. External Qwen Test (all available external test rows in run3_letters): per-source color accuracy
"""

import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset

SCRIPT_DIR = Path(__file__).resolve().parent
MOBILENET_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(MOBILENET_DIR))
sys.path.insert(0, str(MOBILENET_DIR / "run6" / "train"))
import paths
from train_mobilenet_v2_run6 import COLOR_10_LIST, COLOR_10_TO_IDX, COLOR_13_LIST, COLOR_13_TO_IDX, FOLDER_TO_COLOR10, QWEN13_TO_COLOR10

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


class ImgDS(Dataset):
    def __init__(self, items):
        self.items = items  # (path, lbl, top_pct, bot_pct)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        p, lbl, top_p, bot_p = self.items[idx]
        try:
            img = Image.open(p).convert("RGB")
            w, h = img.size
            if top_p > 0 or bot_p > 0:
                t = int(h * top_p)
                b = max(t + 10, int(h * (1.0 - bot_p)))
                img = img.crop((0, t, w, b))
            img = img.resize((512, 512), Image.BILINEAR)
            arr = np.asarray(img, dtype=np.float32) / 255.0
            return arr.transpose(2, 0, 1), lbl
        except Exception:
            return np.zeros((3, 512, 512), dtype=np.float32), -1


def run_infer(sess, items, batch_size=128, num_workers=8):
    inp = sess.get_inputs()[0].name
    loader = DataLoader(ImgDS(items), batch_size=batch_size, num_workers=num_workers, shuffle=False, pin_memory=False)
    probs_list, y_list = [], []
    for xb, yb in loader:
        yn = yb.numpy()
        v = yn >= 0
        if not v.any():
            continue
        xnp = (xb.numpy()[v] - IMAGENET_MEAN) / IMAGENET_STD
        logits = sess.run(["color_predictions"], {inp: xnp})[0].astype(np.float32)
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=1, keepdims=True)
        probs_list.append(p)
        y_list.append(yn[v])
    return np.concatenate(probs_list, axis=0), np.concatenate(y_list, axis=0)


def conf_calibration(yt, yp, confs, name):
    bins = [(0.0, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.01)]
    print(f"\n[{name}] Confidence Calibration (mean conf ok={confs[yt==yp].mean():.3f}, err={confs[yt!=yp].mean():.3f}):")
    for lo, hi in bins:
        m = (confs >= lo) & (confs < hi)
        if m.any():
            print(f"  conf [{lo:.1f}, {hi:.1f}): n={int(m.sum()):6,d} ({m.mean()*100:5.1f}%) | acc={accuracy_score(yt[m], yp[m])*100:5.2f}%")


def print_top_confusions(yt, yp, names, top_k=3):
    cm = confusion_matrix(yt, yp, labels=list(range(len(names))))
    for i, cname in enumerate(names):
        tot = int(cm[i].sum())
        if tot == 0:
            continue
        rec = cm[i, i] / tot * 100
        off = [(names[j], int(cm[i, j])) for j in range(len(names)) if j != i and cm[i, j] > 0]
        off.sort(key=lambda x: -x[1])
        off_str = ", ".join(f"{n}:{cnt} ({cnt/tot*100:.1f}%)" for n, cnt in off[:top_k])
        print(f"  {cname:12s} (n={tot:5d}, rec={rec:5.1f}%) -> {off_str}")


def main():
    s3_dir = MOBILENET_DIR / "run6" / "output_run6" / "stage3_multitask"
    s3_onnx = s3_dir / "models" / "mobilenet_v2_best.onnx"
    lmap = json.loads((s3_dir / "models" / "label_map.json").read_text())
    idx_to_c13 = [lmap["idx_to_color"][str(i)] for i in range(lmap["num_color_classes"])]

    proj = np.zeros((len(idx_to_c13), len(COLOR_10_LIST)), dtype=np.float32)
    for i, c13 in enumerate(idx_to_c13):
        proj[i, COLOR_10_TO_IDX[QWEN13_TO_COLOR10[c13]]] = 1.0

    sess = ort.InferenceSession(str(s3_onnx), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])

    # 1. CompCars CCTV GT
    ext_root = Path(paths.EXT_DATASETS_DIR)
    arch_ext_root = Path(paths.ECON_ROOT) / "data_archive" / "external"
    if not arch_ext_root.is_dir():
        arch_ext_root = Path("/mnt/HDD_Backup/data_archive/external")
    ext_file_map = {f: os.path.join(r, f) for r, _, fs in os.walk(ext_root) for f in fs if f.endswith((".jpg", ".jpeg", ".png"))}

    meta = pd.read_csv(arch_ext_root / "external_metadata_51make.csv")
    cc = meta[meta["color_label"] >= 0]
    cc_items = []
    for p, lbl in zip(cc["image_path"], cc["color_label"]):
        fn = Path(str(p)).name
        rel = str(p).split("external_resized_512/", 1)[-1].lstrip("/")
        if fn in ext_file_map:
            cc_items.append((ext_file_map[fn], int(lbl), 0.0, 0.05))
        elif (arch_ext_root / rel).is_file():
            cc_items.append((str(arch_ext_root / rel), int(lbl), 0.0, 0.05))

    p13_cc, yt_cc = run_infer(sess, cc_items)
    p10_cc = p13_cc @ proj
    yp10_cc = p10_cc.argmax(axis=1)
    yp13_cc = p13_cc.argmax(axis=1)
    print(f"=== [1] CompCars CCTV GT (N={len(yt_cc):,}) | Top-1={accuracy_score(yt_cc, yp10_cc)*100:.2f}% | MF1={f1_score(yt_cc, yp10_cc, average='macro')*100:.2f}% ===")
    print_top_confusions(yt_cc, yp10_cc, COLOR_10_LIST, top_k=4)
    conf_calibration(yt_cc, yp10_cc, p10_cc.max(axis=1), "CompCars CCTV 10-class")

    print("\n[CompCars Weak Classes -> Raw 13-class Argmax]:")
    for cname in ["Brown", "Champagne", "Green", "Yellow", "Blue"]:
        ci = COLOR_10_TO_IDX[cname]
        m = yt_cc == ci
        cnts = Counter(idx_to_c13[j] for j in yp13_cc[m])
        top5 = ", ".join(f"{k}:{v} ({v/m.sum()*100:.1f}%)" for k, v in cnts.most_common(5))
        print(f"  True {cname:10s} (n={int(m.sum()):4d}) -> {top5}")

    # 2. vCorR Test per-folder (15 folders)
    vcorr_dir = Path(paths.COLOUR_DATASET_DIR) / "test"
    v_items, v_folders = [], []
    for folder in sorted(vcorr_dir.iterdir()):
        if not folder.is_dir():
            continue
        canon = FOLDER_TO_COLOR10.get(folder.name.lower())
        if canon is None:
            continue
        lbl = COLOR_10_TO_IDX[canon]
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
                v_items.append((str(p), lbl, 0.0, 0.0))
                v_folders.append(folder.name.lower())
    p13_vc, yt_vc = run_infer(sess, v_items)
    p10_vc = p13_vc @ proj
    yp10_vc = p10_vc.argmax(axis=1)
    v_folders = np.array(v_folders)
    print(f"\n=== [2] vCorR Test Per-Folder (N={len(yt_vc):,}) | Top-1={accuracy_score(yt_vc, yp10_vc)*100:.2f}% ===")
    for fn in sorted(set(v_folders)):
        m = v_folders == fn
        acc = accuracy_score(yt_vc[m], yp10_vc[m]) * 100
        wrong = Counter(COLOR_10_LIST[j] for j in yp10_vc[m & (yp10_vc != yt_vc)])
        w_str = ", ".join(f"{k}:{v}" for k, v in wrong.most_common(3))
        print(f"  {fn:8s} -> {FOLDER_TO_COLOR10[fn]:11s} | n={int(m.sum()):3d} | acc={acc:5.1f}% | errs: {w_str}")

    # 3. PlatesMania & External from run3_letters_annotations.csv
    ann = pd.read_csv(MOBILENET_DIR / "run3_letters_annotations.csv", usecols=["domain", "source", "path", "split", "color", "color_conf"])
    pm_t = ann[(ann["domain"] == "platesmania") & (ann["split"] == "test") & (ann["color_conf"] >= 0.75) & (ann["color"].isin(COLOR_13_TO_IDX))].sample(n=10000, random_state=42)
    pm_root = Path(paths.PM_IMG_DIR)
    pm_items = [(str(pm_root / str(p).lstrip("/")), COLOR_13_TO_IDX[c], 0.15, 0.0) for p, c in zip(pm_t["path"], pm_t["color"])]
    p13_pm, yt13_pm = run_infer(sess, pm_items)
    yp13_pm = p13_pm.argmax(axis=1)
    yt10_pm = np.array([COLOR_10_TO_IDX[QWEN13_TO_COLOR10[idx_to_c13[i]]] for i in yt13_pm])
    yp10_pm = (p13_pm @ proj).argmax(axis=1)
    print(f"\n=== [3] PlatesMania Qwen Test 10k | 13-class={accuracy_score(yt13_pm, yp13_pm)*100:.2f}% (MF1={f1_score(yt13_pm, yp13_pm, average='macro')*100:.2f}%) | 10-class={accuracy_score(yt10_pm, yp10_pm)*100:.2f}% (MF1={f1_score(yt10_pm, yp10_pm, average='macro')*100:.2f}%) ===")
    print_top_confusions(yt13_pm, yp13_pm, idx_to_c13, top_k=3)
    conf_calibration(yt13_pm, yp13_pm, p13_pm.max(axis=1), "PlatesMania 13-class")

    # 4. External Qwen Test per-source
    ext_t = ann[(ann["domain"] == "external") & (ann["split"] == "test") & (ann["color_conf"] >= 0.75) & (ann["color"].isin(COLOR_13_TO_IDX))]
    ex_items, ex_srcs = [], []
    for p, s, c in zip(ext_t["path"], ext_t["source"], ext_t["color"]):
        ap = ext_root / str(p).lstrip("/")
        if ap.is_file():
            ex_items.append((str(ap), COLOR_13_TO_IDX[c], 0.0, 0.05))
            ex_srcs.append(str(s))
    p13_ex, yt13_ex = run_infer(sess, ex_items)
    yp13_ex = p13_ex.argmax(axis=1)
    yt10_ex = np.array([COLOR_10_TO_IDX[QWEN13_TO_COLOR10[idx_to_c13[i]]] for i in yt13_ex])
    yp10_ex = (p13_ex @ proj).argmax(axis=1)
    ex_srcs = np.array(ex_srcs)
    print(f"\n=== [4] External Qwen Test by Source (N={len(yt13_ex):,}) | 13-class={accuracy_score(yt13_ex, yp13_ex)*100:.2f}% | 10-class={accuracy_score(yt10_ex, yp10_ex)*100:.2f}% ===")
    for s in sorted(set(ex_srcs)):
        m = ex_srcs == s
        print(f"  {s:15s} | n={int(m.sum()):4d} | 13-cls={accuracy_score(yt13_ex[m], yp13_ex[m])*100:5.2f}% | 10-cls={accuracy_score(yt10_ex[m], yp10_ex[m])*100:5.2f}%")


if __name__ == "__main__":
    main()
