#!/usr/bin/env python3
"""
Full Trial Evaluation (`eval_run7_full.py`) for Run 7 ONNX models vs. Run 6 Stage 3.

Evaluates:
  1. Make/Model & Make on Run 6 PlatesMania Test (109,340) & External Test (43,620)
  2. Per-Image 9-Class Body Type on unified_dataset_1235.csv Test Splits (PM & EXT, conf>=0.75)
     + Multi-Body Trims (`BMW/3 Series`, `Ford/Focus`, `Honda/Civic`, `Acura/CL`)
  3. Color (13->10) on CompCars CCTV Human GT (33,310) & vCorR Test (1,556)
  4. GPU Latency (CUDAExecutionProvider B=1 & B=32)
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset

SCRIPT_DIR = Path(__file__).resolve().parent
MOBILENET_DIR = SCRIPT_DIR.parent
if str(MOBILENET_DIR) not in sys.path:
    sys.path.insert(0, str(MOBILENET_DIR))

import paths
from annotations.body_type.class_wise.taxonomy import BODY_TYPES, BODY_TYPE_TO_IDX, NUM_BODY_TYPES
from train_common import build_make_proj, load_vmmr_from_pt

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
COLOR_10_LIST = ["Black", "White", "Red", "Yellow", "Blue", "Green", "Purple", "Brown", "Champagne", "Silver/Grey"]
COLOR_10_TO_IDX = {c: i for i, c in enumerate(COLOR_10_LIST)}
QWEN13_TO_COLOR10 = {
    "black": "Black", "white": "White", "red": "Red", "yellow": "Yellow", "orange": "Yellow",
    "blue": "Blue", "green": "Green", "other": "Purple", "brown": "Brown",
    "beige": "Champagne", "gold": "Champagne", "silver": "Silver/Grey", "gray": "Silver/Grey",
}
COMPCARS_COLOR_ID_TO_10 = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9}
FOLDER_TO_COLOR10 = {
    "black": 0, "white": 1, "red": 2, "pink": 2, "yellow": 3, "orange": 3,
    "blue": 4, "green": 5, "purple": 6, "brown": 7, "beige": 8, "gold": 8, "tan": 8,
    "silver": 9, "grey": 9,
}
MULTI_BODY_CLASSES = {"BMW/3 Series", "Ford/Focus", "Honda/Civic", "Acura/CL"}


class OrtImageDataset(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, lbl, top_c, bot_c = self.items[idx]
        try:
            with Image.open(path) as im:
                im = im.convert("RGB")
                w, h = im.size
                t = int(h * top_c) if top_c > 0 else 0
                b = max(t + 10, int(h * (1.0 - bot_c))) if bot_c > 0 else h
                if t > 0 or b < h:
                    im = im.crop((0, t, w, b))
                if im.size != (512, 512):
                    im = im.resize((512, 512), Image.Resampling.BILINEAR)
                arr = np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0
                return arr, lbl
        except Exception:
            return np.zeros((3, 512, 512), dtype=np.float32), -1


def np_collate(batch):
    xs = np.stack([b[0] for b in batch], axis=0)
    ys = np.array([b[1] for b in batch], dtype=np.int64)
    return (xs - IMAGENET_MEAN) / IMAGENET_STD, ys


def make_session(onnx_path: Path):
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])


def benchmark_latency(sess, runs=150):
    inp = sess.get_inputs()[0].name
    res = {}
    for bs in (1, 32):
        x = np.random.randn(bs, 3, 512, 512).astype(np.float32)
        for _ in range(15):
            sess.run(None, {inp: x})
        t0 = time.perf_counter()
        for _ in range(runs):
            sess.run(None, {inp: x})
        ms_per_img = ((time.perf_counter() - t0) / runs) * 1000.0 / bs
        res[f"b{bs}_ms_per_img"] = round(ms_per_img, 3)
    return res


def eval_mm_body(runner, items, class_to_make, body_trues=None, class_ids=None, batch_size=64, num_workers=10):
    loader = DataLoader(OrtImageDataset(items), batch_size=batch_size, num_workers=num_workers, collate_fn=np_collate)
    mm_preds, mk_preds, bt_preds, valid_mask = [], [], [], []
    for x, y in loader:
        mm_l, bt_l, _ = runner(x)
        v = y >= 0
        valid_mask.append(v)
        mm_preds.append(mm_l.argmax(1))
        bt_preds.append(bt_l.argmax(1))
        mk_preds.append(class_to_make[mm_l.argmax(1)])
    vm = np.concatenate(valid_mask)
    yp_mm = np.concatenate(mm_preds)[vm]
    yp_mk = np.concatenate(mk_preds)[vm]
    yp_bt = np.concatenate(bt_preds)[vm]
    yt_mm = np.array([it[1] for it in items], dtype=np.int64)[vm]
    res = {
        "n": int(vm.sum()),
        "model_top1": round(float((yp_mm == yt_mm).mean() * 100.0), 2),
        "make_acc": round(float((yp_mk == class_to_make[yt_mm]).mean() * 100.0), 2),
    }
    if body_trues is not None:
        yt_bt = np.asarray(body_trues, dtype=np.int64)[vm]
        bv = yt_bt >= 0
        if bv.any():
            res["body_acc"] = round(float(accuracy_score(yt_bt[bv], yp_bt[bv]) * 100.0), 2)
            res["body_macro_f1"] = round(float(f1_score(yt_bt[bv], yp_bt[bv], average="macro") * 100.0), 2)
            pf1 = f1_score(yt_bt[bv], yp_bt[bv], average=None, labels=list(range(NUM_BODY_TYPES))) * 100.0
            res["body_per_class_f1"] = {bt: round(float(v), 2) for bt, v in zip(BODY_TYPES, pf1)}
            if class_ids is not None:
                yc = np.asarray(class_ids, dtype=np.int64)[vm][bv]
                res["multibody_acc"] = round(float(accuracy_score(yt_bt[bv][yc == 1], yp_bt[bv][yc == 1]) * 100.0), 2) if (yc == 1).any() else None
    return res


def eval_color(runner, items, idx_to_color, batch_size=64, num_workers=10):
    proj = np.zeros((len(idx_to_color), len(COLOR_10_LIST)), dtype=np.float32)
    for k, c_name in idx_to_color.items():
        c10 = QWEN13_TO_COLOR10.get(str(c_name).lower())
        if c10 in COLOR_10_TO_IDX:
            proj[int(k), COLOR_10_TO_IDX[c10]] = 1.0
    loader = DataLoader(OrtImageDataset(items), batch_size=batch_size, num_workers=num_workers, collate_fn=np_collate)
    preds, trues = [], []
    for x, y in loader:
        _, _, cl = runner(x)
        cl = cl.astype(np.float32)
        cl -= cl.max(axis=1, keepdims=True)
        p = np.exp(cl)
        p /= p.sum(axis=1, keepdims=True)
        p10 = p @ proj if len(idx_to_color) == 13 else p
        v = y >= 0
        preds.append(p10.argmax(1)[v])
        trues.append(y[v])
    yp, yt = np.concatenate(preds), np.concatenate(trues)
    return {
        "n": int(len(yt)),
        "top1": round(float(accuracy_score(yt, yp) * 100.0), 2),
        "macro_f1": round(float(f1_score(yt, yp, average="macro") * 100.0), 2),
    }


def make_runner(onnx_path: str | None, pt_path: str | None):
    if pt_path:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if dev.type == "cuda":
            try:
                _c = torch.nn.Conv2d(3, 3, 3).to(dev)
                _ = _c(torch.randn(1, 3, 16, 16, device=dev))
            except RuntimeError as e:
                if "CUDNN" in str(e):
                    torch.backends.cudnn.enabled = False
                else:
                    raise
        model = load_vmmr_from_pt(pt_path, device=dev)
        amp_dt = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

        @torch.inference_mode()
        def _pt_run(x_np: np.ndarray):
            xt = torch.from_numpy(x_np).to(dev, non_blocking=True)
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dt, enabled=(dev.type == "cuda")):
                outs = model.forward_export(xt)
            return outs[0].float().cpu().numpy(), outs[1].float().cpu().numpy(), outs[2].float().cpu().numpy()

        # Benchmark PyTorch GPU latency
        lat = {}
        for bs in (1, 32):
            x = np.random.randn(bs, 3, 512, 512).astype(np.float32)
            for _ in range(10):
                _pt_run(x)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(80):
                _pt_run(x)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            lat[f"pt_b{bs}_ms_per_img"] = round(((time.perf_counter() - t0) / 80) * 1000.0 / bs, 3)
        return _pt_run, lat

    sess = make_session(Path(onnx_path))
    inp = sess.get_inputs()[0].name
    def _ort_run(x_np: np.ndarray):
        mm_l, bt_l, cl_l = sess.run(["predictions", "body_type_predictions", "color_predictions"], {inp: x_np})
        return mm_l, bt_l, cl_l
    return _ort_run, benchmark_latency(sess)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx-path", default="")
    ap.add_argument("--pt-path", default="")
    ap.add_argument("--label-map", required=True)
    ap.add_argument("--unified-csv", default=str(Path(paths.ANNOT_OUT_DIR) / "unified_dataset_1235" / "unified_dataset_1235.csv"))
    ap.add_argument("--pm-crop-top", type=float, default=0.0)
    ap.add_argument("--ext-crop-bottom", type=float, default=0.0)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    lmap = json.loads(Path(args.label_map).read_text(encoding="utf-8"))
    class_to_idx = lmap["class_to_idx"]
    idx_to_color = lmap.get("idx_to_color", {str(i): c for i, c in enumerate(COLOR_10_LIST)})
    class_to_make = build_make_proj(class_to_idx).argmax(1).numpy()

    runner, lat = make_runner(args.onnx_path, args.pt_path)
    res = {"checkpoint": args.pt_path or args.onnx_path, "latency": lat}

    u = pd.read_csv(args.unified_csv, usecols=["domain", "split", "path", "class_name", "body_type", "body_conf"], low_memory=False)
    u["body_conf"] = pd.to_numeric(u["body_conf"], errors="coerce").fillna(-1.0)
    u = u[u["split"] == "test"].copy()
    u["label"] = u["class_name"].map(class_to_idx).fillna(-1).astype(np.int64)
    u["body_label"] = np.where((u["body_conf"] >= 0.75) & u["body_type"].isin(BODY_TYPE_TO_IDX),
                               u["body_type"].map(BODY_TYPE_TO_IDX).fillna(-1), -1).astype(np.int64)
    u["is_mb"] = u["class_name"].isin(MULTI_BODY_CLASSES).astype(np.int64)

    pm_dir, ext_dir = Path(paths.PM_IMG_DIR), Path(paths.EXT_DATASETS_DIR)
    for dom, top_c, bot_c in [("platesmania", args.pm_crop_top, 0.0), ("external", 0.0, args.ext_crop_bottom)]:
        sub = u[u["domain"] == dom]
        items = []
        for p, lbl in zip(sub["path"], sub["label"]):
            if dom == "platesmania":
                rel = str(p)[7:] if str(p).startswith("images/") and not (pm_dir / "images").is_dir() else str(p)
                ap_p = pm_dir / rel
                if not ap_p.exists():
                    dot_p = ap_p.parent.with_name(ap_p.parent.name + ".") / ap_p.name
                    if dot_p.exists():
                        ap_p = dot_p
                items.append((str(ap_p), int(lbl), top_c, bot_c))
            else:
                items.append((str(ext_dir / str(p).lstrip("/")), int(lbl), top_c, bot_c))
        res[f"test_{dom}"] = eval_mm_body(runner, items, class_to_make, sub["body_label"].values, sub["is_mb"].values)

    # Color: CompCars CCTV GT + vCorR Test
    arch_ext = Path(paths.ECON_ROOT) / "data_archive" / "external"
    if not arch_ext.is_dir():
        arch_ext = Path("/mnt/HDD_Backup/data_archive/external")
    meta_csv = arch_ext / "external_metadata_51make.csv"
    if meta_csv.is_file():
        ext_map = {f: os.path.join(r, f) for r, _, fs in os.walk(ext_dir) for f in fs if f.endswith((".jpg", ".jpeg", ".png"))}
        meta = pd.read_csv(meta_csv, usecols=["image_path", "color_label"])
        meta = meta[meta["color_label"] >= 0]
        cc_items = [(ext_map[Path(p).name], COMPCARS_COLOR_ID_TO_10[int(c)], 0.0, args.ext_crop_bottom)
                    for p, c in zip(meta["image_path"], meta["color_label"]) if Path(p).name in ext_map]
        res["color_compcars_cctv_gt"] = eval_color(runner, cc_items, idx_to_color)

    vc_items = []
    for d in sorted((Path(paths.COLOUR_DATASET_DIR) / "test").iterdir()):
        if d.is_dir() and d.name.lower() in FOLDER_TO_COLOR10:
            c10 = FOLDER_TO_COLOR10[d.name.lower()]
            for p in sorted(d.iterdir()):
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                    vc_items.append((str(p), c10, 0.0, 0.0))
    res["color_vcorr_test"] = eval_color(runner, vc_items, idx_to_color)

    print(json.dumps(res, indent=2))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
