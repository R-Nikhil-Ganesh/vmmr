#!/usr/bin/env python3
"""Comprehensive full test evaluation for Run 6 Improved vs. MMC_MNv2_1235 & Stage 1.

Evaluates:
  1. Run 6 PlatesMania Test (109,340): Stage 1, Stage 3 (Run 6 Improved), MMC_MNv2_1235
  2. Run 6 Improved External Test (43,620 across 7 sources): Stage 1, Stage 3, MMC_MNv2_1235 + per-source breakdown
  3. MMC PlatesMania Test (164,585): Stage 3 vs MMC_MNv2_1235
  4. MMC External Test (43,489): Stage 3 vs MMC_MNv2_1235
  5. Color Benchmarks (10-class aligned):
     - CompCars CCTV Human GT (33,310)
     - vCorR Test (1,556)
     - Qwen run3_letters Test (10,000 sample)
     - Qwen annotation_run2 Test (10,000 sample)
  6. ONNX Runtime GPU Latency (B=1, B=32, B=64)

Saves incrementally after every section to:
  code/run6/output_run6/stage3_multitask/reports/full_test_results.json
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
import torch.nn.functional as F
import torchvision.io as io
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader, Dataset

SCRIPT_DIR = Path(__file__).resolve().parent
MOBILENET_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(MOBILENET_DIR))
sys.path.insert(0, str(MOBILENET_DIR / "run6" / "train"))

import paths
from annotations.body_type.class_wise.taxonomy import BODY_TYPES, BODY_TYPE_TO_IDX
from train_mobilenet_v2_run6 import COLOR_10_LIST, COLOR_10_TO_IDX, QWEN13_TO_COLOR10, _collect_colour_folder

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def build_make_and_body_structures(class_to_idx: dict[str, int], class_to_body_name: dict[str, str]):
    num_classes = len(class_to_idx)
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    makes = sorted({name.split("/")[0] for name in class_to_idx})
    make_to_idx = {m: i for i, m in enumerate(makes)}
    class_to_make = np.array([make_to_idx[idx_to_class[i].split("/")[0]] for i in range(num_classes)], dtype=np.int64)
    M_make = np.zeros((num_classes, len(makes)), dtype=np.float32)
    M_make[np.arange(num_classes), class_to_make] = 1.0

    class_to_body = np.array([BODY_TYPE_TO_IDX[class_to_body_name[idx_to_class[i]]] for i in range(num_classes)], dtype=np.int64)
    return makes, class_to_make, M_make, class_to_body


def build_color_projection(idx_to_color_13: dict[str, str]) -> np.ndarray:
    M = np.zeros((len(idx_to_color_13), len(COLOR_10_LIST)), dtype=np.float32)
    for i_str, c13 in idx_to_color_13.items():
        c10 = QWEN13_TO_COLOR10[c13.strip().lower()]
        M[int(i_str), COLOR_10_TO_IDX[c10]] = 1.0
    return M


class NativeEvalDataset(Dataset):
    def __init__(self, items: list[tuple[str, int, float, float]], mode: str, img_size: int = 512):
        self.items = items
        self.mode = mode
        self.img_size = img_size

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        p, lbl, top_pct, bot_pct = self.items[idx]
        try:
            t_img = io.read_image(p, mode=io.ImageReadMode.RGB)
            _, h, w = t_img.shape
            if self.mode == "run6" and (top_pct > 0 or bot_pct > 0):
                t = int(h * top_pct)
                b = max(t + 10, int(h * (1.0 - bot_pct)))
                t_img = t_img[:, t:b, :]
                _, h, w = t_img.shape
            if h != self.img_size or w != self.img_size:
                t_img = F.interpolate(
                    t_img.unsqueeze(0).float(),
                    size=(self.img_size, self.img_size),
                    mode="bilinear",
                    align_corners=False,
                    antialias=(self.mode == "run6"),
                ).squeeze(0)
            else:
                t_img = t_img.float()
            return t_img.div_(255.0).numpy(), lbl, idx
        except Exception:
            return np.zeros((3, self.img_size, self.img_size), dtype=np.float32), -1, idx


def eval_mm_body_model(
    onnx_path: Path,
    items: list[tuple[str, int, float, float]],
    mode: str,
    makes: list[str],
    class_to_make: np.ndarray,
    M_make: np.ndarray,
    class_to_body: np.ndarray,
    batch_size: int = 64,
    num_workers: int = 10,
    sources: list[str] | None = None,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    sess = ort.InferenceSession(str(onnx_path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    out_names = [o.name for o in sess.get_outputs()]
    mm_out = "model_logits" if "model_logits" in out_names else "predictions"
    has_body = "body_type_predictions" in out_names
    fetch = [mm_out, "body_type_predictions"] if has_body else [mm_out]

    ds = NativeEvalDataset(items, mode=mode)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=False)

    yt_list, pred1_list, top5_hit_list, make_pred_list, body_pred_list, valid_idx_list = [], [], [], [], [], []
    ce_sum = 0.0
    total_n = 0
    conf_ok_sum, conf_ok_n = 0.0, 0
    conf_err_sum, conf_err_n = 0.0, 0

    for x_b, y_b, idx_b in loader:
        y_np = y_b.numpy()
        valid = y_np >= 0
        if not valid.any():
            continue
        x_np = (x_b.numpy()[valid] - IMAGENET_MEAN) / IMAGENET_STD
        y_v = y_np[valid]
        idx_v = idx_b.numpy()[valid]

        outs = sess.run(fetch, {inp_name: x_np})
        logits = outs[0].astype(np.float32)
        logits -= logits.max(axis=1, keepdims=True)
        exp_l = np.exp(logits)
        probs = exp_l / exp_l.sum(axis=1, keepdims=True)

        p_true = np.clip(probs[np.arange(len(y_v)), y_v], 1e-12, 1.0)
        ce_sum += float(-np.log(p_true).sum())
        total_n += len(y_v)

        p1 = probs.argmax(axis=1)
        max_p = probs.max(axis=1)
        ok_mask = (p1 == y_v)
        if ok_mask.any():
            conf_ok_sum += float(max_p[ok_mask].sum())
            conf_ok_n += int(ok_mask.sum())
        if (~ok_mask).any():
            conf_err_sum += float(max_p[~ok_mask].sum())
            conf_err_n += int((~ok_mask).sum())

        top5 = np.argpartition(probs, -5, axis=1)[:, -5:]
        t5_hit = np.any(top5 == y_v[:, None], axis=1)

        mk_probs = probs @ M_make
        mk_pred = mk_probs.argmax(axis=1)

        yt_list.append(y_v)
        pred1_list.append(p1)
        top5_hit_list.append(t5_hit)
        make_pred_list.append(mk_pred)
        valid_idx_list.append(idx_v)
        if has_body:
            body_pred_list.append(outs[1].argmax(axis=1))

    yt = np.concatenate(yt_list)
    p1 = np.concatenate(pred1_list)
    t5 = np.concatenate(top5_hit_list)
    mk_pred = np.concatenate(make_pred_list)
    v_idx = np.concatenate(valid_idx_list)
    mk_true = class_to_make[yt]

    res = {
        "n": int(total_n),
        "model_top1_acc": float((p1 == yt).mean() * 100.0),
        "model_top5_acc": float(t5.mean() * 100.0),
        "model_macro_f1": float(f1_score(yt, p1, average="macro", zero_division=0) * 100.0),
        "model_weighted_f1": float(f1_score(yt, p1, average="weighted", zero_division=0) * 100.0),
        "ce_loss": float(ce_sum / max(1, total_n)),
        "make_acc": float((mk_pred == mk_true).mean() * 100.0),
        "make_macro_f1": float(f1_score(mk_true, mk_pred, average="macro", zero_division=0) * 100.0),
        "make_weighted_f1": float(f1_score(mk_true, mk_pred, average="weighted", zero_division=0) * 100.0),
        "mean_conf_correct": float(conf_ok_sum / max(1, conf_ok_n) * 100.0),
        "mean_conf_error": float(conf_err_sum / max(1, conf_err_n) * 100.0),
    }

    if has_body:
        bt_pred = np.concatenate(body_pred_list)
        bt_true = class_to_body[yt]
        res["body_acc"] = float((bt_pred == bt_true).mean() * 100.0)
        res["body_macro_f1"] = float(f1_score(bt_true, bt_pred, average="macro", zero_division=0) * 100.0)
        res["body_weighted_f1"] = float(f1_score(bt_true, bt_pred, average="weighted", zero_division=0) * 100.0)
        res["per_body_type"] = classification_report(
            bt_true, bt_pred, labels=list(range(len(BODY_TYPES))), target_names=BODY_TYPES, output_dict=True, zero_division=0
        )

    if sources is not None:
        src_arr = np.array(sources)[v_idx]
        per_src = {}
        for s_name in sorted(set(src_arr)):
            m = src_arr == s_name
            per_src[s_name] = {
                "n": int(m.sum()),
                "model_top1_acc": float((p1[m] == yt[m]).mean() * 100.0),
                "model_top5_acc": float(t5[m].mean() * 100.0),
                "make_acc": float((mk_pred[m] == mk_true[m]).mean() * 100.0),
            }
            if has_body:
                per_src[s_name]["body_acc"] = float((bt_pred[m] == bt_true[m]).mean() * 100.0)
        res["per_source"] = per_src

    return res, yt, p1, mk_pred


def eval_color_model(
    onnx_path: Path,
    items: list[tuple[str, int, float, float]],
    mode: str,
    batch_size: int = 64,
    num_workers: int = 10,
    proj_13_to_10: np.ndarray | None = None,
) -> dict:
    sess = ort.InferenceSession(str(onnx_path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    out_names = [o.name for o in sess.get_outputs()]
    c_out = "color_logits" if "color_logits" in out_names else "color_predictions"

    ds = NativeEvalDataset(items, mode=mode)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=False)

    yt_list, yp_list = [], []
    for x_b, y_b, _ in loader:
        y_np = y_b.numpy()
        valid = y_np >= 0
        if not valid.any():
            continue
        x_np = (x_b.numpy()[valid] - IMAGENET_MEAN) / IMAGENET_STD
        logits = sess.run([c_out], {inp_name: x_np})[0].astype(np.float32)
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        if probs.shape[1] == 13 and proj_13_to_10 is not None:
            probs = probs @ proj_13_to_10
        yt_list.append(y_np[valid])
        yp_list.append(probs.argmax(axis=1))

    yt = np.concatenate(yt_list)
    yp = np.concatenate(yp_list)
    return {
        "n": int(len(yt)),
        "top1_acc": float(accuracy_score(yt, yp) * 100.0),
        "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0) * 100.0),
        "weighted_f1": float(f1_score(yt, yp, average="weighted", zero_division=0) * 100.0),
        "per_color": classification_report(
            yt, yp, labels=list(range(len(COLOR_10_LIST))), target_names=COLOR_10_LIST, output_dict=True, zero_division=0
        ),
    }


def benchmark_latency(onnx_path: Path) -> dict:
    sess = ort.InferenceSession(str(onnx_path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name
    res = {
        "file_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
        "outputs": [(o.name, list(o.shape)) for o in sess.get_outputs()],
    }
    for bs in (1, 32, 64):
        x = np.random.randn(bs, 3, 512, 512).astype(np.float32)
        for _ in range(25):
            sess.run(None, {inp: x})
        iters = 200 if bs == 1 else 40
        t0 = time.perf_counter()
        for _ in range(iters):
            sess.run(None, {inp: x})
        ms_batch = (time.perf_counter() - t0) * 1000.0 / iters
        res[f"b{bs}_ms_per_img"] = round(ms_batch / bs, 3)
        res[f"b{bs}_fps"] = round(1000.0 * bs / ms_batch, 1)
    return res


def main():
    parser = argparse.ArgumentParser(description="Full test suite for Run 6 Improved vs MMC_MNv2_1235")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=10)
    parser.add_argument("--color-only", action="store_true", help="Skip Make/Model/Body evals and reuse existing JSON results")
    args = parser.parse_args()

    out_dir = MOBILENET_DIR / "run6" / "output_run6" / "stage3_multitask"
    reports_dir = out_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_json = reports_dir / "full_test_results.json"

    s1_onnx = MOBILENET_DIR / "run6" / "output_run6" / "stage1_mm" / "models" / "mobilenet_v2_best.onnx"
    s3_onnx = out_dir / "models" / "mobilenet_v2_best.onnx"
    mmc_dir = Path(paths.ECON_ROOT) / "Models" / "MMC_MNv2_1235"
    mmc_onnx = mmc_dir / "OUTPUTS" / "mmc_mnv2_1235.onnx"

    lmap = json.loads((MOBILENET_DIR / "label_map_1235.json").read_text())
    bmap = json.loads((MOBILENET_DIR / "annotations" / "body_type" / "class_wise" / "data" / "body_type_map_1235.json").read_text())["class_to_body_type"]
    mmc_lmap = json.loads((mmc_dir / "REPORTS" / "label_map_1235.json").read_text())
    assert lmap["class_to_idx"] == mmc_lmap["class_to_idx"]

    makes, class_to_make, M_make, class_to_body = build_make_and_body_structures(lmap["class_to_idx"], bmap)
    proj_13_to_10 = build_color_projection(mmc_lmap["idx_to_color"])
    s3_lmap = json.loads((out_dir / "models" / "label_map.json").read_text())
    s3_proj_13_to_10 = build_color_projection(s3_lmap["idx_to_color"]) if s3_lmap.get("num_color_classes") == 13 else None

    if args.color_only and out_json.is_file():
        results = json.loads(out_json.read_text(encoding="utf-8"))
        results.setdefault("color", {})
    else:
        results = {
            "latency": {
                "run6_improved_stage3": benchmark_latency(s3_onnx),
                "mmc_mnv2_1235": benchmark_latency(mmc_onnx),
            },
            "make_model_body": {},
            "color": {},
        }

    def _save():
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    _save()

    pm_root = Path(paths.PM_IMG_DIR)
    ext_root = Path(paths.EXT_DATASETS_DIR)
    arch_ext_root = Path(paths.ECON_ROOT) / "data_archive" / "external"
    if not arch_ext_root.is_dir():
        arch_ext_root = Path("/mnt/HDD_Backup/data_archive/external")
    ext_file_map = {f: os.path.join(r, f) for r, _, fs in os.walk(ext_root) for f in fs if f.endswith((".jpg", ".jpeg", ".png"))}

    if not args.color_only:
        # 1. PlatesMania Test (109,340)
        print("\n=== [1/6] PlatesMania Test (109,340) ===")
        pm_df = pd.read_csv(paths.PM_MANIFEST_CSV)
        pm_test = pm_df[pm_df["split"] == "test"].reset_index(drop=True)
        pm_items_r6, pm_items_mmc = [], []
        for rel, lbl in zip(pm_test["image_rel_path"], pm_test["label"]):
            p = str(pm_root / str(rel).removeprefix("images/"))
            pm_items_r6.append((p, int(lbl), 0.15, 0.0))
            pm_items_mmc.append((p, int(lbl), 0.0, 0.0))

        r_s1_pm, _, _, _ = eval_mm_body_model(s1_onnx, pm_items_r6, "run6", makes, class_to_make, M_make, class_to_body, args.batch_size, args.num_workers)
        r_s3_pm, _, _, _ = eval_mm_body_model(s3_onnx, pm_items_r6, "run6", makes, class_to_make, M_make, class_to_body, args.batch_size, args.num_workers)
        r_mmc_pm, _, _, _ = eval_mm_body_model(mmc_onnx, pm_items_mmc, "mmc", makes, class_to_make, M_make, class_to_body, args.batch_size, args.num_workers)
        results["make_model_body"]["platesmania_test"] = {
            "run6_improved_stage1": r_s1_pm,
            "run6_improved_stage3": r_s3_pm,
            "mmc_mnv2_1235": r_mmc_pm,
        }
        _save()
        print(f"  Stage1: Model={r_s1_pm['model_top1_acc']:.2f}% Make={r_s1_pm['make_acc']:.2f}% Body={r_s1_pm['body_acc']:.2f}%")
        print(f"  Stage3: Model={r_s3_pm['model_top1_acc']:.2f}% Make={r_s3_pm['make_acc']:.2f}% Body={r_s3_pm['body_acc']:.2f}%")
        print(f"  MMC   : Model={r_mmc_pm['model_top1_acc']:.2f}% Make={r_mmc_pm['make_acc']:.2f}%")

        # 2. Run 6 Improved External Test (43,620 across 7 sources)
        print("\n=== [2/6] Run 6 Improved External Test (43,620) ===")
        ext_df = pd.read_csv(MOBILENET_DIR / "run6" / "splits_1235models" / "test.csv")
        ext_items_r6, ext_items_mmc, ext_sources = [], [], []
        for rel, lbl, bx1, src in zip(ext_df["image_path"], ext_df["label"], ext_df["bbox_x1"], ext_df["source"]):
            abs_p = str(ext_root / str(rel).lstrip("/"))
            bot = 0.05 if int(bx1) < 0 else 0.0
            ext_items_r6.append((abs_p, int(lbl), 0.0, bot))
            ext_items_mmc.append((abs_p, int(lbl), 0.0, 0.0))
            ext_sources.append(str(src))

        r_s1_ext, _, _, _ = eval_mm_body_model(s1_onnx, ext_items_r6, "run6", makes, class_to_make, M_make, class_to_body, args.batch_size, args.num_workers, sources=ext_sources)
        r_s3_ext, yt_ext, p1_ext, mk_ext = eval_mm_body_model(s3_onnx, ext_items_r6, "run6", makes, class_to_make, M_make, class_to_body, args.batch_size, args.num_workers, sources=ext_sources)
        r_mmc_ext, _, _, _ = eval_mm_body_model(mmc_onnx, ext_items_mmc, "mmc", makes, class_to_make, M_make, class_to_body, args.batch_size, args.num_workers, sources=ext_sources)
        results["make_model_body"]["external_test_43k"] = {
            "run6_improved_stage1": r_s1_ext,
            "run6_improved_stage3": r_s3_ext,
            "mmc_mnv2_1235": r_mmc_ext,
        }
        _save()
        print(f"  Stage1: Model={r_s1_ext['model_top1_acc']:.2f}% Make={r_s1_ext['make_acc']:.2f}% Body={r_s1_ext['body_acc']:.2f}%")
        print(f"  Stage3: Model={r_s3_ext['model_top1_acc']:.2f}% Make={r_s3_ext['make_acc']:.2f}% Body={r_s3_ext['body_acc']:.2f}%")
        print(f"  MMC   : Model={r_mmc_ext['model_top1_acc']:.2f}% Make={r_mmc_ext['make_acc']:.2f}%")

        # Save classwise make & model CSVs on External Test
        idx_to_class = {v: k for k, v in lmap["class_to_idx"].items()}
        mk_true_ext = class_to_make[yt_ext]
        make_rows = []
        for mi, mname in enumerate(makes):
            m = mk_true_ext == mi
            if m.any():
                make_rows.append({"make": mname, "n": int(m.sum()), "make_acc": round(float((mk_ext[m] == mi).mean() * 100.0), 2), "model_top1": round(float((p1_ext[m] == yt_ext[m]).mean() * 100.0), 2)})
        pd.DataFrame(make_rows).sort_values("make_acc").to_csv(reports_dir / "classwise_make_acc_external.csv", index=False)

        cls_rows = []
        for ci in range(len(idx_to_class)):
            m = yt_ext == ci
            if m.any():
                cls_rows.append({"class_name": idx_to_class[ci], "n": int(m.sum()), "top1_acc": round(float((p1_ext[m] == ci).mean() * 100.0), 2)})
        pd.DataFrame(cls_rows).sort_values("top1_acc").to_csv(reports_dir / "classwise_model_acc_external.csv", index=False)

        # 3. MMC PlatesMania & External Test Splits
        print("\n=== [3/6] MMC_MNv2_1235 Test Splits (164,585 PM + 43,489 EXT) ===")
        mmc_df = pd.read_csv(mmc_dir / "splits" / "test.csv")
        for dom in ("platesmania", "external"):
            sub = mmc_df[mmc_df["domain"] == dom]
            top_p = 0.15 if dom == "platesmania" else 0.0
            bot_p = 0.05 if dom == "external" else 0.0
            it_r6 = [(str(p), int(lbl), top_p, bot_p) for p, lbl in zip(sub["image_path"], sub["model_label"])]
            it_mmc = [(str(p), int(lbl), 0.0, 0.0) for p, lbl in zip(sub["image_path"], sub["model_label"])]
            r_s3 = eval_mm_body_model(s3_onnx, it_r6, "run6", makes, class_to_make, M_make, class_to_body, args.batch_size, args.num_workers)[0]
            r_mm = eval_mm_body_model(mmc_onnx, it_mmc, "mmc", makes, class_to_make, M_make, class_to_body, args.batch_size, args.num_workers)[0]
            results["make_model_body"][f"mmc_{dom}_test"] = {"run6_improved_stage3": r_s3, "mmc_mnv2_1235": r_mm}
            _save()
            print(f"  MMC {dom:11s} -> Run6 Improved: Model={r_s3['model_top1_acc']:.2f}% Make={r_s3['make_acc']:.2f}% Body={r_s3['body_acc']:.2f}% | MMC: Model={r_mm['model_top1_acc']:.2f}% Make={r_mm['make_acc']:.2f}%")

    # 4. Color Benchmark A: CompCars CCTV Human GT (33,310)
    print("\n=== [4/6] CompCars CCTV Human GT (33,310) ===")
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
    results["color"]["compcars_cctv_gt"] = {
        "run6_improved_stage3": eval_color_model(s3_onnx, cc_items, "run6", args.batch_size, args.num_workers, s3_proj_13_to_10),
        "mmc_mnv2_1235": eval_color_model(mmc_onnx, cc_items, "mmc", args.batch_size, args.num_workers, proj_13_to_10),
    }
    _save()
    print("  CompCars:", {k: round(v["top1_acc"], 2) for k, v in results["color"]["compcars_cctv_gt"].items()})

    # 5. Color Benchmark B: vCorR Test (1,556)
    print("\n=== [5/6] vCorR Test (1,556) ===")
    cd_items = [(str(p), int(lbl), 0.0, 0.0) for p, lbl in _collect_colour_folder(Path(paths.COLOUR_DATASET_DIR) / "test")]
    results["color"]["vcorr_test"] = {
        "run6_improved_stage3": eval_color_model(s3_onnx, cd_items, "run6", args.batch_size, args.num_workers, s3_proj_13_to_10),
        "mmc_mnv2_1235": eval_color_model(mmc_onnx, cd_items, "mmc", args.batch_size, args.num_workers, proj_13_to_10),
    }
    _save()
    print("  vCorR:", {k: round(v["top1_acc"], 2) for k, v in results["color"]["vcorr_test"].items()})

    # 6. Color Benchmarks C & D: Qwen run3_letters & annotation_run2 (10k each)
    print("\n=== [6/6] Qwen run3_letters & annotation_run2 Test (10k each) ===")
    ann3 = pd.read_csv(MOBILENET_DIR / "run3_letters_annotations.csv", usecols=["split", "domain", "path", "color", "color_conf"])
    t3 = ann3[(ann3["split"] == "test") & (ann3["color_conf"] >= 0.75) & (ann3["color"].isin(QWEN13_TO_COLOR10))].sample(n=10000, random_state=42)
    q3_items = []
    for p, d, c in zip(t3["path"], t3["domain"], t3["color"]):
        base = pm_root if d == "platesmania" else ext_root
        q3_items.append((str(base / str(p).lstrip("/")), COLOR_10_TO_IDX[QWEN13_TO_COLOR10[c]], 0.15 if d == "platesmania" else 0.0, 0.05 if d == "external" else 0.0))
    results["color"]["qwen_run3_letters_test_10k"] = {
        "run6_improved_stage3": eval_color_model(s3_onnx, q3_items, "run6", args.batch_size, args.num_workers, s3_proj_13_to_10),
        "mmc_mnv2_1235": eval_color_model(mmc_onnx, q3_items, "mmc", args.batch_size, args.num_workers, proj_13_to_10),
    }

    ann2 = pd.read_csv(Path(paths.ANNOT_OUT_DIR) / "annotation_run2" / "annotations.csv", usecols=["split", "domain", "path", "color", "color_conf"])
    t2 = ann2[(ann2["split"] == "test") & (ann2["color_conf"] >= 0.75) & (ann2["color"].isin(QWEN13_TO_COLOR10))].sample(n=10000, random_state=42)
    q2_items = []
    for p, d, c in zip(t2["path"], t2["domain"], t2["color"]):
        p_str = str(p)
        if d == "platesmania":
            abs_p = str(pm_root / p_str.split("resized_512/", 1)[-1].lstrip("/"))
        else:
            fn = Path(p_str).name
            rel = p_str.split("external_resized_512/", 1)[-1].lstrip("/")
            abs_p = ext_file_map.get(fn, str(arch_ext_root / rel))
        if Path(abs_p).is_file():
            q2_items.append((abs_p, COLOR_10_TO_IDX[QWEN13_TO_COLOR10[c]], 0.15 if d == "platesmania" else 0.0, 0.05 if d == "external" else 0.0))
    results["color"]["qwen_run2_test_10k"] = {
        "run6_improved_stage3": eval_color_model(s3_onnx, q2_items, "run6", args.batch_size, args.num_workers, s3_proj_13_to_10),
        "mmc_mnv2_1235": eval_color_model(mmc_onnx, q2_items, "mmc", args.batch_size, args.num_workers, proj_13_to_10),
    }
    _save()
    print("  Qwen run3_letters:", {k: round(v["top1_acc"], 2) for k, v in results["color"]["qwen_run3_letters_test_10k"].items()})
    print("  Qwen run2        :", {k: round(v["top1_acc"], 2) for k, v in results["color"]["qwen_run2_test_10k"].items()})
    print(f"\n[DONE] Saved full evaluation results to {out_json}")


if __name__ == "__main__":
    main()
