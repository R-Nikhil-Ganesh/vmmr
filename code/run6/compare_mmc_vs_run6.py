#!/usr/bin/env python3
"""Unified apples-to-apples comparison: MMC_MNv2_1235 vs. Run 6 Stage 3.

Evaluates both ONNX models using each model's native preprocessing across:
  1. Run 6 PlatesMania test split (109,340 images)
  2. Run 6 External test split (5,205 images)
  3. MMC_MNv2_1235 PlatesMania test split (164,585 images)
  4. MMC_MNv2_1235 External test split (43,489 images)
  5. CompCars CCTV Human GT color benchmark (33,310 images)
  6. vCorR colour_dataset/test color benchmark (1,556 images)
  7. Qwen annotation_run2 test color benchmark (10,000 sample)

Outputs structured metrics (Model, Make, Color, Complementarity, Latency) to:
  code/run6/output_run6/stage3_multitask/reports/mmc_vs_run6_comparison.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision.io as io
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader, Dataset

SCRIPT_DIR = Path(__file__).resolve().parent
MOBILENET_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(MOBILENET_DIR))
sys.path.insert(0, str(MOBILENET_DIR / "run6" / "train"))

import paths
from train_mobilenet_v2_run6 import COLOR_10_LIST, COLOR_10_TO_IDX, QWEN13_TO_COLOR10, _collect_colour_folder

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def build_make_structure(class_to_idx: dict[str, int]):
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    makes = sorted({name.split("/")[0] for name in class_to_idx})
    make_to_idx = {m: i for i, m in enumerate(makes)}
    class_to_make = np.array([make_to_idx[idx_to_class[i].split("/")[0]] for i in range(len(class_to_idx))], dtype=np.int64)
    # Matrix [1235, 35] for fast probability marginalization: P(make) = P(model) @ M
    M = np.zeros((len(class_to_idx), len(makes)), dtype=np.float32)
    M[np.arange(len(class_to_idx)), class_to_make] = 1.0
    return makes, make_to_idx, class_to_make, M


def build_color_projection(idx_to_color_13: dict[str, str]) -> np.ndarray:
    M = np.zeros((len(idx_to_color_13), len(COLOR_10_LIST)), dtype=np.float32)
    for i_str, c13 in idx_to_color_13.items():
        i13 = int(i_str)
        c10 = QWEN13_TO_COLOR10[c13.strip().lower()]
        M[i13, COLOR_10_TO_IDX[c10]] = 1.0
    return M


class NativeEvalDataset(Dataset):
    """Loads images with a specified native preprocessing mode."""

    def __init__(self, items: list[tuple[str, int, float, float]], mode: str, img_size: int = 512):
        """
        items: list of (abs_path, label, crop_top_pct, crop_bottom_pct)
        mode: 'run6' (crop + antialiased bilinear) or 'mmc' (uncropped + bilinear)
        """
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
            return t_img.div_(255.0).numpy(), lbl
        except Exception:
            return np.zeros((3, self.img_size, self.img_size), dtype=np.float32), -1


def run_onnx_inference(
    onnx_path: Path,
    items: list[tuple[str, int, float, float]],
    mode: str,
    task: str,
    batch_size: int = 64,
    num_workers: int = 8,
    proj_13_to_10: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Runs ONNX inference and returns (y_true, y_pred_top1, y_pred_top5_or_probs).

    For task=='mm': returns (y_true, probs_top1, top5_hits, make_preds) — wait, returns dict or tuple:
    Actually returns (y_true, pred_top1, top5_hit_bool, extra_preds) where extra_preds is make_pred (for mm) or conf (for color).
    """
    sess = ort.InferenceSession(str(onnx_path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    out_names = [o.name for o in sess.get_outputs()]

    if task == "mm":
        target_out = "model_logits" if "model_logits" in out_names else "predictions"
    else:
        target_out = "color_logits" if "color_logits" in out_names else "color_predictions"

    ds = NativeEvalDataset(items, mode=mode)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=False)

    ys, probs_list = [], []
    for x_b, y_b in loader:
        y_np = y_b.numpy()
        valid = y_np >= 0
        if not valid.any():
            continue
        x_np = (x_b.numpy()[valid] - IMAGENET_MEAN) / IMAGENET_STD
        logits = sess.run([target_out], {inp_name: x_np})[0].astype(np.float32)
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        if task == "color" and probs.shape[1] == 13 and proj_13_to_10 is not None:
            probs = probs @ proj_13_to_10
        ys.append(y_np[valid])
        probs_list.append(probs)

    return np.concatenate(ys), np.concatenate(probs_list, axis=0)


def eval_mm_split(
    split_name: str,
    items_mmc: list[tuple[str, int, float, float]],
    items_run6: list[tuple[str, int, float, float]],
    mmc_onnx: Path,
    run6_onnx: Path,
    makes: list[str],
    class_to_make: np.ndarray,
    M_make: np.ndarray,
    batch_size: int,
    num_workers: int,
) -> dict:
    print(f"\n[MM Eval] {split_name} (N_mmc={len(items_mmc):,}, N_run6={len(items_run6):,})...")
    yt_m, probs_m = run_onnx_inference(mmc_onnx, items_mmc, mode="mmc", task="mm", batch_size=batch_size, num_workers=num_workers)
    yt_r, probs_r = run_onnx_inference(run6_onnx, items_run6, mode="run6", task="mm", batch_size=batch_size, num_workers=num_workers)

    def _summarize(yt: np.ndarray, probs: np.ndarray) -> dict:
        pred_top1 = probs.argmax(axis=1)
        top5 = np.argpartition(probs, -5, axis=1)[:, -5:]
        top5_acc = float(np.mean([yt[i] in top5[i] for i in range(len(yt))]) * 100.0)
        make_true = class_to_make[yt]
        make_probs = probs @ M_make
        make_pred = make_probs.argmax(axis=1)

        per_make_rep = classification_report(
            make_true, make_pred, labels=list(range(len(makes))), target_names=makes, output_dict=True, zero_division=0
        )
        per_make_model_acc = {}
        for mi, mname in enumerate(makes):
            mask = make_true == mi
            if mask.any():
                per_make_model_acc[mname] = {
                    "n": int(mask.sum()),
                    "model_top1": float((pred_top1[mask] == yt[mask]).mean() * 100.0),
                    "make_acc": float((make_pred[mask] == mi).mean() * 100.0),
                    "make_f1": float(per_make_rep[mname]["f1-score"] * 100.0),
                }

        return {
            "n": int(len(yt)),
            "model_top1_acc": float(accuracy_score(yt, pred_top1) * 100.0),
            "model_top5_acc": top5_acc,
            "model_macro_f1": float(f1_score(yt, pred_top1, average="macro", zero_division=0) * 100.0),
            "model_weighted_f1": float(f1_score(yt, pred_top1, average="weighted", zero_division=0) * 100.0),
            "make_acc": float(accuracy_score(make_true, make_pred) * 100.0),
            "make_macro_f1": float(f1_score(make_true, make_pred, average="macro", zero_division=0) * 100.0),
            "make_weighted_f1": float(f1_score(make_true, make_pred, average="weighted", zero_division=0) * 100.0),
            "mean_conf_correct": float(probs.max(axis=1)[pred_top1 == yt].mean() * 100.0) if (pred_top1 == yt).any() else 0.0,
            "mean_conf_error": float(probs.max(axis=1)[pred_top1 != yt].mean() * 100.0) if (pred_top1 != yt).any() else 0.0,
            "per_make": per_make_model_acc,
        }, pred_top1, make_pred

    res_m, pm_m, mk_m = _summarize(yt_m, probs_m)
    res_r, pm_r, mk_r = _summarize(yt_r, probs_r)

    comp = {}
    if len(yt_m) == len(yt_r) and np.array_equal(yt_m, yt_r):
        c_m = pm_m == yt_m
        c_r = pm_r == yt_r
        mk_true = class_to_make[yt_m]
        cm_m = mk_m == mk_true
        cm_r = mk_r == mk_true
        comp = {
            "n_aligned": int(len(yt_m)),
            "model_both_correct_pct": float((c_m & c_r).mean() * 100.0),
            "model_only_mmc_correct_pct": float((c_m & ~c_r).mean() * 100.0),
            "model_only_run6_correct_pct": float((~c_m & c_r).mean() * 100.0),
            "model_both_wrong_pct": float((~c_m & ~c_r).mean() * 100.0),
            "model_prediction_agreement_pct": float((pm_m == pm_r).mean() * 100.0),
            "make_both_correct_pct": float((cm_m & cm_r).mean() * 100.0),
            "make_only_mmc_correct_pct": float((cm_m & ~cm_r).mean() * 100.0),
            "make_only_run6_correct_pct": float((~cm_m & cm_r).mean() * 100.0),
            "make_both_wrong_pct": float((~cm_m & ~cm_r).mean() * 100.0),
        }

    print(
        f"  MMC : Model Top1={res_m['model_top1_acc']:.2f}% Top5={res_m['model_top5_acc']:.2f}% "
        f"Make={res_m['make_acc']:.2f}% (N={res_m['n']:,})"
    )
    print(
        f"  Run6: Model Top1={res_r['model_top1_acc']:.2f}% Top5={res_r['model_top5_acc']:.2f}% "
        f"Make={res_r['make_acc']:.2f}% (N={res_r['n']:,})"
    )
    return {"mmc_mnv2_1235": res_m, "run6_stage3": res_r, "complementarity": comp}


def eval_color_split(
    split_name: str,
    items: list[tuple[str, int, float, float]],
    mmc_onnx: Path,
    run6_onnx: Path,
    proj_13_to_10: np.ndarray,
    batch_size: int,
    num_workers: int,
) -> dict:
    print(f"\n[Color Eval] {split_name} (N={len(items):,})...")
    yt_m, probs_m = run_onnx_inference(
        mmc_onnx, items, mode="mmc", task="color", batch_size=batch_size, num_workers=num_workers, proj_13_to_10=proj_13_to_10
    )
    yt_r, probs_r = run_onnx_inference(
        run6_onnx, items, mode="run6", task="color", batch_size=batch_size, num_workers=num_workers
    )

    def _summarize(yt: np.ndarray, probs: np.ndarray) -> dict:
        yp = probs.argmax(axis=1)
        return {
            "n": int(len(yt)),
            "top1_acc": float(accuracy_score(yt, yp) * 100.0),
            "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0) * 100.0),
            "weighted_f1": float(f1_score(yt, yp, average="weighted", zero_division=0) * 100.0),
            "per_color": classification_report(
                yt, yp, labels=list(range(10)), target_names=COLOR_10_LIST, output_dict=True, zero_division=0
            ),
        }

    res_m = _summarize(yt_m, probs_m)
    res_r = _summarize(yt_r, probs_r)
    print(f"  MMC : Top1={res_m['top1_acc']:.2f}% MacroF1={res_m['macro_f1']:.2f}%")
    print(f"  Run6: Top1={res_r['top1_acc']:.2f}% MacroF1={res_r['macro_f1']:.2f}%")
    return {"mmc_mnv2_1235": res_m, "run6_stage3": res_r}


def benchmark_latency(onnx_path: Path) -> dict:
    sess = ort.InferenceSession(str(onnx_path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name
    res = {"file_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2), "outputs": [o.name for o in sess.get_outputs()]}
    for bs in (1, 64):
        x = np.random.randn(bs, 3, 512, 512).astype(np.float32)
        for _ in range(20):
            sess.run(None, {inp: x})
        iters = 100 if bs == 1 else 30
        t0 = time.perf_counter()
        for _ in range(iters):
            sess.run(None, {inp: x})
        ms_batch = (time.perf_counter() - t0) * 1000.0 / iters
        res[f"b{bs}_ms_per_batch"] = round(ms_batch, 3)
        res[f"b{bs}_ms_per_img"] = round(ms_batch / bs, 3)
        res[f"b{bs}_fps"] = round(1000.0 * bs / ms_batch, 1)
    return res


def main():
    parser = argparse.ArgumentParser(description="In-depth comparison: MMC_MNv2_1235 vs Run 6 Stage 3")
    parser.add_argument("--mmc-dir", default=str(Path(paths.ECON_ROOT) / "Models" / "MMC_MNv2_1235"))
    parser.add_argument("--run6-onnx", default=str(MOBILENET_DIR / "run6" / "output_run6" / "stage3_multitask" / "models" / "mobilenet_v2_best.onnx"))
    parser.add_argument("--out-json", default=str(MOBILENET_DIR / "run6" / "output_run6" / "stage3_multitask" / "reports" / "mmc_vs_run6_comparison.json"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--only", default="all", help="Comma-separated sections to run: all,pm,ext,color")
    args = parser.parse_args()

    sections = {s.strip().lower() for s in args.only.split(",")}
    run_all = "all" in sections

    mmc_dir = Path(args.mmc_dir)
    mmc_onnx = mmc_dir / "OUTPUTS" / "mmc_mnv2_1235.onnx"
    run6_onnx = Path(args.run6_onnx)

    mmc_lmap = json.loads((mmc_dir / "REPORTS" / "label_map_1235.json").read_text())
    run6_lmap = json.loads((MOBILENET_DIR / "label_map_1235.json").read_text())
    assert mmc_lmap["class_to_idx"] == run6_lmap["class_to_idx"], "1235-class label maps do not match!"

    makes, _, class_to_make, M_make = build_make_structure(run6_lmap["class_to_idx"])
    proj_13_to_10 = build_color_projection(mmc_lmap["idx_to_color"])

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        results = json.loads(out_path.read_text())
    else:
        results = {"models": {}, "make_model": {}, "color": {}}

    if not results["models"]:
        results["models"] = {
            "mmc_mnv2_1235": benchmark_latency(mmc_onnx),
            "run6_stage3": benchmark_latency(run6_onnx),
        }

    def _save():
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    pm_root = Path(paths.PM_IMG_DIR)
    ext_root = Path(paths.EXT_DATASETS_DIR)

    # 1. Run 6 PlatesMania test split (109,340)
    if run_all or "pm" in sections:
        pm_df = pd.read_csv(paths.PM_MANIFEST_CSV)
        pm_test = pm_df[pm_df["split"] == "test"].reset_index(drop=True)
        pm_items_r6, pm_items_mmc = [], []
        for rel, lbl in zip(pm_test["image_rel_path"], pm_test["label"]):
            rel_clean = str(rel).removeprefix("images/")
            p = str(pm_root / rel_clean)
            pm_items_r6.append((p, int(lbl), 0.15, 0.0))
            pm_items_mmc.append((p, int(lbl), 0.0, 0.0))
        results["make_model"]["run6_platesmania_test"] = eval_mm_split(
            "Run 6 PlatesMania Test", pm_items_mmc, pm_items_r6, mmc_onnx, run6_onnx, makes, class_to_make, M_make, args.batch_size, args.num_workers
        )
        _save()

    # 2. Run 6 External test split (5,205)
    if run_all or "ext" in sections:
        ext_df = pd.read_csv(MOBILENET_DIR / "run6" / "splits_1235models" / "test.csv")
        ext_items_r6, ext_items_mmc = [], []
        for p, lbl, bx1 in zip(ext_df["image_path"], ext_df["label"], ext_df["bbox_x1"]):
            rel = str(p).split("external_resized_512/", 1)[-1].lstrip("/")
            abs_p = str(ext_root / rel)
            bot = 0.05 if int(bx1) < 0 else 0.0
            ext_items_r6.append((abs_p, int(lbl), 0.0, bot))
            ext_items_mmc.append((abs_p, int(lbl), 0.0, 0.0))
        results["make_model"]["run6_external_test"] = eval_mm_split(
            "Run 6 External Test", ext_items_mmc, ext_items_r6, mmc_onnx, run6_onnx, makes, class_to_make, M_make, args.batch_size, args.num_workers
        )
        _save()

    # 3. MMC PlatesMania & External test splits (208,074 total)
    if run_all or "pm" in sections or "ext" in sections:
        mmc_df = pd.read_csv(mmc_dir / "splits" / "test.csv")
        for dom in ("platesmania", "external"):
            if not run_all and ((dom == "platesmania" and "pm" not in sections) or (dom == "external" and "ext" not in sections)):
                continue
            sub = mmc_df[mmc_df["domain"] == dom]
            items_mmc, items_r6 = [], []
            top_pct = 0.15 if dom == "platesmania" else 0.0
            bot_pct = 0.05 if dom == "external" else 0.0
            for p, lbl in zip(sub["image_path"], sub["model_label"]):
                items_mmc.append((str(p), int(lbl), 0.0, 0.0))
                items_r6.append((str(p), int(lbl), top_pct, bot_pct))
            results["make_model"][f"mmc_{dom}_test"] = eval_mm_split(
                f"MMC {dom.title()} Test", items_mmc, items_r6, mmc_onnx, run6_onnx, makes, class_to_make, M_make, args.batch_size, args.num_workers
            )
            _save()

    # 4. Color Benchmark A: CompCars CCTV Human GT (33,310)
    if run_all or "color" in sections:
        meta = pd.read_csv(ext_root / "external_metadata_51make.csv")
        cc = meta[meta["color_label"] >= 0]
        cc_items = []
        for p, lbl in zip(cc["image_path"], cc["color_label"]):
            rel = str(p).split("external_resized_512/", 1)[-1].lstrip("/")
            fp = ext_root / rel
            if fp.is_file():
                cc_items.append((str(fp), int(lbl), 0.0, 0.05))
        results["color"]["compcars_cctv_gt"] = eval_color_split(
            "CompCars CCTV Human GT", cc_items, mmc_onnx, run6_onnx, proj_13_to_10, args.batch_size, args.num_workers
        )
        _save()

        # 5. Color Benchmark B: vCorR colour_dataset/test (1,556)
        cd_raw = _collect_colour_folder(Path(paths.COLOUR_DATASET_DIR) / "test")
        cd_items = [(str(p), int(lbl), 0.0, 0.0) for p, lbl in cd_raw]
        results["color"]["vcorr_test"] = eval_color_split(
            "vCorR Test", cd_items, mmc_onnx, run6_onnx, proj_13_to_10, args.batch_size, args.num_workers
        )
        _save()

        # 6. Color Benchmark C: Qwen annotation_run2 test (10,000 sample)
        ann = pd.read_csv(Path(paths.ANNOT_OUT_DIR) / "annotation_run2" / "annotations.csv")
        ann_t = ann[(ann["split"] == "test") & (ann["color_conf"] >= 0.75) & (ann["color"].isin(QWEN13_TO_COLOR10))].copy()
        if len(ann_t) > 10000:
            ann_t = ann_t.sample(n=10000, random_state=42)
        q_items = []
        for p, d, c in zip(ann_t["path"], ann_t["domain"], ann_t["color"]):
            p_str = str(p)
            if "external_resized_512/" in p_str:
                rel = p_str.split("external_resized_512/", 1)[-1].lstrip("/")
                abs_p = str(ext_root / rel)
            elif "resized_512/" in p_str:
                rel = p_str.split("resized_512/", 1)[-1].lstrip("/")
                abs_p = str(pm_root / rel)
            else:
                rel = p_str.removeprefix("images/")
                abs_p = str((pm_root if d == "platesmania" else ext_root / "images") / rel)
            top = 0.15 if d == "platesmania" else 0.0
            bot = 0.05 if d == "external" else 0.0
            q_items.append((abs_p, COLOR_10_TO_IDX[QWEN13_TO_COLOR10[c]], top, bot))
        results["color"]["qwen_run2_test_10k"] = eval_color_split(
            "Qwen annotation_run2 Test (10k)", q_items, mmc_onnx, run6_onnx, proj_13_to_10, args.batch_size, args.num_workers
        )
        _save()

    print(f"\nSaved full comparison JSON to {out_path}")


if __name__ == "__main__":
    main()
