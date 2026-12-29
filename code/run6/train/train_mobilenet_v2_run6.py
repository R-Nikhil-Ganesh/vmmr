#!/usr/bin/env python3
"""
MobileNetV2 Run 6 — 1,235-Class Multi-Task Trainer (Make/Model + Body Type + Branched Color Tail)
==================================================================================================
Uses the exact same 1,235-class / 35-make split as Run 5 for apples-to-apples comparison,
supporting both:
  - Stage 1 (single-tail): 1,235-class Make/Model + 8-class Body Type -> 4-output ONNX
  - Stage 3 (double-branch, when `--color-tap-idx` or `--tap-layer-json` is set):
      Warm-starts from Stage 1, keeps the shared stem `features[0:k+1]` unlocked, and jointly
      trains `main_tail` (Make/Model + Body Type) and `color_tail` (10-class Color) -> 5-output ONNX.
"""

import argparse
import copy
import json
import os
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler
from tqdm import tqdm

CURRENT_DIR = Path(__file__).resolve().parent
RUN6_DIR = CURRENT_DIR.parent
ROOT_MOBILENET_DIR = RUN6_DIR.parent
if str(ROOT_MOBILENET_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_MOBILENET_DIR))

import paths
from annotations.body_type.class_wise.taxonomy import BODY_TYPE_TO_IDX, NUM_BODY_TYPES
from train_common import (
    IGNORE_INDEX,
    ColorFolderDataset,
    ExternalMergedDataset,
    ModelEMA,
    PlatesManiaDataset,
    TrainObjective,
    add_robustness_args,
    augment_batch,
    build_make_proj,
    build_param_groups,
    build_val_transform,
    create_vmmr_model,
    evaluate,
    evaluate_with_make,
    export_to_onnx,
    load_warm_start_weights,
    model_cfg_of,
    save_pt_checkpoint,
    save_run_config,
    set_train_mode,
)

COLOR_13_LIST = [
    "white", "black", "silver", "gray", "red", "blue", "green",
    "yellow", "orange", "brown", "beige", "gold", "other",
]
COLOR_13_TO_IDX = {c: i for i, c in enumerate(COLOR_13_LIST)}

FOLDER_TO_COLOR13 = {
    **{c: c for c in COLOR_13_LIST if c != "gray"},
    "grey": "gray", "tan": "beige", "pink": "red", "purple": "other",
}

COLOR_10_LIST = [
    "Black", "White", "Red", "Yellow", "Blue",
    "Green", "Purple", "Brown", "Champagne", "Silver/Grey",
]
COLOR_10_TO_IDX = {c: i for i, c in enumerate(COLOR_10_LIST)}

FOLDER_TO_COLOR10 = {
    "black": "Black", "white": "White", "red": "Red", "pink": "Red",
    "yellow": "Yellow", "orange": "Yellow", "blue": "Blue", "green": "Green",
    "purple": "Purple", "brown": "Brown", "beige": "Champagne", "gold": "Champagne",
    "tan": "Champagne", "silver": "Silver/Grey", "grey": "Silver/Grey",
}

QWEN13_TO_COLOR10 = {
    "black": "Black", "white": "White", "red": "Red", "yellow": "Yellow",
    "orange": "Yellow", "blue": "Blue", "green": "Green", "other": "Purple",
    "brown": "Brown", "beige": "Champagne", "gold": "Champagne",
    "silver": "Silver/Grey", "gray": "Silver/Grey",
}

LAYER_NAME_TO_IDX = {"L3": 3, "L6": 6, "L10": 10, "L13": 13, "L16": 16, "L17": 17}


def _norm_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _load_class_map(path: Path) -> dict[str, int]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {k: int(v) for k, v in raw.get("class_to_idx", raw).items()}


def _remap_split_df(df: pd.DataFrame, src_map: dict[str, int], dst_map: dict[str, int], tag: str) -> pd.DataFrame:
    if df.empty:
        return df
    src_idx_to_name = {v: k for k, v in src_map.items()}
    dst_norm = {_norm_name(k): v for k, v in dst_map.items()}
    lut = {si: dst_norm[_norm_name(name)] for si, name in src_idx_to_name.items() if _norm_name(name) in dst_norm}
    mapped = df["label"].map(lut)
    keep = mapped.notna()
    dropped = int((~keep).sum())
    if dropped > 0:
        print(f"[Remap] {tag}: kept {int(keep.sum()):,} rows, dropped {dropped:,} rows outside target taxonomy")
    out = df[keep].copy().reset_index(drop=True)
    out["label"] = mapped[keep].astype(int).to_numpy()
    return out


def _attach_qwen_colors(df: pd.DataFrame, qwen_lut: dict[str, int]) -> pd.DataFrame:
    if df.empty or not qwen_lut:
        df["color_label"] = IGNORE_INDEX
        return df
    col = "image_path" if "image_path" in df.columns else "image_rel_path"
    df = df.copy()
    df["color_label"] = [
        qwen_lut.get(str(p), qwen_lut.get(Path(str(p)).name, IGNORE_INDEX))
        for p in df[col].values
    ]
    return df


def _collect_colour_folder(split_dir: Path, color_classes: int = 10) -> list[tuple[Path, int]]:
    samples = []
    if not split_dir.is_dir():
        return samples
    folder_map = FOLDER_TO_COLOR13 if color_classes == 13 else FOLDER_TO_COLOR10
    c2i = COLOR_13_TO_IDX if color_classes == 13 else COLOR_10_TO_IDX
    for folder in sorted(split_dir.iterdir()):
        if not folder.is_dir():
            continue
        canon = folder_map.get(folder.name.lower())
        if canon is None:
            continue
        lbl = c2i[canon]
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
                samples.append((p, lbl))
    return samples


@torch.no_grad()
def _eval_color(model: nn.Module, loader: DataLoader, tf, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    use_amp = device.type == "cuda"
    for imgs, _, c_labels in loader:
        imgs = tf(imgs.to(device, non_blocking=True))
        c_labels = c_labels.to(device, non_blocking=True)
        valid = c_labels != IGNORE_INDEX
        if not bool(valid.any()):
            continue
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            _, color_logits = model._forward_features(imgs)
        loss = nn.functional.cross_entropy(color_logits.float(), c_labels, ignore_index=IGNORE_INDEX, reduction="sum")
        total_loss += float(loss.item())
        correct += int(((color_logits.argmax(1) == c_labels) & valid).sum().item())
        total += int(valid.sum().item())
    return (total_loss / max(1, total), correct / max(1, total))


def parse_args():
    parser = argparse.ArgumentParser(description="Train Run 6 MobileNetV2 (1,235 classes + Body Type + optional Branched Color Tail).")
    parser.add_argument("--pm-csv-path", default=paths.PM_MANIFEST_CSV)
    parser.add_argument("--pm-img-dir", default=paths.PM_IMG_DIR)
    parser.add_argument("--pm-label-map-path", default=paths.PM_LABEL_MAP)
    parser.add_argument("--ext-splits-dir", default=str(RUN6_DIR / "splits_1235models"))
    parser.add_argument("--extra-splits-dir", default="", help="Optional extra folder splits (empty = exact 1,235 Run 5 split)")
    parser.add_argument("--label-map-path", default=str(ROOT_MOBILENET_DIR / "run5" / "output_run5" / "models" / "label_map.json"))
    parser.add_argument("--body-type-map", default=str(ROOT_MOBILENET_DIR / "annotations" / "body_type" / "class_wise" / "data" / "body_type_map_1235.json"))
    parser.add_argument("--output-dir", default=str(RUN6_DIR / "output_run6" / "stage1_mm"))
    parser.add_argument("--ext-fraction", type=float, default=0.2)
    parser.add_argument("--pm-crop-top-pct", type=float, default=0.15)
    parser.add_argument("--ext-crop-bottom-pct", type=float, default=0.05)
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--backbone-lr", type=float, default=5e-5)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--unfreeze-layers", type=int, default=19)
    parser.add_argument("--layer-lr-decay", type=float, default=0.85)
    parser.add_argument("--freeze-bn-blocks", type=int, default=0)
    parser.add_argument("--pool", choices=["gap", "gap_gmp", "gem"], default="gem")
    parser.add_argument("--make-gating", choices=["none", "scalar", "per_class"], default="per_class")
    parser.add_argument("--make-head-weight", type=float, default=0.3)
    parser.add_argument("--body-loss-weight", type=float, default=0.3)
    parser.add_argument("--color-tap-idx", type=int, default=None, help="Backbone block index k to fork color_tail (e.g. 10 or 13)")
    parser.add_argument("--tap-layer-json", default=None, help="JSON from layer_probe.py --out-best-layer-json")
    parser.add_argument("--color-loss-weight", type=float, default=0.5)
    parser.add_argument("--color-classes", type=int, choices=[10, 13], default=13)
    parser.add_argument("--no-color-jitter", action="store_true", help="Disable brightness/contrast/saturation jitter")
    parser.add_argument("--annotations", default=str(Path(paths.ANNOT_OUT_DIR) / "annotation_run3_updated" / "annotations.csv"))
    parser.add_argument("--colour-dataset", default=paths.COLOUR_DATASET_DIR)
    parser.add_argument("--warm-start-pt", default=str(Path(paths.ANNOT_OUT_DIR) / "run5" / "output_run5" / "models" / "mobilenet_v2_best.pt"))
    parser.add_argument("--warm-start-label-map", default=str(ROOT_MOBILENET_DIR / "run5" / "output_run5" / "models" / "label_map.json"))
    parser.add_argument("--resume", default=None, help="Path to last_checkpoint.pt for exact mid-run resume")
    parser.add_argument("--resume-auto", action="store_true", help="Auto-resume from output_dir/models/last_checkpoint.pt if present")
    parser.add_argument("--kd-ls-matrix", default=None)
    parser.add_argument("--kd-ls-alpha", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-pt", action="store_true")
    parser.add_argument("--max-steps-per-epoch", type=int, default=0)
    parser.add_argument("--no-pm", action="store_true")
    add_robustness_args(parser)
    return parser.parse_args()


def make_loader(ds, batch_size, num_workers, **kw):
    return DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        prefetch_factor=4 if num_workers > 0 else None,
        **kw,
    )


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    color_tap_idx = args.color_tap_idx
    if color_tap_idx is None and args.tap_layer_json and Path(args.tap_layer_json).exists():
        with open(args.tap_layer_json, "r", encoding="utf-8") as f:
            lid = json.load(f)["layer_id"]
        color_tap_idx = LAYER_NAME_TO_IDX[lid]
        print(f"[ColorBranch] Loaded tap layer {lid} -> color_tap_idx={color_tap_idx}")

    use_color = color_tap_idx is not None
    output_dir = Path(args.output_dir)
    models_dir, plots_dir, reports_dir = output_dir / "models", output_dir / "plots", output_dir / "reports"
    for d in (models_dir, plots_dir, reports_dir):
        d.mkdir(parents=True, exist_ok=True)
    save_run_config(output_dir, args, "run6/train/train_mobilenet_v2_run6.py")

    class_to_idx = _load_class_map(Path(args.label_map_path))
    num_classes = len(class_to_idx)
    lm_out = {
        "class_to_idx": class_to_idx,
        "idx_to_class": {str(v): k for k, v in class_to_idx.items()},
        "num_classes": num_classes,
    }
    color_list = COLOR_13_LIST if args.color_classes == 13 else COLOR_10_LIST
    color_to_idx = COLOR_13_TO_IDX if args.color_classes == 13 else COLOR_10_TO_IDX
    if use_color:
        lm_out["color_to_idx"] = color_to_idx
        lm_out["idx_to_color"] = {str(v): k for k, v in color_to_idx.items()}
        lm_out["num_color_classes"] = len(color_list)
    with open(models_dir / "label_map.json", "w", encoding="utf-8") as f:
        json.dump(lm_out, f, indent=2, ensure_ascii=False)

    with open(args.body_type_map, "r", encoding="utf-8") as f:
        cls_to_bt = json.load(f)["class_to_body_type"]
    class_to_body = torch.full((num_classes,), IGNORE_INDEX, dtype=torch.long)
    for cls_name, idx in class_to_idx.items():
        bt_name = cls_to_bt.get(cls_name)
        if bt_name in BODY_TYPE_TO_IDX:
            class_to_body[idx] = BODY_TYPE_TO_IDX[bt_name]

    qwen_lut = {}
    if use_color and args.annotations and Path(args.annotations).exists():
        ann = pd.read_csv(args.annotations)
        if args.color_classes == 13:
            ann = ann[ann["color"].isin(COLOR_13_TO_IDX) & (ann["color_conf"] >= 0.75)]
            mapped_colors = ann["color"]
        else:
            ann = ann[ann["color"].isin(QWEN13_TO_COLOR10) & (ann["color_conf"] >= 0.75)]
            mapped_colors = ann["color"].map(QWEN13_TO_COLOR10)
        for p, c in zip(ann["path"].astype(str), mapped_colors):
            ci = color_to_idx[c]
            qwen_lut[p] = ci
            qwen_lut[Path(p).name] = ci
        print(f"[ColorBranch] Loaded {len(ann):,} Qwen {args.color_classes}-class color annotations")

    if args.no_pm:
        pm = {s: pd.DataFrame(columns=["image_path", "label", "color_label"]) for s in ("train", "val", "test")}
    else:
        pm_src_map = _load_class_map(Path(args.pm_label_map_path))
        df = pd.read_csv(args.pm_csv_path)
        pm = {
            s: _attach_qwen_colors(
                _remap_split_df(df[df["split"] == s].reset_index(drop=True), pm_src_map, class_to_idx, f"PM/{s}"),
                qwen_lut,
            )
            for s in ("train", "val", "test")
        }

    ext_dir = Path(args.ext_splits_dir)
    ext_src_map = _load_class_map(ext_dir / "label_map.json")
    ex = {
        s: _attach_qwen_colors(
            _remap_split_df(pd.read_csv(ext_dir / f"{s}.csv"), ext_src_map, class_to_idx, f"EXT/{s}"),
            qwen_lut,
        )
        for s in ("train", "val", "test")
    }
    if args.extra_splits_dir and Path(args.extra_splits_dir).is_dir():
        extra_dir = Path(args.extra_splits_dir)
        extra_src_map = _load_class_map(extra_dir / "label_map.json")
        for s in ("train", "val", "test"):
            extra_csv = extra_dir / f"{s}.csv"
            if extra_csv.exists():
                extra_df = _attach_qwen_colors(
                    _remap_split_df(pd.read_csv(extra_csv), extra_src_map, class_to_idx, f"EXTRA/{s}"),
                    qwen_lut,
                )
                ex[s] = pd.concat([ex[s], extra_df], ignore_index=True)

    train_cov = set(pm["train"]["label"].unique()) | set(ex["train"]["label"].unique())
    print(f"[Data] PlatesMania train/val/test: {len(pm['train']):,}/{len(pm['val']):,}/{len(pm['test']):,}")
    print(f"[Data] External    train/val/test: {len(ex['train']):,}/{len(ex['val']):,}/{len(ex['test']):,}")
    print(f"[Coverage] Train classes covered: {len(train_cov)}/{num_classes}")

    def pm_ds(split, jitter=0.0):
        return PlatesManiaDataset(pm[split], Path(args.pm_img_dir), args.img_size, args.pm_crop_top_pct, 0.0,
                                  crop_jitter=jitter, return_color=use_color)

    def ex_ds(split, jitter=0.0):
        return ExternalMergedDataset(ex[split], args.img_size, args.ext_crop_bottom_pct, crop_jitter=jitter,
                                     return_color=use_color)

    cd_train = _collect_colour_folder(Path(args.colour_dataset) / "train", args.color_classes) if use_color else []
    cd_val = _collect_colour_folder(Path(args.colour_dataset) / "val", args.color_classes) if use_color else []

    n_pm, n_ex, n_cd = len(pm["train"]), len(ex["train"]), len(cd_train)
    if args.no_pm:
        datasets = [ex_ds("train", args.crop_jitter)]
        if n_cd > 0:
            datasets.append(ColorFolderDataset(cd_train, args.img_size))
        train_ds = ConcatDataset(datasets) if len(datasets) > 1 else datasets[0]
        train_loader = make_loader(train_ds, args.batch_size, args.num_workers, shuffle=True, drop_last=True)
    else:
        datasets = [pm_ds("train", args.crop_jitter), ex_ds("train", args.crop_jitter)]
        if n_cd > 0:
            datasets.append(ColorFolderDataset(cd_train, args.img_size))
        train_ds = ConcatDataset(datasets)
        if args.ext_fraction > 0 and n_ex > 0:
            cd_frac = 0.05 if n_cd > 0 else 0.0
            pm_frac = 1.0 - args.ext_fraction - cd_frac
            w_parts = [np.full(n_pm, pm_frac / n_pm), np.full(n_ex, args.ext_fraction / n_ex)]
            if n_cd > 0:
                w_parts.append(np.full(n_cd, cd_frac / n_cd))
            sampler = WeightedRandomSampler(torch.from_numpy(np.concatenate(w_parts)), num_samples=n_pm, replacement=True)
            train_loader = make_loader(train_ds, args.batch_size, args.num_workers, sampler=sampler, drop_last=True)
        else:
            train_loader = make_loader(train_ds, args.batch_size, args.num_workers, shuffle=True, drop_last=True)

    domains = ["ext"] if args.no_pm else ["pm", "ext"]
    ds_fn = {"pm": pm_ds, "ext": ex_ds}
    val_loaders = {k: make_loader(ds_fn[k]("val"), args.eval_batch_size, args.num_workers, shuffle=False) for k in domains}
    test_loaders = {k: make_loader(ds_fn[k]("test"), args.eval_batch_size, args.num_workers, shuffle=False) for k in domains}
    color_val_loader = make_loader(ColorFolderDataset(cd_val, args.img_size), args.eval_batch_size, args.num_workers, shuffle=False) if n_cd > 0 and cd_val else None

    val_tf = build_val_transform()
    torch.backends.cudnn.benchmark = True
    model = create_vmmr_model(
        num_classes,
        args.dropout,
        args.unfreeze_layers,
        args.pool,
        args.make_gating,
        class_to_idx,
        body_head=True,
        num_body_types=NUM_BODY_TYPES,
        color_tap_idx=color_tap_idx,
        num_colors=len(color_list),
    ).to(device)

    param_groups = build_param_groups(model, args.backbone_lr, args.lr, args.layer_lr_decay)
    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4, fused=(device.type == "cuda"))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    kd_matrix = np.load(args.kd_ls_matrix) if args.kd_ls_matrix and Path(args.kd_ls_matrix).exists() else None
    train_objective = TrainObjective(
        class_to_idx,
        args.label_smoothing,
        args.make_loss_weight,
        device,
        kd_ls_matrix=kd_matrix,
        kd_ls_alpha=args.kd_ls_alpha,
        body_loss_weight=args.body_loss_weight,
        class_to_body=class_to_body,
        color_loss_weight=(args.color_loss_weight if use_color else 0.0),
    )
    class_to_make = model.make_proj.argmax(1) if args.make_gating != "none" else None
    make_proj = build_make_proj(class_to_idx)
    model_cfg = model_cfg_of(model, args.img_size, args.dropout, args.unfreeze_layers)
    ema = ModelEMA(model, args.ema_decay) if args.ema_decay > 0 else None
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch, best_val, best_state, history = 0, float("inf"), None, []
    last_ckpt_path = models_dir / "last_checkpoint.pt"
    resume_path = Path(args.resume) if args.resume else (last_ckpt_path if args.resume_auto and last_ckpt_path.is_file() else None)
    if resume_path is not None and resume_path.is_file():
        ck = torch.load(str(resume_path), map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        if ema is not None and ck.get("ema_state_dict") is not None:
            ema.module.load_state_dict(ck["ema_state_dict"])
            ema.updates = int(ck.get("ema_updates", 0))
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        scheduler.load_state_dict(ck["scheduler_state_dict"])
        if ck.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ck["scaler_state_dict"])
        start_epoch = int(ck["epoch"]) + 1
        best_val = float(ck.get("best_val", float("inf")))
        history = list(ck.get("history", []))
        print(f"[Resume] Loaded {resume_path} -> resuming at epoch {start_epoch + 1}/{args.epochs} (best_val={best_val:.4f})")
    elif args.warm_start_pt and Path(args.warm_start_pt).exists():
        src_map = _load_class_map(Path(args.warm_start_label_map)) if args.warm_start_label_map and Path(args.warm_start_label_map).exists() else None
        load_warm_start_weights(model, Path(args.warm_start_pt), src_map, class_to_idx)

    best_onnx_path = models_dir / "mobilenet_v2_best.onnx"
    eval_model = ema.module if ema is not None else model

    for epoch in range(start_epoch, args.epochs):
        set_train_mode(model, args.unfreeze_layers, args.freeze_bn_blocks)
        run_loss, correct, total = 0.0, 0, 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}")
        for step, batch in enumerate(pbar):
            if args.max_steps_per_epoch and step >= args.max_steps_per_epoch:
                break
            if use_color:
                imgs, labels, color_labels = batch
                color_labels = color_labels.to(device, non_blocking=True)
            else:
                imgs, labels = batch
                color_labels = None
            imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            valid = labels != IGNORE_INDEX
            n_valid = int(valid.sum().item())
            has_color = color_labels is not None and bool((color_labels != IGNORE_INDEX).any())
            if n_valid == 0 and not has_color:
                continue
            imgs = augment_batch(imgs, args.aug_strength, color_safe=use_color,
                                 color_jitter=not args.no_color_jitter)
            optimizer.zero_grad()
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                if use_color:
                    outputs, make_logits, body_logits, color_logits = model.forward_train(imgs)
                else:
                    outputs, make_logits, body_logits = model.forward_train(imgs)
                    color_logits = None
                loss = train_objective(outputs, labels, body_logits=body_logits,
                                       color_logits=color_logits, color_labels=color_labels)
                if class_to_make is not None and make_logits is not None and n_valid > 0:
                    make_y = torch.where(valid, class_to_make[labels.clamp_min(0)], torch.full_like(labels, IGNORE_INDEX))
                    loss = loss + args.make_head_weight * nn.functional.cross_entropy(
                        make_logits.float(), make_y, ignore_index=IGNORE_INDEX
                    )
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if ema is not None:
                ema.update(model)
            bs_count = max(1, n_valid if n_valid > 0 else int((color_labels != IGNORE_INDEX).sum().item()))
            run_loss += loss.item() * bs_count
            correct += ((outputs.argmax(1) == labels) & valid).sum().item()
            total += n_valid
            pbar.set_postfix({"loss": f"{loss.item():.4f}", "acc": f"{correct / max(1, total):.2%}"})
        scheduler.step()

        eval_model = ema.module if ema is not None else model
        # Unwrap 3-tuple (img, label, color_label) for evaluate() if use_color
        def _mm_eval(loader):
            if not use_color:
                return evaluate(eval_model, loader, val_tf, criterion, device)
            eval_model.eval()
            tl, cor, tot = 0.0, 0, 0
            with torch.no_grad():
                for b_imgs, b_lbls, _ in loader:
                    b_imgs = val_tf(b_imgs.to(device, non_blocking=True))
                    b_lbls = b_lbls.to(device, non_blocking=True)
                    v = b_lbls != IGNORE_INDEX
                    if not bool(v.any()):
                        continue
                    with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                        out = eval_model(b_imgs)
                    tl += float(criterion(out.float(), b_lbls).item()) * int(v.sum().item())
                    cor += int(((out.argmax(1) == b_lbls) & v).sum().item())
                    tot += int(v.sum().item())
            return tl / max(1, tot), cor / max(1, tot)

        vl_pm, va_pm = (float("nan"), float("nan")) if args.no_pm else _mm_eval(val_loaders["pm"])
        vl_ex, va_ex = _mm_eval(val_loaders["ext"])
        val_loss = vl_ex if args.no_pm else (vl_pm + vl_ex) / 2
        c_msg = ""
        vl_col, va_col = float("nan"), float("nan")
        if color_val_loader is not None:
            vl_col, va_col = _eval_color(eval_model, color_val_loader, val_tf, device)
            c_msg = f" | Val Color {vl_col:.4f}/{va_col:.2%}"
        print(
            f"\n[Epoch {epoch + 1:02d}] Train Loss {run_loss / max(1, total):.4f} Acc {correct / max(1, total):.2%} || "
            f"Val PM {vl_pm:.4f}/{va_pm:.2%} | Val EXT {vl_ex:.4f}/{va_ex:.2%}{c_msg} | mean loss {val_loss:.4f}"
        )
        history.append({
            "epoch": epoch + 1,
            "train_loss": run_loss / max(1, total),
            "train_acc": correct / max(1, total),
            "val_loss_pm": vl_pm,
            "val_acc_pm": va_pm,
            "val_loss_ext": vl_ex,
            "val_acc_ext": va_ex,
            "val_loss_color": vl_col,
            "val_acc_color": va_col,
            "val_loss": val_loss,
        })
        if val_loss < best_val:
            best_val = val_loss
            print(f"[*] New best mean validation loss {best_val:.4f}. Exporting ONNX to {best_onnx_path}")
            export_to_onnx(eval_model, num_classes, args.img_size, best_onnx_path)
            best_state = copy.deepcopy(eval_model.state_dict())
            if args.save_pt:
                save_pt_checkpoint(eval_model, models_dir / "mobilenet_v2_best.pt", model_cfg)

        pd.DataFrame(history).to_csv(reports_dir / "training_history.csv", index=False)
        tmp_ckpt = models_dir / "last_checkpoint.pt.tmp"
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "ema_state_dict": (ema.module.state_dict() if ema is not None else None),
            "ema_updates": (ema.updates if ema is not None else 0),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_val": best_val,
            "history": history,
        }, str(tmp_ckpt))
        os.replace(tmp_ckpt, last_ckpt_path)

    best_pt_path = models_dir / "mobilenet_v2_best.pt"
    if best_state is not None:
        eval_model.load_state_dict(best_state)
    elif best_pt_path.is_file():
        ck_best = torch.load(str(best_pt_path), map_location=device, weights_only=False)
        eval_model.load_state_dict(ck_best["state_dict"])

    if best_val < float("inf"):
        metrics = {"best_val_loss_mean": best_val}
        if not use_color:
            for key, name in [("pm", "platesmania"), ("ext", "external")]:
                if key not in test_loaders:
                    continue
                tl, ta, tm = evaluate_with_make(eval_model, test_loaders[key], val_tf, criterion, device, make_proj)
                metrics[f"test_loss_{name}"], metrics[f"test_acc_{name}"] = tl, ta
                if tm is not None:
                    metrics[f"test_make_acc_{name}"] = tm
                print(f"[Test {name}] Loss {tl:.4f} | Acc {ta:.2%}" + (f" | Make acc {tm:.2%}" if tm is not None else ""))
        with open(reports_dir / "test_metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

    hist = pd.DataFrame(history)
    hist.to_csv(reports_dir / "training_history.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    ax[0].plot(hist["epoch"], hist["train_acc"], "o-", label="Train")
    ax[0].plot(hist["epoch"], hist["val_acc_pm"], "s--", label="Val PlatesMania")
    ax[0].plot(hist["epoch"], hist["val_acc_ext"], "^--", label="Val External")
    ax[0].set_title("Accuracy"); ax[0].set_xlabel("Epoch"); ax[0].grid(True, ls="--", alpha=0.5); ax[0].legend()
    ax[1].plot(hist["epoch"], hist["train_loss"], "o-", label="Train")
    ax[1].plot(hist["epoch"], hist["val_loss_pm"], "s--", label="Val PlatesMania")
    ax[1].plot(hist["epoch"], hist["val_loss_ext"], "^--", label="Val External")
    ax[1].set_title("Loss"); ax[1].set_xlabel("Epoch"); ax[1].grid(True, ls="--", alpha=0.5); ax[1].legend()
    plt.tight_layout()
    plt.savefig(str(plots_dir / "training_curves.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
