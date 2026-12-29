#!/usr/bin/env python3
"""
Run 7 Single-Stage Joint Trainer (`train_mobilenet_v2_run7.py`).

Trains Make/Model (1,235), Make (35), Per-Image Body Type (9), and Color (13)
jointly in a single stage on `unified_dataset_1235.csv` (+ optional vCorR `colour_dataset`),
warm-started from Run 6 Stage 3 (`mobilenet_v2_best.pt`) with `L13` `color_tail` fork,
epoch speedups (`--channels-last`, zero-sync loss, GPU metric accumulation), and
composite validation checkpoint selection.
"""

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
RUN7_DIR = SCRIPT_DIR.parent
MOBILENET_DIR = RUN7_DIR.parent
if str(MOBILENET_DIR) not in sys.path:
    sys.path.insert(0, str(MOBILENET_DIR))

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
    build_param_groups,
    build_val_transform,
    create_vmmr_model,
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
    "white": "white", "black": "black", "silver": "silver", "grey": "gray",
    "red": "red", "pink": "red", "blue": "blue", "green": "green",
    "yellow": "yellow", "orange": "orange", "brown": "brown",
    "beige": "beige", "tan": "beige", "gold": "gold", "purple": "other",
}


class Color4TupleDataset(Dataset):
    def __init__(self, samples: list, img_size: int = 512):
        self.base = ColorFolderDataset(samples, img_size)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx: int):
        img, lbl, c_lbl = self.base[idx]
        return img, lbl, IGNORE_INDEX, c_lbl


def collect_vcorr(split_dir: Path) -> list[tuple[Path, int]]:
    if not split_dir.is_dir():
        return []
    out = []
    for d in sorted(split_dir.iterdir()):
        if not d.is_dir():
            continue
        c13 = FOLDER_TO_COLOR13.get(d.name.lower())
        if c13 is None:
            continue
        ci = COLOR_13_TO_IDX[c13]
        for p in sorted(d.iterdir()):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                out.append((p, ci))
    return out


def make_loader(ds, batch_size: int, num_workers: int, persistent: bool = False, **kw):
    return DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(persistent and num_workers > 0),
        prefetch_factor=2 if num_workers > 0 else None,
        **kw,
    )


def prepare_unified(csv_path: Path, class_to_idx: dict, min_conf: float = 0.75):
    df = pd.read_csv(
        csv_path,
        usecols=["domain", "split", "path", "class_name", "color", "color_conf", "body_type", "body_conf"],
        low_memory=False,
    )
    df["label"] = df["class_name"].map(class_to_idx).fillna(IGNORE_INDEX).astype(np.int64)
    cc = pd.to_numeric(df["color_conf"], errors="coerce").fillna(-1.0)
    bc = pd.to_numeric(df["body_conf"], errors="coerce").fillna(-1.0)
    df["color_label"] = np.where(
        (cc >= min_conf) & df["color"].isin(COLOR_13_TO_IDX),
        df["color"].map(COLOR_13_TO_IDX).fillna(IGNORE_INDEX),
        IGNORE_INDEX,
    ).astype(np.int64)
    df["body_label"] = np.where(
        (bc >= min_conf) & df["body_type"].isin(BODY_TYPE_TO_IDX),
        df["body_type"].map(BODY_TYPE_TO_IDX).fillna(IGNORE_INDEX),
        IGNORE_INDEX,
    ).astype(np.int64)

    pm_df = df[df["domain"] == "platesmania"].rename(columns={"path": "image_rel_path"})
    ex_df = df[df["domain"] == "external"].rename(columns={"path": "image_path"})
    pm = {s: pm_df[pm_df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    ex = {s: ex_df[ex_df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    return pm, ex


@torch.inference_mode()
def eval_domain_joint(model, loader: DataLoader, tf, device: torch.device, max_samples: int = 0):
    model.eval()
    mm_loss, mm_cor, mm_tot = 0.0, 0, 0
    bt_loss, bt_cor, bt_tot = 0.0, 0, 0
    cl_loss, cl_cor, cl_tot = 0.0, 0, 0
    seen = 0
    use_amp = device.type == "cuda"
    for imgs, lbls, blbls, clbls in loader:
        imgs = tf(imgs.to(device, non_blocking=True))
        lbls = lbls.to(device, non_blocking=True)
        blbls = blbls.to(device, non_blocking=True)
        clbls = clbls.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            mm_out, _, bt_out, cl_out = model.forward_train(imgs)

        vm = lbls != IGNORE_INDEX
        if bool(vm.any()):
            nm = int(vm.sum().item())
            mm_loss += float(F.cross_entropy(mm_out.float(), lbls, ignore_index=IGNORE_INDEX, reduction="sum").item())
            mm_cor += int(((mm_out.argmax(1) == lbls) & vm).sum().item())
            mm_tot += nm
        vb = blbls != IGNORE_INDEX
        if bool(vb.any()):
            nb = int(vb.sum().item())
            bt_loss += float(F.cross_entropy(bt_out.float(), blbls, ignore_index=IGNORE_INDEX, reduction="sum").item())
            bt_cor += int(((bt_out.argmax(1) == blbls) & vb).sum().item())
            bt_tot += nb
        vc = clbls != IGNORE_INDEX
        if bool(vc.any()):
            nc = int(vc.sum().item())
            cl_loss += float(F.cross_entropy(cl_out.float(), clbls, ignore_index=IGNORE_INDEX, reduction="sum").item())
            cl_cor += int(((cl_out.argmax(1) == clbls) & vc).sum().item())
            cl_tot += nc

        seen += len(imgs)
        if max_samples > 0 and seen >= max_samples:
            break
    return {
        "mm_loss": mm_loss / max(1, mm_tot), "mm_acc": mm_cor / max(1, mm_tot),
        "bt_loss": bt_loss / max(1, bt_tot), "bt_acc": bt_cor / max(1, bt_tot),
        "cl_loss": cl_loss / max(1, cl_tot), "cl_acc": cl_cor / max(1, cl_tot),
    }


@torch.inference_mode()
def eval_vcorr(model, loader: DataLoader, tf, device: torch.device):
    model.eval()
    loss_sum, cor, tot = 0.0, 0, 0
    for imgs, _, clbls in loader:
        imgs = tf(imgs.to(device, non_blocking=True))
        clbls = clbls.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            _, cl_out = model._forward_features(imgs)
        loss_sum += float(F.cross_entropy(cl_out.float(), clbls, ignore_index=IGNORE_INDEX, reduction="sum").item())
        cor += int((cl_out.argmax(1) == clbls).sum().item())
        tot += len(clbls)
    return loss_sum / max(1, tot), cor / max(1, tot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unified-csv", default=str(Path(paths.ANNOT_OUT_DIR) / "unified_dataset_1235" / "unified_dataset_1235.csv"))
    ap.add_argument("--warm-start-pt", default=str(MOBILENET_DIR / "run6" / "output_run6" / "stage3_multitask" / "models" / "mobilenet_v2_best.pt"))
    ap.add_argument("--label-map-path", default=str(MOBILENET_DIR / "run6" / "output_run6" / "stage3_multitask" / "models" / "label_map.json"))
    ap.add_argument("--colour-dataset", default=paths.COLOUR_DATASET_DIR)
    ap.add_argument("--output-dir", default=str(RUN7_DIR / "trials" / "t3_joint"))
    ap.add_argument("--body-tap-idx", type=int, default=None)
    ap.add_argument("--body-pool", choices=["gap", "gem"], default="gap")
    ap.add_argument("--pm-crop-top-pct", type=float, default=0.0)
    ap.add_argument("--ext-crop-bottom-pct", type=float, default=0.0)
    ap.add_argument("--ext-fraction", type=float, default=0.2)
    ap.add_argument("--cd-frac", type=float, default=0.05)
    ap.add_argument("--make-head-weight", type=float, default=0.3)
    ap.add_argument("--body-loss-weight", type=float, default=0.35)
    ap.add_argument("--color-loss-weight", type=float, default=0.5)
    ap.add_argument("--backbone-lr", type=float, default=2e-5)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--layer-lr-decay", type=float, default=0.85)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-steps-per-epoch", type=int, default=0)
    ap.add_argument("--max-val-samples", type=int, default=25000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--eval-batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--channels-last", action="store_true")
    ap.add_argument("--log-interval", type=int, default=100)
    ap.add_argument("--no-color-jitter", action="store_true", default=True)
    ap.add_argument("--seed", type=int, default=42)
    add_robustness_args(ap)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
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

    out_dir = Path(args.output_dir)
    models_dir, reports_dir = out_dir / "models", out_dir / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    save_run_config(out_dir, args, "run7/train/train_mobilenet_v2_run7.py")

    lmap = json.loads(Path(args.label_map_path).read_text(encoding="utf-8"))
    class_to_idx = lmap["class_to_idx"]
    (models_dir / "label_map.json").write_text(json.dumps(lmap, indent=2, ensure_ascii=False), encoding="utf-8")

    pm, ex = prepare_unified(Path(args.unified_csv), class_to_idx, min_conf=0.75)
    cd_train = collect_vcorr(Path(args.colour_dataset) / "train") if args.cd_frac > 0 else []
    cd_val = collect_vcorr(Path(args.colour_dataset) / "val")

    pm_ds = PlatesManiaDataset(pm["train"], Path(paths.PM_IMG_DIR), 512, args.pm_crop_top_pct, 0.0, args.crop_jitter, return_color=True, return_body=True)
    ex_ds = ExternalMergedDataset(ex["train"], 512, args.ext_crop_bottom_pct, args.crop_jitter, return_color=True, return_body=True)
    datasets = [pm_ds, ex_ds]
    n_pm, n_ex, n_cd = len(pm["train"]), len(ex["train"]), len(cd_train)
    pm_frac = 1.0 - args.ext_fraction - (args.cd_frac if n_cd > 0 else 0.0)
    w_parts = [np.full(n_pm, pm_frac / n_pm), np.full(n_ex, args.ext_fraction / n_ex)]
    if n_cd > 0:
        datasets.append(Color4TupleDataset(cd_train, 512))
        w_parts.append(np.full(n_cd, args.cd_frac / n_cd))
    train_ds = ConcatDataset(datasets)
    n_epoch_samples = min(n_pm, args.max_steps_per_epoch * args.batch_size) if args.max_steps_per_epoch > 0 else n_pm
    sampler = WeightedRandomSampler(torch.from_numpy(np.concatenate(w_parts)), num_samples=n_epoch_samples, replacement=True)
    train_loader = make_loader(train_ds, args.batch_size, args.num_workers, persistent=True, sampler=sampler, drop_last=True)

    val_loaders = {
        "pm": make_loader(PlatesManiaDataset(pm["val"], Path(paths.PM_IMG_DIR), 512, args.pm_crop_top_pct, 0.0, 0.0, return_color=True, return_body=True),
                          args.eval_batch_size, args.num_workers, shuffle=False),
        "ext": make_loader(ExternalMergedDataset(ex["val"], 512, args.ext_crop_bottom_pct, 0.0, return_color=True, return_body=True),
                           args.eval_batch_size, args.num_workers, shuffle=False),
    }
    vcorr_val_loader = make_loader(ColorFolderDataset(cd_val, 512), args.eval_batch_size, args.num_workers, shuffle=False) if cd_val else None

    ck = torch.load(args.warm_start_pt, map_location="cpu", weights_only=False)
    src_cfg = ck["model_cfg"]
    model = create_vmmr_model(
        num_classes=src_cfg["num_classes"],
        dropout=src_cfg.get("dropout", 0.25),
        unfreeze_layers=src_cfg.get("unfreeze_layers", 19),
        pool=src_cfg.get("pool", "gem"),
        make_gating=src_cfg.get("make_gating", "per_class"),
        class_to_idx=class_to_idx,
        body_head=True,
        num_body_types=NUM_BODY_TYPES,
        color_tap_idx=src_cfg.get("color_tap_idx", 13),
        num_colors=src_cfg.get("num_colors", 13),
        body_tap_idx=args.body_tap_idx,
        body_pool=args.body_pool,
    ).to(device)
    load_warm_start_weights(model, Path(args.warm_start_pt), class_to_idx, class_to_idx)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)

    param_groups = build_param_groups(model, args.backbone_lr, args.lr, args.layer_lr_decay)
    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4, fused=(device.type == "cuda"))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    objective = TrainObjective(
        class_to_idx,
        label_smoothing=args.label_smoothing,
        make_loss_weight=args.make_loss_weight,
        device=device,
        body_loss_weight=args.body_loss_weight,
        color_loss_weight=args.color_loss_weight,
    )
    class_to_make = model.make_proj.argmax(1) if src_cfg.get("make_gating", "per_class") != "none" else None
    ema = ModelEMA(model, args.ema_decay) if args.ema_decay > 0 else None
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    val_tf = build_val_transform()
    model_cfg = model_cfg_of(model, 512, src_cfg.get("dropout", 0.25), src_cfg.get("unfreeze_layers", 19))

    best_comp, best_state, history = float("inf"), None, []
    for epoch in range(args.epochs):
        set_train_mode(model, src_cfg.get("unfreeze_layers", 19))
        loss_sum_t = torch.zeros((), device=device)
        cor_t = torch.zeros((), device=device, dtype=torch.long)
        tot_t = torch.zeros((), device=device, dtype=torch.long)
        steps_t = 0
        t_ep = time.perf_counter()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for step, (imgs, lbls, blbls, clbls) in enumerate(pbar):
            if args.max_steps_per_epoch and step >= args.max_steps_per_epoch:
                break
            imgs = imgs.to(device, non_blocking=True)
            if args.channels_last:
                imgs = imgs.contiguous(memory_format=torch.channels_last)
            lbls = lbls.to(device, non_blocking=True)
            blbls = blbls.to(device, non_blocking=True)
            clbls = clbls.to(device, non_blocking=True)

            imgs = augment_batch(imgs, args.aug_strength, color_safe=True, color_jitter=not args.no_color_jitter)
            optimizer.zero_grad()
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                outputs, make_logits, body_logits, color_logits = model.forward_train(imgs)
                loss = objective(outputs, lbls, body_logits=body_logits, body_labels=blbls,
                                 color_logits=color_logits, color_labels=clbls)
                if class_to_make is not None and make_logits is not None:
                    valid_m = lbls != IGNORE_INDEX
                    make_y = torch.where(valid_m, class_to_make[lbls.clamp_min(0)], torch.full_like(lbls, IGNORE_INDEX))
                    ce_make = F.cross_entropy(make_logits.float(), make_y, ignore_index=IGNORE_INDEX, reduction="sum")
                    loss = loss + args.make_head_weight * (ce_make / valid_m.sum().clamp_min(1))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if ema is not None:
                ema.update(model)

            valid = lbls != IGNORE_INDEX
            n_v = valid.sum()
            loss_sum_t += loss.detach()
            cor_t += ((outputs.detach().argmax(1) == lbls) & valid).sum()
            tot_t += n_v
            steps_t += 1
            if (step + 1) % args.log_interval == 0:
                pbar.set_postfix({
                    "loss": f"{(loss_sum_t / max(1, steps_t)).item():.4f}",
                    "acc": f"{(cor_t.float() / tot_t.clamp_min(1)).item():.2%}",
                })
        scheduler.step()
        ep_sec = time.perf_counter() - t_ep

        eval_model = ema.module if ema is not None else model
        v_pm = eval_domain_joint(eval_model, val_loaders["pm"], val_tf, device, max_samples=args.max_val_samples)
        v_ex = eval_domain_joint(eval_model, val_loaders["ext"], val_tf, device, max_samples=args.max_val_samples)
        vc_loss, vc_acc = eval_vcorr(eval_model, vcorr_val_loader, val_tf, device) if vcorr_val_loader else (0.0, 0.0)

        mm_mean = 0.5 * (v_pm["mm_loss"] + v_ex["mm_loss"])
        bt_mean = 0.5 * (v_pm["bt_loss"] + v_ex["bt_loss"])
        cl_mean = 0.5 * (v_pm["cl_loss"] + v_ex["cl_loss"])
        comp_val = mm_mean + args.body_loss_weight * bt_mean + args.color_loss_weight * (0.5 * cl_mean + 0.5 * vc_loss)

        tr_loss = float((loss_sum_t / max(1, steps_t)).item())
        tr_acc = float((cor_t.float() / tot_t.clamp_min(1)).item())
        print(
            f"\n[Epoch {epoch+1:02d}] {ep_sec:.1f}s | Train {tr_loss:.4f} / {tr_acc:.2%} || "
            f"MM {v_pm['mm_acc']:.2%}/{v_ex['mm_acc']:.2%} | Body {v_pm['bt_acc']:.2%}/{v_ex['bt_acc']:.2%} | "
            f"Color {v_pm['cl_acc']:.2%}/{v_ex['cl_acc']:.2%} vCorR {vc_acc:.2%} | comp={comp_val:.4f}"
        )
        history.append({
            "epoch": epoch + 1, "sec": round(ep_sec, 1), "train_loss": tr_loss, "train_acc": tr_acc,
            "val_pm_mm_acc": v_pm["mm_acc"], "val_ex_mm_acc": v_ex["mm_acc"],
            "val_pm_bt_acc": v_pm["bt_acc"], "val_ex_bt_acc": v_ex["bt_acc"],
            "val_pm_cl_acc": v_pm["cl_acc"], "val_ex_cl_acc": v_ex["cl_acc"],
            "val_vcorr_acc": vc_acc, "comp_val_loss": comp_val,
        })
        if comp_val < best_comp:
            best_comp = comp_val
            best_state = copy.deepcopy(eval_model.state_dict())
            save_pt_checkpoint(eval_model, models_dir / "mobilenet_v2_best.pt", model_cfg)
            export_to_onnx(eval_model, src_cfg["num_classes"], 512, models_dir / "mobilenet_v2_best.onnx")

    pd.DataFrame(history).to_csv(reports_dir / "training_history.csv", index=False)


if __name__ == "__main__":
    main()
