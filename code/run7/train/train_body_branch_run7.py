#!/usr/bin/env python3
"""
Phase T2 / Stage 6: Fast Frozen-Stub Body-Type Branch Trainer (`train_body_branch_run7.py`).

Freezes the entire Phase 1 (Run 6 Stage 3) model (`stem`, `main_tail`, `classifier`,
`make_fc`, `color_tail`, `color_fc`, and all frozen BatchNorm stats) and trains ONLY
`body_fc` (or `body_tail` + `body_fc` if `--body-tap-idx` is set) via `forward_body_train()`
on per-image 9-class body labels from `unified_dataset_1235.csv` (`body_conf >= 0.75`).
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
RUN7_DIR = SCRIPT_DIR.parent
MOBILENET_DIR = RUN7_DIR.parent
if str(MOBILENET_DIR) not in sys.path:
    sys.path.insert(0, str(MOBILENET_DIR))

import paths
from annotations.body_type.class_wise.taxonomy import BODY_TYPES, BODY_TYPE_TO_IDX, NUM_BODY_TYPES
from train_common import (
    IGNORE_INDEX,
    ExternalMergedDataset,
    PlatesManiaDataset,
    augment_batch,
    build_param_groups,
    build_val_transform,
    create_vmmr_model,
    export_to_onnx,
    freeze_all_except_body_branch,
    load_warm_start_weights,
    model_cfg_of,
    save_pt_checkpoint,
    save_run_config,
)

MULTI_BODY_CLASSES = {"BMW/3 Series", "Ford/Focus", "Honda/Civic", "Acura/CL"}


class LDAMLoss(nn.Module):
    """Label-Distribution-Aware Margin Loss (Cao et al., NeurIPS 2019) with optional DRW weights."""

    def __init__(self, cls_counts: np.ndarray, max_m: float = 0.5, s: float = 30.0):
        super().__init__()
        m_list = 1.0 / np.sqrt(np.sqrt(np.maximum(cls_counts, 1.0)))
        m_list = m_list * (max_m / np.max(m_list))
        self.register_buffer("m_list", torch.tensor(m_list, dtype=torch.float32))
        self.s = float(s)

    def forward(self, logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
        valid = target != IGNORE_INDEX
        if not bool(valid.any()):
            return logits.sum() * 0.0
        x = logits[valid].float()
        y = target[valid]
        # `logits` are already s * cosine_sim; subtract margin * s on the true class
        index = torch.zeros_like(x, dtype=torch.bool)
        index.scatter_(1, y.unsqueeze(1), True)
        margins = self.m_list[y].unsqueeze(1) * self.s
        x_m = torch.where(index, x - margins, x)
        return F.cross_entropy(x_m, y, weight=weight)


def compute_drw_weights(cls_counts: np.ndarray, beta: float = 0.9999) -> torch.Tensor:
    eff = 1.0 - np.power(beta, np.maximum(cls_counts, 1.0))
    w = (1.0 - beta) / np.maximum(eff, 1e-12)
    w = w / np.sum(w) * len(cls_counts)
    return torch.tensor(w, dtype=torch.float32)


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


def prepare_unified_splits(csv_path: Path, class_to_idx: dict, min_conf: float = 0.75):
    df = pd.read_csv(
        csv_path,
        usecols=["domain", "split", "path", "label", "class_name", "body_type", "body_conf"],
        low_memory=False,
    )
    df["body_conf"] = pd.to_numeric(df["body_conf"], errors="coerce").fillna(-1.0)
    df["body_label"] = np.where(
        (df["body_conf"] >= min_conf) & df["body_type"].isin(BODY_TYPE_TO_IDX),
        df["body_type"].map(BODY_TYPE_TO_IDX).fillna(IGNORE_INDEX),
        IGNORE_INDEX,
    ).astype(np.int64)
    # Keep only rows with valid body_label for Stage 6 frozen-stub training/eval
    df = df[df["body_label"] != IGNORE_INDEX].copy()
    df["label"] = df["class_name"].map(class_to_idx).fillna(IGNORE_INDEX).astype(np.int64)

    pm_df = df[df["domain"] == "platesmania"].copy()
    pm_df = pm_df.rename(columns={"path": "image_rel_path"})
    ext_df = df[df["domain"] == "external"].copy()
    ext_df = ext_df.rename(columns={"path": "image_path"})

    pm = {s: pm_df[pm_df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    ex = {s: ext_df[ext_df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    return pm, ex


@torch.inference_mode()
def evaluate_body(model, loaders: dict, tf, device: torch.device, max_samples: int = 0):
    model.eval()
    all_preds, all_trues, all_cls = [], [], []
    per_dom = {}
    for dom, loader in loaders.items():
        dp, dt = [], []
        seen = 0
        for imgs, lbls, blbls in loader:
            valid = blbls != IGNORE_INDEX
            if not bool(valid.any()):
                continue
            imgs = tf(imgs[valid].to(device, non_blocking=True))
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model.forward_body_train(imgs)
            preds = logits.argmax(1).cpu().numpy()
            trues = blbls[valid].numpy()
            dp.append(preds)
            dt.append(trues)
            all_preds.append(preds)
            all_trues.append(trues)
            all_cls.append(lbls[valid].numpy())
            seen += len(trues)
            if max_samples > 0 and seen >= max_samples:
                break
        dp_arr = np.concatenate(dp)
        dt_arr = np.concatenate(dt)
        per_dom[dom] = {
            "n": int(len(dt_arr)),
            "acc": round(float(accuracy_score(dt_arr, dp_arr) * 100.0), 2),
            "macro_f1": round(float(f1_score(dt_arr, dp_arr, average="macro") * 100.0), 2),
        }

    yp = np.concatenate(all_preds)
    yt = np.concatenate(all_trues)
    yc = np.concatenate(all_cls)
    overall_acc = float(accuracy_score(yt, yp) * 100.0)
    overall_mf1 = float(f1_score(yt, yp, average="macro") * 100.0)
    pf1 = f1_score(yt, yp, average=None, labels=list(range(NUM_BODY_TYPES))) * 100.0
    return {
        "overall_acc": round(overall_acc, 2),
        "overall_macro_f1": round(overall_mf1, 2),
        "per_domain": per_dom,
        "per_class_f1": {bt: round(float(v), 2) for bt, v in zip(BODY_TYPES, pf1)},
    }, yp, yt, yc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unified-csv", default=str(Path(paths.ANNOT_OUT_DIR) / "unified_dataset_1235" / "unified_dataset_1235.csv"))
    ap.add_argument("--warm-start-pt", default=str(MOBILENET_DIR / "run6" / "output_run6" / "stage3_multitask" / "models" / "mobilenet_v2_best.pt"))
    ap.add_argument("--label-map-path", default=str(MOBILENET_DIR / "run6" / "output_run6" / "stage3_multitask" / "models" / "label_map.json"))
    ap.add_argument("--output-dir", default=str(RUN7_DIR / "trials" / "t2_body"))
    ap.add_argument("--body-tap-idx", type=int, default=None)
    ap.add_argument("--body-pool", choices=["gap", "gem"], default="gap")
    ap.add_argument("--body-loss", choices=["ce", "ldam", "ldam_drw"], default="ce")
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--ldam-max-m", type=float, default=0.5)
    ap.add_argument("--ldam-scale", type=float, default=30.0)
    ap.add_argument("--drw-start-frac", type=float, default=0.6)
    ap.add_argument("--pm-crop-top-pct", type=float, default=0.15)
    ap.add_argument("--ext-crop-bottom-pct", type=float, default=0.05)
    ap.add_argument("--ext-fraction", type=float, default=0.25)
    ap.add_argument("--aug-strength", choices=["base", "strong"], default="strong")
    ap.add_argument("--crop-jitter", type=float, default=0.08)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-steps-per-epoch", type=int, default=2500)
    ap.add_argument("--max-val-samples", type=int, default=25000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eval-batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--backbone-lr", type=float, default=3e-4)
    ap.add_argument("--channels-last", action="store_true")
    ap.add_argument("--log-interval", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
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
    models_dir = out_dir / "models"
    reports_dir = out_dir / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    save_run_config(out_dir, args, "run7/train/train_body_branch_run7.py")

    lmap = json.loads(Path(args.label_map_path).read_text(encoding="utf-8"))
    class_to_idx = lmap["class_to_idx"]
    (models_dir / "label_map.json").write_text(json.dumps(lmap, indent=2, ensure_ascii=False), encoding="utf-8")

    pm, ex = prepare_unified_splits(Path(args.unified_csv), class_to_idx, min_conf=0.75)
    print(f"[Data] PM train/val={len(pm['train']):,}/{len(pm['val']):,} | EXT train/val={len(ex['train']):,}/{len(ex['val']):,}")

    pm_train_ds = PlatesManiaDataset(pm["train"], Path(paths.PM_IMG_DIR), 512, args.pm_crop_top_pct, 0.0, args.crop_jitter, return_body=True)
    ex_train_ds = ExternalMergedDataset(ex["train"], 512, args.ext_crop_bottom_pct, args.crop_jitter, return_body=True)
    train_ds = ConcatDataset([pm_train_ds, ex_train_ds])
    n_pm, n_ex = len(pm["train"]), len(ex["train"])
    w_parts = np.concatenate([
        np.full(n_pm, (1.0 - args.ext_fraction) / n_pm),
        np.full(n_ex, args.ext_fraction / n_ex),
    ])
    n_epoch_samples = min(n_pm, args.max_steps_per_epoch * args.batch_size) if args.max_steps_per_epoch > 0 else n_pm
    sampler = WeightedRandomSampler(torch.from_numpy(w_parts), num_samples=n_epoch_samples, replacement=True)
    train_loader = make_loader(train_ds, args.batch_size, args.num_workers, persistent=True, sampler=sampler, drop_last=True)

    val_loaders = {
        "pm": make_loader(PlatesManiaDataset(pm["val"], Path(paths.PM_IMG_DIR), 512, args.pm_crop_top_pct, 0.0, 0.0, return_body=True),
                          args.eval_batch_size, args.num_workers, shuffle=False),
        "ext": make_loader(ExternalMergedDataset(ex["val"], 512, args.ext_crop_bottom_pct, 0.0, return_body=True),
                           args.eval_batch_size, args.num_workers, shuffle=False),
    }

    ck = torch.load(args.warm_start_pt, map_location="cpu", weights_only=False)
    src_cfg = ck["model_cfg"]
    use_cosine = args.body_loss in ("ldam", "ldam_drw")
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
        body_cosine_scale=(args.ldam_scale if use_cosine else 0.0),
    ).to(device)
    load_warm_start_weights(model, Path(args.warm_start_pt), class_to_idx, class_to_idx)
    freeze_all_except_body_branch(model)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)

    n_train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[BodyBranch] tap={args.body_tap_idx} pool={args.body_pool} loss={args.body_loss} | trainable params={n_train_p:,}")

    cls_counts = np.bincount(
        np.concatenate([pm["train"]["body_label"].values, ex["train"]["body_label"].values]),
        minlength=NUM_BODY_TYPES,
    )
    if use_cosine:
        criterion = LDAMLoss(cls_counts, max_m=args.ldam_max_m, s=args.ldam_scale).to(device)
        drw_w = compute_drw_weights(cls_counts).to(device)
    else:
        criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX, label_smoothing=args.label_smoothing)
        drw_w = None

    param_groups = build_param_groups(model, args.backbone_lr, args.lr, layer_lr_decay=0.85)
    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4, fused=(device.type == "cuda"))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    val_tf = build_val_transform()
    model_cfg = model_cfg_of(model, 512, src_cfg.get("dropout", 0.25), src_cfg.get("unfreeze_layers", 19))

    best_mf1, best_state, history = -1.0, None, []
    t_all = time.perf_counter()
    for epoch in range(args.epochs):
        freeze_all_except_body_branch(model)
        use_drw = args.body_loss == "ldam_drw" and (epoch / max(1, args.epochs)) >= args.drw_start_frac
        loss_sum_t = torch.zeros((), device=device)
        cor_t = torch.zeros((), device=device, dtype=torch.long)
        tot_t = torch.zeros((), device=device, dtype=torch.long)

        t_ep = time.perf_counter()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs} (drw={use_drw})")
        for step, (imgs, _, blbls) in enumerate(pbar):
            if args.max_steps_per_epoch and step >= args.max_steps_per_epoch:
                break
            imgs = imgs.to(device, non_blocking=True)
            if args.channels_last:
                imgs = imgs.contiguous(memory_format=torch.channels_last)
            blbls = blbls.to(device, non_blocking=True)
            imgs = augment_batch(imgs, args.aug_strength, color_safe=True, color_jitter=False)

            optimizer.zero_grad()
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model.forward_body_train(imgs)
                if use_cosine:
                    loss = criterion(logits, blbls, weight=(drw_w if use_drw else None))
                else:
                    loss = criterion(logits.float(), blbls)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            valid = blbls != IGNORE_INDEX
            n_v = valid.sum()
            loss_sum_t += loss.detach() * n_v
            cor_t += ((logits.detach().argmax(1) == blbls) & valid).sum()
            tot_t += n_v
            if (step + 1) % args.log_interval == 0:
                pbar.set_postfix({"loss": f"{(loss_sum_t / tot_t.clamp_min(1)).item():.4f}",
                                  "acc": f"{(cor_t.float() / tot_t.clamp_min(1)).item():.2%}"})
        scheduler.step()
        ep_sec = time.perf_counter() - t_ep

        val_res, yp, yt, yc = evaluate_body(model, val_loaders, val_tf, device, max_samples=args.max_val_samples)
        multi_idx = {class_to_idx[c] for c in MULTI_BODY_CLASSES if c in class_to_idx}
        mask_mb = np.isin(yc, list(multi_idx))
        mb_acc = round(float(accuracy_score(yt[mask_mb], yp[mask_mb]) * 100.0), 2) if mask_mb.any() else float("nan")
        tr_acc = round(float((cor_t.float() / tot_t.clamp_min(1)).item() * 100.0), 2)
        tr_loss = round(float((loss_sum_t / tot_t.clamp_min(1)).item()), 4)

        print(
            f"[Epoch {epoch+1:02d}] {ep_sec:.1f}s | Train {tr_loss:.4f} / {tr_acc:.2f}% || "
            f"Val Acc={val_res['overall_acc']:.2f}% | MF1={val_res['overall_macro_f1']:.2f}% | MultiBody={mb_acc:.2f}%"
        )
        history.append({"epoch": epoch + 1, "sec": round(ep_sec, 1), "train_loss": tr_loss, "train_acc": tr_acc,
                        "val_acc": val_res["overall_acc"], "val_macro_f1": val_res["overall_macro_f1"], "val_multibody_acc": mb_acc,
                        **{f"f1_{k}": v for k, v in val_res["per_class_f1"].items()}})
        if val_res["overall_macro_f1"] > best_mf1:
            best_mf1 = val_res["overall_macro_f1"]
            best_state = copy.deepcopy(model.state_dict())
            best_summary = {"best_epoch": epoch + 1, "val": val_res, "val_multibody_acc": mb_acc}

    if best_state is not None:
        model.load_state_dict(best_state)
        save_pt_checkpoint(model, models_dir / "mobilenet_v2_best.pt", model_cfg)
        export_to_onnx(model, src_cfg["num_classes"], 512, models_dir / "mobilenet_v2_best.onnx")

    pd.DataFrame(history).to_csv(reports_dir / "training_history.csv", index=False)
    (reports_dir / "trial_summary.json").write_text(json.dumps({
        "total_sec": round(time.perf_counter() - t_all, 1),
        "best": best_summary,
        "history": history,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
