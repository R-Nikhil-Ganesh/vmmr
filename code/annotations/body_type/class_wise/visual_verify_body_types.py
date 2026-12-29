#!/usr/bin/env python3
"""Tier 2 Visual Verification of all 1,235 body-type classes using Qwen3-VL-8B-Instruct.

Optimizations applied:
  - Full bfloat16 (no 4-bit quantization noise) + SDPA attention
  - Full native 512x512 resolution (max_side=512), center_crop=0.0
  - Multiple-choice letter scoring (A..I) in a single forward pass (no generate() loop)
  - Batched GPU inference (batch_size=16, left-padded, use_cache=False)
  - Resumable per-image CSV cache (tier2_per_image.csv)

Outputs:
  - code/body_type/data/tier2_per_image.csv
  - code/body_type/data/tier2_visual_audit.csv
  - code/body_type/data/review_sheets/*.png  (for any flagged/disagreeing classes)
"""

import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
MOBILENET_DIR = SCRIPT_DIR.parent.parent.parent
sys.path.insert(0, str(MOBILENET_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

import paths
from taxonomy import BODY_TYPES

LETTERS = "ABCDEFGHI"
BODY_PROMPT = (
    "What is the body type of the main vehicle in this image?\n"
    "Options:\n"
    "A) sedan (4-door passenger car with a separate enclosed rear trunk)\n"
    "B) suv (sport utility vehicle or crossover, tall ride height, rear liftgate)\n"
    "C) hatchback (compact car with a slanted/vertical rear hatch door, no separate trunk)\n"
    "D) coupe (2-door sporty passenger car or fastback)\n"
    "E) convertible (open-top car, cabriolet, or roadster with soft/retractable roof)\n"
    "F) wagon (station wagon / estate with elongated roofline to the rear D-pillar)\n"
    "G) pickup (pickup truck or cab chassis with an open rear cargo bed)\n"
    "H) van (minivan, MPV, passenger/cargo van, or minibus with sliding/tall boxy body)\n"
    "I) motorcycle (two-wheeled motorcycle, scooter, moped, or motor-tricycle)\n"
    "Answer with the letter only."
)


def sample_images_per_class(
    pm_csv: Path,
    pm_root: Path,
    ext_csv: Path,
    ext_root: Path,
    class_to_idx: dict[str, int],
    k: int = 5,
    seed: int = 42,
) -> list[dict]:
    rng = np.random.default_rng(seed)

    pm_df = pd.read_csv(pm_csv, usecols=["image_rel_path", "label"])
    pm_by_lbl: dict[int, list[str]] = {}
    for rel, lbl in zip(pm_df["image_rel_path"], pm_df["label"]):
        pm_by_lbl.setdefault(int(lbl), []).append(str(rel).removeprefix("images/"))

    ext_df = pd.read_csv(ext_csv, usecols=["image_path", "label"])
    ext_by_lbl: dict[int, list[str]] = {}
    for rel, lbl in zip(ext_df["image_path"], ext_df["label"]):
        ext_by_lbl.setdefault(int(lbl), []).append(str(rel).lstrip("/"))

    samples = []
    for cls_name, lbl in sorted(class_to_idx.items(), key=lambda x: x[1]):
        pm_pool = pm_by_lbl.get(lbl, [])
        ext_pool = ext_by_lbl.get(lbl, [])

        chosen = []
        # Take up to 2 from external if available, rest from PlatesMania
        if ext_pool:
            n_ext = min(len(ext_pool), 2 if pm_pool else k)
            idxs = rng.choice(len(ext_pool), size=n_ext, replace=False)
            for idx in idxs:
                p = ext_root / ext_pool[idx]
                if p.is_file():
                    chosen.append((str(p), "external", 0.0, 0.05))
        if pm_pool and len(chosen) < k:
            need = k - len(chosen)
            idxs = rng.choice(len(pm_pool), size=min(len(pm_pool), need * 2), replace=False)
            for idx in idxs:
                p = pm_root / pm_pool[idx]
                if p.is_file():
                    chosen.append((str(p), "platesmania", 0.15, 0.0))
                    if len(chosen) == k:
                        break
        # Backfill from external if still < k
        if ext_pool and len(chosen) < k:
            used = {c[0] for c in chosen}
            for rel in ext_pool:
                p = str(ext_root / rel)
                if p not in used and Path(p).is_file():
                    chosen.append((p, "external", 0.0, 0.05))
                    if len(chosen) == k:
                        break

        for rank, (abs_p, dom, top_pct, bot_pct) in enumerate(chosen):
            samples.append({
                "class_name": cls_name,
                "class_idx": lbl,
                "sample_rank": rank,
                "domain": dom,
                "image_path": abs_p,
                "crop_top_pct": top_pct,
                "crop_bottom_pct": bot_pct,
            })
    return samples


def load_cropped_image(path: str, top_pct: float, bot_pct: float, max_side: int) -> Image.Image:
    im = Image.open(path).convert("RGB")
    if top_pct > 0 or bot_pct > 0:
        w, h = im.size
        t = int(h * top_pct)
        b = max(t + 10, int(h * (1.0 - bot_pct)))
        im = im.crop((0, t, w, b))
    if max(im.size) > max_side:
        s = max_side / max(im.size)
        im = im.resize((max(28, round(im.width * s)), max(28, round(im.height * s))), Image.BILINEAR)
    return im


def make_contact_sheet(class_name: str, current_bt: str, vlm_maj: str, sub_df: pd.DataFrame, out_path: Path):
    thumbs = []
    for _, r in sub_df.iterrows():
        try:
            im = load_cropped_image(r["image_path"], float(r["crop_top_pct"]), float(r["crop_bottom_pct"]), 320)
            im = im.resize((256, 256), Image.BILINEAR)
        except Exception:
            im = Image.new("RGB", (256, 256), (40, 40, 40))
        draw = ImageDraw.Draw(im)
        draw.rectangle([0, 0, 256, 26], fill=(0, 0, 0))
        draw.text((6, 6), f"{r['vlm_pred']} ({r['vlm_conf']:.0%}) [{r['domain'][:3]}]", fill=(255, 220, 100))
        thumbs.append(im)

    n = len(thumbs)
    sheet = Image.new("RGB", (256 * max(1, n), 296), (25, 25, 25))
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 6), f"{class_name} | map={current_bt} vs vlm={vlm_maj}", fill=(255, 255, 255))
    for i, th in enumerate(thumbs):
        sheet.paste(th, (i * 256, 36))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def main():
    parser = argparse.ArgumentParser(description="Tier 2 Qwen3-VL visual body-type verification across all 1,235 classes.")
    parser.add_argument("--model-id", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--k-per-class", type=int, default=5)
    parser.add_argument("--max-side", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--body-map", default=str(SCRIPT_DIR / "data" / "body_type_map_1235.json"))
    parser.add_argument("--label-map", default=str(MOBILENET_DIR / "label_map_1235.json"))
    parser.add_argument("--ext-csv", default=str(MOBILENET_DIR / "run6" / "splits_1235models" / "all_splits.csv"))
    parser.add_argument("--out-dir", default=str(SCRIPT_DIR / "data"))
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", "/mnt/HDD_Backup/hf_cache")
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_img_csv = out_dir / "tier2_per_image.csv"
    audit_csv = out_dir / "tier2_visual_audit.csv"
    sheets_dir = out_dir / "review_sheets"

    lmap = json.loads(Path(args.label_map).read_text())["class_to_idx"]
    bmap = json.loads(Path(args.body_map).read_text())["class_to_body_type"]

    samples = sample_images_per_class(
        Path(paths.PM_MANIFEST_CSV),
        Path(paths.PM_IMG_DIR),
        Path(args.ext_csv),
        Path(paths.EXT_DATASETS_DIR),
        lmap,
        k=args.k_per_class,
        seed=args.seed,
    )
    print(f"[Tier 2] Sampled {len(samples):,} images across {len(lmap)} classes (k={args.k_per_class})")

    # Resume support
    done_keys = set()
    if per_img_csv.exists():
        prev_df = pd.read_csv(per_img_csv)
        done_keys = set(zip(prev_df["class_name"], prev_df["image_path"]))
        print(f"[Tier 2] Resuming: {len(done_keys):,} already scored in {per_img_csv.name}")

    todo = [s for s in samples if (s["class_name"], s["image_path"]) not in done_keys]

    if todo:
        print(f"[Tier 2] Loading {args.model_id} (bfloat16, SDPA, max_side={args.max_side})...")
        processor = AutoProcessor.from_pretrained(args.model_id, local_files_only=True)
        processor.tokenizer.padding_side = "left"
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            args.model_id,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map="auto",
            local_files_only=True,
        )
        model.eval()
        tok = processor.tokenizer
        option_ids = [sorted({tok.encode(f, add_special_tokens=False)[0] for f in (ch, " " + ch)}) for ch in LETTERS]
        flat = [i for ids in option_ids for i in ids]
        assert len(flat) == len(set(flat)), f"Ambiguous option tokens: {option_ids}"
        mem_gb = torch.cuda.memory_allocated() / (1024 ** 3)
        print(f"[Tier 2] Model loaded (VRAM: {mem_gb:.2f} GB). Scoring {len(todo):,} images...")

        write_header = not per_img_csv.exists()
        with open(per_img_csv, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow([
                    "class_name", "class_idx", "sample_rank", "domain", "image_path",
                    "crop_top_pct", "crop_bottom_pct", "vlm_pred", "vlm_conf", "option_mass",
                ])

            for start in tqdm(range(0, len(todo), args.batch_size), desc="Qwen3-VL BodyType"):
                batch = todo[start:start + args.batch_size]
                imgs = [load_cropped_image(s["image_path"], s["crop_top_pct"], s["crop_bottom_pct"], args.max_side) for s in batch]
                msgs = [[{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": BODY_PROMPT}]}] for im in imgs]
                inputs = processor.apply_chat_template(
                    msgs, tokenize=True, add_generation_prompt=True,
                    return_dict=True, return_tensors="pt", padding=True,
                )
                target_dev = getattr(model, "device", "cuda")
                inputs = {k: (v.to(target_dev) if hasattr(v, "to") else v) for k, v in inputs.items()}
                with torch.inference_mode():
                    logits = model(**inputs, use_cache=False).logits[:, -1, :].float()
                full = torch.softmax(logits, dim=-1)
                opt = torch.stack([full[:, ids].sum(-1) for ids in option_ids], dim=-1)
                mass = opt.sum(-1).cpu().numpy()
                probs = (opt / opt.sum(-1, keepdim=True).clamp_min(1e-12)).cpu().numpy()

                for s, p_row, m_val in zip(batch, probs, mass):
                    pi = int(p_row.argmax())
                    writer.writerow([
                        s["class_name"], s["class_idx"], s["sample_rank"], s["domain"], s["image_path"],
                        s["crop_top_pct"], s["crop_bottom_pct"], BODY_TYPES[pi], f"{float(p_row[pi]):.4f}", f"{float(m_val):.4f}",
                    ])
                f.flush()

    # Aggregate per-class audit
    full_df = pd.read_csv(per_img_csv)
    audit_rows = []
    flagged = 0
    for cls_name, grp in full_df.groupby("class_name", sort=False):
        cnt = Counter(grp["vlm_pred"].tolist())
        vlm_maj, maj_count = cnt.most_common(1)[0]
        n = len(grp)
        agree_pct = maj_count / n * 100.0
        cur_bt = bmap[cls_name]
        is_mismatch = (vlm_maj != cur_bt)
        is_ambig = (agree_pct < 60.0)
        votes_str = "|".join(f"{k}:{v}" for k, v in cnt.most_common())
        audit_rows.append({
            "class_name": cls_name,
            "class_idx": int(grp["class_idx"].iloc[0]),
            "current_body_type": cur_bt,
            "vlm_majority": vlm_maj,
            "vlm_votes": votes_str,
            "agreement_pct": round(agree_pct, 1),
            "mean_conf": round(float(grp["vlm_conf"].mean()), 4),
            "mismatch": is_mismatch,
            "ambiguous": is_ambig,
        })
        if is_mismatch or is_ambig:
            flagged += 1
            safe_name = cls_name.replace("/", "__").replace(" ", "_")
            make_contact_sheet(cls_name, cur_bt, vlm_maj, grp, sheets_dir / f"{safe_name}.png")

    adf = pd.DataFrame(audit_rows).sort_values(["mismatch", "ambiguous", "class_idx"], ascending=[False, False, True])
    adf.to_csv(audit_csv, index=False)
    n_mm = int(adf["mismatch"].sum())
    n_amb = int(adf["ambiguous"].sum())
    print(f"[Tier 2] Complete: {len(adf)} classes | Mismatches: {n_mm} | Ambiguous (<60%): {n_amb} | Flagged sheets: {flagged} -> {audit_csv}")


if __name__ == "__main__":
    main()
