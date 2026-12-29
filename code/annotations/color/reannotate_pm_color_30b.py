#!/usr/bin/env python3
"""
Complete PlatesMania color annotations by annotating all `93` missing + `45,586`
low-confidence (`color_conf < 0.75`) PlatesMania rows using
`cyankiwi/Qwen3-VL-30B-A3B-Instruct-AWQ-4bit` via vLLM (82+ img/s on RTX 4090).

Uses `crop_top_pct=0.15` to strip the PlatesMania top banner/watermark (matching training).
Writes:
  - `main_branch_artifacts/annotation_run4_external_complete/reannotated_pm_30b.csv`
  - `main_branch_artifacts/annotation_run4_external_complete/reannotated_pm_30b_probs.csv`
  - `main_branch_artifacts/annotation_run4_external_complete/annotations_color_complete.csv`
"""

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
MOBILENET_DIR = SCRIPT_DIR.parent.parent
if str(MOBILENET_DIR) not in sys.path:
    sys.path.insert(0, str(MOBILENET_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import paths
from annotate_external_missing import (
    COLORS,
    COLOR_LETTERS,
    build_color_prompt,
    collect_chunk,
    decode_letter_logprobs,
)

DEFAULT_MODEL_ID = "cyankiwi/Qwen3-VL-30B-A3B-Instruct-AWQ-4bit"
DATA_DIR = Path(paths.ANNOT_OUT_DIR) / "annotation_run4_external_complete"


def resolve_pm_path(rel_p: str, base_dir: Path) -> str:
    p = str(rel_p)
    if os.path.isabs(p) and os.path.exists(p):
        return p
    if p.startswith("images/") and not (base_dir / "images").is_dir():
        p = p[7:]
    full_p = os.path.join(str(base_dir), p)
    if not os.path.exists(full_p):
        parent, fname = os.path.split(full_p)
        dot_p = os.path.join(parent + ".", fname)
        if os.path.exists(dot_p):
            return dot_p
        if parent.endswith(".") and os.path.exists(os.path.join(parent[:-1], fname)):
            return os.path.join(parent[:-1], fname)
    return full_p


def load_pm_image(r: dict, base_dir: Path, max_side: int, crop_top_pct: float) -> Tuple[dict, Optional[Image.Image]]:
    abs_p = resolve_pm_path(r["path"], base_dir)
    try:
        with Image.open(abs_p) as im:
            im = im.convert("RGB")
            w, h = im.size
            if crop_top_pct > 0.0:
                top = int(h * crop_top_pct)
                im = im.crop((0, top, w, h))
            if max(im.size) > max_side:
                s = max_side / max(im.size)
                im = im.resize(
                    (max(28, round(im.width * s)), max(28, round(im.height * s))),
                    Image.BILINEAR,
                )
            else:
                im = im.copy()
            return r, im
    except Exception:
        return r, None


def submit_pm_chunk(rows, base_dir: Path, max_side: int, crop_top_pct: float, executor: ThreadPoolExecutor):
    return [executor.submit(load_pm_image, r, base_dir, max_side, crop_top_pct) for r in rows]


def merge_final(base_csv: Path, pm_new_csv: Path, out_csv: Path) -> None:
    base = pd.read_csv(base_csv, low_memory=False)
    pm_new = pd.read_csv(pm_new_csv, low_memory=False)
    pm_lut = pm_new.set_index("path")[["color", "color_conf", "split"]].to_dict("index")

    is_pm = base["domain"] == "platesmania"
    updated = 0
    seen = set()
    for idx in base.index[is_pm]:
        p = str(base.at[idx, "path"])
        if p in pm_lut:
            base.at[idx, "color"] = str(pm_lut[p]["color"]).strip().lower()
            base.at[idx, "color_conf"] = float(pm_lut[p]["color_conf"])
            updated += 1
            seen.add(p)

    # Append any previously completely missing PM rows
    missing_rows = []
    for p, info in pm_lut.items():
        if p not in seen:
            missing_rows.append({
                "domain": "platesmania",
                "source": "platesmania",
                "path": p,
                "split": info["split"],
                "color": str(info["color"]).strip().lower(),
                "color_conf": float(info["color_conf"]),
            })
    if missing_rows:
        base = pd.concat([base, pd.DataFrame(missing_rows)], ignore_index=True)

    base.to_csv(out_csv, index=False)

    pm = base[base["domain"] == "platesmania"]
    pm_conf = pd.to_numeric(pm["color_conf"], errors="coerce").fillna(-1.0)
    ext = base[base["domain"] == "external"]
    ext_conf = pd.to_numeric(ext["color_conf"], errors="coerce").fillna(-1.0)
    print(f"\n[Merge] Saved {out_csv} ({len(base):,} total rows)")
    print(f"  PM updated: {updated:,} | PM newly added: {len(missing_rows):,}")
    print(f"  PM conf >= 0.75:  {(pm_conf >= 0.75).sum():,} / {len(pm):,} ({100*(pm_conf>=0.75).mean():.2f}%)")
    print(f"  EXT conf >= 0.75: {(ext_conf >= 0.75).sum():,} / {len(ext):,} ({100*(ext_conf>=0.75).mean():.2f}%)")
    tot_ok = (pm_conf >= 0.75).sum() + (ext_conf >= 0.75).sum()
    print(f"  ALL conf >= 0.75: {tot_ok:,} / {len(base):,} ({100*tot_ok/len(base):.2f}%)")


def main():
    parser = argparse.ArgumentParser(description="Complete PlatesMania missing + low-conf color labels via 30B-A3B AWQ.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--base-csv", default=str(DATA_DIR / "annotations_smart_merged_v2.csv"))
    parser.add_argument("--pm-manifest", default=paths.PM_MANIFEST_CSV)
    parser.add_argument("--pm-img-dir", default=paths.PM_IMG_DIR)
    parser.add_argument("--out-dir", default=str(DATA_DIR))
    parser.add_argument("--conf-threshold", type=float, default=0.75)
    parser.add_argument("--pm-crop-top-pct", type=float, default=0.15)
    parser.add_argument("--max-side", type=int, default=336)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--prefetch-workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_reann = out_dir / "reannotated_pm_30b.csv"
    out_probs = out_dir / "reannotated_pm_30b_probs.csv"
    out_merged = out_dir / "annotations_color_complete.csv"
    base_img_dir = Path(args.pm_img_dir)

    ann = pd.read_csv(args.base_csv, usecols=["domain", "path", "split", "color", "color_conf"], low_memory=False)
    pm_ann = ann[ann["domain"] == "platesmania"].copy()
    pm_ann["color_conf"] = pd.to_numeric(pm_ann["color_conf"], errors="coerce").fillna(-1.0)
    pm_low = pm_ann[pm_ann["color_conf"] < args.conf_threshold][["path", "split", "color", "color_conf"]].copy()
    pm_low = pm_low.rename(columns={"color": "base_color", "color_conf": "base_conf"})

    # Also grab any completely missing rows from PM_MANIFEST_CSV (normalize by stripping leading "images/")
    pm_all_paths = set(pm_ann["path"].astype(str))
    pm_all_names = {Path(p).name for p in pm_all_paths}
    man = pd.read_csv(args.pm_manifest)
    pcol = "image_path" if "image_path" in man.columns else "image_rel_path"
    man_rel = man[pcol].astype(str).map(lambda p: p[7:] if p.startswith("images/") else p)
    man_names = man_rel.map(lambda p: Path(p).name)
    man_miss = man[~(man_rel.isin(pm_all_paths) | man_names.isin(pm_all_names))].copy()
    if len(man_miss) > 0:
        miss_df = pd.DataFrame({
            "path": man_rel.loc[man_miss.index],
            "split": man_miss["split"].astype(str),
            "base_color": "",
            "base_conf": -1.0,
        })
        queue = pd.concat([miss_df, pm_low], ignore_index=True)
    else:
        queue = pm_low
    queue = queue.drop_duplicates("path").reset_index(drop=True)
    print(f"[Queue] PlatesMania missing ({len(man_miss):,}) + conf < {args.conf_threshold} ({len(pm_low):,}) = {len(queue):,} rows", flush=True)

    if args.resume and out_reann.exists():
        prev = pd.read_csv(out_reann, usecols=["path"])
        done_set = set(prev["path"].astype(str))
        before = len(queue)
        queue = queue[~queue["path"].astype(str).isin(done_set)].reset_index(drop=True)
        print(f"[Resume] Skipping {before - len(queue):,}; remaining: {len(queue):,}", flush=True)

    if len(queue) == 0:
        merge_final(Path(args.base_csv), out_reann, out_merged)
        return

    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=args.model_id,
        dtype="auto",
        limit_mm_per_prompt={"image": 1},
        trust_remote_code=True,
        max_model_len=1024,
        max_num_seqs=64,
        gpu_memory_utilization=0.92,
        enable_prefix_caching=True,
    )
    sampling = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
    prompt = (
        "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
        f"{build_color_prompt()}<|im_end|>\n<|im_start|>assistant\n"
    )

    write_hdr = not (args.resume and out_reann.exists() and out_reann.stat().st_size > 0)
    write_phdr = not (args.resume and out_probs.exists() and out_probs.stat().st_size > 0)

    records = queue.to_dict("records")
    chunks = [records[i : i + args.chunk_size] for i in range(0, len(records), args.chunk_size)]
    t_start = time.perf_counter()
    total_done = 0

    with (
        open(out_reann, "a", newline="", encoding="utf-8") as f_ann,
        open(out_probs, "a", newline="", encoding="utf-8") as f_prob,
        ThreadPoolExecutor(max_workers=args.prefetch_workers) as executor,
    ):
        w_ann = csv.writer(f_ann)
        w_prob = csv.writer(f_prob)
        if write_hdr:
            w_ann.writerow(["domain", "source", "path", "split", "base_color", "base_conf", "color", "color_conf", "option_mass"])
        if write_phdr:
            w_prob.writerow(["path", "split", "option_mass"] + [f"p_{c}" for c in COLORS])

        next_futs = submit_pm_chunk(chunks[0], base_img_dir, args.max_side, args.pm_crop_top_pct, executor)
        for ci, _ in enumerate(chunks):
            v_rows, v_imgs = collect_chunk(next_futs)
            if ci + 1 < len(chunks):
                next_futs = submit_pm_chunk(chunks[ci + 1], base_img_dir, args.max_side, args.pm_crop_top_pct, executor)
            if not v_imgs:
                continue

            t0 = time.perf_counter()
            inputs = [{"prompt": prompt, "multi_modal_data": {"image": im}} for im in v_imgs]
            outs = llm.generate(inputs, sampling_params=sampling, use_tqdm=False)
            c_probs, c_mass = decode_letter_logprobs(outs, COLORS, COLOR_LETTERS)
            dt = time.perf_counter() - t0

            for r, p_row, m_val in zip(v_rows, c_probs, c_mass):
                c_idx = int(p_row.argmax())
                w_ann.writerow([
                    "platesmania",
                    "platesmania",
                    r["path"],
                    r["split"],
                    str(r["base_color"]),
                    f"{float(r['base_conf']):.5f}",
                    COLORS[c_idx],
                    f"{float(p_row[c_idx]):.5f}",
                    f"{float(m_val):.5f}",
                ])
                w_prob.writerow(
                    [r["path"], r["split"], f"{float(m_val):.5f}"]
                    + [f"{float(x):.5f}" for x in p_row]
                )
            f_ann.flush()
            f_prob.flush()

            total_done += len(v_imgs)
            elapsed = time.perf_counter() - t_start
            avg_ips = total_done / max(elapsed, 1e-6)
            eta_min = (len(records) - total_done) / max(avg_ips, 1e-6) / 60.0
            print(
                f"[Chunk {ci+1:02d}/{len(chunks)}] +{len(v_imgs)} | total={total_done:,}/{len(records):,} | "
                f"chunk={len(v_imgs)/max(dt,1e-6):.1f} img/s | avg={avg_ips:.1f} img/s | "
                f"mean_mass={c_mass.mean():.3f} | ETA={eta_min:.1f} min",
                flush=True,
            )

    merge_final(Path(args.base_csv), out_reann, out_merged)


if __name__ == "__main__":
    main()
