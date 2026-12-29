#!/usr/bin/env python3
"""
Re-annotate External images with `color_conf < 0.98` using
`cyankiwi/Qwen3-VL-30B-A3B-Instruct-AWQ-4bit` via vLLM (82+ img/s on RTX 4090).

Outputs in `--out-dir` (default: `main_branch_artifacts/annotation_run4_external_complete`):
  - `reannotated_30b_lt98.csv`         (31,836 rows with base_color, color, color_conf, option_mass)
  - `reannotated_30b_lt98_probs.csv`   (full 13-class probability vectors)
  - `annotations_30b_upgraded.csv`     (full 1,384,173-row merged CSV with <0.98 External rows upgraded)
"""

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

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
    submit_chunk,
)

DEFAULT_MODEL_ID = "cyankiwi/Qwen3-VL-30B-A3B-Instruct-AWQ-4bit"
DEFAULT_DATA_DIR = Path(paths.ANNOT_OUT_DIR) / "annotation_run4_external_complete"


def merge_upgraded(base_csv: Path, reann_csv: Path, out_csv: Path) -> None:
    base = pd.read_csv(base_csv, low_memory=False)
    new = pd.read_csv(reann_csv, low_memory=False)
    new_lut = new.set_index("path")[["color", "color_conf"]].to_dict("index")

    is_ext = base["domain"] == "external"
    changed = 0
    for idx in base.index[is_ext]:
        p = str(base.at[idx, "path"])
        if p in new_lut:
            old_c = str(base.at[idx, "color"]).strip().lower()
            new_c = str(new_lut[p]["color"]).strip().lower()
            if old_c != new_c:
                changed += 1
            base.at[idx, "color"] = new_c
            base.at[idx, "color_conf"] = float(new_lut[p]["color_conf"])

    base.to_csv(out_csv, index=False)
    ext = base[base["domain"] == "external"]
    ext_conf = pd.to_numeric(ext["color_conf"], errors="coerce").fillna(-1.0)
    print(f"[Merge] Saved {out_csv} ({len(base):,} total rows)")
    print(f"[Merge] Replaced {len(new):,} External rows | {changed:,} labels changed ({100*changed/max(1,len(new)):.1f}%)")
    print(f"[Merge] External conf>=0.75: {(ext_conf >= 0.75).sum():,}/{len(ext):,} ({100*(ext_conf>=0.75).mean():.2f}%)")
    print(f"[Merge] External conf>=0.90: {(ext_conf >= 0.90).sum():,}/{len(ext):,} ({100*(ext_conf>=0.90).mean():.2f}%)")


def main():
    parser = argparse.ArgumentParser(description="Re-annotate External rows with color_conf < threshold using Qwen3-VL-30B-A3B AWQ.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--ext-img-dir", default=paths.EXT_DATASETS_DIR)
    parser.add_argument("--conf-threshold", type=float, default=0.98)
    parser.add_argument("--ext-crop-bottom-pct", type=float, default=0.0)
    parser.add_argument("--max-side", type=int, default=336)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--prefetch-workers", type=int, default=8)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--max-model-len", type=int, default=1024)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-merge", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    base_csv = data_dir / "annotations.csv"
    out_reann = data_dir / "reannotated_30b_lt98.csv"
    out_probs = data_dir / "reannotated_30b_lt98_probs.csv"
    out_merged = data_dir / "annotations_30b_upgraded.csv"
    base_img_dir = Path(args.ext_img_dir)

    ann = pd.read_csv(base_csv, usecols=["domain", "source", "path", "split", "color", "color_conf"])
    ext = ann[ann["domain"] == "external"].copy()
    ext["color_conf"] = pd.to_numeric(ext["color_conf"], errors="coerce").fillna(-1.0)
    queue = ext[ext["color_conf"] < args.conf_threshold].copy()
    queue = queue.rename(columns={"path": "image_path", "color": "base_color", "color_conf": "base_conf"})
    queue["bbox_x1"] = -1
    queue = queue.sort_values(["base_conf", "source", "image_path"]).reset_index(drop=True)

    print(f"[Queue] External rows with conf < {args.conf_threshold}: {len(queue):,}", flush=True)
    print(queue["source"].value_counts().to_string(), flush=True)

    if args.resume and out_reann.exists():
        prev = pd.read_csv(out_reann, usecols=["path"])
        done = set(prev["path"].astype(str))
        before = len(queue)
        queue = queue[~queue["image_path"].astype(str).isin(done)].reset_index(drop=True)
        print(f"[Resume] Skipping {before - len(queue):,}; remaining: {len(queue):,}", flush=True)

    if len(queue) == 0:
        print("[Done] Nothing left to re-annotate.", flush=True)
        if not args.no_merge:
            merge_upgraded(base_csv, out_reann, out_merged)
        return

    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    from vllm import LLM, SamplingParams

    print(f"[vLLM] Loading {args.model_id}...", flush=True)
    llm = LLM(
        model=args.model_id,
        dtype="auto",
        limit_mm_per_prompt={"image": 1},
        trust_remote_code=True,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_memory_utilization,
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
            w_prob.writerow(["path", "source", "split", "option_mass"] + [f"p_{c}" for c in COLORS])

        next_futs = submit_chunk(chunks[0], base_img_dir, args.max_side, args.ext_crop_bottom_pct, executor)
        for ci, _ in enumerate(chunks):
            v_rows, v_imgs = collect_chunk(next_futs)
            if ci + 1 < len(chunks):
                next_futs = submit_chunk(chunks[ci + 1], base_img_dir, args.max_side, args.ext_crop_bottom_pct, executor)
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
                    "external",
                    r["source"],
                    r["image_path"],
                    r["split"],
                    str(r["base_color"]).strip().lower(),
                    f"{float(r['base_conf']):.5f}",
                    COLORS[c_idx],
                    f"{float(p_row[c_idx]):.5f}",
                    f"{float(m_val):.5f}",
                ])
                w_prob.writerow(
                    [r["image_path"], r["source"], r["split"], f"{float(m_val):.5f}"]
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

    if not args.no_merge:
        merge_upgraded(base_csv, out_reann, out_merged)


if __name__ == "__main__":
    main()
