#!/usr/bin/env python3
"""
Targeted `hue_rule` tie-breaker pass using `cyankiwi/Qwen3-VL-30B-A3B-Instruct-AWQ-4bit`
ONLY on ambiguous External `gray` rows (`color == "gray"` and `color_conf < 0.75`).

Rescues muted/glare-washed green, brown, blue, red, and black cars without hurting
true Silver/Grey recall across the rest of the dataset.

Writes:
  - `tiebreak_gray_hue_rule.csv`
  - `annotations_smart_merged_v2.csv`
"""

import csv
import json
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
    collect_chunk,
    decode_letter_logprobs,
    submit_chunk,
)

MODEL_ID = "cyankiwi/Qwen3-VL-30B-A3B-Instruct-AWQ-4bit"
DATA_DIR = Path(paths.ANNOT_OUT_DIR) / "annotation_run4_external_complete"


def build_hue_rule_prompt() -> str:
    opts = "\n".join(f"{l}) {c}" for l, c in zip(COLOR_LETTERS, COLORS))
    return (
        "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
        "What is the main body color of the vehicle in this image? "
        "Choose gray or silver only if there is no visible color tint; dark or muted green, brown, blue, or red paint should be labeled green, brown, blue, or red.\n"
        f"Options:\n{opts}\nAnswer with the letter only."
        "<|im_end|>\n<|im_start|>assistant\n"
    )


def main():
    in_csv = DATA_DIR / "annotations_smart_merged.csv"
    out_tb = DATA_DIR / "tiebreak_gray_hue_rule.csv"
    out_merged = DATA_DIR / "annotations_smart_merged_v2.csv"
    flags_json = DATA_DIR / "review_flags.json"
    base_img_dir = Path(paths.EXT_DATASETS_DIR)

    df = pd.read_csv(in_csv, low_memory=False)
    df["color_conf"] = pd.to_numeric(df["color_conf"], errors="coerce").fillna(-1.0)
    mask = (df["domain"] == "external") & (df["color"].astype(str).str.lower() == "gray") & (df["color_conf"] < 0.75)
    sub = df[mask].copy().reset_index(drop=True)
    sub["image_path"] = sub["path"]
    sub["bbox_x1"] = -1

    print(f"[Tiebreak] Ambiguous External gray rows (conf < 0.75): {len(sub):,}", flush=True)
    if len(sub) == 0:
        print("[Done] No ambiguous gray rows found.")
        return

    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=MODEL_ID,
        dtype="auto",
        limit_mm_per_prompt={"image": 1},
        trust_remote_code=True,
        max_model_len=1024,
        max_num_seqs=64,
        gpu_memory_utilization=0.92,
        enable_prefix_caching=True,
    )
    sampling = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
    prompt = build_hue_rule_prompt()

    records = sub.to_dict("records")
    chunk_size = 512
    chunks = [records[i : i + chunk_size] for i in range(0, len(records), chunk_size)]

    updates = {}
    t0 = time.perf_counter()
    done = 0
    with (
        open(out_tb, "w", newline="", encoding="utf-8") as f_out,
        ThreadPoolExecutor(max_workers=8) as ex,
    ):
        w = csv.writer(f_out)
        w.writerow(["source", "path", "split", "old_color", "old_conf", "new_color", "new_conf", "option_mass"])
        next_futs = submit_chunk(chunks[0], base_img_dir, 336, 0.0, ex)
        for ci, _ in enumerate(chunks):
            v_rows, v_imgs = collect_chunk(next_futs)
            if ci + 1 < len(chunks):
                next_futs = submit_chunk(chunks[ci + 1], base_img_dir, 336, 0.0, ex)
            if not v_imgs:
                continue
            inputs = [{"prompt": prompt, "multi_modal_data": {"image": im}} for im in v_imgs]
            outs = llm.generate(inputs, sampling_params=sampling, use_tqdm=False)
            probs, mass = decode_letter_logprobs(outs, COLORS, COLOR_LETTERS)
            for r, p_row, m_val in zip(v_rows, probs, mass):
                ci_max = int(p_row.argmax())
                nc, np_val = COLORS[ci_max], float(p_row[ci_max])
                p = str(r["image_path"])
                w.writerow([r["source"], p, r["split"], "gray", f"{float(r['color_conf']):.5f}", nc, f"{np_val:.5f}", f"{float(m_val):.5f}"])
                # Adopt the hue_rule prediction
                updates[p] = (nc, np_val)
            done += len(v_imgs)
            dt = time.perf_counter() - t0
            print(f"[Chunk {ci+1:02d}/{len(chunks)}] {done:,}/{len(records):,} | avg={done/max(dt,1e-6):.1f} img/s", flush=True)

    # Apply updates + manual flags
    rescued = 0
    rescued_counts = {}
    is_ext = df["domain"] == "external"
    for idx in df.index[is_ext]:
        p = str(df.at[idx, "path"])
        if p in updates:
            nc, np_val = updates[p]
            df.at[idx, "color"] = nc
            df.at[idx, "color_conf"] = np_val
            if nc != "gray":
                rescued += 1
                rescued_counts[nc] = rescued_counts.get(nc, 0) + 1

    if flags_json.is_file():
        flags = json.loads(flags_json.read_text(encoding="utf-8"))
        corr_lut = {
            str(p): str(info.get("corrected_color", "")).strip().lower()
            for p, info in flags.items()
            if info.get("corrected_color")
        }
        for idx in df.index[is_ext]:
            p = str(df.at[idx, "path"])
            if p in corr_lut:
                df.at[idx, "color"] = corr_lut[p]
                df.at[idx, "color_conf"] = 1.0

    df.to_csv(out_merged, index=False)
    ext = df[df["domain"] == "external"]
    print(f"\n[Done] Saved {out_merged}")
    print(f"  Rescued from ambiguous gray -> other color: {rescued:,} / {len(updates):,}")
    for k, v in sorted(rescued_counts.items(), key=lambda x: -x[1]):
        print(f"    gray -> {k:8s}: {v:,}")
    print(f"  External conf >= 0.75: {(ext['color_conf'] >= 0.75).sum():,} / {len(ext):,} ({100*(ext['color_conf']>=0.75).mean():.2f}%)")


if __name__ == "__main__":
    main()
