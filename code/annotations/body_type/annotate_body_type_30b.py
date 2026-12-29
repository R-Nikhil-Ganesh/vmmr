#!/usr/bin/env python3
"""
Full-dataset per-image 9-class Body Type annotation using
`cyankiwi/Qwen3-VL-30B-A3B-Instruct-AWQ-4bit` via vLLM.

Winning `boundary_aware` prompt (~70 img/s on RTX 4090, 90.0% Tier-2 audit agree).
Zero cropping on both PlatesMania and External (preserves rooflines, wheels, bumpers).
Processes External (290,765) first, then PlatesMania (1,093,501) = 1,384,266 total.

Outputs in `--out-dir` (default: `main_branch_artifacts/annotation_run5_body_type`):
  - `body_type_annotated.csv` (domain, source, split, path, class_name, label, map_body_type, body_type, body_conf, option_mass)
  - `body_type_probs.csv`     (domain, source, split, path, option_mass, p_sedan..p_motorcycle)
And auto-builds:
  - `main_branch_artifacts/unified_dataset_1235/unified_dataset_1235.csv`
"""

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
ANNOTATIONS_DIR = SCRIPT_DIR.parent
COLOR_DIR = ANNOTATIONS_DIR / "color"
MOBILENET_DIR = ANNOTATIONS_DIR.parent
if str(MOBILENET_DIR) not in sys.path:
    sys.path.insert(0, str(MOBILENET_DIR))
if str(COLOR_DIR) not in sys.path:
    sys.path.insert(0, str(COLOR_DIR))

import paths
from annotations.body_type.class_wise.taxonomy import BODY_TYPES
from annotate_external_missing import decode_letter_logprobs, resolve_ext_path
from reannotate_pm_color_30b import resolve_pm_path

DEFAULT_MODEL_ID = "cyankiwi/Qwen3-VL-30B-A3B-Instruct-AWQ-4bit"
DEFAULT_OUT_DIR = Path(paths.ANNOT_OUT_DIR) / "annotation_run5_body_type"
DEFAULT_COLOR_CSV = Path(paths.ANNOT_OUT_DIR) / "annotation_run4_external_complete" / "annotations_color_complete.csv"
DEFAULT_UNIFIED_CSV = Path(paths.ANNOT_OUT_DIR) / "unified_dataset_1235" / "unified_dataset_1235.csv"
BODY_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: len(BODY_TYPES)]


def build_boundary_aware_prompt() -> str:
    opts = "\n".join(f"{l}) {bt}" for l, bt in zip(BODY_LETTERS, BODY_TYPES))
    return (
        "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
        "What is the body type of the vehicle in this image? "
        "Note: wagon is a low sedan-height car with an extended rear roof/cargo area; "
        "hatchback is a compact 2-box car with a short rear liftgate; "
        "suv is tall with high ground clearance; coupe is a 2-door fixed-roof car.\n"
        f"Options:\n{opts}\nAnswer with the letter only."
        "<|im_end|>\n<|im_start|>assistant\n"
    )


def load_uncropped_row(
    r: dict,
    pm_dir: Path,
    ext_dir: Path,
    max_side: int,
) -> Tuple[dict, Optional[Image.Image]]:
    abs_p = (
        resolve_pm_path(r["path"], pm_dir)
        if r["domain"] == "platesmania"
        else resolve_ext_path(r["path"], ext_dir)
    )
    try:
        with Image.open(abs_p) as im:
            im = im.convert("RGB")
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


def submit_rows(rows, pm_dir: Path, ext_dir: Path, max_side: int, executor: ThreadPoolExecutor):
    return [executor.submit(load_uncropped_row, r, pm_dir, ext_dir, max_side) for r in rows]


def collect_rows(futures):
    v_rows, v_imgs = [], []
    for fut in futures:
        r, im = fut.result()
        if im is not None:
            v_rows.append(r)
            v_imgs.append(im)
    return v_rows, v_imgs


def build_queue(scope: str, bmap: dict) -> pd.DataFrame:
    dfs = []
    if scope in ("external", "all"):
        ext = pd.read_csv(
            MOBILENET_DIR / "run6" / "splits_1235models" / "all_splits.csv",
            usecols=["image_path", "label", "class_name", "source", "split"],
        )
        ext["domain"] = "external"
        ext["path"] = ext["image_path"].astype(str)
        ext["map_body_type"] = ext["class_name"].map(bmap).fillna("")
        dfs.append(ext[["domain", "source", "split", "path", "class_name", "label", "map_body_type"]])

    if scope in ("pm", "all"):
        lmap = json.loads(Path(paths.PM_LABEL_MAP).read_text())
        idx_to_cls = {int(k): v for k, v in lmap["idx_to_class"].items()}
        pm = pd.read_csv(paths.PM_MANIFEST_CSV)
        pcol = "image_path" if "image_path" in pm.columns else "image_rel_path"
        pm["domain"] = "platesmania"
        pm["source"] = "platesmania"
        pm["path"] = pm[pcol].astype(str).map(lambda p: p[7:] if p.startswith("images/") else p)
        pm["class_name"] = pm["label"].map(idx_to_cls).fillna("")
        pm["map_body_type"] = pm["class_name"].map(bmap).fillna("")
        dfs.append(pm[["domain", "source", "split", "path", "class_name", "label", "map_body_type"]])

    return pd.concat(dfs, ignore_index=True)


def build_unified_manifest(body_csv: Path, color_csv: Path, out_csv: Path) -> None:
    print(f"[Unify] Joining {color_csv} + {body_csv} -> {out_csv} ...", flush=True)
    col = pd.read_csv(color_csv, usecols=["domain", "source", "split", "path", "color", "color_conf"], low_memory=False)
    bt = pd.read_csv(body_csv, low_memory=False)

    col["_key"] = col["domain"].astype(str) + "|" + col["path"].astype(str)
    bt["_key"] = bt["domain"].astype(str) + "|" + bt["path"].astype(str)

    bt_dedup = bt.drop_duplicates("_key")[["_key", "class_name", "label", "map_body_type", "body_type", "body_conf"]]
    unified = col.merge(bt_dedup, on="_key", how="left").drop(columns=["_key"])
    unified["make"] = unified["class_name"].astype(str).str.split("/", n=1).str[0]
    unified["model"] = unified["class_name"].astype(str).str.split("/", n=1).str[1].fillna("")

    cols = [
        "domain", "source", "split", "path", "label", "class_name", "make", "model",
        "color", "color_conf", "body_type", "body_conf", "map_body_type",
    ]
    unified = unified[cols]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    unified.to_csv(out_csv, index=False)

    bt_ok = pd.to_numeric(unified["body_conf"], errors="coerce").fillna(-1.0) >= 0.75
    col_ok = pd.to_numeric(unified["color_conf"], errors="coerce").fillna(-1.0) >= 0.75
    print(f"[Unify] Saved {out_csv} ({len(unified):,} rows)")
    print(f"  color conf >= 0.75: {col_ok.sum():,} ({100*col_ok.mean():.2f}%)")
    print(f"  body  conf >= 0.75: {bt_ok.sum():,} ({100*bt_ok.mean():.2f}%)")
    print(f"  body == map agree:  {(unified['body_type'] == unified['map_body_type']).mean()*100:.2f}%")


def main():
    parser = argparse.ArgumentParser(description="Annotate per-image 9-class Body Type via Qwen3-VL-30B-A3B AWQ (zero crops).")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--scope", choices=["all", "external", "pm"], default="all")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--color-csv", default=str(DEFAULT_COLOR_CSV))
    parser.add_argument("--unified-csv", default=str(DEFAULT_UNIFIED_CSV))
    parser.add_argument("--max-side", type=int, default=336)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--prefetch-workers", type=int, default=8)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--max-model-len", type=int, default=1024)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    parser.add_argument("--max-images", type=int, default=0, help="Cap images for smoke tests (0 = full queue)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-unify", action="store_true")
    parser.add_argument("--unify-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_ann = out_dir / "body_type_annotated.csv"
    out_probs = out_dir / "body_type_probs.csv"

    if args.unify_only:
        build_unified_manifest(out_ann, Path(args.color_csv), Path(args.unified_csv))
        return

    bmap = json.loads((MOBILENET_DIR / "annotations" / "body_type" / "class_wise" / "data" / "body_type_map_1235.json").read_text())["class_to_body_type"]
    queue = build_queue(args.scope, bmap)
    print(f"[Queue] scope={args.scope} | total={len(queue):,}", flush=True)
    print(queue["domain"].value_counts().to_string(), flush=True)

    if args.resume and out_ann.exists():
        prev = pd.read_csv(out_ann, usecols=["domain", "path"])
        done_keys = set(prev["domain"].astype(str) + "|" + prev["path"].astype(str))
        before = len(queue)
        q_keys = queue["domain"].astype(str) + "|" + queue["path"].astype(str)
        queue = queue[~q_keys.isin(done_keys)].reset_index(drop=True)
        print(f"[Resume] Skipping {before - len(queue):,}; remaining: {len(queue):,}", flush=True)

    if args.max_images > 0:
        queue = queue.head(args.max_images).reset_index(drop=True)
        print(f"[Cap] Running on first {len(queue):,} rows (--max-images {args.max_images})", flush=True)

    if len(queue) == 0:
        print("[Done] Nothing left to annotate.", flush=True)
        if not args.no_unify:
            build_unified_manifest(out_ann, Path(args.color_csv), Path(args.unified_csv))
        return

    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    from vllm import LLM, SamplingParams

    print(f"[vLLM] Loading {args.model_id} (boundary_aware, zero crops)...", flush=True)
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
    prompt = build_boundary_aware_prompt()

    pm_dir = Path(paths.PM_IMG_DIR)
    ext_dir = Path(paths.EXT_DATASETS_DIR)
    write_hdr = not (args.resume and out_ann.exists() and out_ann.stat().st_size > 0)
    write_phdr = not (args.resume and out_probs.exists() and out_probs.stat().st_size > 0)

    records = queue.to_dict("records")
    chunks = [records[i : i + args.chunk_size] for i in range(0, len(records), args.chunk_size)]
    t_start = time.perf_counter()
    total_done = 0

    with (
        open(out_ann, "a", newline="", encoding="utf-8") as f_ann,
        open(out_probs, "a", newline="", encoding="utf-8") as f_prob,
        ThreadPoolExecutor(max_workers=args.prefetch_workers) as executor,
    ):
        w_ann = csv.writer(f_ann)
        w_prob = csv.writer(f_prob)
        if write_hdr:
            w_ann.writerow(["domain", "source", "split", "path", "class_name", "label", "map_body_type", "body_type", "body_conf", "option_mass"])
        if write_phdr:
            w_prob.writerow(["domain", "source", "split", "path", "option_mass"] + [f"p_{bt}" for bt in BODY_TYPES])

        next_futs = submit_rows(chunks[0], pm_dir, ext_dir, args.max_side, executor)
        for ci, _ in enumerate(chunks):
            v_rows, v_imgs = collect_rows(next_futs)
            if ci + 1 < len(chunks):
                next_futs = submit_rows(chunks[ci + 1], pm_dir, ext_dir, args.max_side, executor)
            if not v_imgs:
                continue

            t0 = time.perf_counter()
            inputs = [{"prompt": prompt, "multi_modal_data": {"image": im}} for im in v_imgs]
            outs = llm.generate(inputs, sampling_params=sampling, use_tqdm=False)
            b_probs, b_mass = decode_letter_logprobs(outs, BODY_TYPES, BODY_LETTERS)
            dt = time.perf_counter() - t0

            for r, p_row, m_val in zip(v_rows, b_probs, b_mass):
                bi = int(p_row.argmax())
                w_ann.writerow([
                    r["domain"], r["source"], r["split"], r["path"], r["class_name"], r["label"],
                    r["map_body_type"], BODY_TYPES[bi], f"{float(p_row[bi]):.5f}", f"{float(m_val):.5f}",
                ])
                w_prob.writerow(
                    [r["domain"], r["source"], r["split"], r["path"], f"{float(m_val):.5f}"]
                    + [f"{float(x):.5f}" for x in p_row]
                )
            f_ann.flush()
            f_prob.flush()

            total_done += len(v_imgs)
            elapsed = time.perf_counter() - t_start
            avg_ips = total_done / max(elapsed, 1e-6)
            eta_min = (len(records) - total_done) / max(avg_ips, 1e-6) / 60.0
            print(
                f"[Chunk {ci+1:04d}/{len(chunks)}] +{len(v_imgs)} | total={total_done:,}/{len(records):,} | "
                f"chunk={len(v_imgs)/max(dt,1e-6):.1f} img/s | avg={avg_ips:.1f} img/s | "
                f"mean_mass={b_mass.mean():.3f} | ETA={eta_min:.1f} min",
                flush=True,
            )

    if not args.no_unify and args.max_images == 0:
        build_unified_manifest(out_ann, Path(args.color_csv), Path(args.unified_csv))


if __name__ == "__main__":
    main()
