#!/usr/bin/env python3
"""
Annotate missing External vehicle color labels (and optional 9-class body type)
using Qwen/Qwen3-VL-8B-Instruct in native bfloat16 via vLLM (default) or HF.

Key features:
  - Targets External rows in `run6/splits_1235models/{train,val,test}.csv` absent
    from `main_branch_artifacts/annotation_run3_updated/annotations.csv` (212,797 images).
  - Exact Run 3 champion prompt (`letters` scoring over A..M 13 colors, max_side=336).
  - No bottom crop by default (`--ext-crop-bottom-pct 0.0`).
  - vLLM throughput tuning: `max_tokens=1`, `enable_prefix_caching=True`,
    `ThreadPoolExecutor` background image prefetching across chunks.
  - Saves full 13-class softmax probability sidecar (`p_white..p_other`, `option_mass`).
  - Train-first ordering (`train` -> `val` -> `test`), chunked disk flush, `--resume`.
  - Built-in `--parity-check N` mode against existing `run3_letters` External labels.
  - Optional `--also-body-type` second pass reusing the already-decoded PIL images.
  - Merges into `main_branch_artifacts/annotation_run4_external_complete/annotations.csv`.
"""

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
MOBILENET_DIR = SCRIPT_DIR.parent.parent
if str(MOBILENET_DIR) not in sys.path:
    sys.path.insert(0, str(MOBILENET_DIR))

import paths
from annotations.body_type.class_wise.taxonomy import BODY_TYPES

COLORS = [
    "white", "black", "silver", "gray", "red", "blue",
    "green", "yellow", "orange", "brown", "beige", "gold", "other",
]
COLOR_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: len(COLORS)]
BODY_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: len(BODY_TYPES)]

DEFAULT_MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
DEFAULT_EXT_SPLITS_DIR = MOBILENET_DIR / "run6" / "splits_1235models"
DEFAULT_BASE_ANN_CSV = Path(paths.ANNOT_OUT_DIR) / "annotation_run3_updated" / "annotations.csv"
DEFAULT_OUT_DIR = Path(paths.ANNOT_OUT_DIR) / "annotation_run4_external_complete"

SPLIT_ORDER = {"train": 0, "val": 1, "test": 2}


def build_color_prompt() -> str:
    options = "\n".join(f"{l}) {c}" for l, c in zip(COLOR_LETTERS, COLORS))
    return (
        "What is the main body color of the vehicle in this image?\n"
        f"Options:\n{options}\nAnswer with the letter only."
    )


def build_body_prompt() -> str:
    options = "\n".join(f"{l}) {bt}" for l, bt in zip(BODY_LETTERS, BODY_TYPES))
    return (
        "What is the body type of the vehicle in this image?\n"
        f"Options:\n{options}\nAnswer with the letter only."
    )


def resolve_ext_path(raw_p: str, base_dir: Path) -> str:
    p = str(raw_p)
    if os.path.isabs(p) and os.path.exists(p):
        return p
    if "/external_resized_512/" in p:
        return str(base_dir / p.split("/external_resized_512/", 1)[1].lstrip("/"))
    if not os.path.isabs(p):
        return str(base_dir / p.lstrip("/"))
    return p


def load_and_prep(
    abs_path: str,
    max_side: int = 336,
    crop_bottom_pct: float = 0.0,
    bbox: Optional[Tuple[int, int, int, int]] = None,
) -> Optional[Image.Image]:
    try:
        with Image.open(abs_path) as im:
            im = im.convert("RGB")
            w, h = im.size
            if bbox is not None and bbox[0] >= 0:
                x1, y1, x2, y2 = bbox
                x1 = max(0, min(x1, w - 1))
                y1 = max(0, min(y1, h - 1))
                x2 = max(x1 + 1, min(x2, w))
                y2 = max(y1 + 1, min(y2, h))
                im = im.crop((x1, y1, x2, y2))
            elif crop_bottom_pct > 0.0:
                bottom_h = max(20, int(h * (1.0 - crop_bottom_pct)))
                im = im.crop((0, 0, w, bottom_h))
            if max(im.size) > max_side:
                s = max_side / max(im.size)
                im = im.resize(
                    (max(28, round(im.width * s)), max(28, round(im.height * s))),
                    Image.BILINEAR,
                )
            else:
                im = im.copy()
            return im
    except Exception as e:
        print(f"[WARN] Failed to load {abs_path}: {e}", file=sys.stderr, flush=True)
        return None


def _load_one_row(
    r: dict,
    base_dir: Path,
    max_side: int,
    crop_bottom_pct: float,
) -> Tuple[dict, Optional[Image.Image]]:
    bbox = None
    if r.get("bbox_x1", -1) >= 0:
        bbox = (int(r["bbox_x1"]), int(r["bbox_y1"]), int(r["bbox_x2"]), int(r["bbox_y2"]))
    im = load_and_prep(
        resolve_ext_path(r["image_path"], base_dir),
        max_side=max_side,
        crop_bottom_pct=crop_bottom_pct,
        bbox=bbox,
    )
    return r, im


def submit_chunk(
    rows: List[dict],
    base_dir: Path,
    max_side: int,
    crop_bottom_pct: float,
    executor: ThreadPoolExecutor,
) -> list:
    return [executor.submit(_load_one_row, r, base_dir, max_side, crop_bottom_pct) for r in rows]


def collect_chunk(futures: list) -> Tuple[List[dict], List[Image.Image]]:
    valid_rows, valid_imgs = [], []
    for fut in futures:
        r, im = fut.result()
        if im is not None:
            valid_rows.append(r)
            valid_imgs.append(im)
    return valid_rows, valid_imgs


def decode_letter_logprobs(
    outputs,
    labels: List[str],
    letters: str,
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(labels)
    all_probs = np.zeros((len(outputs), n), dtype=np.float32)
    all_mass = np.zeros(len(outputs), dtype=np.float32)

    for i, out in enumerate(outputs):
        text = out.outputs[0].text.strip()
        probs = np.zeros(n, dtype=np.float32)
        mass = 0.0
        has_lp = False

        lp_list = out.outputs[0].logprobs
        if lp_list:
            first_tok = lp_list[0]
            lp_map: Dict[str, float] = {}
            for lp_obj in first_tok.values():
                tok = (lp_obj.decoded_token or "").strip()
                if not tok:
                    continue
                if tok not in lp_map or lp_obj.logprob > lp_map[tok]:
                    lp_map[tok] = lp_obj.logprob

            raw = np.zeros(n, dtype=np.float64)
            for idx in range(n):
                up, lo = letters[idx], letters[idx].lower()
                best = max(lp_map.get(up, -999.0), lp_map.get(lo, -999.0))
                if best > -900.0:
                    raw[idx] = np.exp(best)
            mass = float(raw.sum())
            if mass > 1e-12:
                probs = (raw / mass).astype(np.float32)
                has_lp = True

        if not has_lp:
            matched = None
            for idx in range(n):
                if text.startswith(letters[idx]) or text.startswith(letters[idx].lower()):
                    matched = idx
                    break
            if matched is None:
                tl = text.lower()
                for idx, lbl in enumerate(labels):
                    if lbl in tl:
                        matched = idx
                        break
            if matched is None:
                matched = n - 1
            probs[matched] = 1.0
            mass = 1.0

        all_probs[i] = probs
        all_mass[i] = mass

    return all_probs, all_mass


class VLLMAnnotator:
    def __init__(
        self,
        model_id: str,
        gpu_memory_utilization: float = 0.88,
        max_model_len: int = 2048,
        dtype: str = "bfloat16",
    ):
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        from vllm import LLM, SamplingParams

        print(f"[vLLM] Loading {model_id} (dtype={dtype}, prefix_caching=True)...")
        self.llm = LLM(
            model=model_id,
            dtype=dtype,
            limit_mm_per_prompt={"image": 1},
            trust_remote_code=True,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            enable_prefix_caching=True,
        )
        self.sampling = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
        self.color_prompt = (
            "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
            f"{build_color_prompt()}<|im_end|>\n<|im_start|>assistant\n"
        )
        self.body_prompt = (
            "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
            f"{build_body_prompt()}<|im_end|>\n<|im_start|>assistant\n"
        )

    def predict_color(self, images: List[Image.Image]) -> Tuple[np.ndarray, np.ndarray]:
        inputs = [{"prompt": self.color_prompt, "multi_modal_data": {"image": im}} for im in images]
        outputs = self.llm.generate(inputs, sampling_params=self.sampling, use_tqdm=False)
        return decode_letter_logprobs(outputs, COLORS, COLOR_LETTERS)

    def predict_body(self, images: List[Image.Image]) -> Tuple[np.ndarray, np.ndarray]:
        inputs = [{"prompt": self.body_prompt, "multi_modal_data": {"image": im}} for im in images]
        outputs = self.llm.generate(inputs, sampling_params=self.sampling, use_tqdm=False)
        return decode_letter_logprobs(outputs, BODY_TYPES, BODY_LETTERS)


class HFAnnotator:
    def __init__(self, model_id: str, max_side: int = 336):
        sys.path.insert(0, str(Path(paths.ARCHIVE_DIR) / "mobilenet_archive" / "annotation"))
        from color_heads import Qwen3VLHead

        self.head = Qwen3VLHead(
            model_id=model_id,
            max_side=max_side,
            scoring="letters",
            prompt_style="short",
            load_in_4bit=False,
        )

    def predict_color(self, images: List[Image.Image]) -> Tuple[np.ndarray, np.ndarray]:
        return self.head.predict_proba(images)

    def predict_body(self, images: List[Image.Image]) -> Tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError("--also-body-type is supported on --backend vllm only.")


def build_queue(
    ext_splits_dir: Path,
    base_ann_csv: Path,
    include_low_conf: bool = False,
    splits: Optional[List[str]] = None,
) -> pd.DataFrame:
    ann = pd.read_csv(base_ann_csv, usecols=["domain", "path", "color", "color_conf"])
    ann["color_conf"] = pd.to_numeric(ann["color_conf"], errors="coerce").fillna(-1.0)
    if include_low_conf:
        valid_mask = ann["color"].notna() & (ann["color"].astype(str) != "-1") & (ann["color_conf"] >= 0.75)
    else:
        valid_mask = ann["color"].notna() & (ann["color"].astype(str) != "-1")
    covered_ext = set(ann.loc[(ann["domain"] == "external") & valid_mask, "path"].astype(str))
    covered_names = {Path(p).name for p in covered_ext}

    use_splits = splits or ["train", "val", "test"]
    dfs = []
    for s in use_splits:
        csv_p = ext_splits_dir / f"{s}.csv"
        if not csv_p.exists():
            continue
        df = pd.read_csv(csv_p, usecols=lambda c: c in {"image_path", "source", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"})
        df["split"] = s
        dfs.append(df)
    ext = pd.concat(dfs, ignore_index=True)

    p_str = ext["image_path"].astype(str)
    names = p_str.map(lambda p: Path(p).name)
    missing = ext[~(p_str.isin(covered_ext) | names.isin(covered_names))].copy()
    missing["_order"] = missing["split"].map(SPLIT_ORDER).fillna(9)
    missing = missing.sort_values(["_order", "source", "image_path"]).drop(columns=["_order"]).reset_index(drop=True)
    return missing


def merge_annotations(base_ann_csv: Path, new_ann_csv: Path, out_merged_csv: Path) -> None:
    print(f"[Merge] Reading base: {base_ann_csv}")
    base = pd.read_csv(base_ann_csv, usecols=["domain", "source", "path", "split", "color", "color_conf"], low_memory=False)
    print(f"[Merge] Reading new:  {new_ann_csv}")
    new = pd.read_csv(new_ann_csv, usecols=["domain", "source", "path", "split", "color", "color_conf"], low_memory=False)

    existing_ext = set(base.loc[base["domain"] == "external", "path"].astype(str))
    new_dedup = new[~new["path"].astype(str).isin(existing_ext)].copy()

    merged = pd.concat([base, new_dedup], ignore_index=True)
    out_merged_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_merged_csv, index=False)

    ext_ok = merged[(merged["domain"] == "external") & (pd.to_numeric(merged["color_conf"], errors="coerce") >= 0.75)]
    print(f"[Merge] Wrote {out_merged_csv} ({len(merged):,} total rows, +{len(new_dedup):,} added external rows)")
    print("[Merge] External conf>=0.75 by source:")
    print(ext_ok["source"].value_counts().to_string())


def main():
    parser = argparse.ArgumentParser(description="Annotate missing External vehicle colors via Qwen3-VL + vLLM.")
    parser.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--ext-splits-dir", default=str(DEFAULT_EXT_SPLITS_DIR))
    parser.add_argument("--ext-img-dir", default=paths.EXT_DATASETS_DIR)
    parser.add_argument("--base-ann-csv", default=str(DEFAULT_BASE_ANN_CSV))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--max-side", type=int, default=336)
    parser.add_argument("--ext-crop-bottom-pct", type=float, default=0.0, help="Bottom crop fraction (0.0 = no crop)")
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--prefetch-workers", type=int, default=8)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--splits", nargs="*", default=["train", "val", "test"])
    parser.add_argument("--include-low-conf", action="store_true")
    parser.add_argument("--also-body-type", action="store_true", help="Run a second pass for 9-class body type")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-images", type=int, default=0, help="Cap total images (0 = all missing)")
    parser.add_argument("--parity-check", type=int, default=0, help="Compare N already-annotated External rows vs base CSV")
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--no-merge", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    new_ann_csv = out_dir / "missing_external_annotated.csv"
    probs_csv = out_dir / "missing_external_color_probs.csv"
    merged_csv = out_dir / "annotations.csv"
    base_img_dir = Path(args.ext_img_dir)

    if args.merge_only:
        merge_annotations(Path(args.base_ann_csv), new_ann_csv, merged_csv)
        return

    # Parity check mode against already-annotated run3_letters External rows
    if args.parity_check > 0:
        ann = pd.read_csv(args.base_ann_csv, usecols=["domain", "source", "path", "color", "color_conf"])
        ext_ann = ann[
            (ann["domain"] == "external")
            & ann["color"].notna()
            & (pd.to_numeric(ann["color_conf"], errors="coerce") >= 0.75)
        ].copy()
        sample = ext_ann.sample(n=min(args.parity_check, len(ext_ann)), random_state=args.seed).reset_index(drop=True)
        rows = [
            {"image_path": r["path"], "source": r["source"], "split": "parity", "bbox_x1": -1}
            for r in sample.to_dict("records")
        ]
        print(f"[Parity] Testing {len(rows)} already-annotated External images (crop_bottom_pct={args.ext_crop_bottom_pct})...")
        annotator = (
            VLLMAnnotator(args.model_id, args.gpu_memory_utilization, args.max_model_len)
            if args.backend == "vllm"
            else HFAnnotator(args.model_id, args.max_side)
        )
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=args.prefetch_workers) as ex:
            v_rows, v_imgs = collect_chunk(submit_chunk(rows, base_img_dir, args.max_side, args.ext_crop_bottom_pct, ex))
        t_load = time.perf_counter() - t0
        t1 = time.perf_counter()
        c_probs, c_mass = annotator.predict_color(v_imgs)
        t_infer = time.perf_counter() - t1

        body_preds = None
        if args.also_body_type:
            t2 = time.perf_counter()
            b_probs, b_mass = annotator.predict_body(v_imgs)
            t_body = time.perf_counter() - t2
            body_preds = (b_probs, b_mass)
            print(f"[Parity] Body pass: {len(v_imgs)} imgs in {t_body:.2f}s ({len(v_imgs)/max(t_body,1e-6):.1f} img/s), mean_mass={b_mass.mean():.4f}")

        gt_lut = dict(zip(sample["path"].astype(str), sample["color"].astype(str).str.lower()))
        agree = 0
        for r, p_row in zip(v_rows, c_probs):
            pred = COLORS[int(p_row.argmax())]
            if pred == gt_lut[r["image_path"]]:
                agree += 1
        print(
            f"[Parity] Color: {len(v_imgs)} imgs | load={t_load:.2f}s | infer={t_infer:.2f}s "
            f"({len(v_imgs)/max(t_infer,1e-6):.1f} img/s) | mean_conf={c_probs.max(1).mean():.4f} | "
            f"mean_option_mass={c_mass.mean():.4f} | agreement_vs_base={agree}/{len(v_rows)} ({100*agree/max(1,len(v_rows)):.1f}%)"
        )
        # Save sample output for inspection
        parity_out = out_dir / "parity_check_results.csv"
        with open(parity_out, "w", newline="", encoding="utf-8") as f:
            cols = ["path", "source", "base_color", "vllm_color", "vllm_conf", "option_mass", "agree"]
            if body_preds is not None:
                cols += ["body_type", "body_conf", "body_mass"]
            w = csv.writer(f)
            w.writerow(cols)
            for idx, (r, p_row, m_val) in enumerate(zip(v_rows, c_probs, c_mass)):
                pred = COLORS[int(p_row.argmax())]
                base_c = gt_lut[r["image_path"]]
                out_row = [r["image_path"], r["source"], base_c, pred, f"{float(p_row.max()):.4f}", f"{float(m_val):.4f}", pred == base_c]
                if body_preds is not None:
                    bp, bm = body_preds[0][idx], body_preds[1][idx]
                    out_row += [BODY_TYPES[int(bp.argmax())], f"{float(bp.max()):.4f}", f"{float(bm):.4f}"]
                w.writerow(out_row)
        print(f"[Parity] Wrote {parity_out}")
        return

    # Full annotation queue
    queue_df = build_queue(
        Path(args.ext_splits_dir),
        Path(args.base_ann_csv),
        include_low_conf=args.include_low_conf,
        splits=args.splits,
    )
    print(f"[Queue] Total missing External rows: {len(queue_df):,}")
    if len(queue_df) > 0:
        print(queue_df["source"].value_counts().to_string())

    done_paths = set()
    if args.resume and new_ann_csv.exists():
        prev = pd.read_csv(new_ann_csv, usecols=["path"])
        done_paths = set(prev["path"].astype(str))
        before = len(queue_df)
        queue_df = queue_df[~queue_df["image_path"].astype(str).isin(done_paths)].reset_index(drop=True)
        print(f"[Resume] Skipping {before - len(queue_df):,} already-annotated rows; remaining: {len(queue_df):,}")

    if args.max_images > 0:
        queue_df = queue_df.head(args.max_images).reset_index(drop=True)
        print(f"[Cap] Running on first {len(queue_df):,} rows (--max-images {args.max_images})")

    if len(queue_df) == 0:
        print("[Done] Nothing left to annotate.")
        if not args.no_merge and new_ann_csv.exists():
            merge_annotations(Path(args.base_ann_csv), new_ann_csv, merged_csv)
        return

    annotator = (
        VLLMAnnotator(args.model_id, args.gpu_memory_utilization, args.max_model_len)
        if args.backend == "vllm"
        else HFAnnotator(args.model_id, args.max_side)
    )

    write_header = not (args.resume and new_ann_csv.exists() and new_ann_csv.stat().st_size > 0)
    write_prob_header = not (args.resume and probs_csv.exists() and probs_csv.stat().st_size > 0)

    ann_cols = ["domain", "source", "path", "split", "color", "color_conf", "option_mass"]
    if args.also_body_type:
        ann_cols += ["body_type", "body_conf", "body_mass"]
    prob_cols = ["path", "source", "split", "option_mass"] + [f"p_{c}" for c in COLORS]

    records = queue_df.to_dict("records")
    chunks = [records[i : i + args.chunk_size] for i in range(0, len(records), args.chunk_size)]

    t_start = time.perf_counter()
    total_done = 0

    with (
        open(new_ann_csv, "a", newline="", encoding="utf-8") as f_ann,
        open(probs_csv, "a", newline="", encoding="utf-8") as f_prob,
        ThreadPoolExecutor(max_workers=args.prefetch_workers) as executor,
    ):
        w_ann = csv.writer(f_ann)
        w_prob = csv.writer(f_prob)
        if write_header:
            w_ann.writerow(ann_cols)
        if write_prob_header:
            w_prob.writerow(prob_cols)

        # Prefetch chunk 0 before loop
        next_futs = submit_chunk(chunks[0], base_img_dir, args.max_side, args.ext_crop_bottom_pct, executor)

        for ci, _ in enumerate(chunks):
            v_rows, v_imgs = collect_chunk(next_futs)
            if ci + 1 < len(chunks):
                next_futs = submit_chunk(chunks[ci + 1], base_img_dir, args.max_side, args.ext_crop_bottom_pct, executor)

            if not v_imgs:
                continue

            t_c = time.perf_counter()
            c_probs, c_mass = annotator.predict_color(v_imgs)
            b_res = annotator.predict_body(v_imgs) if args.also_body_type else None
            dt_c = time.perf_counter() - t_c

            for idx, (r, p_row, m_val) in enumerate(zip(v_rows, c_probs, c_mass)):
                c_idx = int(p_row.argmax())
                row_out = [
                    "external",
                    r["source"],
                    r["image_path"],
                    r["split"],
                    COLORS[c_idx],
                    f"{float(p_row[c_idx]):.5f}",
                    f"{float(m_val):.5f}",
                ]
                if b_res is not None:
                    bp, bm = b_res[0][idx], b_res[1][idx]
                    b_idx = int(bp.argmax())
                    row_out += [BODY_TYPES[b_idx], f"{float(bp[b_idx]):.5f}", f"{float(bm):.5f}"]
                w_ann.writerow(row_out)

                w_prob.writerow(
                    [r["image_path"], r["source"], r["split"], f"{float(m_val):.5f}"]
                    + [f"{float(x):.5f}" for x in p_row]
                )

            f_ann.flush()
            f_prob.flush()

            total_done += len(v_imgs)
            elapsed = time.perf_counter() - t_start
            overall_ips = total_done / max(elapsed, 1e-6)
            chunk_ips = len(v_imgs) / max(dt_c, 1e-6)
            eta_min = (len(records) - total_done) / max(overall_ips, 1e-6) / 60.0
            print(
                f"[Chunk {ci + 1:03d}/{len(chunks)}] +{len(v_imgs)} imgs | total={total_done:,}/{len(records):,} | "
                f"chunk={chunk_ips:.1f} img/s | avg={overall_ips:.1f} img/s | "
                f"mean_mass={c_mass.mean():.3f} | ETA={eta_min:.1f} min",
                flush=True,
            )

    if not args.no_merge and args.max_images == 0:
        merge_annotations(Path(args.base_ann_csv), new_ann_csv, merged_csv)


if __name__ == "__main__":
    main()
