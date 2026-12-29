#!/usr/bin/env python3
"""
Fast A/B/C prompt test for 9-class Body Type annotation using
`cyankiwi/Qwen3-VL-30B-A3B-Instruct-AWQ-4bit` via vLLM (zero crops on PM & EXT).

Compares 3 prompts:
  1. `baseline`         — plain A..I option list
  2. `boundary_aware`   — adds 1-sentence boundary rule for wagon/hatchback/suv/coupe
  3. `feature_examples` — concise defining visual cues inline on each option letter

Benchmarks on:
  - ~360 stratified rows across all 9 body types (40 per class) from PM + External
    against `body_type_map_1235.json`
  - ~90 rows from `tier2_per_image.csv` (multi-body / audited samples) against `vlm_pred`
"""

import json
import os
import sys
import time
from pathlib import Path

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

MODEL_ID = "cyankiwi/Qwen3-VL-30B-A3B-Instruct-AWQ-4bit"
BODY_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: len(BODY_TYPES)]

FEATURE_LINES = [
    ("sedan",       "3-box profile, separate enclosed trunk, low ride height"),
    ("suv",         "tall boxy/crossover body, high ground clearance, rear hatch"),
    ("hatchback",   "compact 2-box, short rear overhang, steep liftgate"),
    ("coupe",       "2-door fixed roof, low sporty/sloping roofline"),
    ("convertible", "open-top, soft or retractable roof, roadster/cabriolet"),
    ("wagon",       "low sedan-height body with extended rear roof and long cargo area"),
    ("pickup",      "enclosed truck cab with open rear cargo bed"),
    ("van",         "tall monovolume/boxy minivan, MPV, or cargo/passenger van"),
    ("motorcycle",  "two- or three-wheeled motorbike or scooter"),
]


def load_uncropped(abs_path: str, max_side: int = 336):
    try:
        with Image.open(abs_path) as im:
            im = im.convert("RGB")
            if max(im.size) > max_side:
                s = max_side / max(im.size)
                im = im.resize(
                    (max(28, round(im.width * s)), max(28, round(im.height * s))),
                    Image.BILINEAR,
                )
            else:
                im = im.copy()
            return im
    except Exception:
        return None


def main():
    pm_dir = Path(paths.PM_IMG_DIR)
    ext_dir = Path(paths.EXT_DATASETS_DIR)

    bmap = json.loads((MOBILENET_DIR / "annotations" / "body_type" / "class_wise" / "data" / "body_type_map_1235.json").read_text())["class_to_body_type"]

    # 1. Stratified sample across all 9 body types from PM + EXT (zero crops)
    pm = pd.read_csv(paths.PM_MANIFEST_CSV)
    pcol = "image_path" if "image_path" in pm.columns else "image_rel_path"
    lmap = json.loads(Path(paths.PM_LABEL_MAP).read_text())
    idx_to_cls = {int(k): v for k, v in lmap["idx_to_class"].items()}
    pm["class_name"] = pm["label"].map(idx_to_cls)
    pm["map_bt"] = pm["class_name"].map(bmap)
    pm["domain"] = "platesmania"
    pm["path"] = pm[pcol].astype(str).map(lambda p: p[7:] if p.startswith("images/") else p)

    ext = pd.read_csv(MOBILENET_DIR / "run6" / "splits_1235models" / "all_splits.csv", usecols=["image_path", "class_name", "source"])
    ext["map_bt"] = ext["class_name"].map(bmap)
    ext["domain"] = "external"
    ext["path"] = ext["image_path"].astype(str)

    pool = pd.concat([
        pm[["domain", "path", "class_name", "map_bt"]].dropna(subset=["map_bt"]).sample(n=100000, random_state=42),
        ext[["domain", "path", "class_name", "map_bt"]].dropna(subset=["map_bt"]).sample(n=50000, random_state=42),
    ], ignore_index=True)

    parts = []
    for bt in BODY_TYPES:
        sub = pool[pool["map_bt"] == bt]
        parts.append(sub.sample(n=min(40, len(sub)), random_state=42))
    strat = pd.concat(parts, ignore_index=True)

    strat_imgs, strat_gt, strat_dom = [], [], []
    for r in strat.itertuples():
        abs_p = resolve_pm_path(r.path, pm_dir) if r.domain == "platesmania" else resolve_ext_path(r.path, ext_dir)
        im = load_uncropped(abs_p, max_side=336)
        if im is not None:
            strat_imgs.append(im)
            strat_gt.append(r.map_bt)
            strat_dom.append(r.domain)

    # 2. Tier 2 audited sample (multi-body / checked rows)
    t2 = pd.read_csv(MOBILENET_DIR / "annotations" / "body_type" / "class_wise" / "data" / "tier2_per_image.csv")
    t2_s = t2.sample(n=min(90, len(t2)), random_state=42).reset_index(drop=True)
    t2_imgs, t2_gt = [], []
    for r in t2_s.itertuples():
        abs_p = str(r.image_path)
        if not os.path.exists(abs_p):
            continue
        im = load_uncropped(abs_p, max_side=336)
        if im is not None:
            t2_imgs.append(im)
            t2_gt.append(str(r.vlm_pred).strip().lower())

    print(f"[Setup] Loaded {len(strat_imgs)} stratified imgs (9 classes) + {len(t2_imgs)} tier2 audit imgs (zero crops)", flush=True)

    opts_plain = "\n".join(f"{l}) {bt}" for l, bt in zip(BODY_LETTERS, BODY_TYPES))
    opts_feat = "\n".join(f"{l}) {bt}: {desc}" for l, (bt, desc) in zip(BODY_LETTERS, FEATURE_LINES))

    PROMPTS = {
        "baseline": (
            f"What is the body type of the vehicle in this image?\nOptions:\n{opts_plain}\nAnswer with the letter only."
        ),
        "boundary_aware": (
            "What is the body type of the vehicle in this image? "
            "Note: wagon is a low sedan-height car with an extended rear roof/cargo area; "
            "hatchback is a compact 2-box car with a short rear liftgate; "
            "suv is tall with high ground clearance; coupe is a 2-door fixed-roof car.\n"
            f"Options:\n{opts_plain}\nAnswer with the letter only."
        ),
        "feature_examples": (
            f"What is the body type of the vehicle in this image?\nOptions:\n{opts_feat}\nAnswer with the letter only."
        ),
    }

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

    for name, body in PROMPTS.items():
        prompt = f"<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{body}<|im_end|>\n<|im_start|>assistant\n"
        t0 = time.perf_counter()
        outs = llm.generate([{"prompt": prompt, "multi_modal_data": {"image": im}} for im in strat_imgs], sampling_params=sampling, use_tqdm=False)
        dt = time.perf_counter() - t0
        probs, mass = decode_letter_logprobs(outs, BODY_TYPES, BODY_LETTERS)
        preds = [BODY_TYPES[int(p.argmax())] for p in probs]
        acc = sum(p == g for p, g in zip(preds, strat_gt)) / len(strat_gt)

        t2_outs = llm.generate([{"prompt": prompt, "multi_modal_data": {"image": im}} for im in t2_imgs], sampling_params=sampling, use_tqdm=False)
        t2_probs, _ = decode_letter_logprobs(t2_outs, BODY_TYPES, BODY_LETTERS)
        t2_preds = [BODY_TYPES[int(p.argmax())] for p in t2_probs]
        t2_acc = sum(p == g for p, g in zip(t2_preds, t2_gt)) / max(1, len(t2_gt))

        print(f"\n=== {name} | Strat Acc vs map: {acc*100:.2f}% | Tier2 agree: {t2_acc*100:.2f}% | {len(strat_imgs)/dt:.1f} img/s | mass={mass.mean():.4f} | conf={probs.max(1).mean():.4f} ===")
        for bt in BODY_TYPES:
            idx = [i for i, g in enumerate(strat_gt) if g == bt]
            if not idx:
                continue
            rec = sum(preds[i] == bt for i in idx) / len(idx)
            prec = sum(preds[i] == bt for i in idx) / max(1, sum(p == bt for p in preds))
            print(f"  {bt:12s} (n={len(idx):2d}): P={prec*100:5.1f}%  R={rec*100:5.1f}%")


if __name__ == "__main__":
    main()
