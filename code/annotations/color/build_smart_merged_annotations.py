#!/usr/bin/env python3
"""
Build `annotations_smart_merged.csv` combining:
  - `annotations.csv` (Run 3 + Run 4 8B bfloat16 External complete: 1,384,173 rows)
  - `reannotated_30b_lt98.csv` (31,836 External rows with 8B conf < 0.98 re-run on Qwen3-VL-30B-A3B AWQ)
  - `review_flags.json` (manual human corrections, applied at color_conf = 1.0)

Smart merge rule for rows in `reannotated_30b_lt98.csv`:
  1. If `30B == gray` with `30B_conf < 0.75` AND `8B` is a confident chromatic color
     (`brown`, `green`, `red`, `blue`, `yellow`, `orange` with `8B_conf >= 0.85`),
     keep the `8B` label (prevents glare-driven 30B collapse to gray).
  2. Otherwise, adopt the `30B` prediction and confidence (ambiguous `< 0.75` rows remain
     safely masked out during training via `IGNORE_INDEX = -100`).
  3. Apply any human-corrected rows from `review_flags.json` at `color_conf = 1.0`.
"""

import json
import sys
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
MOBILENET_DIR = SCRIPT_DIR.parent.parent
if str(MOBILENET_DIR) not in sys.path:
    sys.path.insert(0, str(MOBILENET_DIR))

import paths

CHROMATIC = {"brown", "green", "red", "blue", "yellow", "orange"}
DATA_DIR = Path(paths.ANNOT_OUT_DIR) / "annotation_run4_external_complete"


def main():
    base_csv = DATA_DIR / "annotations.csv"
    reann_csv = DATA_DIR / "reannotated_30b_lt98.csv"
    flags_json = DATA_DIR / "review_flags.json"
    out_csv = DATA_DIR / "annotations_smart_merged.csv"

    base = pd.read_csv(base_csv, low_memory=False)
    reann = pd.read_csv(reann_csv, low_memory=False)

    reann_lut = {}
    kept_8b_chromatic = 0
    used_30b = 0
    for r in reann.to_dict("records"):
        p = str(r["path"])
        c8 = str(r["base_color"]).strip().lower()
        p8 = float(r["base_conf"])
        c30 = str(r["color"]).strip().lower()
        p30 = float(r["color_conf"])
        if c30 == "gray" and p30 < 0.75 and c8 in CHROMATIC and p8 >= 0.85:
            reann_lut[p] = (c8, p8)
            kept_8b_chromatic += 1
        else:
            reann_lut[p] = (c30, p30)
            used_30b += 1

    is_ext = base["domain"] == "external"
    changed_from_8b = 0
    for idx in base.index[is_ext]:
        p = str(base.at[idx, "path"])
        if p in reann_lut:
            new_c, new_p = reann_lut[p]
            if str(base.at[idx, "color"]).strip().lower() != new_c:
                changed_from_8b += 1
            base.at[idx, "color"] = new_c
            base.at[idx, "color_conf"] = new_p

    # Apply manual corrections from review_flags.json
    manual_applied = 0
    if flags_json.is_file():
        flags = json.loads(flags_json.read_text(encoding="utf-8"))
        corr_lut = {
            str(p): str(info.get("corrected_color", "")).strip().lower()
            for p, info in flags.items()
            if info.get("corrected_color")
        }
        for idx in base.index[is_ext]:
            p = str(base.at[idx, "path"])
            if p in corr_lut:
                base.at[idx, "color"] = corr_lut[p]
                base.at[idx, "color_conf"] = 1.0
                manual_applied += 1

    base.to_csv(out_csv, index=False)

    ext = base[base["domain"] == "external"]
    ext_conf = pd.to_numeric(ext["color_conf"], errors="coerce").fillna(-1.0)
    pm = base[base["domain"] == "platesmania"]
    pm_conf = pd.to_numeric(pm["color_conf"], errors="coerce").fillna(-1.0)

    print(f"Saved {out_csv} ({len(base):,} total rows)")
    print(f"  30B rows adopted:           {used_30b:,}")
    print(f"  8B chromatic rows kept:     {kept_8b_chromatic:,} (blocked 30B gray collapse)")
    print(f"  Total labels changed vs 8B: {changed_from_8b:,}")
    print(f"  Manual flags applied:       {manual_applied}")
    print(f"  External conf >= 0.75:      {(ext_conf >= 0.75).sum():,} / {len(ext):,} ({100*(ext_conf>=0.75).mean():.2f}%)")
    print(f"  PlatesMania conf >= 0.75:   {(pm_conf >= 0.75).sum():,} / {len(pm):,} ({100*(pm_conf>=0.75).mean():.2f}%)")
    print("\nExternal conf >= 0.75 by source:")
    print(ext.loc[ext_conf >= 0.75, "source"].value_counts().to_string())


if __name__ == "__main__":
    main()
