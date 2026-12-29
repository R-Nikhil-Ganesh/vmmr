#!/usr/bin/env python3
"""Tier 1 verification of body_type_map_1235.json and body_type_proj_1235.npy.

Checks:
  1. Exact 1,235-class key parity with code/label_map_1235.json.
  2. All assigned body types belong to taxonomy.BODY_TYPES (9 classes).
  3. body_type_proj_1235.npy has shape (1235, 9) and exact one-hot rows matching the JSON.
  4. Cross-checks against MMC_MNv2_1235/TEMP_OPERATIONS/body_type_map_1235.json and writes
     code/body_type/data/tier1_discrepancies.csv.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
MOBILENET_DIR = SCRIPT_DIR.parent.parent.parent
sys.path.insert(0, str(MOBILENET_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

import paths
from taxonomy import BODY_TYPE_TO_IDX, BODY_TYPES, NUM_BODY_TYPES


def main():
    parser = argparse.ArgumentParser(description="Verify body_type_map_1235.json invariants and cross-check.")
    parser.add_argument("--label-map", default=str(MOBILENET_DIR / "label_map_1235.json"))
    parser.add_argument("--body-map", default=str(SCRIPT_DIR / "data" / "body_type_map_1235.json"))
    parser.add_argument("--proj-npy", default=str(SCRIPT_DIR / "data" / "body_type_proj_1235.npy"))
    parser.add_argument("--mmc-body-map", default=str(Path(paths.ECON_ROOT) / "Models" / "MMC_MNv2_1235" / "TEMP_OPERATIONS" / "body_type_map_1235.json"))
    parser.add_argument("--out-csv", default=str(SCRIPT_DIR / "data" / "tier1_discrepancies.csv"))
    parser.add_argument("--audit-csv", default="", help="Optional Tier 2 visual audit CSV to check for unresolved mismatches")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if any discrepancy remains unresolved")
    args = parser.parse_args()

    lmap = json.loads(Path(args.label_map).read_text())
    c2i = lmap.get("class_to_idx", lmap)
    bmap = json.loads(Path(args.body_map).read_text())
    c2b = bmap["class_to_body_type"]
    proj = np.load(args.proj_npy)

    assert bmap["num_body_types"] == NUM_BODY_TYPES == len(BODY_TYPES), "num_body_types mismatch"
    assert bmap["body_types"] == BODY_TYPES, "body_types list mismatch"
    assert set(c2b.keys()) == set(c2i.keys()), f"Key mismatch: {len(c2b)} vs {len(c2i)}"
    assert proj.shape == (len(c2i), NUM_BODY_TYPES), f"Bad proj shape: {proj.shape}"

    for cls_name, idx in c2i.items():
        bt = c2b[cls_name]
        assert bt in BODY_TYPE_TO_IDX, f"Invalid body_type {bt!r} for {cls_name}"
        row = proj[int(idx)]
        assert row.sum() == 1.0 and row[BODY_TYPE_TO_IDX[bt]] == 1.0, f"One-hot mismatch at idx={idx} ({cls_name})"

    print(f"[Tier 1] Structural checks PASSED: {len(c2i)} classes, {NUM_BODY_TYPES} body types, proj={proj.shape}")

    mmc_path = Path(args.mmc_body_map)
    if mmc_path.is_file():
        mmc_c2b = json.loads(mmc_path.read_text()).get("class_to_body_type", {})
        diffs = []
        for cls_name in sorted(c2i.keys()):
            b_cur = c2b[cls_name]
            b_mmc = mmc_c2b.get(cls_name, "")
            if b_cur != b_mmc:
                diffs.append((cls_name, c2i[cls_name], b_cur, b_mmc))
        out_csv = Path(args.out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["class_name", "class_idx", "run6_body_type", "mmc_body_type"])
            w.writerows(diffs)
        non_moto = [d for d in diffs if d[2] != "motorcycle"]
        print(f"[Tier 1] Cross-check vs MMC: {len(diffs)} total diffs ({len(diffs) - len(non_moto)} motorcycle, {len(non_moto)} other) -> {out_csv}")

    if args.audit_csv and Path(args.audit_csv).is_file():
        import pandas as pd
        adf = pd.read_csv(args.audit_csv)
        mismatches = adf[adf["vlm_majority"] != adf["current_body_type"]]
        print(f"[Tier 1+2] Audit mismatches vs current body_type_map: {len(mismatches)} / {len(adf)}")
        if args.strict and len(mismatches) > 0:
            sys.exit(1)


if __name__ == "__main__":
    main()
