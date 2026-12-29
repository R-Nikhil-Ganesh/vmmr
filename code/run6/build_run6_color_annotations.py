#!/usr/bin/env python3
"""
Build `run6/run6_color_annotations.csv` by merging `run3_letters_annotations.csv`
with the missing external color labels (`dvm` + remaining `compcars_cctv`) from
`MMC_MNv2_1235/REPORTS/comp_annotations.csv`.
"""

from pathlib import Path
import pandas as pd

import sys
if str(MOBILENET_DIR := Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(MOBILENET_DIR))
import paths

RUN6_DIR = Path(__file__).resolve().parent
RUN3_CSV = MOBILENET_DIR / "run3_letters_annotations.csv"
MMC_CSV = Path("/home/researchadmin/Econ/Models/MMC_MNv2_1235/REPORTS/comp_annotations.csv")
EXT_SPLITS_CSV = RUN6_DIR / "splits_1235models" / "all_splits.csv"
OUT_CSV = Path(paths.ANNOT_OUT_DIR) / "annotation_run3_updated" / "annotations.csv"


def main():
    r3 = pd.read_csv(RUN3_CSV, usecols=["domain", "source", "path", "split", "color", "color_conf"])
    r3["color_conf"] = pd.to_numeric(r3["color_conf"], errors="coerce").fillna(-1.0)
    existing_ext = set(r3.loc[r3["domain"] == "external", "path"].astype(str))

    ext_splits = pd.read_csv(EXT_SPLITS_CSV, usecols=["image_path", "source", "split"])
    split_lut = dict(zip(ext_splits["image_path"].astype(str), ext_splits["split"].astype(str)))
    src_lut = dict(zip(ext_splits["image_path"].astype(str), ext_splits["source"].astype(str)))

    mmc = pd.read_csv(MMC_CSV, usecols=["Path", "color", "color_conf"], low_memory=False)
    mmc["color_conf"] = pd.to_numeric(mmc["color_conf"], errors="coerce").fillna(-1.0)
    mmc["color"] = mmc["color"].astype(str).str.strip().str.lower()

    is_ext = mmc["Path"].astype(str).str.startswith("resized_to_512/external/")
    mmc_ext = mmc[is_ext & (mmc["color_conf"] >= 0.75)].copy()
    mmc_ext["path"] = mmc_ext["Path"].str.replace("resized_to_512/external/", "", regex=False)
    mmc_ext = mmc_ext[~mmc_ext["path"].isin(existing_ext)].copy()

    add_df = pd.DataFrame({
        "domain": "external",
        "source": mmc_ext["path"].map(lambda p: src_lut.get(p, "external")),
        "path": mmc_ext["path"],
        "split": mmc_ext["path"].map(lambda p: split_lut.get(p, "train")),
        "color": mmc_ext["color"],
        "color_conf": mmc_ext["color_conf"],
    })

    merged = pd.concat([r3, add_df], ignore_index=True)
    merged.to_csv(OUT_CSV, index=False)

    ext_valid = merged[(merged["domain"] == "external") & (merged["color_conf"] >= 0.75)]
    print(f"Saved {OUT_CSV} ({len(merged):,} total rows, +{len(add_df):,} added external rows)")
    print("External conf>=0.75 by source:")
    print(ext_valid["source"].value_counts().to_string())


if __name__ == "__main__":
    main()
