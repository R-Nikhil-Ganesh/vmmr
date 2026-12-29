# VMMR Data Sources, Manifests & Disk Inventory

Comprehensive reference of all image directories, CSV manifests, color annotation files, and label maps used by **Run 6** (`train_mobilenet_v2_run6.py`), **`MMC_MNv2_1235`** (`train_mmc_mnv2_1235.py`), and evaluation scripts, along with where each dataset lives on disk.

---

## 1. Quick Side-by-Side: Run 6 vs. `MMC_MNv2_1235`

| Dimension | **Run 6** (`train_mobilenet_v2_run6.py`) | **`MMC_MNv2_1235`** (`train_mmc_mnv2_1235.py`) |
|---|---|---|
| **PlatesMania Images** | `/home/researchadmin/Econ/resized_to_512/web_scrap` (`1,093,501` rows in `dataset_1235models_splits.csv`) | `/home/researchadmin/Econ/resized_to_512/web_scrap` (`1,096,389` rows in `comp_annotations.csv`) |
| **External Images (7 sources)** | `/home/researchadmin/Econ/resized_to_512/external` (`290,765` rows in `run6/splits_1235models/all_splits.csv`) | `/home/researchadmin/Econ/resized_to_512/external` (`290,765` rows in `comp_annotations.csv`) |
| **Extra Color Dataset (vCorR)** | `/home/researchadmin/Econ-n/repo-clone/colour_dataset` (`10,373` images across 15 folders; `5%` sampler weight) | **Not used** |
| **Color Annotation CSV** | `repo-clone/vmmr/code/run3_letters_annotations.csv` (`1,126,549` rows; **`1,079,478`** `conf >= 0.75`) | `/home/researchadmin/Econ/Models/MMC_MNv2_1235/REPORTS/comp_annotations.csv` (`1,387,154` rows; **`1,125,797`** `conf >= 0.75`) |
| **External Color Coverage (`conf >= 0.75`)** | **`31,659`** rows (only ~11% of external images) | **`76,486`** rows (**2.4× more** external color labels) |
| **Human GT Benchmark (CompCars CCTV)** | `/mnt/HDD_Backup/data_archive/external/external_metadata_51make.csv` (`33,310` `color_label >= 0` rows) | Same (`33,310` rows) |
| **Train/Val/Test Split Method** | Pre-built domain manifests (`874,773 / 109,388 / 109,340` PM + `203,525 / 43,620 / 43,620` EXT) | `comp_annotations.csv` stratified 70/15/15 (`971,007 / 208,073 / 208,074`) |
| **Taxonomy** | `1,235` Make/Model classes, `35` Makes, `9` Body Types, `13` Colors | `1,235` Make/Model classes, `35` Makes, `9` Body Types, `13` Colors |

> [!IMPORTANT]
> **Why `data_archive` was still touched during evaluation:**
> Training for both Run 6 and `MMC_MNv2_1235` uses **only** `/home/researchadmin/Econ/resized_to_512/{web_scrap,external}` (and `colour_dataset` for Run 6). Neither model trains on `data_archive`.
> However, `external_metadata_51make.csv` (which holds the **33,310 CompCars CCTV human color labels** used for ground-truth color evaluation) lived in `/home/researchadmin/Econ/data_archive/external/` and was moved to **`/mnt/HDD_Backup/data_archive/external/external_metadata_51make.csv`**. Evaluation scripts (`eval_color_comparison.py`, `eval_run6_improved_full.py`, `diagnose_run6_shortcomings.py`) now fall back to `/mnt/HDD_Backup/data_archive/external`.

---

## 2. Image Directories on Disk

### A. Active NVMe Training & Evaluation Directories (`/home/researchadmin/Econ/resized_to_512/`)
- **`web_scrap/`** (`PM_IMG_DIR`): `512×512` letterboxed PlatesMania street photos (`~1.09M` images across 35+ make folders). Run 6 crops the top `15%` (`--pm-crop-top-pct 0.15`) to remove the PlatesMania watermark/banner; `MMC_MNv2_1235` feeds the full `512×512` image.
- **`external/`** (`EXT_DATASETS_DIR`): `512×512` letterboxed vehicle crops from **7 external sources** (`290,765` images total across `35` make folders):
  - `vmmrdb`: `160,865`
  - `compcars_cctv`: `35,043`
  - `compcars_web`: `31,793`
  - `dvm`: `31,150`
  - `car1000`: `21,697`
  - `boxcars116k`: `5,970`
  - `stanford_cars`: `4,247`
  - Run 6 crops the bottom `5%` (`--ext-crop-bottom-pct 0.05`) when `bbox_x1 < 0`; `MMC_MNv2_1235` feeds the full `512×512` image.
- **`/home/researchadmin/Econ/resized_to_512.tar`** (`91 GB`): Archived tarball of `resized_to_512/`.

### B. vCorR Studio/Web Color Dataset (`/home/researchadmin/Econ-n/repo-clone/colour_dataset/`)
- `10,373` clean web/studio vehicle crops (`train` / `val` / `test`: `1,556` in `test`), organized into **15 color folders**:
  `beige, black, blue, brown, gold, green, grey, orange, pink, purple, red, silver, tan, white, yellow`.
- Used **only by Run 6** (`cd_frac = 0.05` in `WeightedRandomSampler`) and as the `vCorR Test` (`1,556` images) color benchmark.
- Mapped to 13 classes via `FOLDER_TO_COLOR13` (`grey → gray`, `tan → beige`, `purple → other`, `pink → red`, 11 exact matches).

### C. HDD Backup (`/mnt/HDD_Backup/data_archive/`)
Moved off NVMe to free disk space:
- **`external/external_metadata_51make.csv`** (`9.4 MB`): Metadata for the legacy 51-make external set, including **33,310 CompCars CCTV human-labeled color rows** (`color_label >= 0` in CompCars 10-class taxonomy).
- **`external/images/`**, **`external.tar`** (`50 GB`), **`annotations.csv`** (`314 MB`), **`1 - merged_data/`**, **`label_map_1297.json`**, **`label_map_final.json`**.

---

## 3. CSV Manifests & Annotation Files

| File | Size | Rows | Used By | Purpose & Key Columns |
|---|---:|---:|---|---|
| `/home/researchadmin/Econ/archive/models/dataset_manifests/dataset_1235models_splits.csv` | 77M | `1,093,501` | Run 6 (`--pm-csv-path`) | PlatesMania train/val/test split (`874,773 / 109,388 / 109,340`) with `image_rel_path, label, split`. |
| `repo-clone/vmmr/code/run6/splits_1235models/{train,val,test,all_splits}.csv` | 26M | `290,765` | Run 6 (`--ext-splits-dir`) | 7-source External train/val/test split (`203,525 / 43,620 / 43,620`) with `image_path, label, bbox_x1..y2, source, split`. |
| `main_branch_artifacts/annotation_run3_updated/annotations.csv` | 87M | `1,171,376` | Run 6 (`--annotations`, updated) | `run3_letters_annotations.csv` merged with `44,827` missing external color rows (`30,309` `dvm` + `14,518` `compcars_cctv`) from `comp_annotations.csv` (`76,486` external `conf >= 0.75`). |
| `repo-clone/vmmr/code/run3_letters_annotations.csv` | 297M | `1,126,549` | Run 6 (legacy) | Qwen3-VL-8B color annotations (`1,093,408` PM + `33,141` EXT; `1,079,478` with `color_conf >= 0.75`). |
| `/home/researchadmin/Econ/Models/MMC_MNv2_1235/REPORTS/comp_annotations.csv` | 122M | `1,387,154` | `MMC_MNv2_1235` (`--comp-csv`) | Combined manifest + Qwen color annotations (`1,096,389` PM + `290,765` EXT; `1,125,797` with `color_conf >= 0.75`, incl. **`76,486` external**). |
| `/home/researchadmin/Econ/Models/MMC_MNv2_1235/splits/{train,val,test}.csv` | 130M | `1,387,154` | `MMC_MNv2_1235` & `eval_run6_improved_full.py` | 70/15/15 stratified splits generated from `comp_annotations.csv` (`971,007 / 208,073 / 208,074`). |
| `/home/researchadmin/Econ-n/main_branch_artifacts/annotation_run2/annotations.csv` | 340M | ~`1.14M` | `eval_color_comparison.py`, `eval_run6_improved_full.py` | Historical Run 2 Qwen3-VL-8B color benchmark (`qwen_run2_test_10k`). |
| `/mnt/HDD_Backup/data_archive/external/external_metadata_51make.csv` | 9.4M | `67,695` | `eval_color_comparison.py`, `eval_run6_improved_full.py`, `diagnose_run6_shortcomings.py` | Source of the `33,310` CompCars CCTV human ground-truth color labels (`color_label >= 0`). |

---

## 4. Key Takeaway: Annotation & Split Differences
1. **External Color Supervision Gap (`-1` sentinels vs. valid labels)**:
   In `comp_annotations.csv`, new unannotated external sources (`vmmrdb`: `160,865`, `car1000`: `21,697`, plus `28,665` of `compcars_web`, `841` of `dvm`, `687` of `boxcars116k`) are explicitly marked **`color = "-1"` / `color_conf = "-1.0"`**. In `train_mmc_mnv2_1235.py` (`build_splits_from_manifest`), `"-1"` maps to `color_label = -1` so those rows train Make/Model/Body-Type only and are masked out of the color loss (`vc = c_y >= 0`).
   However, `comp_annotations.csv` **does** have valid `conf >= 0.75` color labels for **`dvm` (`30,309` at `conf=1.0`)** and **`compcars_cctv` (`33,894` vs. `19,376` in `run3_letters_annotations.csv`)**, giving MMC **`76,486`** external color labels vs. Run 6's **`31,659`** (`2.4×` more).

   | External Source | Total Images | Run 6 (`run3_letters`, `conf >= 0.75`) | MMC (`comp_annotations`, `conf >= 0.75`) | MMC `color = "-1"` |
   |---|---:|---:|---:|---:|
   | `compcars_cctv` | `35,043` | `19,376` | **`33,894`** | `0` |
   | `dvm` | `31,150` | `0` | **`30,309`** | `841` |
   | `boxcars116k` | `5,970` | `5,145` | `5,145` | `687` |
   | `stanford_cars` | `4,247` | `4,127` | `4,127` | `0` |
   | `compcars_web` | `31,793` | `3,011` | `3,011` | `28,665` |
   | `car1000` | `21,697` | `0` | `0` | `21,697` |
   | `vmmrdb` | `160,865` | `0` | `0` | `160,865` |
   | **Total** | **`290,765`** | **`31,659`** | **`76,486`** | **`211,755`** |

2. **Split Partition Difference**: Run 6 and `MMC_MNv2_1235` use the same `1,235` Make/Model classes (`label_map.json` == `label_map_1235.json`), but different random train/val/test partitions (`dataset_1235models_splits.csv` + `run6/splits_1235models` vs. `MMC_MNv2_1235/splits/`), which is why each model scores ~`1 pp` higher on the other's test split and why both must be evaluated on both splits.
3. **Human Color GT Dependency**: The only true human-labeled color benchmark (`compcars_cctv_gt`, `33,310` images) is indexed by `external_metadata_51make.csv` on `/mnt/HDD_Backup/data_archive/external/`.
