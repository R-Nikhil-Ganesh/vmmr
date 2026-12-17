# 1,235-Class Body Type Verification Report (`body_type_map_1235.json`)

**Canonical 9-Class Taxonomy** (`code/body_type/taxonomy.py`):
`0: sedan`, `1: suv`, `2: hatchback`, `3: coupe`, `4: convertible`, `5: wagon`, `6: pickup`, `7: van`, `8: motorcycle`

---

## 1. Verification Pipeline
1. **Tier 1 — Structural & Metadata Cross-Check ([`verify_body_type_map.py`](file:///home/researchadmin/Econ-n/repo-clone/vmmr/code/body_type/verify_body_type_map.py))**:
   - Verified exact key parity across all `1,235` classes in `code/label_map_1235.json`, valid 9-class labels, and `(1235, 9)` one-hot `body_type_proj_1235.npy`.
   - Cross-checked against `MMC_MNv2_1235/TEMP_OPERATIONS/body_type_map_1235.json` (`tier1_discrepancies.csv`).
2. **Tier 2 — Exhaustive Visual VLM Audit ([`visual_verify_body_types.py`](file:///home/researchadmin/Econ-n/repo-clone/vmmr/code/body_type/visual_verify_body_types.py))**:
   - Sampled `K = 5` real dataset images per class (`6,170` images across `1,234` classes; `Alfa Romeo/S.Z` verified as `coupe`) from PlatesMania (`15%` top banner crop) and External (`5%` bottom crop).
   - Scored with `Qwen/Qwen3-VL-8B-Instruct` in **full `bfloat16`**, `SDPA`, **native `512×512` (`max_side=512`)**, `center_crop=0.0`, using single-forward-pass multiple-choice letter (`A..I`) log-probabilities (`tier2_visual_audit.csv` + `review_sheets/`).
3. **Tier 3 — Resolution & Override Lock-In ([`build_body_type_map.py`](file:///home/researchadmin/Econ-n/repo-clone/vmmr/code/body_type/build_body_type_map.py))**:
   - Caught and moved **`Honda/Blade`** into `MOTORCYCLE_CLASSES` (`77` motorcycle/scooter classes total; verified visually in `review_sheets/Honda__Blade.png`).
   - Added `160+` verified corrections to `EXACT_BODY_TYPE_OVERRIDES` (trucks/pickups like `Ford/Cargo`, `F-Max`, `Nissan/Diesel Big Thumb`, `Isuzu/Forward`; vans/MPVs like `Kia/Pregio`, `Besta`, `Toyota/ProAce`, `ProAce City`; SUVs like `Kia/EV3/5/6/9`, `Chevrolet/2123 Niva`; wagons like `Audi/RS2`, `RS6`, `Honda/Orthia`; coupes like `Alfa Romeo/Junior Zagato`, `Sprint`, `Ford/RS200`; convertibles like `Chrysler/Prowler`, `BMW/327`, `328`; and hatchbacks like `Mazda/Axela`, `Honda/Logo`, `Today`).
   - Kept known multi-body-style or VLM-borderline classes on their canonical majority label (e.g., `BMW/1 Series` `hatchback`, `Volkswagen/Eos` `convertible`, `Subaru/Outback` `wagon`, `Kia/Stinger` `sedan`).

---

## 2. Final Verified Class Distribution (`1,235` Total)

| Body Type | Index | Class Count |
|---|---:|---:|
| `sedan` | 0 | 371 |
| `suv` | 1 | 248 |
| `van` | 7 | 187 |
| `hatchback` | 2 | 107 |
| `coupe` | 3 | 99 |
| `pickup` | 6 | 96 |
| `motorcycle` | 8 | 77 |
| `wagon` | 5 | 30 |
| `convertible` | 4 | 20 |
| **Total** | — | **1,235** |
