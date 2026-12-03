# CrowdFlux-Net Phase 1 Gate Report

- **Project Root:** `E:\GRD` (migrated from `D:\hacathons\SEM 2\GRD`)
- **Free Disk Space (E:):** `226,917,568,512` bytes (~211.33 GB) at start of Phase 1.2
- **Synthetic Tests (`pytest -q`):** `13 passed in 13.46s`
- **Legacy Cleanup:** 18 Guardian Vision artifacts archived to `E:\GRD\_legacy_archive\` (`scripts/clean_legacy.py --verify` = PASS)
- **NWPU-Crowd:** Explicitly excluded from `spatial` and `priority` groups in `configs/datasets.yaml` (`group: "optional"`)

## Real-Data Validation & Loader Integration

| Dataset | Group | Status | Samples | Notes |
| :--- | :--- | :--- | :---: | :--- |
| **ShanghaiTech Part A** | `spatial`, `priority` | **OK** | 300 | `SpatialCrowdDataset` `(3, 768, 1024)`, `dmap_sum=1546.0 == gt_count=1546`, `has_nan=False` |
| **ShanghaiTech Part B** | `spatial`, `priority` | **OK** | 400 | 0 malformed, 0 missing |
| **CroHD / HT21** | `video`, `priority` | **OK** | 5,741 | `HT21.zip` (4,389,558,730 B, 11,520 entries) verified & extracted; `VideoCrowdDataset` `(8, 3, 1080, 1920)` |
| **JHU-CROWD++** | `spatial`, `priority` | Downloading | — | Updated slug to `hoangxuanviet/jhu-crowd` (downloading in `task-94`) |
| **PETS 2009** | `video`, `priority` | Downloading | — | Updated slug to `yeeandres/pets2009` (downloading in `task-94`) |
| **WorldExpo'10** | `spatial`, `priority` | Blocked (403) | 0 | Kaggle slug `tthien/worldexpo10-crowd-counting` returned `403 Forbidden`; no public Kaggle mirror found |
| **UMN Crowd Anomaly** | `video`, `priority` | Blocked (403) | 0 | Kaggle slug `sayanf/umn-crowd-anomaly` returned `403 Forbidden`; no public Kaggle mirror found |
| **NWPU-Crowd** | `optional` | Excluded | 0 | Intentionally excluded from Phase 1.2 |

## Bugs Found & Fixed
1. `scripts/validate_datasets.py` & `scripts/generate_manifests.py`: Added `ROOT_DIR` to `sys.path` so they run directly from `E:\GRD`.
2. `scripts/download_datasets.py`: Added support for `~/.kaggle/access_token` and `KAGGLE_API_TOKEN` (Kaggle CLI 2.2.5).
3. `datasets/parsers/shanghaitech.py`: Added fallback for `ShanghaiTech/part_A|part_B` nesting from Kaggle archive.
4. `configs/datasets.yaml`: Excluded `nwpu` from `spatial`, defined `priority`/`spatial`/`video`/`optional` groups, and updated `jhu` and `pets` to verified public Kaggle slugs.
