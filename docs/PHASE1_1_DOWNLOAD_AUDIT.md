# Phase 1.1 Download & Repository Audit

## 1. Disk & Hardware State
- **D: Drive**: `24.8 GB` free out of `227.6 GB` total (sufficient for `HT21.zip` ~4.39 GB + extracted frames).
- **GPU**: `NVIDIA GeForce RTX 5050 Laptop GPU` (`7.93 GB` VRAM, CUDA `12.8`).

## 2. Existing Download & Extraction State
- `data/raw/`: `0` files present; no partial `.part` archives or extracted datasets exist.
- `scripts/download_datasets.py`: Supports `--dataset <single_key>`, `--group <spatial|video|priority>`, `--status`, `--verify`. Uses streaming HTTP with `Range` resume, retries, SHA-256 checksums, and safe ZIP extraction.
- `scripts/validate_datasets.py`: Supports `--all-available`.
- `scripts/generate_manifests.py`: Generates `data/manifests/dataset_manifest.json` from `validate_all()`.

## 3. Kaggle CLI & Credentials
- `kaggle` Python package: Not installed (installing via `python -m pip install kaggle`).
- `$HOME\.kaggle\kaggle.json`: Not found (`False`).
- `$HOME\Downloads\kaggle.json`: Not found (`False`).
- **Action**: Install `kaggle` CLI; Kaggle datasets remain blocked until user provides `kaggle.json` in `$HOME\.kaggle\kaggle.json`.

## 4. Immediate Execution Plan
1. Install `kaggle` CLI in active Python environment.
2. Download and extract `crohd` (`https://motchallenge.net/data/HT21.zip`) into `data/raw/crohd/`.
3. Validate `crohd` with `parse_crohd`, `VideoCrowdDataset`, and generate `data/manifests/crohd_manifest.json`.
4. Update `docs/PHASE1_GATE_REPORT.md` with real-data results and remaining Kaggle blocker.
