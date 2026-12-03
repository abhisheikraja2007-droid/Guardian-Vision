# Phase 1 Baseline Audit — CrowdFlux-Net

## 1. Current Repository Architecture
The repository (`d:\hacathons\SEM 2\GRD`) currently contains:
- **Frontend (`src/`, `public/`, `index.html`, `package.json`)**: React + Vite + Tailwind CSS dashboard.
- **Backend (`server/`)**: Node.js Express server.
- **Edge Detector (`detector.py`, `detector.env`, `custom_tracker.yaml`, `yolo11n.pt`)**: Python YOLOv11-based crowd detector/tracker.
- **Missing ML/Data Infrastructure**: No `datasets/`, `physics/`, `configs/`, `data/`, `tests/`, or `scripts/` directories exist yet.

## 2. Existing Reusable Implementations
- `detector.py` + `custom_tracker.yaml` + `yolo11n.pt`: Existing YOLO11n detection/tracking pipeline.
- `package.json` & `server/`: Existing full-stack web dashboard (left untouched per Phase 1 rules).

## 3. Missing Components
- `configs/` (`datasets.yaml`, `preprocessing.yaml`, `spatial_training.yaml`, `video_training.yaml`)
- `datasets/` (`base_dataset.py`, `spatial_loader.py`, `video_loader.py`, `transforms.py`, `density_map.py`, `perspective.py`, `validation.py`, `parsers/*`)
- `physics/` (`social_force.py`, `bottleneck_simulation.py`, `pressure_validation.py`)
- `scripts/` (`check_environment.py`, `download_datasets.py`, `inspect_datasets.py`, `validate_datasets.py`, `generate_density_maps.py`, `generate_manifests.py`, `benchmark_dataloader.py`)
- `tests/` (unit and integration tests for all parsers, loaders, density maps, perspective, physics)
- `docs/` (`DATASET_CATALOG.md`, `ANNOTATION_SCHEMA.md`, `PHASE1_GATE_REPORT.md`)

## 4. Dependency Status & Conflicts
- **Python**: `3.11.9`
- **PyTorch**: `2.11.0+cu128` (CUDA available: `True`, Device: `NVIDIA GeForce RTX 5050 Laptop GPU`)
- **Installed**: `cv2`, `scipy`, `numpy`, `PIL`, `h5py`, `yaml` (`PyYAML`), `pytest`, `ultralytics`
- **Missing**: `kaggle` (and `~/.kaggle/kaggle.json` not configured), `pysocialforce` (to be installed and verified).

## 5. Potential Bugs / Risks
- Windows `multiprocessing` requires `if __name__ == "__main__":` guards for `DataLoader` with `num_workers > 0`.
- Kaggle datasets (`shanghaitech`, `worldexpo`, `jhu`, `nwpu`, `pets2009`, `umn`) cannot be downloaded without `~/.kaggle/kaggle.json` or `KAGGLE_USERNAME`/`KAGGLE_KEY` unless public HTTP mirrors exist.
- `HT21.zip` (`https://motchallenge.net/data/HT21.zip`) is a direct HTTP download (~several GB) that must be verified for availability and disk space.

## 6. Dataset Availability (Pre-Download)
- **HT21 / CroHD**: Direct HTTP (`https://motchallenge.net/data/HT21.zip`) — to be verified.
- **ShanghaiTech, WorldExpo'10, JHU-CROWD++, NWPU-Crowd, PETS 2009, UMN**: Kaggle-hosted mirrors require Kaggle API credentials (`~/.kaggle/kaggle.json`), which are currently absent.

## 7. Hardware Limitations
- **GPU**: NVIDIA GeForce RTX 5050 Laptop GPU (~8 GB VRAM).
- **Recommended DataLoader settings**: `batch_size=1`, `num_workers=0` initially on Windows (benchmark `num_workers=2`), `pin_memory=True` when CUDA is used.

## 8. Implementation Sequence
1. Repository & environment audit + `scripts/check_environment.py`.
2. Directory structure, `.gitignore`, and `configs/*.yaml`.
3. `scripts/download_datasets.py` + source verification + priority downloads.
4. `datasets/` parsers, unified schema, `density_map.py`, `perspective.py`, `spatial_loader.py`, `video_loader.py`.
5. `physics/` (`pysocialforce` installation, `social_force.py`, `bottleneck_simulation.py`, `pressure_validation.py`).
6. `tests/` + `pytest -q` + `scripts/validate_datasets.py` + `scripts/benchmark_dataloader.py`.
7. `data/manifests/dataset_manifest.json`, `docs/DATASET_CATALOG.md`, `docs/ANNOTATION_SCHEMA.md`, `docs/PHASE1_GATE_REPORT.md`.
