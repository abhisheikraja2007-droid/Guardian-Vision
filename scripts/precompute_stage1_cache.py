import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.density_map import generate_density_map
from datasets.parsers import parse_jhu_crowd, parse_shanghaitech

CACHE_VERSION = "stage1_v1"


def _hash_points(points: list[list[float]], boxes: list[list[float]]) -> str:
    payload = json.dumps({"points": points, "boxes": boxes}, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _build_scale_map(
    height: int,
    width: int,
    boxes: list[list[float]],
    calibration_const: float = 0.19,
) -> tuple[np.ndarray, np.ndarray]:
    scale_map = np.zeros((height, width), dtype=np.float32)
    valid_mask = np.zeros((height, width), dtype=np.uint8)
    for x, y, w, h in boxes:
        if w <= 1.0 or h <= 1.0:
            continue
        val = float(calibration_const / w)
        x0 = max(0, int(round(x)))
        y0 = max(0, int(round(y)))
        x1 = min(width, int(round(x + w)))
        y1 = min(height, int(round(y + h)))
        if x1 > x0 and y1 > y0:
            scale_map[y0:y1, x0:x1] = val
            valid_mask[y0:y1, x0:x1] = 1
    return scale_map, valid_mask


def gather_stage1_samples() -> list[tuple[str, object]]:
    raw = PROJECT_ROOT / "data" / "raw"
    items: list[tuple[str, object]] = []
    for s in parse_shanghaitech(raw / "shanghaitech", "part_A", "train_data")["samples"]:
        items.append(("train", s))
    for s in parse_shanghaitech(raw / "shanghaitech", "part_B", "train_data")["samples"]:
        items.append(("train", s))
    for s in parse_jhu_crowd(raw / "jhu_crowd", "train")["samples"]:
        items.append(("train", s))
    for s in parse_jhu_crowd(raw / "jhu_crowd", "valid")["samples"]:
        items.append(("valid", s))
    return items


def main() -> int:
    parser = argparse.ArgumentParser(description="Precompute Stage 1 density and scale cache")
    parser.add_argument("--cache-dir", default=str(PROJECT_ROOT / "data" / "cache" / "stage1"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cfg_hash = hashlib.sha256(f"{CACHE_VERSION}:adaptive:1".encode()).hexdigest()[:12]

    items = gather_stage1_samples()
    requested = len(items)
    cached, skipped, failed = 0, 0, 0
    t0 = time.time()
    index_records: list[dict] = []

    for split, sample in items:
        rel_img = str(Path(sample.image_path).resolve().relative_to(PROJECT_ROOT))
        out_path = cache_dir / f"{sample.image_id}.npz"
        ann_hash = _hash_points(sample.points, sample.boxes)

        if out_path.exists() and not args.force:
            try:
                with np.load(out_path, allow_pickle=False) as d:
                    if str(d["cache_version"]) == CACHE_VERSION and str(d["source_annotation_hash"]) == ann_hash:
                        skipped += 1
                        index_records.append({
                            "sample_id": sample.image_id,
                            "dataset": sample.dataset,
                            "split": split,
                            "image_path": rel_img,
                            "cache_path": str(out_path.relative_to(PROJECT_ROOT)),
                            "width": int(sample.width),
                            "height": int(sample.height),
                            "annotation_count": len(sample.points),
                            "has_scale": bool(sample.scale_supervision_available),
                        })
                        continue
            except Exception:
                pass

        try:
            dmap = generate_density_map(
                height=sample.height,
                width=sample.width,
                points=sample.points,
                method="adaptive",
                downsample_factor=1,
            )
            n_pts = len(sample.points)
            if abs(float(dmap.sum()) - n_pts) > 1e-2:
                raise ValueError(f"Mass mismatch for {sample.image_id}: {dmap.sum():.4f} vs {n_pts}")

            payload = {
                "sample_id": np.array(sample.image_id),
                "dataset": np.array(sample.dataset),
                "split": np.array(split),
                "density_map": dmap.astype(np.float32),
                "original_width": np.array(sample.width, dtype=np.int32),
                "original_height": np.array(sample.height, dtype=np.int32),
                "annotation_count": np.array(n_pts, dtype=np.int32),
                "annotation_type": np.array("boxes_and_points" if sample.boxes else "points"),
                "has_scale": np.array(bool(sample.scale_supervision_available)),
                "cache_version": np.array(CACHE_VERSION),
                "source_annotation_hash": np.array(ann_hash),
                "generation_config_hash": np.array(cfg_hash),
            }
            if sample.scale_supervision_available and sample.boxes:
                smap, smask = _build_scale_map(sample.height, sample.width, sample.boxes)
                payload["scale_map"] = smap
                payload["scale_valid_mask"] = smask

            tmp_path = out_path.with_name(f"{sample.image_id}.tmp.npz")
            with open(tmp_path, "wb") as f:
                np.savez(f, **payload)
            os.replace(tmp_path, out_path)
            cached += 1
            index_records.append({
                "sample_id": sample.image_id,
                "dataset": sample.dataset,
                "split": split,
                "image_path": rel_img,
                "cache_path": str(out_path.relative_to(PROJECT_ROOT)),
                "width": int(sample.width),
                "height": int(sample.height),
                "annotation_count": n_pts,
                "has_scale": bool(sample.scale_supervision_available),
            })
        except Exception as exc:
            failed += 1
            print(f"[ERROR] {sample.image_id}: {exc}", file=sys.stderr)

    elapsed = time.time() - t0
    total_bytes = sum(p.stat().st_size for p in cache_dir.glob("*.npz"))
    index_path = cache_dir / "cache_index.json"
    summary = {
        "samples_requested": requested,
        "samples_cached": cached,
        "samples_skipped": skipped,
        "samples_failed": failed,
        "total_cache_size_bytes": total_bytes,
        "total_generation_time_s": round(elapsed, 2),
        "average_generation_time_per_sample_s": round(elapsed / max(1, cached), 4),
        "records": index_records,
    }
    tmp_idx = index_path.with_suffix(".tmp")
    tmp_idx.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    os.replace(tmp_idx, index_path)
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
