from collections import defaultdict
from pathlib import Path
from typing import Any

from datasets.base_dataset import TrackRecord, VideoSample
from datasets.validation import get_image_size, validate_bboxes_xywh


def parse_crohd(root_dir: str | Path, split: str = "train") -> dict[str, Any]:
    root = Path(root_dir)
    split_dir = root / split
    if not split_dir.exists():
        split_dir = root / "HT21" / split
    if not split_dir.exists():
        return {"samples": [], "malformed": [], "missing": [str(split_dir)], "status": "missing"}

    samples: list[VideoSample] = []
    malformed: list[dict[str, Any]] = []
    missing: list[str] = []

    for seq_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        img_dir = seq_dir / "img1"
        gt_path = seq_dir / "gt" / "gt.txt"
        if not img_dir.exists():
            missing.append(str(img_dir))
            continue

        tracks_by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
        seen_pairs: set[tuple[int, int]] = set()

        if gt_path.exists():
            with open(gt_path, "r", encoding="utf-8") as f:
                for line_idx, line in enumerate(f, start=1):
                    parts = [p.strip() for p in line.strip().split(",")]
                    if len(parts) < 6:
                        malformed.append({"seq": seq_dir.name, "line": line_idx, "reason": "fewer than 6 columns"})
                        continue
                    frame_id = int(float(parts[0]))
                    track_id = int(float(parts[1]))
                    x, y, w, h = map(float, parts[2:6])
                    conf = float(parts[6]) if len(parts) > 6 else 1.0
                    vis = float(parts[8]) if len(parts) > 8 else None

                    if (frame_id, track_id) in seen_pairs:
                        malformed.append({"seq": seq_dir.name, "line": line_idx, "reason": "duplicate frame/track"})
                        continue
                    seen_pairs.add((frame_id, track_id))

                    rec = TrackRecord(
                        sequence_id=seq_dir.name,
                        frame_id=frame_id,
                        track_id=track_id,
                        bbox=[x, y, w, h],
                        confidence=conf,
                        visibility=vis,
                    )
                    tracks_by_frame[frame_id].append(rec.__dict__)

        img_files = sorted(img_dir.glob("*.jpg"))
        if not img_files:
            missing.append(str(img_dir))
            continue

        width, height = get_image_size(img_files[0])
        for img_path in img_files:
            frame_id = int(img_path.stem)
            raw_tracks = tracks_by_frame.get(frame_id, [])
            valid_tracks = []
            for t in raw_tracks:
                vb, bad = validate_bboxes_xywh([t["bbox"]], width, height)
                if bad:
                    malformed.append({"seq": seq_dir.name, "frame": frame_id, "bad_bbox": bad})
                else:
                    valid_tracks.append(t)

            samples.append(
                VideoSample(
                    dataset="crohd_ht21",
                    sequence_id=seq_dir.name,
                    camera_id=seq_dir.name,
                    frame_id=frame_id,
                    frame_path=str(img_path),
                    tracks=valid_tracks,
                    metadata={"split": split, "width": width, "height": height},
                )
            )

    return {"samples": samples, "malformed": malformed, "missing": missing, "status": "ok"}
