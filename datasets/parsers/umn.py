from pathlib import Path
from typing import Any

import cv2

from datasets.base_dataset import VideoSample


def parse_umn(root_dir: str | Path) -> dict[str, Any]:
    root = Path(root_dir)
    if not root.exists():
        return {"samples": [], "malformed": [], "missing": [str(root)], "status": "missing"}

    samples: list[VideoSample] = []
    for vid_path in sorted(root.rglob("*.avi")):
        cap = cv2.VideoCapture(str(vid_path))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()

        for frame_idx in range(frame_count):
            samples.append(
                VideoSample(
                    dataset="umn_anomaly",
                    sequence_id=vid_path.stem,
                    camera_id=vid_path.parent.name,
                    frame_id=frame_idx,
                    frame_path=str(vid_path),
                    timestamp=frame_idx / fps if fps > 0 else None,
                    anomaly_label=None,
                    metadata={"annotation_status": "unverified", "fps": fps},
                )
            )

    return {"samples": samples, "malformed": [], "missing": [], "status": "ok"}
