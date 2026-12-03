from pathlib import Path
from typing import Any

from datasets.base_dataset import VideoSample


def parse_pets2009(root_dir: str | Path) -> dict[str, Any]:
    root = Path(root_dir)
    if not root.exists():
        return {"samples": [], "malformed": [], "missing": [str(root)], "status": "missing"}

    samples: list[VideoSample] = []
    for img_path in sorted(root.rglob("*.jpg")):
        camera_id = img_path.parent.name
        sequence_id = img_path.parent.parent.name if img_path.parent.parent != root else "default"
        digits = "".join(c for c in img_path.stem if c.isdigit())
        frame_id = int(digits) if digits else 0

        samples.append(
            VideoSample(
                dataset="pets2009",
                sequence_id=sequence_id,
                camera_id=camera_id,
                frame_id=frame_id,
                frame_path=str(img_path),
                tracks=[],
                metadata={"camera_aware": True},
            )
        )

    return {"samples": samples, "malformed": [], "missing": [], "status": "ok"}
