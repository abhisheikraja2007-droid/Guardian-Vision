from dataclasses import asdict, dataclass, field
from typing import Any, Optional


@dataclass
class SpatialSample:
    dataset: str
    image_path: str
    image_id: str
    width: int
    height: int
    points: list[list[float]] = field(default_factory=list)
    boxes: list[list[float]] = field(default_factory=list)
    density_map: Optional[Any] = None
    perspective_map: Optional[Any] = None
    roi_mask: Optional[Any] = None
    scale_supervision_available: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrackRecord:
    sequence_id: str
    frame_id: int
    track_id: int
    bbox: list[float]  # [x, y, width, height]
    confidence: float = 1.0
    visibility: Optional[float] = None


@dataclass
class VideoSample:
    dataset: str
    sequence_id: str
    camera_id: str
    frame_id: int
    frame_path: str
    timestamp: Optional[float] = None
    tracks: list[dict[str, Any]] = field(default_factory=list)
    anomaly_label: Optional[int] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def xywh_to_xyxy(bbox: list[float]) -> list[float]:
    x, y, w, h = bbox
    return [x, y, x + w, y + h]


def xyxy_to_xywh(bbox: list[float]) -> list[float]:
    x1, y1, x2, y2 = bbox
    return [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]
