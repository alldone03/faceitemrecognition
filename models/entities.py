"""Pure Python domain entities shared across core, workers, and UI layers."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned bounding box in pixel coordinates (x1, y1, x2, y2)."""

    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def iou(self, other: "BoundingBox") -> float:
        """Compute Intersection over Union (IoU) with another bounding box."""
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)

        inter_w = max(0, ix2 - ix1)
        inter_h = max(0, iy2 - iy1)
        inter_area = inter_w * inter_h
        if inter_area == 0:
            return 0.0

        union_area = self.area + other.area - inter_area
        if union_area <= 0:
            return 0.0
        return inter_area / float(union_area)

    def contains_point(self, x: float, y: float) -> bool:
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2

    def expanded(self, margin_x: int, margin_y: int) -> "BoundingBox":
        return BoundingBox(
            x1=self.x1 - margin_x,
            y1=self.y1 - margin_y,
            x2=self.x2 + margin_x,
            y2=self.y2 + margin_y,
        )


@dataclass(frozen=True)
class DetectedObject:
    """Single object detection output from an object detector."""

    label: str
    confidence: float
    bbox: BoundingBox
    class_id: int = -1


@dataclass(frozen=True)
class DetectedFace:
    """Detected face region, embedding vector, and recognition result."""

    bbox: BoundingBox
    confidence: float
    embedding: Optional[Sequence[float]] = None
    person_id: Optional[str] = None
    person_name: str = "Unknown"
    similarity: float = 0.0

    @property
    def is_known(self) -> bool:
        return self.person_id is not None and self.person_name != "Unknown"


@dataclass
class TrackedPerson:
    """A tracked person in the scene along with recognized identity and carried items."""

    track_id: int
    bbox: BoundingBox
    confidence: float
    person_id: Optional[str] = None
    person_name: str = "Unknown"
    face_similarity: float = 0.0
    face_bbox: Optional[BoundingBox] = None
    carried_items: List[DetectedObject] = field(default_factory=list)
    missing_frames: int = 0

    @property
    def item_labels(self) -> List[str]:
        return sorted({item.label for item in self.carried_items})


@dataclass(frozen=True)
class KnownPerson:
    """Registered person in the face recognition database."""

    person_id: str
    name: str
    embedding: List[float]
    image_path: Optional[str] = None
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


@dataclass(frozen=True)
class DetectionEvent:
    """Logged event representing a person carrying one or more detected items."""

    timestamp: str
    person_id: Optional[str]
    person_name: str
    track_id: int
    items: List[str]
    confidence: float
    snapshot_path: Optional[str] = None
    event_id: Optional[int] = None


@dataclass(frozen=True)
class EventFilter:
    """Query criteria for filtering logged detection events."""

    search_text: str = ""
    person_name: str = ""
    item_label: str = ""
    only_unknown: bool = False
    limit: int = 200


class VideoSourceType(str, Enum):
    CAMERA = "camera"
    RTSP = "rtsp"
    VIDEO_FILE = "video_file"


@dataclass(frozen=True)
class VideoSourceConfig:
    """Selected video input source configuration."""

    source_type: VideoSourceType
    source: str  # Camera index string ("0"), RTSP URL, or file path

    def open_target(self) -> Any:
        if self.source_type == VideoSourceType.CAMERA:
            return int(self.source)
        return self.source


@dataclass
class FrameResult:
    """Aggregated inference output for a single processed video frame."""

    annotated_frame: Any  # numpy.ndarray (BGR) when running with OpenCV
    raw_frame: Any
    tracked_persons: List[TrackedPerson]
    unassigned_items: List[DetectedObject]
    faces: List[DetectedFace]
    new_events: List[DetectionEvent]
    fps: float = 0.0
