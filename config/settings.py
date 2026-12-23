"""Application configuration, defaults, and filesystem paths."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import FrozenSet

# Default COCO classes commonly carried by people
DEFAULT_CARRIED_ITEM_CLASSES: FrozenSet[str] = frozenset(
    {
        "backpack",
        "umbrella",
        "handbag",
        "tie",
        "suitcase",
        "bottle",
        "cup",
        "knife",
        "laptop",
        "mouse",
        "remote",
        "keyboard",
        "cell phone",
        "book",
        "scissors",
        "teddy bear",
        "toothbrush",
    }
)


@dataclass
class AppConfig:
    """Centralized configuration for detection, recognition, tracking, and storage."""

    # Storage paths
    data_dir: Path = field(default_factory=lambda: Path("data"))
    db_path: Path = field(default_factory=lambda: Path("data/events.db"))
    snapshots_dir: Path = field(default_factory=lambda: Path("data/snapshots"))
    faces_dir: Path = field(default_factory=lambda: Path("data/faces"))

    # Object detection settings
    object_model_name: str = "yolov8n.pt"
    object_device: str = "auto"  # "auto", "cpu", "cuda:0"
    object_conf_threshold: float = 0.45
    person_class_name: str = "person"
    carried_item_classes: FrozenSet[str] = field(
        default_factory=lambda: DEFAULT_CARRIED_ITEM_CLASSES
    )

    # Face detection & recognition settings
    face_backend: str = "auto"  # "auto", "insightface", "opencv_sface", "opencv_haar"
    face_similarity_threshold: float = 0.55
    face_min_size: int = 40

    # Tracking & association settings
    tracker_max_missing_frames: int = 15
    tracker_iou_threshold: float = 0.25
    tracker_max_centroid_distance: float = 120.0
    association_max_distance_ratio: float = 0.75

    # Deduplication / cooldown settings
    log_cooldown_seconds: float = 10.0
    save_snapshots: bool = True

    # Video capture defaults
    default_camera_index: int = 0
    target_fps: float = 30.0

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self.faces_dir.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
