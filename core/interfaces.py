"""Abstract base interfaces for swappable detectors, recognizers, and storage."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, List, Optional

from models.entities import (
    DetectedFace,
    DetectedObject,
    DetectionEvent,
    EventFilter,
    KnownPerson,
)


class BaseObjectDetector(ABC):
    """Abstract interface for object/item detection models (e.g., YOLOv8, ONNX, RT-DETR)."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable identifier for this detector backend."""

    @abstractmethod
    def detect(self, frame: Any, conf_threshold: float = 0.45) -> List[DetectedObject]:
        """Run object detection on a BGR frame and return detected objects."""


class BaseFaceRecognizer(ABC):
    """Abstract interface for face detection and embedding extraction."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable identifier for this face recognition backend."""

    @abstractmethod
    def detect_and_extract(self, frame: Any) -> List[DetectedFace]:
        """Detect all faces in a BGR frame and extract embedding vectors."""

    @abstractmethod
    def extract_embedding_from_image(self, image: Any) -> Optional[List[float]]:
        """Extract a single primary face embedding from an enrollment image."""


class BaseEventRepository(ABC):
    """Abstract persistence interface for logged detection events."""

    @abstractmethod
    def add_event(self, event: DetectionEvent) -> DetectionEvent:
        """Persist a detection event and return it with its assigned event_id."""

    @abstractmethod
    def query_events(self, event_filter: Optional[EventFilter] = None) -> List[DetectionEvent]:
        """Query stored events matching the given filter."""

    @abstractmethod
    def get_event_by_id(self, event_id: int) -> Optional[DetectionEvent]:
        """Retrieve a single event by its unique ID."""


class BaseFaceRepository(ABC):
    """Abstract persistence interface for registered known faces."""

    @abstractmethod
    def add_person(self, person: KnownPerson) -> KnownPerson:
        """Persist a new known person with face embedding."""

    @abstractmethod
    def list_persons(self) -> List[KnownPerson]:
        """Return all registered known persons."""

    @abstractmethod
    def delete_person(self, person_id: str) -> bool:
        """Delete a registered person by person_id."""


class BaseSnapshotStore(ABC):
    """Abstract interface for saving event snapshot images."""

    @abstractmethod
    def save_snapshot(self, frame: Any, prefix: str = "event") -> Optional[str]:
        """Save a frame to storage and return its file path, or None if unavailable."""
