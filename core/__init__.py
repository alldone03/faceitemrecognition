"""Core business logic and computer-vision services (UI-independent)."""

from core.annotator import FrameAnnotator
from core.associator import ItemPersonAssociator
from core.deduplicator import EventDeduplicator
from core.enrollment_service import FaceEnrollmentService
from core.face_matcher import FaceMatcher, cosine_similarity, l2_normalize
from core.face_recognizer import (
    InsightFaceRecognizer,
    MockFaceRecognizer,
    OpenCVHaarFaceRecognizer,
    create_face_recognizer,
)
from core.interfaces import (
    BaseEventRepository,
    BaseFaceRecognizer,
    BaseFaceRepository,
    BaseObjectDetector,
    BaseSnapshotStore,
)
from core.pipeline import RecognitionPipeline
from core.storage import (
    DiskSnapshotStore,
    EventExporter,
    SQLiteEventRepository,
    SQLiteFaceRepository,
)
from core.tracker import PersonTracker
from core.yolo_detector import MockObjectDetector, YoloObjectDetector

__all__ = [
    "BaseEventRepository",
    "BaseFaceRecognizer",
    "BaseFaceRepository",
    "BaseObjectDetector",
    "BaseSnapshotStore",
    "DiskSnapshotStore",
    "EventDeduplicator",
    "EventExporter",
    "FaceEnrollmentService",
    "FaceMatcher",
    "FrameAnnotator",
    "InsightFaceRecognizer",
    "ItemPersonAssociator",
    "MockFaceRecognizer",
    "MockObjectDetector",
    "OpenCVHaarFaceRecognizer",
    "PersonTracker",
    "RecognitionPipeline",
    "SQLiteEventRepository",
    "SQLiteFaceRepository",
    "YoloObjectDetector",
    "cosine_similarity",
    "create_face_recognizer",
    "l2_normalize",
]
