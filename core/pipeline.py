"""Main recognition pipeline orchestrating detection, recognition, tracking, and logging."""

from __future__ import annotations

from datetime import datetime
import threading
from typing import Any, FrozenSet, List, Optional

from config.settings import AppConfig
from core.annotator import FrameAnnotator
from core.associator import ItemPersonAssociator
from core.deduplicator import EventDeduplicator
from core.face_matcher import FaceMatcher
from core.interfaces import (
    BaseEventRepository,
    BaseFaceRecognizer,
    BaseObjectDetector,
    BaseSnapshotStore,
)
from core.tracker import PersonTracker
from models.entities import DetectionEvent, FrameResult


class RecognitionPipeline:
    """Stateless-friendly orchestrator for per-frame CV inference and event logging."""

    def __init__(
        self,
        config: AppConfig,
        object_detector: BaseObjectDetector,
        face_recognizer: BaseFaceRecognizer,
        face_matcher: FaceMatcher,
        tracker: PersonTracker,
        associator: ItemPersonAssociator,
        deduplicator: EventDeduplicator,
        event_repository: BaseEventRepository,
        snapshot_store: Optional[BaseSnapshotStore] = None,
        annotator: Optional[FrameAnnotator] = None,
    ) -> None:
        self._config = config
        self._object_detector = object_detector
        self._face_recognizer = face_recognizer
        self._face_matcher = face_matcher
        self._tracker = tracker
        self._associator = associator
        self._deduplicator = deduplicator
        self._event_repository = event_repository
        self._snapshot_store = snapshot_store
        self._annotator = annotator or FrameAnnotator()
        self._lock = threading.RLock()

        self._object_conf_threshold = config.object_conf_threshold
        self._carried_item_classes: FrozenSet[str] = config.carried_item_classes
        self._person_class_name = config.person_class_name
        self._save_snapshots = config.save_snapshots

    def set_object_conf_threshold(self, value: float) -> None:
        with self._lock:
            self._object_conf_threshold = max(0.05, min(0.99, float(value)))

    def set_face_similarity_threshold(self, value: float) -> None:
        with self._lock:
            self._face_matcher.similarity_threshold = value

    def reset_session_state(self) -> None:
        with self._lock:
            self._tracker.reset()
            self._deduplicator.reset()

    def process_frame(self, frame: Any, fps: float = 0.0) -> FrameResult:
        """Run full detection, face recognition, tracking, association, and event logging."""
        with self._lock:
            conf_threshold = self._object_conf_threshold
            detections = self._object_detector.detect(frame, conf_threshold=conf_threshold)

            person_dets = [d for d in detections if d.label == self._person_class_name]
            item_dets = [
                d
                for d in detections
                if d.label != self._person_class_name
                and (not self._carried_item_classes or d.label in self._carried_item_classes)
            ]

            tracked_persons = self._tracker.update(person_dets)

            raw_faces = self._face_recognizer.detect_and_extract(frame)
            identified_faces = self._face_matcher.identify_faces(raw_faces)

            self._associator.associate_faces(tracked_persons, identified_faces)
            unassigned_items = self._associator.associate_items(tracked_persons, item_dets)

            annotated_frame = self._annotator.annotate(
                frame=frame,
                tracked_persons=tracked_persons,
                unassigned_items=unassigned_items,
                faces=identified_faces,
                fps=fps,
            )

            new_events: List[DetectionEvent] = []
            for person in tracked_persons:
                if not person.carried_items:
                    continue
                labels = person.item_labels
                if not self._deduplicator.should_log(person.person_id, person.track_id, labels):
                    continue

                avg_item_conf = sum(item.confidence for item in person.carried_items) / len(
                    person.carried_items
                )
                snapshot_path: Optional[str] = None
                if self._save_snapshots and self._snapshot_store is not None:
                    snapshot_path = self._snapshot_store.save_snapshot(
                        annotated_frame if annotated_frame is not None else frame,
                        prefix=f"trk{person.track_id}",
                    )

                event = DetectionEvent(
                    timestamp=datetime.now().isoformat(timespec="seconds"),
                    person_id=person.person_id,
                    person_name=person.person_name,
                    track_id=person.track_id,
                    items=labels,
                    confidence=round(avg_item_conf, 4),
                    snapshot_path=snapshot_path,
                )
                saved = self._event_repository.add_event(event)
                new_events.append(saved)

            return FrameResult(
                annotated_frame=annotated_frame,
                raw_frame=frame,
                tracked_persons=tracked_persons,
                unassigned_items=unassigned_items,
                faces=identified_faces,
                new_events=new_events,
                fps=fps,
            )
