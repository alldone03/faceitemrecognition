"""End-to-end unit test for RecognitionPipeline without any GUI or OpenCV dependencies."""

import unittest

from config.settings import AppConfig
from core.associator import ItemPersonAssociator
from core.deduplicator import EventDeduplicator
from core.face_matcher import FaceMatcher
from core.face_recognizer import MockFaceRecognizer
from core.pipeline import RecognitionPipeline
from core.storage import SQLiteEventRepository
from core.tracker import PersonTracker
from core.yolo_detector import MockObjectDetector
from models.entities import BoundingBox, DetectedFace, DetectedObject, KnownPerson


class StepClock:
    def __init__(self, start: float = 0.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


class TestRecognitionPipeline(unittest.TestCase):
    def test_pipeline_detects_recognizes_associates_and_deduplicates(self) -> None:
        clock = StepClock(10.0)
        config = AppConfig(
            object_conf_threshold=0.45,
            face_similarity_threshold=0.70,
            log_cooldown_seconds=10.0,
            save_snapshots=False,
        )

        detector = MockObjectDetector(
            [
                DetectedObject("person", 0.95, BoundingBox(100, 80, 240, 380)),
                DetectedObject("backpack", 0.88, BoundingBox(170, 150, 245, 280)),
                DetectedObject("chair", 0.90, BoundingBox(10, 10, 80, 80)),  # non-carried item
            ]
        )
        face_recognizer = MockFaceRecognizer(
            [
                DetectedFace(
                    bbox=BoundingBox(140, 95, 200, 160),
                    confidence=0.97,
                    embedding=[1.0, 0.0, 0.0],
                )
            ]
        )
        matcher = FaceMatcher(
            known_persons=[
                KnownPerson(person_id="P-777", name="Budi Santoso", embedding=[1.0, 0.0, 0.0])
            ],
            similarity_threshold=config.face_similarity_threshold,
        )
        event_repo = SQLiteEventRepository(":memory:")

        pipeline = RecognitionPipeline(
            config=config,
            object_detector=detector,
            face_recognizer=face_recognizer,
            face_matcher=matcher,
            tracker=PersonTracker(),
            associator=ItemPersonAssociator(),
            deduplicator=EventDeduplicator(cooldown_seconds=10.0, clock=clock),
            event_repository=event_repo,
            snapshot_store=None,
        )

        # Frame 1: should log 1 event for Budi Santoso carrying backpack
        res1 = pipeline.process_frame(frame=None, fps=25.0)
        self.assertEqual(len(res1.tracked_persons), 1)
        self.assertEqual(res1.tracked_persons[0].person_name, "Budi Santoso")
        self.assertEqual(res1.tracked_persons[0].item_labels, ["backpack"])
        self.assertEqual(len(res1.new_events), 1)
        self.assertEqual(res1.new_events[0].person_id, "P-777")
        self.assertEqual(res1.new_events[0].items, ["backpack"])

        # Frame 2 (3 seconds later): deduplicated -> 0 new events
        clock.advance(3.0)
        res2 = pipeline.process_frame(frame=None, fps=25.0)
        self.assertEqual(len(res2.new_events), 0)

        # Frame 3 (8 more seconds later -> 11s total > 10s cooldown): logs again
        clock.advance(8.0)
        res3 = pipeline.process_frame(frame=None, fps=25.0)
        self.assertEqual(len(res3.new_events), 1)

        # Total persisted events in SQLite should be 2
        self.assertEqual(len(event_repo.query_events()), 2)


if __name__ == "__main__":
    unittest.main()
