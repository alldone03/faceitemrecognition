"""Application entry point (Composition Root) wiring Core, Workers, and PyQt UI."""

from __future__ import annotations

import sys

from config.settings import AppConfig
from core.annotator import FrameAnnotator
from core.associator import ItemPersonAssociator
from core.deduplicator import EventDeduplicator
from core.enrollment_service import FaceEnrollmentService
from core.face_matcher import FaceMatcher
from core.face_recognizer import create_face_recognizer
from core.pipeline import RecognitionPipeline
from core.storage import DiskSnapshotStore, SQLiteEventRepository, SQLiteFaceRepository
from core.tracker import PersonTracker
from core.yolo_detector import YoloObjectDetector
from ui.main_window import MainWindow
from ui.presenter import MainPresenter
from ui.qt_compat import QtWidgets


def build_application(config: AppConfig) -> tuple[MainWindow, MainPresenter]:
    """Assemble all dependencies cleanly using Dependency Injection."""
    config.ensure_directories()

    # Storage layer
    event_repo = SQLiteEventRepository(config.db_path)
    face_repo = SQLiteFaceRepository(config.db_path)
    snapshot_store = DiskSnapshotStore(config.snapshots_dir)

    # AI / CV adapters (easily swappable via BaseObjectDetector & BaseFaceRecognizer)
    object_detector = YoloObjectDetector(
        model_path=config.object_model_name,
        device=config.object_device,
    )
    face_recognizer = create_face_recognizer(
        backend=config.face_backend,
        min_size=config.face_min_size,
    )

    # Domain services
    face_matcher = FaceMatcher(similarity_threshold=config.face_similarity_threshold)
    enrollment_service = FaceEnrollmentService(
        face_recognizer=face_recognizer,
        face_repository=face_repo,
        face_matcher=face_matcher,
        faces_dir=config.faces_dir,
    )
    tracker = PersonTracker(
        iou_threshold=config.tracker_iou_threshold,
        max_centroid_distance=config.tracker_max_centroid_distance,
        max_missing_frames=config.tracker_max_missing_frames,
    )
    associator = ItemPersonAssociator(
        max_distance_ratio=config.association_max_distance_ratio,
    )
    deduplicator = EventDeduplicator(
        cooldown_seconds=config.log_cooldown_seconds,
    )
    pipeline = RecognitionPipeline(
        config=config,
        object_detector=object_detector,
        face_recognizer=face_recognizer,
        face_matcher=face_matcher,
        tracker=tracker,
        associator=associator,
        deduplicator=deduplicator,
        event_repository=event_repo,
        snapshot_store=snapshot_store,
        annotator=FrameAnnotator(),
    )

    # MVP View & Presenter
    window = MainWindow(
        default_object_conf=config.object_conf_threshold,
        default_face_sim=config.face_similarity_threshold,
    )
    presenter = MainPresenter(
        view=window,
        pipeline=pipeline,
        event_repository=event_repo,
        enrollment_service=enrollment_service,
    )
    return window, presenter


def main() -> int:
    app = QtWidgets.QApplication(sys.argv)
    config = AppConfig()
    window, _presenter = build_application(config)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
