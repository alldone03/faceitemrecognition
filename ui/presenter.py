"""MVP Presenter connecting PyQt Views to Core business logic and background Workers."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, List, Optional

from core.enrollment_service import FaceEnrollmentService
from core.interfaces import BaseEventRepository
from core.pipeline import RecognitionPipeline
from core.storage import EventExporter
from models.entities import DetectionEvent, EventFilter, VideoSourceConfig
from ui.qt_compat import QImage, QObject, pyqtSlot
from workers.video_worker import VideoInferenceWorker

if TYPE_CHECKING:
    from ui.main_window import MainWindow


class MainPresenter(QObject):
    """Coordinates UI events, background video inference, face enrollment, and log queries."""

    def __init__(
        self,
        view: "MainWindow",
        pipeline: RecognitionPipeline,
        event_repository: BaseEventRepository,
        enrollment_service: FaceEnrollmentService,
    ) -> None:
        super().__init__(view)
        self._view = view
        self._pipeline = pipeline
        self._event_repository = event_repository
        self._enrollment_service = enrollment_service
        self._worker: Optional[VideoInferenceWorker] = None
        self._current_filter = EventFilter()
        self._cached_events: List[DetectionEvent] = []

        self._bind_view_signals()
        self.refresh_events()
        self._update_enrolled_count()

    def _bind_view_signals(self) -> None:
        ctrl = self._view.control_panel
        history = self._view.event_history

        ctrl.start_requested.connect(self.start_stream)
        ctrl.stop_requested.connect(self.stop_stream)
        ctrl.object_threshold_changed.connect(self.on_object_threshold_changed)
        ctrl.face_threshold_changed.connect(self.on_face_threshold_changed)
        ctrl.enroll_requested.connect(self.on_enroll_requested)
        ctrl.filter_changed.connect(self.on_filter_changed)
        ctrl.export_csv_requested.connect(self.on_export_csv)
        ctrl.export_json_requested.connect(self.on_export_json)

        history.event_selected.connect(self.on_event_selected)
        self._view.closing.connect(self.shutdown)

    @pyqtSlot(object)
    def start_stream(self, source_config: VideoSourceConfig) -> None:
        if self._worker is not None and self._worker.isRunning():
            return

        self._worker = VideoInferenceWorker(
            pipeline=self._pipeline,
            source_config=source_config,
            parent=self,
        )
        self._worker.frame_ready.connect(self._on_frame_ready)
        self._worker.events_detected.connect(self._on_events_detected)
        self._worker.status_changed.connect(self._view.set_status_message)
        self._worker.error_occurred.connect(self._on_worker_error)
        self._worker.stream_stopped.connect(self._on_stream_stopped)

        self._view.control_panel.set_running_state(True)
        self._worker.start()

    @pyqtSlot()
    def stop_stream(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._view.set_status_message("Menghentikan stream...")
            self._worker.stop()
            self._worker.wait(3000)

    @pyqtSlot(float)
    def on_object_threshold_changed(self, threshold: float) -> None:
        self._pipeline.set_object_conf_threshold(threshold)

    @pyqtSlot(float)
    def on_face_threshold_changed(self, threshold: float) -> None:
        self._pipeline.set_face_similarity_threshold(threshold)

    @pyqtSlot()
    def on_enroll_requested(self) -> None:
        has_live_frame = (
            self._worker is not None
            and self._worker.isRunning()
            and self._worker.get_latest_raw_frame() is not None
        )
        result = self._view.prompt_face_enrollment(has_live_frame=has_live_frame)
        if result is None:
            return

        name, use_live_frame, image_path = result
        try:
            if use_live_frame:
                if self._worker is None:
                    raise RuntimeError("Stream kamera tidak aktif.")
                frame = self._worker.get_latest_raw_frame()
                person = self._enrollment_service.enroll_from_frame(name=name, frame=frame)
            else:
                person = self._enrollment_service.enroll_from_image_path(
                    name=name, image_path=image_path
                )
        except Exception as exc:
            self._view.show_error("Gagal Mendaftarkan Wajah", str(exc))
            return

        self._update_enrolled_count()
        self._view.show_info(
            "Wajah Terdaftar",
            f"Berhasil mendaftarkan '{person.name}' (ID: {person.person_id}).",
        )

    @pyqtSlot(object)
    def on_filter_changed(self, event_filter: EventFilter) -> None:
        self._current_filter = event_filter
        self.refresh_events()

    @pyqtSlot(int)
    def on_event_selected(self, event_id: int) -> None:
        event = self._event_repository.get_event_by_id(event_id)
        if event is None:
            self._view.event_history.show_snapshot(None, "Kejadian tidak ditemukan.")
            return
        caption = (
            f"#{event.event_id} | {event.timestamp} | {event.person_name} | "
            f"Barang: {', '.join(event.items)} ({event.confidence:.2f})"
        )
        self._view.event_history.show_snapshot(event.snapshot_path, caption)

    @pyqtSlot(str)
    def on_export_csv(self, output_path: str) -> None:
        try:
            saved = EventExporter.export_csv(self._cached_events, Path(output_path))
            self._view.show_info("Export CSV Berhasil", f"Log disimpan ke:\n{saved}")
        except Exception as exc:
            self._view.show_error("Export CSV Gagal", str(exc))

    @pyqtSlot(str)
    def on_export_json(self, output_path: str) -> None:
        try:
            saved = EventExporter.export_json(self._cached_events, Path(output_path))
            self._view.show_info("Export JSON Berhasil", f"Log disimpan ke:\n{saved}")
        except Exception as exc:
            self._view.show_error("Export JSON Gagal", str(exc))

    def refresh_events(self) -> None:
        self._cached_events = self._event_repository.query_events(self._current_filter)
        self._view.event_history.set_events(self._cached_events)

    @pyqtSlot(QImage, float)
    def _on_frame_ready(self, image: QImage, fps: float) -> None:
        self._view.video_widget.update_frame(image, fps)

    @pyqtSlot(list)
    def _on_events_detected(self, _new_events: list) -> None:
        self.refresh_events()

    @pyqtSlot(str)
    def _on_worker_error(self, message: str) -> None:
        self._view.set_status_message(f"Error: {message}")
        self._view.show_error("Error Video / Inferensi", message)

    @pyqtSlot()
    def _on_stream_stopped(self) -> None:
        self._view.control_panel.set_running_state(False)
        self._view.video_widget.clear_frame()

    @pyqtSlot()
    def shutdown(self) -> None:
        self.stop_stream()

    def _update_enrolled_count(self) -> None:
        count = len(self._enrollment_service.list_enrolled())
        self._view.control_panel.set_enrolled_count(count)
