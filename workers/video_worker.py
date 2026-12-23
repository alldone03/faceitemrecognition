"""Background QThread worker for video capture and real-time AI inference."""

from __future__ import annotations

import threading
import time
from typing import Any, Optional

from core.pipeline import RecognitionPipeline
from models.entities import VideoSourceConfig, VideoSourceType
from ui.qt_compat import IMAGE_FORMAT_RGB888, QImage, QThread, pyqtSignal


class VideoInferenceWorker(QThread):
    """Captures frames from Camera/RTSP/Video and runs RecognitionPipeline off the UI thread."""

    frame_ready = pyqtSignal(QImage, float)  # (annotated_qimage, fps)
    events_detected = pyqtSignal(list)  # list[DetectionEvent]
    status_changed = pyqtSignal(str)
    error_occurred = pyqtSignal(str)
    stream_stopped = pyqtSignal()

    def __init__(
        self,
        pipeline: RecognitionPipeline,
        source_config: VideoSourceConfig,
        parent: Optional[Any] = None,
    ) -> None:
        super().__init__(parent)
        self._pipeline = pipeline
        self._source_config = source_config
        self._stop_event = threading.Event()
        self._frame_lock = threading.Lock()
        self._latest_raw_frame: Any = None

    def stop(self) -> None:
        """Signal the worker loop to terminate cleanly."""
        self._stop_event.set()

    def get_latest_raw_frame(self) -> Any:
        """Return a safe copy of the most recently captured raw BGR frame (for face enrollment)."""
        with self._frame_lock:
            if self._latest_raw_frame is None:
                return None
            return self._latest_raw_frame.copy()

    def run(self) -> None:
        try:
            import cv2
        except ImportError:
            self.error_occurred.emit(
                "Paket 'opencv-python' belum terpasang. Jalankan: pip install opencv-python"
            )
            self.stream_stopped.emit()
            return

        target = self._source_config.open_target()
        self.status_changed.emit(f"Membuka sumber video: {self._source_config.source} ...")
        cap = cv2.VideoCapture(target)
        if not cap.isOpened():
            self.error_occurred.emit(
                f"Gagal membuka sumber video ({self._source_config.source_type.value}): {self._source_config.source}"
            )
            self.stream_stopped.emit()
            return

        self._pipeline.reset_session_state()
        self.status_changed.emit(f"Streaming aktif: {self._source_config.source}")

        fps = 0.0
        prev_time = time.perf_counter()

        try:
            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    if self._source_config.source_type == VideoSourceType.VIDEO_FILE:
                        self.status_changed.emit("Pemutaran file video selesai.")
                    else:
                        self.error_occurred.emit("Koneksi stream terputus atau gagal membaca frame.")
                    break

                with self._frame_lock:
                    self._latest_raw_frame = frame

                now = time.perf_counter()
                dt = max(now - prev_time, 1e-6)
                prev_time = now
                inst_fps = 1.0 / dt
                fps = inst_fps if fps == 0.0 else (0.85 * fps + 0.15 * inst_fps)

                try:
                    result = self._pipeline.process_frame(frame, fps=fps)
                except Exception as exc:
                    self.error_occurred.emit(f"Error inferensi: {exc}")
                    break

                display_frame = (
                    result.annotated_frame if result.annotated_frame is not None else frame
                )
                qimage = self._bgr_to_qimage(display_frame)
                self.frame_ready.emit(qimage, fps)

                if result.new_events:
                    self.events_detected.emit(result.new_events)
        finally:
            cap.release()
            self.status_changed.emit("Streaming berhenti.")
            self.stream_stopped.emit()

    @staticmethod
    def _bgr_to_qimage(frame: Any) -> QImage:
        import cv2

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width, channels = rgb.shape
        bytes_per_line = channels * width
        image = QImage(rgb.data, width, height, bytes_per_line, IMAGE_FORMAT_RGB888)
        return image.copy()
