"""Pure PyQt widget for rendering live annotated video frames and FPS indicator."""

from __future__ import annotations

from typing import Optional

from ui.qt_compat import (
    ALIGN_CENTER,
    KEEP_ASPECT_RATIO,
    QImage,
    QPixmap,
    QtWidgets,
    SMOOTH_TRANSFORM,
    pyqtSlot,
)


class VideoCanvasWidget(QtWidgets.QWidget):
    """Displays live video frames received via slots without any CV processing."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self._last_pixmap: Optional[QPixmap] = None
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        header = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel("Live Video Preview")
        title.setStyleSheet("font-weight: bold; font-size: 13px;")
        self._fps_label = QtWidgets.QLabel("FPS: 0.0")
        self._fps_label.setStyleSheet(
            "background-color: #1e293b; color: #4ade80; padding: 3px 10px; "
            "border-radius: 4px; font-weight: bold;"
        )
        header.addWidget(title)
        header.addStretch(1)
        header.addWidget(self._fps_label)
        layout.addLayout(header)

        self._canvas = QtWidgets.QLabel("Tekan 'Start' untuk memulai deteksi real-time")
        self._canvas.setAlignment(ALIGN_CENTER)
        self._canvas.setMinimumSize(640, 360)
        self._canvas.setStyleSheet(
            "background-color: #0f172a; color: #94a3b8; border: 1px solid #334155; "
            "border-radius: 6px; font-size: 13px;"
        )
        self._canvas.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding
            if hasattr(QtWidgets.QSizePolicy, "Policy")
            else QtWidgets.QSizePolicy.Expanding,
            QtWidgets.QSizePolicy.Policy.Expanding
            if hasattr(QtWidgets.QSizePolicy, "Policy")
            else QtWidgets.QSizePolicy.Expanding,
        )
        layout.addWidget(self._canvas, stretch=1)

    @pyqtSlot(QImage, float)
    def update_frame(self, image: QImage, fps: float) -> None:
        self._fps_label.setText(f"FPS: {fps:.1f}")
        self._last_pixmap = QPixmap.fromImage(image)
        self._render_scaled()

    @pyqtSlot()
    def clear_frame(self) -> None:
        self._last_pixmap = None
        self._fps_label.setText("FPS: 0.0")
        self._canvas.clear()
        self._canvas.setText("Stream berhenti. Tekan 'Start' untuk memulai ulang.")

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        if self._last_pixmap is not None:
            self._render_scaled()

    def _render_scaled(self) -> None:
        if self._last_pixmap is None:
            return
        scaled = self._last_pixmap.scaled(
            self._canvas.size(),
            KEEP_ASPECT_RATIO,
            SMOOTH_TRANSFORM,
        )
        self._canvas.setPixmap(scaled)
