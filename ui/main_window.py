"""Main PyQt application window (pure View layer — zero CV, ML, or DB logic)."""

from __future__ import annotations

from typing import Optional, Tuple

from ui.control_panel import ControlPanelWidget
from ui.enroll_dialog import EnrollFaceDialog
from ui.event_history_widget import EventHistoryWidget
from ui.qt_compat import HORIZONTAL, QtWidgets, VERTICAL, pyqtSignal
from ui.video_widget import VideoCanvasWidget


class MainWindow(QtWidgets.QMainWindow):
    """Top-level desktop window composing video preview, controls, and event history."""

    closing = pyqtSignal()

    def __init__(
        self,
        default_object_conf: float = 0.45,
        default_face_sim: float = 0.55,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Carried Item & Face Recognition Monitor")
        self.resize(1280, 820)

        self.video_widget = VideoCanvasWidget()
        self.control_panel = ControlPanelWidget(
            default_object_conf=default_object_conf,
            default_face_sim=default_face_sim,
        )
        self.event_history = EventHistoryWidget()

        self._build_layout()
        self._apply_theme()
        self.statusBar().showMessage("Siap.")

    def _build_layout(self) -> None:
        central = QtWidgets.QWidget()
        root_layout = QtWidgets.QVBoxLayout(central)
        root_layout.setContentsMargins(10, 10, 10, 10)
        root_layout.setSpacing(8)

        # Top area: Video canvas (left) + Control panel (right)
        top_splitter = QtWidgets.QSplitter(HORIZONTAL)
        top_splitter.addWidget(self.video_widget)

        self.control_panel.setMaximumWidth(340)
        self.control_panel.setMinimumWidth(270)
        top_splitter.addWidget(self.control_panel)
        top_splitter.setStretchFactor(0, 4)
        top_splitter.setStretchFactor(1, 1)

        # Main vertical split: Top (live + controls) / Bottom (event history + snapshot)
        main_splitter = QtWidgets.QSplitter(VERTICAL)
        main_splitter.addWidget(top_splitter)
        main_splitter.addWidget(self.event_history)
        main_splitter.setStretchFactor(0, 3)
        main_splitter.setStretchFactor(1, 2)

        root_layout.addWidget(main_splitter)
        self.setCentralWidget(central)

    def _apply_theme(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background-color: #111827;
                color: #f1f5f9;
                font-family: "Segoe UI", Arial, sans-serif;
                font-size: 12px;
            }
            QGroupBox {
                border: 1px solid #334155;
                border-radius: 6px;
                margin-top: 8px;
                padding-top: 10px;
                font-weight: bold;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 4px;
                color: #93c5fd;
            }
            QLineEdit, QComboBox, QTableWidget {
                background-color: #1e293b;
                border: 1px solid #334155;
                border-radius: 4px;
                padding: 4px 6px;
                color: #f8fafc;
            }
            QHeaderView::section {
                background-color: #0f172a;
                color: #cbd5e1;
                padding: 5px;
                border: 1px solid #334155;
            }
            QPushButton {
                background-color: #334155;
                color: #f8fafc;
                border: none;
                border-radius: 4px;
                padding: 5px 10px;
            }
            QPushButton:hover {
                background-color: #475569;
            }
            QPushButton:disabled {
                background-color: #1e293b;
                color: #64748b;
            }
            """
        )

    def set_status_message(self, message: str) -> None:
        self.statusBar().showMessage(message)

    def show_error(self, title: str, message: str) -> None:
        QtWidgets.QMessageBox.critical(self, title, message)

    def show_info(self, title: str, message: str) -> None:
        QtWidgets.QMessageBox.information(self, title, message)

    def prompt_face_enrollment(self, has_live_frame: bool) -> Optional[Tuple[str, bool, str]]:
        dialog = EnrollFaceDialog(has_live_frame=has_live_frame, parent=self)
        return dialog.get_result()

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self.closing.emit()
        super().closeEvent(event)
