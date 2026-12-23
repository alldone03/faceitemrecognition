"""Pure PyQt control panel for source selection, thresholds, enrollment, and log filters."""

from __future__ import annotations

from typing import Optional

from models.entities import EventFilter, VideoSourceConfig, VideoSourceType
from ui.qt_compat import HORIZONTAL, QtWidgets, pyqtSignal


class ControlPanelWidget(QtWidgets.QWidget):
    """Emits user actions via Qt signals; contains zero business/CV logic."""

    start_requested = pyqtSignal(object)  # VideoSourceConfig
    stop_requested = pyqtSignal()
    object_threshold_changed = pyqtSignal(float)
    face_threshold_changed = pyqtSignal(float)
    enroll_requested = pyqtSignal()
    filter_changed = pyqtSignal(object)  # EventFilter
    export_csv_requested = pyqtSignal(str)
    export_json_requested = pyqtSignal(str)

    def __init__(
        self,
        default_object_conf: float = 0.45,
        default_face_sim: float = 0.55,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._default_object_conf = default_object_conf
        self._default_face_sim = default_face_sim
        self._build_ui()

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        # --- Video Source Group ---
        src_group = QtWidgets.QGroupBox("Sumber Video")
        src_layout = QtWidgets.QVBoxLayout(src_group)

        self._source_type_combo = QtWidgets.QComboBox()
        self._source_type_combo.addItem("Kamera (Webcam)", VideoSourceType.CAMERA)
        self._source_type_combo.addItem("RTSP Stream", VideoSourceType.RTSP)
        self._source_type_combo.addItem("File Video", VideoSourceType.VIDEO_FILE)
        self._source_type_combo.currentIndexChanged.connect(self._on_source_type_changed)

        src_input_row = QtWidgets.QHBoxLayout()
        self._source_input = QtWidgets.QLineEdit("0")
        self._source_input.setPlaceholderText("Index kamera (mis. 0)")
        self._browse_btn = QtWidgets.QPushButton("Browse...")
        self._browse_btn.setVisible(False)
        self._browse_btn.clicked.connect(self._on_browse_video)
        src_input_row.addWidget(self._source_input, stretch=1)
        src_input_row.addWidget(self._browse_btn)

        btn_row = QtWidgets.QHBoxLayout()
        self._start_btn = QtWidgets.QPushButton("Start")
        self._start_btn.setStyleSheet(
            "background-color: #16a34a; color: white; font-weight: bold; padding: 6px 12px;"
        )
        self._stop_btn = QtWidgets.QPushButton("Stop")
        self._stop_btn.setEnabled(False)
        self._stop_btn.setStyleSheet(
            "background-color: #dc2626; color: white; font-weight: bold; padding: 6px 12px;"
        )
        self._start_btn.clicked.connect(self._emit_start)
        self._stop_btn.clicked.connect(self.stop_requested.emit)
        btn_row.addWidget(self._start_btn)
        btn_row.addWidget(self._stop_btn)

        src_layout.addWidget(self._source_type_combo)
        src_layout.addLayout(src_input_row)
        src_layout.addLayout(btn_row)
        root.addWidget(src_group)

        # --- Thresholds Group ---
        thresh_group = QtWidgets.QGroupBox("Threshold Deteksi")
        thresh_layout = QtWidgets.QVBoxLayout(thresh_group)

        self._obj_conf_label = QtWidgets.QLabel(
            f"Confidence Barang/Orang: {self._default_object_conf:.2f}"
        )
        self._obj_conf_slider = QtWidgets.QSlider(HORIZONTAL)
        self._obj_conf_slider.setRange(10, 95)
        self._obj_conf_slider.setValue(int(round(self._default_object_conf * 100)))
        self._obj_conf_slider.valueChanged.connect(self._on_obj_slider_changed)

        self._face_sim_label = QtWidgets.QLabel(
            f"Threshold Kemiripan Wajah: {self._default_face_sim:.2f}"
        )
        self._face_sim_slider = QtWidgets.QSlider(HORIZONTAL)
        self._face_sim_slider.setRange(20, 95)
        self._face_sim_slider.setValue(int(round(self._default_face_sim * 100)))
        self._face_sim_slider.valueChanged.connect(self._on_face_slider_changed)

        thresh_layout.addWidget(self._obj_conf_label)
        thresh_layout.addWidget(self._obj_conf_slider)
        thresh_layout.addWidget(self._face_sim_label)
        thresh_layout.addWidget(self._face_sim_slider)
        root.addWidget(thresh_group)

        # --- Face Database Group ---
        face_group = QtWidgets.QGroupBox("Database Wajah")
        face_layout = QtWidgets.QVBoxLayout(face_group)
        self._enrolled_label = QtWidgets.QLabel("Wajah terdaftar: 0")
        self._enroll_btn = QtWidgets.QPushButton("+ Enroll / Tambah Wajah Baru")
        self._enroll_btn.setStyleSheet(
            "background-color: #2563eb; color: white; font-weight: bold; padding: 6px 10px;"
        )
        self._enroll_btn.clicked.connect(self.enroll_requested.emit)
        face_layout.addWidget(self._enrolled_label)
        face_layout.addWidget(self._enroll_btn)
        root.addWidget(face_group)

        # --- Log Filter & Export Group ---
        log_group = QtWidgets.QGroupBox("Filter & Export Riwayat")
        log_layout = QtWidgets.QVBoxLayout(log_group)

        self._search_input = QtWidgets.QLineEdit()
        self._search_input.setPlaceholderText("Cari nama orang / barang / waktu...")
        self._search_input.textChanged.connect(self._emit_filter)

        self._unknown_only_cb = QtWidgets.QCheckBox("Tampilkan hanya 'Unknown'")
        self._unknown_only_cb.stateChanged.connect(self._emit_filter)

        export_row = QtWidgets.QHBoxLayout()
        self._export_csv_btn = QtWidgets.QPushButton("Export CSV")
        self._export_json_btn = QtWidgets.QPushButton("Export JSON")
        self._export_csv_btn.clicked.connect(self._on_export_csv_clicked)
        self._export_json_btn.clicked.connect(self._on_export_json_clicked)
        export_row.addWidget(self._export_csv_btn)
        export_row.addWidget(self._export_json_btn)

        log_layout.addWidget(self._search_input)
        log_layout.addWidget(self._unknown_only_cb)
        log_layout.addLayout(export_row)
        root.addWidget(log_group)

        root.addStretch(1)

    def set_running_state(self, running: bool) -> None:
        self._start_btn.setEnabled(not running)
        self._stop_btn.setEnabled(running)
        self._source_type_combo.setEnabled(not running)
        self._source_input.setEnabled(not running)
        self._browse_btn.setEnabled(not running)

    def set_enrolled_count(self, count: int) -> None:
        self._enrolled_label.setText(f"Wajah terdaftar: {count}")

    def _on_source_type_changed(self) -> None:
        source_type: VideoSourceType = self._source_type_combo.currentData()
        if source_type == VideoSourceType.CAMERA:
            self._source_input.setText("0")
            self._source_input.setPlaceholderText("Index kamera (mis. 0)")
            self._browse_btn.setVisible(False)
        elif source_type == VideoSourceType.RTSP:
            self._source_input.setText("")
            self._source_input.setPlaceholderText("rtsp://user:pass@ip:554/stream")
            self._browse_btn.setVisible(False)
        else:
            self._source_input.setText("")
            self._source_input.setPlaceholderText("Pilih file video (.mp4, .avi, .mkv)")
            self._browse_btn.setVisible(True)

    def _on_browse_video(self) -> None:
        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Pilih File Video",
            "",
            "Video Files (*.mp4 *.avi *.mkv *.mov);;All Files (*)",
        )
        if file_path:
            self._source_input.setText(file_path)

    def _emit_start(self) -> None:
        source_type: VideoSourceType = self._source_type_combo.currentData()
        source_text = self._source_input.text().strip()
        if not source_text:
            QtWidgets.QMessageBox.warning(
                self, "Sumber Video Kosong", "Masukkan index kamera, URL RTSP, atau path file video."
            )
            return
        if source_type == VideoSourceType.CAMERA and not source_text.isdigit():
            QtWidgets.QMessageBox.warning(
                self, "Index Kamera Tidak Valid", "Index kamera harus berupa angka (mis. 0)."
            )
            return
        self.start_requested.emit(VideoSourceConfig(source_type=source_type, source=source_text))

    def _on_obj_slider_changed(self, value: int) -> None:
        conf = value / 100.0
        self._obj_conf_label.setText(f"Confidence Barang/Orang: {conf:.2f}")
        self.object_threshold_changed.emit(conf)

    def _on_face_slider_changed(self, value: int) -> None:
        sim = value / 100.0
        self._face_sim_label.setText(f"Threshold Kemiripan Wajah: {sim:.2f}")
        self.face_threshold_changed.emit(sim)

    def _emit_filter(self) -> None:
        event_filter = EventFilter(
            search_text=self._search_input.text().strip(),
            only_unknown=self._unknown_only_cb.isChecked(),
        )
        self.filter_changed.emit(event_filter)

    def _on_export_csv_clicked(self) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export Log ke CSV", "detection_events.csv", "CSV Files (*.csv)"
        )
        if path:
            self.export_csv_requested.emit(path)

    def _on_export_json_clicked(self) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export Log ke JSON", "detection_events.json", "JSON Files (*.json)"
        )
        if path:
            self.export_json_requested.emit(path)
