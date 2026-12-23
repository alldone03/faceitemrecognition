"""Pure PyQt widget showing real-time event history table and selected snapshot preview."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

from models.entities import DetectionEvent
from ui.qt_compat import (
    ALIGN_CENTER,
    HEADER_RESIZE_TO_CONTENTS,
    HEADER_STRETCH,
    HORIZONTAL,
    KEEP_ASPECT_RATIO,
    NO_EDIT_TRIGGERS,
    QPixmap,
    QtWidgets,
    SELECT_ROWS,
    SINGLE_SELECTION,
    SMOOTH_TRANSFORM,
    pyqtSignal,
)


class EventHistoryWidget(QtWidgets.QWidget):
    """Displays DetectionEvent rows and previews the snapshot of the selected row."""

    event_selected = pyqtSignal(int)  # event_id

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self._current_pixmap: Optional[QPixmap] = None
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        title = QtWidgets.QLabel("Riwayat Kejadian Real-Time & Preview Snapshot")
        title.setStyleSheet("font-weight: bold; font-size: 13px;")
        layout.addWidget(title)

        splitter = QtWidgets.QSplitter(HORIZONTAL)

        # Event table
        self._table = QtWidgets.QTableWidget(0, 6)
        self._table.setHorizontalHeaderLabels(
            ["ID", "Waktu", "Orang", "Track", "Barang Dibawa", "Confidence"]
        )
        self._table.setSelectionBehavior(SELECT_ROWS)
        self._table.setSelectionMode(SINGLE_SELECTION)
        self._table.setEditTriggers(NO_EDIT_TRIGGERS)
        self._table.verticalHeader().setVisible(False)
        self._table.setAlternatingRowColors(True)

        header = self._table.horizontalHeader()
        header.setSectionResizeMode(0, HEADER_RESIZE_TO_CONTENTS)
        header.setSectionResizeMode(1, HEADER_RESIZE_TO_CONTENTS)
        header.setSectionResizeMode(2, HEADER_RESIZE_TO_CONTENTS)
        header.setSectionResizeMode(3, HEADER_RESIZE_TO_CONTENTS)
        header.setSectionResizeMode(4, HEADER_STRETCH)
        header.setSectionResizeMode(5, HEADER_RESIZE_TO_CONTENTS)

        self._table.itemSelectionChanged.connect(self._on_selection_changed)
        splitter.addWidget(self._table)

        # Snapshot preview panel
        preview_box = QtWidgets.QWidget()
        preview_layout = QtWidgets.QVBoxLayout(preview_box)
        preview_layout.setContentsMargins(6, 0, 0, 0)

        self._snapshot_label = QtWidgets.QLabel("Pilih baris kejadian untuk melihat snapshot")
        self._snapshot_label.setAlignment(ALIGN_CENTER)
        self._snapshot_label.setMinimumSize(280, 180)
        self._snapshot_label.setStyleSheet(
            "background-color: #0f172a; color: #94a3b8; border: 1px solid #334155; "
            "border-radius: 6px;"
        )
        self._caption_label = QtWidgets.QLabel("")
        self._caption_label.setWordWrap(True)
        self._caption_label.setStyleSheet("color: #cbd5e1; font-size: 11px;")

        preview_layout.addWidget(self._snapshot_label, stretch=1)
        preview_layout.addWidget(self._caption_label)
        splitter.addWidget(preview_box)

        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter, stretch=1)

    def set_events(self, events: Sequence[DetectionEvent]) -> None:
        self._table.setRowCount(len(events))
        for row_idx, ev in enumerate(events):
            values = [
                str(ev.event_id if ev.event_id is not None else "-"),
                ev.timestamp,
                ev.person_name,
                f"#{ev.track_id}",
                ", ".join(ev.items),
                f"{ev.confidence:.2f}",
            ]
            for col_idx, text in enumerate(values):
                item = QtWidgets.QTableWidgetItem(text)
                if col_idx == 0 and ev.event_id is not None:
                    item.setData(256, ev.event_id)  # Qt.UserRole == 256
                self._table.setItem(row_idx, col_idx, item)

    def show_snapshot(self, snapshot_path: Optional[str], caption: str) -> None:
        self._caption_label.setText(caption)
        if not snapshot_path or not Path(snapshot_path).exists():
            self._current_pixmap = None
            self._snapshot_label.clear()
            self._snapshot_label.setText("Snapshot tidak tersedia untuk kejadian ini.")
            return

        pixmap = QPixmap(snapshot_path)
        if pixmap.isNull():
            self._current_pixmap = None
            self._snapshot_label.clear()
            self._snapshot_label.setText("Gagal memuat gambar snapshot.")
            return

        self._current_pixmap = pixmap
        self._render_snapshot()

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        if self._current_pixmap is not None:
            self._render_snapshot()

    def _render_snapshot(self) -> None:
        if self._current_pixmap is None:
            return
        scaled = self._current_pixmap.scaled(
            self._snapshot_label.size(),
            KEEP_ASPECT_RATIO,
            SMOOTH_TRANSFORM,
        )
        self._snapshot_label.setPixmap(scaled)

    def _on_selection_changed(self) -> None:
        selected = self._table.selectedItems()
        if not selected:
            return
        row = selected[0].row()
        id_item = self._table.item(row, 0)
        if id_item is None:
            return
        event_id = id_item.data(256)
        if event_id is not None:
            self.event_selected.emit(int(event_id))
