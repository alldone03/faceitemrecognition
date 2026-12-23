"""Pure PyQt modal dialog for enrolling a new person's face."""

from __future__ import annotations

from typing import Optional, Tuple

from ui.qt_compat import DIALOG_ACCEPTED, QtWidgets


class EnrollFaceDialog(QtWidgets.QDialog):
    """Collects person name and enrollment source (live camera frame or image file)."""

    def __init__(
        self,
        has_live_frame: bool = False,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Enroll / Tambah Wajah Baru")
        self.setMinimumWidth(400)
        self._has_live_frame = has_live_frame
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)

        form = QtWidgets.QFormLayout()
        self._name_input = QtWidgets.QLineEdit()
        self._name_input.setPlaceholderText("Masukkan nama lengkap...")
        form.addRow("Nama Orang:", self._name_input)
        layout.addLayout(form)

        self._radio_live = QtWidgets.QRadioButton("Gunakan frame kamera live saat ini")
        self._radio_file = QtWidgets.QRadioButton("Pilih file foto dari komputer")

        self._radio_live.setEnabled(self._has_live_frame)
        if self._has_live_frame:
            self._radio_live.setChecked(True)
        else:
            self._radio_file.setChecked(True)

        self._radio_live.toggled.connect(self._update_file_controls)
        self._radio_file.toggled.connect(self._update_file_controls)

        layout.addWidget(self._radio_live)
        layout.addWidget(self._radio_file)

        file_row = QtWidgets.QHBoxLayout()
        self._file_input = QtWidgets.QLineEdit()
        self._file_input.setPlaceholderText("Path foto wajah (.jpg, .png)...")
        self._browse_btn = QtWidgets.QPushButton("Browse...")
        self._browse_btn.clicked.connect(self._on_browse)
        file_row.addWidget(self._file_input, stretch=1)
        file_row.addWidget(self._browse_btn)
        layout.addLayout(file_row)

        self._update_file_controls()

        buttons = QtWidgets.QDialogButtonBox()
        ok_btn = buttons.addButton("Simpan Wajah", QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole if hasattr(QtWidgets.QDialogButtonBox, "ButtonRole") else QtWidgets.QDialogButtonBox.AcceptRole)
        cancel_btn = buttons.addButton("Batal", QtWidgets.QDialogButtonBox.ButtonRole.RejectRole if hasattr(QtWidgets.QDialogButtonBox, "ButtonRole") else QtWidgets.QDialogButtonBox.RejectRole)
        ok_btn.clicked.connect(self._validate_and_accept)
        cancel_btn.clicked.connect(self.reject)
        layout.addWidget(buttons)

    def _update_file_controls(self) -> None:
        use_file = self._radio_file.isChecked()
        self._file_input.setEnabled(use_file)
        self._browse_btn.setEnabled(use_file)

    def _on_browse(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Pilih Foto Wajah",
            "",
            "Image Files (*.jpg *.jpeg *.png *.bmp);;All Files (*)",
        )
        if path:
            self._file_input.setText(path)

    def _validate_and_accept(self) -> None:
        if not self._name_input.text().strip():
            QtWidgets.QMessageBox.warning(self, "Nama Kosong", "Masukkan nama orang terlebih dahulu.")
            return
        if self._radio_file.isChecked() and not self._file_input.text().strip():
            QtWidgets.QMessageBox.warning(self, "Foto Kosong", "Pilih file foto wajah terlebih dahulu.")
            return
        self.accept()

    def get_result(self) -> Optional[Tuple[str, bool, str]]:
        """Execute modal dialog and return (name, use_live_frame, image_path) or None."""
        if self.exec() != DIALOG_ACCEPTED:
            return None
        return (
            self._name_input.text().strip(),
            self._radio_live.isChecked(),
            self._file_input.text().strip(),
        )
