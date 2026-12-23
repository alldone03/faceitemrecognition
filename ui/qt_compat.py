"""Thin compatibility layer supporting both PyQt6 (preferred) and PyQt5."""

from __future__ import annotations

try:
    from PyQt6 import QtCore, QtGui, QtWidgets
    from PyQt6.QtCore import QObject, QThread, Qt, pyqtSignal, pyqtSlot
    from PyQt6.QtGui import QImage, QPixmap

    QT_API = "PyQt6"
    ALIGN_CENTER = Qt.AlignmentFlag.AlignCenter
    KEEP_ASPECT_RATIO = Qt.AspectRatioMode.KeepAspectRatio
    SMOOTH_TRANSFORM = Qt.TransformationMode.SmoothTransformation
    IMAGE_FORMAT_RGB888 = QImage.Format.Format_RGB888
    SELECT_ROWS = QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
    SINGLE_SELECTION = QtWidgets.QAbstractItemView.SelectionMode.SingleSelection
    NO_EDIT_TRIGGERS = QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers
    HEADER_STRETCH = QtWidgets.QHeaderView.ResizeMode.Stretch
    HEADER_RESIZE_TO_CONTENTS = QtWidgets.QHeaderView.ResizeMode.ResizeToContents
    HORIZONTAL = Qt.Orientation.Horizontal
    VERTICAL = Qt.Orientation.Vertical
    DIALOG_ACCEPTED = QtWidgets.QDialog.DialogCode.Accepted
except ImportError:
    from PyQt5 import QtCore, QtGui, QtWidgets  # type: ignore[no-redef]
    from PyQt5.QtCore import QObject, QThread, Qt, pyqtSignal, pyqtSlot  # type: ignore[no-redef]
    from PyQt5.QtGui import QImage, QPixmap  # type: ignore[no-redef]

    QT_API = "PyQt5"
    ALIGN_CENTER = Qt.AlignCenter
    KEEP_ASPECT_RATIO = Qt.KeepAspectRatio
    SMOOTH_TRANSFORM = Qt.SmoothTransformation
    IMAGE_FORMAT_RGB888 = QImage.Format_RGB888
    SELECT_ROWS = QtWidgets.QAbstractItemView.SelectRows
    SINGLE_SELECTION = QtWidgets.QAbstractItemView.SingleSelection
    NO_EDIT_TRIGGERS = QtWidgets.QAbstractItemView.NoEditTriggers
    HEADER_STRETCH = QtWidgets.QHeaderView.Stretch
    HEADER_RESIZE_TO_CONTENTS = QtWidgets.QHeaderView.ResizeToContents
    HORIZONTAL = Qt.Horizontal
    VERTICAL = Qt.Vertical
    DIALOG_ACCEPTED = QtWidgets.QDialog.Accepted

__all__ = [
    "ALIGN_CENTER",
    "DIALOG_ACCEPTED",
    "HEADER_RESIZE_TO_CONTENTS",
    "HEADER_STRETCH",
    "HORIZONTAL",
    "IMAGE_FORMAT_RGB888",
    "KEEP_ASPECT_RATIO",
    "NO_EDIT_TRIGGERS",
    "QImage",
    "QObject",
    "QPixmap",
    "QT_API",
    "QThread",
    "Qt",
    "QtCore",
    "QtGui",
    "QtWidgets",
    "SELECT_ROWS",
    "SINGLE_SELECTION",
    "SMOOTH_TRANSFORM",
    "VERTICAL",
    "pyqtSignal",
    "pyqtSlot",
]
