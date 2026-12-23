"""Swappable object detector implementations (Ultralytics YOLOv8 + Mock)."""

from __future__ import annotations

from typing import Any, List, Optional, Sequence

from core.interfaces import BaseObjectDetector
from models.entities import BoundingBox, DetectedObject


class YoloObjectDetector(BaseObjectDetector):
    """Ultralytics YOLO implementation of BaseObjectDetector."""

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        device: str = "auto",
    ) -> None:
        self._model_path = model_path
        self._device = device
        self._model: Any = None

    @property
    def name(self) -> str:
        return f"YOLO ({self._model_path})"

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "Paket 'ultralytics' belum terpasang. Jalankan: pip install ultralytics"
            ) from exc

        self._model = YOLO(self._model_path)

    def detect(self, frame: Any, conf_threshold: float = 0.45) -> List[DetectedObject]:
        if frame is None:
            return []
        self._ensure_loaded()

        kwargs: dict[str, Any] = {"conf": float(conf_threshold), "verbose": False}
        if self._device and self._device != "auto":
            kwargs["device"] = self._device

        results = self._model.predict(frame, **kwargs)
        detections: List[DetectedObject] = []
        if not results:
            return detections

        result = results[0]
        names = result.names or {}
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return detections

        xyxy_list = boxes.xyxy.tolist()
        conf_list = boxes.conf.tolist()
        cls_list = boxes.cls.tolist()

        for coords, conf, cls_idx in zip(xyxy_list, conf_list, cls_list):
            class_id = int(cls_idx)
            label = str(names.get(class_id, f"class_{class_id}"))
            x1, y1, x2, y2 = (int(round(v)) for v in coords)
            detections.append(
                DetectedObject(
                    label=label,
                    confidence=float(conf),
                    bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                    class_id=class_id,
                )
            )
        return detections


class MockObjectDetector(BaseObjectDetector):
    """Deterministic mock detector useful for unit tests or headless dry-runs."""

    def __init__(self, canned_detections: Optional[Sequence[DetectedObject]] = None) -> None:
        self._canned = list(canned_detections or [])

    @property
    def name(self) -> str:
        return "MockObjectDetector"

    def set_detections(self, detections: Sequence[DetectedObject]) -> None:
        self._canned = list(detections)

    def detect(self, frame: Any, conf_threshold: float = 0.45) -> List[DetectedObject]:
        return [d for d in self._canned if d.confidence >= conf_threshold]
