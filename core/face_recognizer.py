"""Swappable face detector & embedding extractor implementations."""

from __future__ import annotations

from typing import Any, List, Optional, Sequence

from core.face_matcher import l2_normalize
from core.interfaces import BaseFaceRecognizer
from models.entities import BoundingBox, DetectedFace


class InsightFaceRecognizer(BaseFaceRecognizer):
    """High-accuracy face detection + ArcFace embedding extractor via insightface."""

    def __init__(self, model_name: str = "buffalo_l", providers: Optional[List[str]] = None) -> None:
        self._model_name = model_name
        self._providers = providers or ["CPUExecutionProvider"]
        self._app: Any = None

    @property
    def name(self) -> str:
        return f"InsightFace ({self._model_name})"

    def _ensure_loaded(self) -> None:
        if self._app is not None:
            return
        try:
            from insightface.app import FaceAnalysis
        except ImportError as exc:
            raise RuntimeError(
                "Paket 'insightface' belum terpasang. Jalankan: pip install insightface onnxruntime"
            ) from exc

        app = FaceAnalysis(name=self._model_name, providers=self._providers)
        app.prepare(ctx_id=0, det_size=(640, 640))
        self._app = app

    def detect_and_extract(self, frame: Any) -> List[DetectedFace]:
        if frame is None:
            return []
        self._ensure_loaded()
        raw_faces = self._app.get(frame)
        results: List[DetectedFace] = []
        for f in raw_faces:
            x1, y1, x2, y2 = (int(round(v)) for v in f.bbox[:4])
            emb = f.normed_embedding.tolist() if getattr(f, "normed_embedding", None) is not None else None
            results.append(
                DetectedFace(
                    bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                    confidence=float(getattr(f, "det_score", 0.99)),
                    embedding=emb,
                )
            )
        return results

    def extract_embedding_from_image(self, image: Any) -> Optional[List[float]]:
        faces = self.detect_and_extract(image)
        if not faces:
            return None
        largest = max(faces, key=lambda f: f.bbox.area)
        return list(largest.embedding) if largest.embedding else None


class OpenCVHaarFaceRecognizer(BaseFaceRecognizer):
    """Zero-extra-dependency OpenCV face detector + normalized appearance embedding.

    Intended as an out-of-the-box CPU fallback when InsightFace / dlib is not installed.
    Swap to InsightFaceRecognizer for production-grade face recognition accuracy.
    """

    def __init__(self, min_size: int = 40) -> None:
        self._min_size = min_size
        self._cascade: Any = None

    @property
    def name(self) -> str:
        return "OpenCV-Haar-Fallback"

    def _ensure_loaded(self) -> None:
        if self._cascade is not None:
            return
        import cv2

        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(cascade_path)
        if cascade.empty():
            raise RuntimeError(f"Gagal memuat Haar cascade: {cascade_path}")
        self._cascade = cascade

    def _compute_embedding(self, face_bgr: Any) -> List[float]:
        import cv2
        import numpy as np

        gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
        equalized = cv2.equalizeHist(resized)
        # Compact 128-dim feature vector: 8x8 downsampled intensity + 64-bin histogram
        small = cv2.resize(equalized, (8, 8), interpolation=cv2.INTER_AREA).astype(np.float32).flatten()
        small = small / 255.0
        hist = cv2.calcHist([equalized], [0], None, [64], [0, 256]).astype(np.float32).flatten()
        hist_sum = float(hist.sum()) or 1.0
        hist = hist / hist_sum
        raw_vec = list(small.tolist()) + list(hist.tolist())
        return l2_normalize(raw_vec)

    def detect_and_extract(self, frame: Any) -> List[DetectedFace]:
        if frame is None:
            return []
        import cv2

        self._ensure_loaded()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        boxes = self._cascade.detectMultiScale(
            gray,
            scaleFactor=1.15,
            minNeighbors=5,
            minSize=(self._min_size, self._min_size),
        )
        h, w = frame.shape[:2]
        faces: List[DetectedFace] = []
        for x, y, bw, bh in boxes:
            x1 = max(0, int(x))
            y1 = max(0, int(y))
            x2 = min(w, int(x + bw))
            y2 = min(h, int(y + bh))
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            emb = self._compute_embedding(crop)
            faces.append(
                DetectedFace(
                    bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                    confidence=0.90,
                    embedding=emb,
                )
            )
        return faces

    def extract_embedding_from_image(self, image: Any) -> Optional[List[float]]:
        if image is None:
            return None
        faces = self.detect_and_extract(image)
        if faces:
            largest = max(faces, key=lambda f: f.bbox.area)
            return list(largest.embedding) if largest.embedding else None
        # Fallback: compute embedding from the full cropped portrait image
        return self._compute_embedding(image)


class MockFaceRecognizer(BaseFaceRecognizer):
    """Deterministic mock face recognizer for unit tests."""

    def __init__(self, canned_faces: Optional[Sequence[DetectedFace]] = None) -> None:
        self._canned = list(canned_faces or [])

    @property
    def name(self) -> str:
        return "MockFaceRecognizer"

    def set_faces(self, faces: Sequence[DetectedFace]) -> None:
        self._canned = list(faces)

    def detect_and_extract(self, frame: Any) -> List[DetectedFace]:
        return list(self._canned)

    def extract_embedding_from_image(self, image: Any) -> Optional[List[float]]:
        if self._canned and self._canned[0].embedding:
            return list(self._canned[0].embedding)
        return [1.0, 0.0, 0.0, 0.0]


def create_face_recognizer(backend: str = "auto", min_size: int = 40) -> BaseFaceRecognizer:
    """Factory that creates the requested face recognizer backend with graceful fallback."""
    if backend == "insightface":
        return InsightFaceRecognizer()
    if backend == "opencv_haar":
        return OpenCVHaarFaceRecognizer(min_size=min_size)

    # Auto mode: prefer InsightFace if installed, otherwise OpenCV Haar fallback
    try:
        import insightface  # noqa: F401

        return InsightFaceRecognizer()
    except ImportError:
        return OpenCVHaarFaceRecognizer(min_size=min_size)
