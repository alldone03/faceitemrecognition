"""Face enrollment service for registering and managing known people."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional
import uuid

from core.face_matcher import FaceMatcher
from core.interfaces import BaseFaceRecognizer, BaseFaceRepository
from models.entities import KnownPerson


class FaceEnrollmentService:
    """Handles face embedding extraction, persistence, and live matcher synchronization."""

    def __init__(
        self,
        face_recognizer: BaseFaceRecognizer,
        face_repository: BaseFaceRepository,
        face_matcher: FaceMatcher,
        faces_dir: Path | str = Path("data/faces"),
    ) -> None:
        self._recognizer = face_recognizer
        self._repository = face_repository
        self._matcher = face_matcher
        self._faces_dir = Path(faces_dir)
        self._faces_dir.mkdir(parents=True, exist_ok=True)
        self.reload_gallery()

    def reload_gallery(self) -> List[KnownPerson]:
        """Load all registered faces from storage into the live FaceMatcher."""
        persons = self._repository.list_persons()
        self._matcher.set_known_persons(persons)
        return persons

    def list_enrolled(self) -> List[KnownPerson]:
        return self._repository.list_persons()

    def delete_person(self, person_id: str) -> bool:
        deleted = self._repository.delete_person(person_id)
        if deleted:
            self.reload_gallery()
        return deleted

    def enroll_from_image_path(self, name: str, image_path: str | Path) -> KnownPerson:
        """Read an image file from disk, extract face embedding, and register the person."""
        import cv2

        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"File gambar tidak ditemukan: {path}")

        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Gagal membaca gambar: {path}")

        return self.enroll_from_frame(name=name, frame=image)

    def enroll_from_frame(self, name: str, frame: Any) -> KnownPerson:
        """Extract face embedding from a BGR frame and register the person."""
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Nama orang tidak boleh kosong.")
        if frame is None:
            raise ValueError("Frame gambar kosong.")

        embedding = self._recognizer.extract_embedding_from_image(frame)
        if not embedding:
            raise ValueError("Wajah tidak terdeteksi pada gambar yang diberikan.")

        person_id = f"P-{uuid.uuid4().hex[:8].upper()}"
        saved_image_path = self._save_reference_image(person_id, frame)
        person = KnownPerson(
            person_id=person_id,
            name=clean_name,
            embedding=list(embedding),
            image_path=saved_image_path,
        )
        self._repository.add_person(person)
        self.reload_gallery()
        return person

    def _save_reference_image(self, person_id: str, frame: Any) -> Optional[str]:
        try:
            import cv2
        except ImportError:
            return None
        out_path = self._faces_dir / f"{person_id}.jpg"
        ok = cv2.imwrite(str(out_path), frame)
        return str(out_path) if ok else None
