"""Pure-Python cosine similarity matcher for face recognition embeddings."""

from __future__ import annotations

import math
from typing import Iterable, List, Optional, Sequence, Tuple

from models.entities import DetectedFace, KnownPerson


def l2_normalize(vector: Sequence[float]) -> List[float]:
    """Return an L2-normalized copy of a numeric vector."""
    norm = math.sqrt(sum(v * v for v in vector))
    if norm <= 1e-12:
        return [0.0 for _ in vector]
    return [float(v) / norm for v in vector]


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity in [-1.0, 1.0] between two equal-length vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    return dot / (norm_a * norm_b)


class FaceMatcher:
    """Matches face embeddings against a gallery of registered KnownPerson records."""

    def __init__(
        self,
        known_persons: Optional[Iterable[KnownPerson]] = None,
        similarity_threshold: float = 0.55,
    ) -> None:
        self._similarity_threshold = similarity_threshold
        self._known_persons: List[KnownPerson] = []
        self._normalized_embeddings: List[List[float]] = []
        if known_persons is not None:
            self.set_known_persons(known_persons)

    @property
    def similarity_threshold(self) -> float:
        return self._similarity_threshold

    @similarity_threshold.setter
    def similarity_threshold(self, value: float) -> None:
        self._similarity_threshold = max(0.0, min(1.0, float(value)))

    def set_known_persons(self, persons: Iterable[KnownPerson]) -> None:
        self._known_persons = list(persons)
        self._normalized_embeddings = [
            l2_normalize(person.embedding) for person in self._known_persons
        ]

    def match_embedding(
        self, embedding: Optional[Sequence[float]]
    ) -> Tuple[Optional[str], str, float]:
        """Return (person_id, person_name, similarity) or (None, 'Unknown', best_score)."""
        if not embedding or not self._known_persons:
            return None, "Unknown", 0.0

        query = l2_normalize(embedding)
        best_score = -1.0
        best_person: Optional[KnownPerson] = None

        for person, ref_emb in zip(self._known_persons, self._normalized_embeddings):
            if len(query) != len(ref_emb):
                continue
            score = sum(a * b for a, b in zip(query, ref_emb))
            if score > best_score:
                best_score = score
                best_person = person

        if best_person is not None and best_score >= self._similarity_threshold:
            return best_person.person_id, best_person.name, float(best_score)

        return None, "Unknown", max(0.0, float(best_score))

    def identify_faces(self, faces: Sequence[DetectedFace]) -> List[DetectedFace]:
        """Return new DetectedFace instances populated with recognition identities."""
        identified: List[DetectedFace] = []
        for face in faces:
            person_id, person_name, similarity = self.match_embedding(face.embedding)
            identified.append(
                DetectedFace(
                    bbox=face.bbox,
                    confidence=face.confidence,
                    embedding=face.embedding,
                    person_id=person_id,
                    person_name=person_name,
                    similarity=similarity,
                )
            )
        return identified
