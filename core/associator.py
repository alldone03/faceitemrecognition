"""Spatial association linking faces and carried items to tracked persons."""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

from models.entities import BoundingBox, DetectedFace, DetectedObject, TrackedPerson


def _distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def _overlap_ratio(inner: BoundingBox, outer: BoundingBox) -> float:
    """Fraction of `inner` box area that lies inside `outer` box."""
    if inner.area <= 0:
        return 0.0
    ix1 = max(inner.x1, outer.x1)
    iy1 = max(inner.y1, outer.y1)
    ix2 = min(inner.x2, outer.x2)
    iy2 = min(inner.y2, outer.y2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    return inter / float(inner.area)


class ItemPersonAssociator:
    """Associates detected faces and carried items with the most likely tracked person."""

    def __init__(self, max_distance_ratio: float = 0.75) -> None:
        self._max_distance_ratio = max_distance_ratio

    def associate_faces(
        self, persons: Sequence[TrackedPerson], faces: Sequence[DetectedFace]
    ) -> None:
        """Assign detected faces to tracked persons (mutates TrackedPerson identity fields)."""
        if not persons or not faces:
            return

        used_person_ids = set()
        # Process highest-confidence/known faces first
        sorted_faces = sorted(
            faces, key=lambda f: (f.is_known, f.similarity, f.confidence), reverse=True
        )

        for face in sorted_faces:
            best_person: Optional[TrackedPerson] = None
            best_score = 0.0
            fcx, fcy = face.bbox.center

            for person in persons:
                if person.track_id in used_person_ids:
                    continue

                overlap = _overlap_ratio(face.bbox, person.bbox)
                upper_body_y = person.bbox.y1 + person.bbox.height * 0.6
                in_upper = person.bbox.contains_point(fcx, fcy) and fcy <= upper_body_y

                if overlap >= 0.4 or in_upper:
                    score = overlap + (0.5 if in_upper else 0.0)
                    if score > best_score:
                        best_score = score
                        best_person = person

            if best_person is not None:
                used_person_ids.add(best_person.track_id)
                best_person.face_bbox = face.bbox
                # Preserve previously recognized identity if current face is momentarily Unknown
                if face.is_known:
                    best_person.person_id = face.person_id
                    best_person.person_name = face.person_name
                    best_person.face_similarity = face.similarity
                elif best_person.person_id is None:
                    best_person.person_name = "Unknown"
                    best_person.face_similarity = face.similarity

    def associate_items(
        self, persons: Sequence[TrackedPerson], items: Sequence[DetectedObject]
    ) -> List[DetectedObject]:
        """Link each carried item to its closest/overlapping person; return unassigned items."""
        for person in persons:
            person.carried_items = []

        if not persons:
            return list(items)

        unassigned: List[DetectedObject] = []
        for item in items:
            best_person: Optional[TrackedPerson] = None
            best_score = -1.0
            item_center = item.bbox.center

            for person in persons:
                overlap = _overlap_ratio(item.bbox, person.bbox)
                margin_x = int(person.bbox.width * 0.25)
                margin_y = int(person.bbox.height * 0.15)
                expanded = person.bbox.expanded(margin_x, margin_y)
                expanded_overlap = _overlap_ratio(item.bbox, expanded)

                person_scale = max(person.bbox.width, person.bbox.height, 1)
                dist = _distance(item_center, person.bbox.center)
                norm_dist = dist / float(person_scale)

                if overlap > 0.15 or expanded_overlap > 0.25 or norm_dist <= self._max_distance_ratio:
                    score = (overlap * 2.0) + expanded_overlap + max(0.0, 1.0 - norm_dist)
                    if score > best_score:
                        best_score = score
                        best_person = person

            if best_person is not None:
                best_person.carried_items.append(item)
            else:
                unassigned.append(item)

        return unassigned
