"""Lightweight multi-person tracker using IoU and centroid distance."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

from models.entities import BoundingBox, DetectedObject, TrackedPerson


def _centroid_distance(a: BoundingBox, b: BoundingBox) -> float:
    ax, ay = a.center
    bx, by = b.center
    return math.hypot(ax - bx, ay - by)


class PersonTracker:
    """Assigns stable track IDs to detected persons across consecutive frames."""

    def __init__(
        self,
        iou_threshold: float = 0.25,
        max_centroid_distance: float = 120.0,
        max_missing_frames: int = 15,
    ) -> None:
        self._iou_threshold = iou_threshold
        self._max_centroid_distance = max_centroid_distance
        self._max_missing_frames = max_missing_frames
        self._next_track_id = 1
        self._tracks: Dict[int, TrackedPerson] = {}

    def reset(self) -> None:
        self._next_track_id = 1
        self._tracks.clear()

    def update(self, person_detections: Sequence[DetectedObject]) -> List[TrackedPerson]:
        """Update active tracks with current frame person detections."""
        if not self._tracks:
            for det in person_detections:
                self._create_track(det)
            return list(self._tracks.values())

        # Compute candidate match scores (higher is better)
        candidates: List[Tuple[float, int, int]] = []
        for track_id, track in self._tracks.items():
            for det_idx, det in enumerate(person_detections):
                iou = track.bbox.iou(det.bbox)
                dist = _centroid_distance(track.bbox, det.bbox)
                if iou >= self._iou_threshold:
                    score = 1.0 + iou
                    candidates.append((score, track_id, det_idx))
                elif dist <= self._max_centroid_distance:
                    score = 1.0 - (dist / max(self._max_centroid_distance, 1.0))
                    candidates.append((score, track_id, det_idx))

        candidates.sort(key=lambda item: item[0], reverse=True)

        matched_tracks = set()
        matched_dets = set()

        for _, track_id, det_idx in candidates:
            if track_id in matched_tracks or det_idx in matched_dets:
                continue
            det = person_detections[det_idx]
            track = self._tracks[track_id]
            track.bbox = det.bbox
            track.confidence = det.confidence
            track.missing_frames = 0
            track.carried_items = []
            track.face_bbox = None
            matched_tracks.add(track_id)
            matched_dets.add(det_idx)

        # Age unmatched tracks and prune expired ones
        expired_ids: List[int] = []
        for track_id, track in self._tracks.items():
            if track_id not in matched_tracks:
                track.missing_frames += 1
                track.carried_items = []
                track.face_bbox = None
                if track.missing_frames > self._max_missing_frames:
                    expired_ids.append(track_id)

        for track_id in expired_ids:
            del self._tracks[track_id]

        # Create tracks for unmatched detections
        for det_idx, det in enumerate(person_detections):
            if det_idx not in matched_dets:
                self._create_track(det)

        # Return only currently visible tracks (matched or newly created)
        active = [t for t in self._tracks.values() if t.missing_frames == 0]
        active.sort(key=lambda t: t.track_id)
        return active

    def _create_track(self, det: DetectedObject) -> TrackedPerson:
        track_id = self._next_track_id
        self._next_track_id += 1
        track = TrackedPerson(
            track_id=track_id,
            bbox=det.bbox,
            confidence=det.confidence,
        )
        self._tracks[track_id] = track
        return track
