"""Unit tests for PersonTracker and ItemPersonAssociator."""

import unittest

from core.associator import ItemPersonAssociator
from core.tracker import PersonTracker
from models.entities import BoundingBox, DetectedFace, DetectedObject


class TestTrackerAndAssociator(unittest.TestCase):
    def test_tracker_maintains_id_and_expires_missing_tracks(self) -> None:
        tracker = PersonTracker(iou_threshold=0.2, max_missing_frames=2)

        p1_f1 = DetectedObject("person", 0.9, BoundingBox(100, 100, 220, 350))
        tracks_f1 = tracker.update([p1_f1])
        self.assertEqual(len(tracks_f1), 1)
        tid = tracks_f1[0].track_id

        # Slight movement in frame 2 should preserve same track_id
        p1_f2 = DetectedObject("person", 0.92, BoundingBox(110, 102, 230, 352))
        tracks_f2 = tracker.update([p1_f2])
        self.assertEqual(len(tracks_f2), 1)
        self.assertEqual(tracks_f2[0].track_id, tid)

        # Missing for 3 frames (> max_missing_frames=2) expires the track
        self.assertEqual(tracker.update([]), [])
        self.assertEqual(tracker.update([]), [])
        self.assertEqual(tracker.update([]), [])

        # Reappearance gets a new track_id
        tracks_reappear = tracker.update([p1_f1])
        self.assertEqual(len(tracks_reappear), 1)
        self.assertNotEqual(tracks_reappear[0].track_id, tid)

    def test_associator_links_faces_and_carried_items_to_correct_person(self) -> None:
        tracker = PersonTracker()
        associator = ItemPersonAssociator(max_distance_ratio=0.75)

        person_left = DetectedObject("person", 0.95, BoundingBox(50, 50, 170, 320))
        person_right = DetectedObject("person", 0.93, BoundingBox(400, 60, 520, 330))
        persons = tracker.update([person_left, person_right])

        faces = [
            DetectedFace(
                bbox=BoundingBox(80, 65, 135, 125),
                confidence=0.98,
                person_id="P-001",
                person_name="Budi",
                similarity=0.88,
            ),
            DetectedFace(
                bbox=BoundingBox(430, 70, 485, 130),
                confidence=0.94,
                person_id=None,
                person_name="Unknown",
                similarity=0.25,
            ),
        ]
        associator.associate_faces(persons, faces)

        items = [
            DetectedObject("backpack", 0.85, BoundingBox(130, 140, 195, 250)),
            DetectedObject("laptop", 0.80, BoundingBox(420, 190, 495, 250)),
            DetectedObject("suitcase", 0.78, BoundingBox(900, 300, 980, 420)),  # far away
        ]
        unassigned = associator.associate_items(persons, items)

        by_name = {p.person_name: p for p in persons}
        self.assertIn("Budi", by_name)
        self.assertIn("Unknown", by_name)
        self.assertEqual(by_name["Budi"].item_labels, ["backpack"])
        self.assertEqual(by_name["Unknown"].item_labels, ["laptop"])
        self.assertEqual([u.label for u in unassigned], ["suitcase"])


if __name__ == "__main__":
    unittest.main()
