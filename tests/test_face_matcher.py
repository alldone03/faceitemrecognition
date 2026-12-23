"""Unit tests for cosine similarity and FaceMatcher."""

import unittest

from core.face_matcher import FaceMatcher, cosine_similarity, l2_normalize
from models.entities import BoundingBox, DetectedFace, KnownPerson


class TestFaceMatcher(unittest.TestCase):
    def test_cosine_similarity_and_normalization(self) -> None:
        v = l2_normalize([3.0, 4.0])
        self.assertAlmostEqual(v[0], 0.6, places=5)
        self.assertAlmostEqual(v[1], 0.8, places=5)
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0, places=5)
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0, places=5)

    def test_identifies_known_and_unknown_faces(self) -> None:
        gallery = [
            KnownPerson(person_id="P-A", name="Andi", embedding=[1.0, 0.0, 0.0]),
            KnownPerson(person_id="P-B", name="Siti", embedding=[0.0, 1.0, 0.0]),
        ]
        matcher = FaceMatcher(known_persons=gallery, similarity_threshold=0.75)

        faces = [
            DetectedFace(BoundingBox(0, 0, 50, 50), 0.99, embedding=[0.98, 0.10, 0.0]),
            DetectedFace(BoundingBox(60, 0, 110, 50), 0.95, embedding=[0.0, 0.0, 1.0]),
        ]
        identified = matcher.identify_faces(faces)

        self.assertEqual(identified[0].person_id, "P-A")
        self.assertEqual(identified[0].person_name, "Andi")
        self.assertTrue(identified[0].is_known)
        self.assertGreater(identified[0].similarity, 0.9)

        self.assertIsNone(identified[1].person_id)
        self.assertEqual(identified[1].person_name, "Unknown")
        self.assertFalse(identified[1].is_known)


if __name__ == "__main__":
    unittest.main()
