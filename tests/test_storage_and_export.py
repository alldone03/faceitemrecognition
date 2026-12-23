"""Unit tests for SQLite repositories and CSV/JSON EventExporter."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

from core.storage import EventExporter, SQLiteEventRepository, SQLiteFaceRepository
from models.entities import DetectionEvent, EventFilter, KnownPerson


class TestStorageAndExport(unittest.TestCase):
    def test_event_repository_insert_query_and_export(self) -> None:
        repo = SQLiteEventRepository(":memory:")

        e1 = repo.add_event(
            DetectionEvent(
                timestamp="2026-12-23T10:00:00",
                person_id="P-100",
                person_name="Rina",
                track_id=1,
                items=["backpack", "bottle"],
                confidence=0.87,
                snapshot_path="data/snapshots/e1.jpg",
            )
        )
        e2 = repo.add_event(
            DetectionEvent(
                timestamp="2026-12-23T10:01:00",
                person_id=None,
                person_name="Unknown",
                track_id=2,
                items=["laptop"],
                confidence=0.76,
                snapshot_path=None,
            )
        )

        self.assertIsNotNone(e1.event_id)
        self.assertIsNotNone(e2.event_id)

        fetched = repo.get_event_by_id(e1.event_id)  # type: ignore[arg-type]
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched.person_name, "Rina")  # type: ignore[union-attr]
        self.assertEqual(fetched.items, ["backpack", "bottle"])  # type: ignore[union-attr]

        only_unknown = repo.query_events(EventFilter(only_unknown=True))
        self.assertEqual(len(only_unknown), 1)
        self.assertEqual(only_unknown[0].person_name, "Unknown")

        by_item = repo.query_events(EventFilter(search_text="backpack"))
        self.assertEqual(len(by_item), 1)
        self.assertEqual(by_item[0].person_name, "Rina")

        # Export CSV and JSON to temp directory
        with tempfile.TemporaryDirectory() as tmpdir:
            all_events = repo.query_events()
            csv_path = EventExporter.export_csv(all_events, Path(tmpdir) / "out.csv")
            json_path = EventExporter.export_json(all_events, Path(tmpdir) / "out.json")

            with csv_path.open("r", encoding="utf-8") as fh:
                rows = list(csv.reader(fh))
            self.assertEqual(len(rows), 3)  # header + 2 rows
            self.assertEqual(rows[0][3], "person_name")

            data = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(len(data), 2)
            self.assertEqual(data[0]["person_name"], "Unknown")  # DESC order

    def test_face_repository_crud(self) -> None:
        repo = SQLiteFaceRepository(":memory:")
        person = KnownPerson(
            person_id="P-01",
            name="Dewi",
            embedding=[0.1, 0.2, 0.3],
            image_path="data/faces/P-01.jpg",
        )
        repo.add_person(person)

        listed = repo.list_persons()
        self.assertEqual(len(listed), 1)
        self.assertEqual(listed[0].name, "Dewi")
        self.assertEqual(listed[0].embedding, [0.1, 0.2, 0.3])

        self.assertTrue(repo.delete_person("P-01"))
        self.assertEqual(repo.list_persons(), [])


if __name__ == "__main__":
    unittest.main()
