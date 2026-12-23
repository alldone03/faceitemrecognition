"""Unit tests for EventDeduplicator cooldown logic."""

import unittest

from core.deduplicator import EventDeduplicator


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class TestEventDeduplicator(unittest.TestCase):
    def test_suppresses_duplicates_within_cooldown_and_allows_after(self) -> None:
        clock = FakeClock(100.0)
        dedup = EventDeduplicator(cooldown_seconds=10.0, clock=clock)

        self.assertTrue(dedup.should_log("P-001", track_id=1, items=["backpack"]))
        clock.advance(4.0)
        # Same person + same items within cooldown -> suppressed
        self.assertFalse(dedup.should_log("P-001", track_id=2, items=["backpack"]))

        # Different item set -> allowed immediately
        self.assertTrue(dedup.should_log("P-001", track_id=2, items=["backpack", "laptop"]))

        # After cooldown elapses -> original item set allowed again
        clock.advance(7.0)
        self.assertTrue(dedup.should_log("P-001", track_id=2, items=["backpack"]))

    def test_unknown_person_uses_track_id_and_ignores_empty_items(self) -> None:
        clock = FakeClock(0.0)
        dedup = EventDeduplicator(cooldown_seconds=5.0, clock=clock)

        self.assertFalse(dedup.should_log(None, track_id=1, items=[]))
        self.assertTrue(dedup.should_log(None, track_id=1, items=["bottle"]))
        self.assertFalse(dedup.should_log(None, track_id=1, items=["bottle"]))
        # Different track_id for another unknown person -> allowed
        self.assertTrue(dedup.should_log(None, track_id=2, items=["bottle"]))


if __name__ == "__main__":
    unittest.main()
