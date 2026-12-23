"""Cooldown-based event deduplicator to prevent log spamming."""

from __future__ import annotations

import time
from typing import Callable, Dict, FrozenSet, Iterable, Optional, Tuple


class EventDeduplicator:
    """Suppresses repeated logging of the same person + carried item set within a cooldown."""

    def __init__(
        self,
        cooldown_seconds: float = 10.0,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self._cooldown_seconds = max(0.0, float(cooldown_seconds))
        self._clock = clock or time.monotonic
        self._last_logged: Dict[Tuple[str, FrozenSet[str]], float] = {}

    @property
    def cooldown_seconds(self) -> float:
        return self._cooldown_seconds

    @cooldown_seconds.setter
    def cooldown_seconds(self, value: float) -> None:
        self._cooldown_seconds = max(0.0, float(value))

    def should_log(
        self,
        person_id: Optional[str],
        track_id: int,
        items: Iterable[str],
    ) -> bool:
        """Return True if this event should be recorded, and update last-seen timestamp."""
        item_set = frozenset(items)
        if not item_set:
            return False

        identity_key = f"person:{person_id}" if person_id else f"track:{track_id}"
        key = (identity_key, item_set)
        now = self._clock()

        last_time = self._last_logged.get(key)
        if last_time is not None and (now - last_time) < self._cooldown_seconds:
            return False

        self._last_logged[key] = now
        self._prune_expired(now)
        return True

    def reset(self) -> None:
        self._last_logged.clear()

    def _prune_expired(self, now: float) -> None:
        ttl = max(self._cooldown_seconds * 4.0, 60.0)
        stale_keys = [k for k, ts in self._last_logged.items() if (now - ts) > ttl]
        for key in stale_keys:
            del self._last_logged[key]
