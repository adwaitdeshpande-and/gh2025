"""Event generation logic for intrusion, loitering and crowd counting."""
from __future__ import annotations

import logging
import time
from typing import Dict, Iterable, List, Set

from .tracker import Track
from .zones import Zones

LOGGER = logging.getLogger(__name__)


class EventEngine:
    """Generates semantic events from tracker output."""

    def __init__(self, loiter_seconds: float = 30.0, crowd_threshold: int = 10) -> None:
        self.loiter_seconds = loiter_seconds
        self.crowd_threshold = crowd_threshold
        self._first_seen: Dict[int, float] = {}
        self._loiter_reported: Set[int] = set()
        self._intrusion_state: Dict[int, bool] = {}
        self._crowd_active = False
        self._last_crowd_event = 0.0

    def update(self, tracks: Iterable[Track], zones: Zones) -> List[Dict[str, float | int]]:
        now = time.time()
        events: List[Dict[str, float | int]] = []
        active_ids: Set[int] = set()
        person_count = 0

        for track in tracks:
            active_ids.add(track.id)
            self._first_seen.setdefault(track.id, track.meta.get("first_seen", now))
            if track.cls == 0:  # person
                person_count += 1

            # Intrusion detection for restricted zone.
            in_restricted = zones.in_zone(track.box, "restricted_zone")
            prev_state = self._intrusion_state.get(track.id, False)
            if in_restricted and not prev_state:
                event = {"type": "intrusion", "track_id": track.id, "t": now}
                events.append(event)
                LOGGER.debug("Intrusion event: track %s", track.id)
                self._intrusion_state[track.id] = True
            elif not in_restricted and prev_state:
                self._intrusion_state[track.id] = False

            # Loitering detection.
            seen_time = self._first_seen.get(track.id, now)
            if now - seen_time >= self.loiter_seconds and track.id not in self._loiter_reported:
                event = {"type": "loitering", "track_id": track.id, "t": now}
                events.append(event)
                self._loiter_reported.add(track.id)
                LOGGER.debug("Loitering event: track %s", track.id)

        # Crowd event detection.
        if self.crowd_threshold > 0:
            if person_count >= self.crowd_threshold and not self._crowd_active:
                event = {"type": "crowding", "count": person_count, "t": now}
                events.append(event)
                self._crowd_active = True
                self._last_crowd_event = now
                LOGGER.debug("Crowding event with %d persons", person_count)
            elif person_count < max(1, self.crowd_threshold - 1) and self._crowd_active:
                self._crowd_active = False

        # Cleanup stale entries.
        stale_ids = set(self._first_seen.keys()) - active_ids
        for track_id in stale_ids:
            self._first_seen.pop(track_id, None)
            self._loiter_reported.discard(track_id)
            self._intrusion_state.pop(track_id, None)

        return events
