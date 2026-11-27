"""Event models and logging utilities for video analytics."""

from __future__ import annotations

import contextlib
import json
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

EventType = Literal[
    "line_crossed_in",
    "line_crossed_out",
    "zone_enter",
    "zone_exit",
    "zone_intrusion",
]


@dataclass(slots=True)
class AnalyticsEvent:
    """Represents a discrete analytics event occurring on a specific frame."""

    type: EventType
    track_id: int
    frame_idx: int
    timestamp: float
    class_name: str = "person"
    zone: str | None = None
    dwell_time_sec: float | None = None
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert event to dictionary."""
        return asdict(self)

    def to_json(self) -> str:
        """Serialize event to a single-line JSON string."""
        return json.dumps(self.to_dict())


class EventManager:
    """Manages active event history buffer and persistence to JSONL log."""

    def __init__(
        self,
        log_path: str | Path | None = None,
        max_history: int = 1000,
    ) -> None:
        """Initialize the event manager.

        Args:
            log_path: Path to write newline-delimited JSON log (JSONL). If None, in-memory only.
            max_history: Max capacity of in-memory event ring buffer.
        """
        self.log_path = Path(log_path) if log_path else None
        self._history: deque[AnalyticsEvent] = deque(maxlen=max_history)
        self._subscribers: list[Callable[[AnalyticsEvent], None]] = []

        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def add_subscriber(self, callback: Callable[[AnalyticsEvent], None]) -> None:
        """Register a callback subscriber to receive published events.

        Args:
            callback: Function accepting an AnalyticsEvent.
        """
        if callback not in self._subscribers:
            self._subscribers.append(callback)

    def publish(self, event: AnalyticsEvent) -> None:
        """Publish a new event, buffering in memory, appending to JSONL log, and alerting subscribers.

        Args:
            event: AnalyticsEvent instance to record.
        """
        self._history.append(event)

        if self.log_path is not None:
            with open(self.log_path, mode="a", encoding="utf-8") as f:
                f.write(event.to_json() + "\n")

        for subscriber in self._subscribers:
            with contextlib.suppress(Exception):
                subscriber(event)

    def get_recent(self, limit: int = 50) -> list[AnalyticsEvent]:
        """Retrieve recent events in reverse chronological order (newest first).

        Args:
            limit: Maximum number of events to return.

        Returns:
            List of recent AnalyticsEvent instances.
        """
        items = list(self._history)
        return items[-limit:][::-1]

    def clear(self) -> None:
        """Clear the in-memory history."""
        self._history.clear()
