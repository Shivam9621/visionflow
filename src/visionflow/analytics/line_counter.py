"""Bidirectional line-crossing counter analytics supporting single and multi-line deployments."""

from __future__ import annotations

import logging
from collections import defaultdict

import numpy as np
import supervision as sv

from visionflow.analytics.events import AnalyticsEvent
from visionflow.config import LineCounterConfig

logger = logging.getLogger(__name__)


class SingleLineCounter:
    """Tracks bidirectional crossing across a single directed line vector."""

    def __init__(self, config: LineCounterConfig) -> None:
        """Initialize a single line counter.

        Args:
            config: LineCounterConfig with endpoints, name, and optional class filters.
        """
        self.config = config
        self.name = config.name
        self.start_point = sv.Point(x=config.start_point[0], y=config.start_point[1])
        self.end_point = sv.Point(x=config.end_point[0], y=config.end_point[1])

        self.line_zone = sv.LineZone(
            start=self.start_point,
            end=self.end_point,
            triggering_anchors=(sv.Position.BOTTOM_CENTER,),
        )
        self.annotator = sv.LineZoneAnnotator(
            thickness=2,
            text_thickness=1,
            text_scale=0.5,
            display_in_count=True,
            display_out_count=True,
        )

        self.class_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"in": 0, "out": 0})

    @property
    def in_count(self) -> int:
        """Total in count for this line."""
        return self.line_zone.in_count

    @property
    def out_count(self) -> int:
        """Total out count for this line."""
        return self.line_zone.out_count

    def update(
        self,
        detections: sv.Detections,
        frame_idx: int,
        timestamp: float,
    ) -> list[AnalyticsEvent]:
        """Process detections across this counting line and emit crossing events.

        Args:
            detections: supervision.Detections with tracker_id.
            frame_idx: Integer sequence number of current frame.
            timestamp: Seconds since pipeline start or epoch.

        Returns:
            List of generated AnalyticsEvent instances for crossings on this line.
        """
        if not self.config.enabled or len(detections) == 0:
            return []

        # Filter by line-specific target_classes if specified
        if self.config.target_classes is not None and detections.class_id is not None:
            mask = np.isin(detections.class_id, self.config.target_classes)
            if not np.any(mask):
                return []
            active_detections = detections[mask]
        else:
            active_detections = detections

        crossed_in, crossed_out = self.line_zone.trigger(active_detections)
        events: list[AnalyticsEvent] = []

        # Process inward crossings
        for idx in np.flatnonzero(crossed_in):
            track_id = (
                int(active_detections.tracker_id[idx])
                if active_detections.tracker_id is not None
                else -1
            )
            class_name = (
                str(active_detections.data["class_name"][idx])
                if "class_name" in active_detections.data
                and len(active_detections.data["class_name"]) > idx
                else "object"
            )

            self.class_counts[class_name]["in"] += 1
            event = AnalyticsEvent(
                type="line_crossed_in",
                track_id=track_id,
                frame_idx=frame_idx,
                timestamp=timestamp,
                class_name=class_name,
                zone=self.name,
                extra={
                    "line_name": self.name,
                    "in_count": self.in_count,
                    "out_count": self.out_count,
                },
            )
            events.append(event)
            logger.info(
                "Line '%s' Crossed IN: Track #%d (%s) at frame %d",
                self.name,
                track_id,
                class_name,
                frame_idx,
            )

        # Process outward crossings
        for idx in np.flatnonzero(crossed_out):
            track_id = (
                int(active_detections.tracker_id[idx])
                if active_detections.tracker_id is not None
                else -1
            )
            class_name = (
                str(active_detections.data["class_name"][idx])
                if "class_name" in active_detections.data
                and len(active_detections.data["class_name"]) > idx
                else "object"
            )

            self.class_counts[class_name]["out"] += 1
            event = AnalyticsEvent(
                type="line_crossed_out",
                track_id=track_id,
                frame_idx=frame_idx,
                timestamp=timestamp,
                class_name=class_name,
                zone=self.name,
                extra={
                    "line_name": self.name,
                    "in_count": self.in_count,
                    "out_count": self.out_count,
                },
            )
            events.append(event)
            logger.info(
                "Line '%s' Crossed OUT: Track #%d (%s) at frame %d",
                self.name,
                track_id,
                class_name,
                frame_idx,
            )

        return events

    def annotate(self, frame: np.ndarray) -> np.ndarray:
        """Render the counting line and in/out labels on the frame.

        Args:
            frame: uint8 BGR image array.

        Returns:
            Frame with annotated line.
        """
        if not self.config.enabled:
            return frame
        return self.annotator.annotate(frame=frame, line_counter=self.line_zone)


class LineCounterAnalytics:
    """Manages one or more named bidirectional line counters with per-class tracking."""

    def __init__(self, config: LineCounterConfig | list[LineCounterConfig]) -> None:
        """Initialize line counter analytics engine.

        Args:
            config: A single LineCounterConfig or a list of LineCounterConfig objects.
        """
        configs = [config] if isinstance(config, LineCounterConfig) else config
        self.lines: dict[str, SingleLineCounter] = {
            cfg.name: SingleLineCounter(cfg) for cfg in configs
        }

    @property
    def config(self) -> LineCounterConfig:
        """Return the configuration of the primary line (backwards compatibility)."""
        first = next(iter(self.lines.values()))
        return first.config

    @property
    def in_count(self) -> int:
        """Total in count across all managed lines."""
        return sum(line.in_count for line in self.lines.values())

    @property
    def out_count(self) -> int:
        """Total out count across all managed lines."""
        return sum(line.out_count for line in self.lines.values())

    @property
    def class_counts(self) -> dict[str, dict[str, int]]:
        """Aggregated in/out counts per object class across all lines."""
        aggregated: dict[str, dict[str, int]] = defaultdict(lambda: {"in": 0, "out": 0})
        for line in self.lines.values():
            for cls_name, counts in line.class_counts.items():
                aggregated[cls_name]["in"] += counts["in"]
                aggregated[cls_name]["out"] += counts["out"]
        return dict(aggregated)

    @property
    def line_counts(self) -> dict[str, dict[str, int]]:
        """Dictionary of counts per named line: {name: {'in': X, 'out': Y}}."""
        return {
            name: {"in": line.in_count, "out": line.out_count} for name, line in self.lines.items()
        }

    def get_line(self, name: str) -> SingleLineCounter | None:
        """Retrieve a specific line counter by its name."""
        return self.lines.get(name)

    def update(
        self,
        detections: sv.Detections,
        frame_idx: int,
        timestamp: float,
    ) -> list[AnalyticsEvent]:
        """Process detections across all counting lines.

        Args:
            detections: supervision.Detections with tracker_id.
            frame_idx: Current frame number.
            timestamp: Seconds since start or epoch.

        Returns:
            Combined list of AnalyticsEvent instances.
        """
        events: list[AnalyticsEvent] = []
        for line in self.lines.values():
            events.extend(line.update(detections, frame_idx, timestamp))
        return events

    def annotate(self, frame: np.ndarray) -> np.ndarray:
        """Render all configured counting lines and in/out annotations onto the frame.

        Args:
            frame: uint8 BGR image array.

        Returns:
            Annotated frame.
        """
        for line in self.lines.values():
            frame = line.annotate(frame)
        return frame


# Backward-compatible alias
LineCounterManager = LineCounterAnalytics
