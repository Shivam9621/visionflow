"""Bidirectional line-crossing counter analytics."""

from __future__ import annotations

import logging
from collections import defaultdict

import numpy as np
import supervision as sv

from visionflow.analytics.events import AnalyticsEvent
from visionflow.config import LineCounterConfig

logger = logging.getLogger(__name__)


class LineCounterAnalytics:
    """Tracks bidirectional line crossing for objects and logs per-class in/out counts."""

    def __init__(self, config: LineCounterConfig) -> None:
        """Initialize the line counter.

        Args:
            config: LineCounterConfig specifying start and end coordinates.
        """
        self.config = config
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
        """Total in count across all classes."""
        return self.line_zone.in_count

    @property
    def out_count(self) -> int:
        """Total out count across all classes."""
        return self.line_zone.out_count

    def update(
        self,
        detections: sv.Detections,
        frame_idx: int,
        timestamp: float,
    ) -> list[AnalyticsEvent]:
        """Process detections across the counting line and emit crossing events.

        Args:
            detections: supervision.Detections with tracker_id.
            frame_idx: Integer sequence number of current frame.
            timestamp: Seconds since pipeline start or epoch.

        Returns:
            List of generated AnalyticsEvent instances for crossings in this frame.
        """
        if not self.config.enabled or len(detections) == 0:
            return []

        crossed_in, crossed_out = self.line_zone.trigger(detections)
        events: list[AnalyticsEvent] = []

        # Process inward crossings
        for idx in np.flatnonzero(crossed_in):
            track_id = int(detections.tracker_id[idx]) if detections.tracker_id is not None else -1
            class_name = (
                str(detections.data["class_name"][idx])
                if "class_name" in detections.data and len(detections.data["class_name"]) > idx
                else "person"
            )

            self.class_counts[class_name]["in"] += 1
            event = AnalyticsEvent(
                type="line_crossed_in",
                track_id=track_id,
                frame_idx=frame_idx,
                timestamp=timestamp,
                class_name=class_name,
                extra={"in_count": self.in_count, "out_count": self.out_count},
            )
            events.append(event)
            logger.info(
                "Line Crossed IN: Track #%d (%s) at frame %d",
                track_id,
                class_name,
                frame_idx,
            )

        # Process outward crossings
        for idx in np.flatnonzero(crossed_out):
            track_id = int(detections.tracker_id[idx]) if detections.tracker_id is not None else -1
            class_name = (
                str(detections.data["class_name"][idx])
                if "class_name" in detections.data and len(detections.data["class_name"]) > idx
                else "person"
            )

            self.class_counts[class_name]["out"] += 1
            event = AnalyticsEvent(
                type="line_crossed_out",
                track_id=track_id,
                frame_idx=frame_idx,
                timestamp=timestamp,
                class_name=class_name,
                extra={"in_count": self.in_count, "out_count": self.out_count},
            )
            events.append(event)
            logger.info(
                "Line Crossed OUT: Track #%d (%s) at frame %d",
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
