"""Polygon zone intrusion detection and dwell time analytics."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import supervision as sv

from visionflow.analytics.events import AnalyticsEvent
from visionflow.config import ZoneConfig

logger = logging.getLogger(__name__)


class SingleZoneTracker:
    """Tracks presence, entry/exit, intrusion alerts, and dwell time for a single polygon zone."""

    def __init__(self, config: ZoneConfig) -> None:
        """Initialize the zone tracker.

        Args:
            config: ZoneConfig with polygon vertices, cooldown, and dwell threshold.
        """
        self.config = config
        self.polygon_array = np.array(config.polygon, dtype=np.int32)

        self.zone = sv.PolygonZone(
            polygon=self.polygon_array,
            triggering_anchors=(sv.Position.BOTTOM_CENTER,),
        )
        self.annotator = sv.PolygonZoneAnnotator(
            zone=self.zone,
            thickness=2,
            text_scale=0.5,
            text_thickness=1,
            display_in_zone_count=True,
        )

        # Mapping: track_id -> dict with keys:
        # 'enter_time', 'enter_frame', 'last_seen_time', 'last_alert_time', 'class_name'
        self._active_dwellers: dict[int, dict[str, Any]] = {}

    @property
    def name(self) -> str:
        """Zone name."""
        return self.config.name

    @property
    def current_count(self) -> int:
        """Current number of objects inside zone."""
        return len(self._active_dwellers)

    def get_dwell_times(self, current_time: float) -> dict[int, float]:
        """Get mapping of track_id to current dwell time in seconds."""
        return {
            tid: max(0.0, current_time - meta["enter_time"])
            for tid, meta in self._active_dwellers.items()
        }

    def update(
        self,
        detections: sv.Detections,
        frame_idx: int,
        timestamp: float,
    ) -> list[AnalyticsEvent]:
        """Update zone with new tracked detections and detect intrusions / dwell alerts.

        Args:
            detections: supervision.Detections with tracker_id.
            frame_idx: Current frame sequence index.
            timestamp: Monotonic or stream timestamp in seconds.

        Returns:
            List of generated AnalyticsEvent instances.
        """
        if len(detections) == 0:
            in_zone_mask = np.zeros(0, dtype=bool)
        else:
            in_zone_mask = self.zone.trigger(detections)

        events: list[AnalyticsEvent] = []
        current_frame_tracks: dict[int, str] = {}

        for idx in np.flatnonzero(in_zone_mask):
            track_id = int(detections.tracker_id[idx]) if detections.tracker_id is not None else -1
            if track_id < 0:
                continue

            class_name = (
                str(detections.data["class_name"][idx])
                if "class_name" in detections.data and len(detections.data["class_name"]) > idx
                else "person"
            )
            current_frame_tracks[track_id] = class_name

        current_ids = set(current_frame_tracks.keys())
        previous_ids = set(self._active_dwellers.keys())

        # 1. Newly entered tracks
        new_ids = current_ids - previous_ids
        for tid in new_ids:
            c_name = current_frame_tracks[tid]
            self._active_dwellers[tid] = {
                "enter_time": timestamp,
                "enter_frame": frame_idx,
                "last_seen_time": timestamp,
                "last_alert_time": -1.0,
                "class_name": c_name,
            }
            events.append(
                AnalyticsEvent(
                    type="zone_enter",
                    track_id=tid,
                    frame_idx=frame_idx,
                    timestamp=timestamp,
                    class_name=c_name,
                    zone=self.name,
                )
            )
            logger.info("Zone [%s] ENTER: Track #%d (%s)", self.name, tid, c_name)

            # If min_dwell_time_sec is 0, trigger immediate intrusion alert
            if self.config.min_dwell_time_sec == 0.0:
                self._active_dwellers[tid]["last_alert_time"] = timestamp
                events.append(
                    AnalyticsEvent(
                        type="zone_intrusion",
                        track_id=tid,
                        frame_idx=frame_idx,
                        timestamp=timestamp,
                        class_name=c_name,
                        zone=self.name,
                        dwell_time_sec=0.0,
                    )
                )
                logger.warning(
                    "Zone [%s] INTRUSION ALERT: Track #%d (%s)",
                    self.name,
                    tid,
                    c_name,
                )

        # 2. Tracks still inside (evaluate dwell time and cooldown)
        retained_ids = current_ids & previous_ids
        for tid in retained_ids:
            meta = self._active_dwellers[tid]
            meta["last_seen_time"] = timestamp
            dwell_time = timestamp - meta["enter_time"]

            # Check if dwell threshold is reached
            if dwell_time >= self.config.min_dwell_time_sec:
                last_alert = meta["last_alert_time"]
                # Fire if alert has never fired, or cooldown period has elapsed
                if last_alert < 0.0 or (timestamp - last_alert >= self.config.alert_cooldown_sec):
                    meta["last_alert_time"] = timestamp
                    events.append(
                        AnalyticsEvent(
                            type="zone_intrusion",
                            track_id=tid,
                            frame_idx=frame_idx,
                            timestamp=timestamp,
                            class_name=meta["class_name"],
                            zone=self.name,
                            dwell_time_sec=round(dwell_time, 2),
                        )
                    )
                    logger.warning(
                        "Zone [%s] INTRUSION/DWELL ALERT: Track #%d dwell=%.2fs (cooldown: %.1fs)",
                        self.name,
                        tid,
                        dwell_time,
                        self.config.alert_cooldown_sec,
                    )

        # 3. Tracks that left the zone
        exited_ids = previous_ids - current_ids
        for tid in exited_ids:
            meta = self._active_dwellers.pop(tid)
            total_dwell = timestamp - meta["enter_time"]
            events.append(
                AnalyticsEvent(
                    type="zone_exit",
                    track_id=tid,
                    frame_idx=frame_idx,
                    timestamp=timestamp,
                    class_name=meta["class_name"],
                    zone=self.name,
                    dwell_time_sec=round(total_dwell, 2),
                )
            )
            logger.info(
                "Zone [%s] EXIT: Track #%d total_dwell=%.2fs",
                self.name,
                tid,
                total_dwell,
            )

        return events

    def annotate(self, frame: np.ndarray) -> np.ndarray:
        """Render the zone polygon and count on the frame.

        Args:
            frame: uint8 BGR image array.

        Returns:
            Annotated frame.
        """
        return self.annotator.annotate(scene=frame)


class ZoneAnalyticsManager:
    """Manages tracking, alerts, and rendering across multiple spatial zones."""

    def __init__(self, zone_configs: list[ZoneConfig]) -> None:
        """Initialize zone managers from list of ZoneConfigs."""
        self.zones: list[SingleZoneTracker] = [SingleZoneTracker(cfg) for cfg in zone_configs]

    def update(
        self,
        detections: sv.Detections,
        frame_idx: int,
        timestamp: float,
    ) -> list[AnalyticsEvent]:
        """Update all zones and aggregate events."""
        events: list[AnalyticsEvent] = []
        for zone in self.zones:
            events.extend(zone.update(detections, frame_idx, timestamp))
        return events

    def annotate(self, frame: np.ndarray) -> np.ndarray:
        """Annotate all zones onto the frame."""
        for zone in self.zones:
            frame = zone.annotate(frame)
        return frame

    def get_occupancy(self) -> dict[str, int]:
        """Return current occupancy count per zone."""
        return {zone.name: zone.current_count for zone in self.zones}

    def get_dwell_times(self, current_time: float) -> dict[str, dict[int, float]]:
        """Return dwell time per track ID per zone."""
        return {zone.name: zone.get_dwell_times(current_time) for zone in self.zones}
