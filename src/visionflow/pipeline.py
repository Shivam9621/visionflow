"""End-to-end video analytics pipeline orchestrating detection, tracking, and analytics."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from visionflow.analytics.events import AnalyticsEvent, EventManager
from visionflow.analytics.heatmap import HeatmapAnalytics
from visionflow.analytics.line_counter import LineCounterAnalytics
from visionflow.analytics.webhook import WebhookDispatcher
from visionflow.analytics.zones import ZoneAnalyticsManager
from visionflow.config import PipelineConfig
from visionflow.detect.base import BaseDetector
from visionflow.detect.yolo_torch import YOLOTorchDetector
from visionflow.track.tracker import ByteTrackTracker
from visionflow.viz import Visualizer

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class StageTimings:
    """Stage latencies in milliseconds."""

    detect_ms: float = 0.0
    track_ms: float = 0.0
    analytics_ms: float = 0.0
    viz_ms: float = 0.0
    total_ms: float = 0.0


@dataclass(slots=True)
class PipelineMetrics:
    """Consolidated telemetry and state metrics for a processed frame."""

    frame_idx: int
    fps: float
    timings: StageTimings = field(default_factory=StageTimings)
    active_tracks: int = 0
    in_count: int = 0
    out_count: int = 0
    class_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    line_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    zone_occupancy: dict[str, int] = field(default_factory=dict)
    zone_dwell_times: dict[str, dict[int, float]] = field(default_factory=dict)


class AnalyticsPipeline:
    """Orchestrates detection, tracking, spatial analytics, telemetry HUD, and events."""

    def __init__(
        self,
        config: PipelineConfig,
        event_log_path: str | Path | None = "logs/events.jsonl",
        enable_trails: bool = True,
    ) -> None:
        """Initialize the pipeline with all constituent subsystems.

        Args:
            config: Validated PipelineConfig instance.
            event_log_path: Path for output JSONL event logging.
            enable_trails: Whether to render historical object motion trails.
        """
        self.config = config

        # Initialize detector
        if config.detector.backend == "yolo_torch":
            self.detector: BaseDetector = YOLOTorchDetector(config.detector)
        elif config.detector.backend == "yolo_onnx":
            from visionflow.detect.yolo_onnx import YOLOONNXDetector

            self.detector = YOLOONNXDetector(config.detector)
        else:
            raise ValueError(f"Unsupported detector backend: {config.detector.backend}")

        # Initialize tracker
        self.tracker = ByteTrackTracker(config.tracker)

        # Initialize analytics
        lines_cfg = (
            config.analytics.lines if config.analytics.lines else [config.analytics.line_counter]
        )
        self.line_counter = LineCounterAnalytics(lines_cfg)
        self.zone_manager = ZoneAnalyticsManager(config.analytics.zones)
        self.heatmap = HeatmapAnalytics(config.analytics.heatmap)
        self.event_manager = EventManager(log_path=event_log_path)

        # Initialize webhook dispatcher
        self.webhook_dispatcher = WebhookDispatcher(config.analytics.webhook)
        if config.analytics.webhook.enabled:
            self.webhook_dispatcher.start()
            self.event_manager.add_subscriber(self.webhook_dispatcher.dispatch)

        # Initialize visualizer
        self.visualizer = Visualizer(enable_trails=enable_trails)

        # Telemetry tracking
        self._prev_frame_time = time.perf_counter()
        self._fps: float = 0.0
        self._alpha_fps = 0.9

    def process_frame(
        self,
        frame: np.ndarray,
        frame_idx: int,
        timestamp: float | None = None,
    ) -> tuple[np.ndarray, PipelineMetrics, list[AnalyticsEvent]]:
        """Process a single frame through all pipeline stages.

        Args:
            frame: uint8 BGR image array.
            frame_idx: Sequential frame index.
            timestamp: Optional timestamp in seconds (defaults to monotonic time).

        Returns:
            Tuple of (annotated_frame, metrics, new_events_list).
        """
        if timestamp is None:
            timestamp = time.perf_counter()

        t_start = time.perf_counter()
        timings = StageTimings()

        # Stage 1: Detection
        t0 = time.perf_counter()
        detections = self.detector.detect(frame)
        timings.detect_ms = (time.perf_counter() - t0) * 1000.0

        # Stage 2: Tracking
        t0 = time.perf_counter()
        tracked = self.tracker.update(detections)
        timings.track_ms = (time.perf_counter() - t0) * 1000.0

        # Stage 3: Analytics (Line Crossing & Polygon Zones)
        t0 = time.perf_counter()
        new_events: list[AnalyticsEvent] = []

        line_events = self.line_counter.update(tracked, frame_idx, timestamp)
        new_events.extend(line_events)

        zone_events = self.zone_manager.update(tracked, frame_idx, timestamp)
        new_events.extend(zone_events)

        if self.config.analytics.heatmap.enabled and len(tracked) > 0:
            coords = [(int((box[0] + box[2]) / 2), int(box[3])) for box in tracked.xyxy]
            self.heatmap.update(frame.shape[:2], coords)

        for ev in new_events:
            self.event_manager.publish(ev)

        timings.analytics_ms = (time.perf_counter() - t0) * 1000.0

        # Stage 4: Visual Annotations
        t0 = time.perf_counter()
        annotated = frame
        if self.config.analytics.heatmap.enabled:
            annotated = self.heatmap.render_overlay(annotated)
        annotated = self.visualizer.annotate(annotated, tracked)
        annotated = self.line_counter.annotate(annotated)
        annotated = self.zone_manager.annotate(annotated)

        # Smooth FPS calculation
        curr_time = time.perf_counter()
        instant_fps = 1.0 / max(curr_time - self._prev_frame_time, 1e-6)
        self._fps = (
            instant_fps
            if frame_idx == 0
            else self._alpha_fps * self._fps + (1 - self._alpha_fps) * instant_fps
        )
        self._prev_frame_time = curr_time

        timings.total_ms = (time.perf_counter() - t_start) * 1000.0
        timings.viz_ms = (time.perf_counter() - t0) * 1000.0

        # Draw Telemetry HUD
        hud_counts = {}
        if len(self.line_counter.lines) == 1 and "main_line" in self.line_counter.lines:
            hud_counts["in"] = self.line_counter.in_count
            hud_counts["out"] = self.line_counter.out_count
        else:
            for l_name, l_stat in self.line_counter.line_counts.items():
                hud_counts[f"{l_name}_in"] = l_stat["in"]
                hud_counts[f"{l_name}_out"] = l_stat["out"]

        for z_name, occ in self.zone_manager.get_occupancy().items():
            hud_counts[z_name] = occ

        annotated = self.visualizer.draw_hud(
            annotated,
            fps=self._fps,
            latency_ms=timings.total_ms,
            counts=hud_counts,
            active_tracks=len(tracked),
        )

        metrics = PipelineMetrics(
            frame_idx=frame_idx,
            fps=self._fps,
            timings=timings,
            active_tracks=len(tracked),
            in_count=self.line_counter.in_count,
            out_count=self.line_counter.out_count,
            class_counts=dict(self.line_counter.class_counts),
            line_counts=dict(self.line_counter.line_counts),
            zone_occupancy=self.zone_manager.get_occupancy(),
            zone_dwell_times=self.zone_manager.get_dwell_times(timestamp),
        )

        return annotated, metrics, new_events

    def get_heatmap_image(self) -> np.ndarray:
        """Return standalone cumulative foot-traffic heatmap image."""
        return self.heatmap.get_standalone_image()

    def close(self) -> None:
        """Release pipeline resources and terminate background workers."""
        if hasattr(self, "webhook_dispatcher") and self.webhook_dispatcher.is_running():
            self.webhook_dispatcher.stop()
