"""Unit tests for spatial analytics: line crossing, polygon zones, dwell time, and events."""

import json
from pathlib import Path

import numpy as np
import supervision as sv

from visionflow.analytics.events import AnalyticsEvent, EventManager
from visionflow.analytics.line_counter import LineCounterAnalytics
from visionflow.analytics.zones import SingleZoneTracker
from visionflow.config import LineCounterConfig, ZoneConfig


def test_event_serialization_and_manager(tmp_path: Path) -> None:
    """Verify AnalyticsEvent JSON serialization and EventManager JSONL logging."""
    log_file = tmp_path / "events.jsonl"
    manager = EventManager(log_path=log_file, max_history=10)

    event1 = AnalyticsEvent(
        type="zone_enter",
        track_id=1,
        frame_idx=10,
        timestamp=0.4,
        class_name="person",
        zone="lobby",
    )
    event2 = AnalyticsEvent(
        type="zone_intrusion",
        track_id=1,
        frame_idx=35,
        timestamp=1.4,
        class_name="person",
        zone="lobby",
        dwell_time_sec=1.0,
    )

    manager.publish(event1)
    manager.publish(event2)

    recent = manager.get_recent(limit=5)
    assert len(recent) == 2
    assert recent[0].type == "zone_intrusion"  # newest first
    assert recent[1].type == "zone_enter"

    # Verify JSONL content on disk
    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    d1 = json.loads(lines[0])
    assert d1["type"] == "zone_enter"
    assert d1["track_id"] == 1
    assert d1["zone"] == "lobby"


def test_line_counter_crossing_synthetic() -> None:
    """Verify bidirectional line crossing counts and events using synthetic detections."""
    # Horizontal line from (0, 200) to (500, 200)
    config = LineCounterConfig(
        enabled=True,
        start_point=(0, 200),
        end_point=(500, 200),
    )
    counter = LineCounterAnalytics(config)

    # 1. Crossing IN: Foot point moving from y=220 (below) to y=180 (above)
    det_before_in = sv.Detections(
        xyxy=np.array([[200, 140, 300, 220]], dtype=np.float32),
        confidence=np.array([0.9], dtype=np.float32),
        class_id=np.array([0]),
        tracker_id=np.array([1]),
        data={"class_name": np.array(["person"])},
    )
    ev0 = counter.update(det_before_in, frame_idx=0, timestamp=0.0)
    assert len(ev0) == 0

    # Cross line (foot now at y=180, above)
    det_after_in = sv.Detections(
        xyxy=np.array([[200, 100, 300, 180]], dtype=np.float32),
        confidence=np.array([0.9], dtype=np.float32),
        class_id=np.array([0]),
        tracker_id=np.array([1]),
        data={"class_name": np.array(["person"])},
    )
    ev1 = counter.update(det_after_in, frame_idx=1, timestamp=0.1)
    assert len(ev1) == 1
    assert ev1[0].type == "line_crossed_in"
    assert counter.in_count == 1
    assert counter.class_counts["person"]["in"] == 1

    # 2. Crossing OUT: Object 2 moving from y=170 (above) to y=230 (below)
    det_before_out = sv.Detections(
        xyxy=np.array([[100, 90, 200, 170]], dtype=np.float32),
        confidence=np.array([0.9], dtype=np.float32),
        class_id=np.array([0]),
        tracker_id=np.array([2]),
        data={"class_name": np.array(["person"])},
    )
    counter.update(det_before_out, frame_idx=2, timestamp=0.2)

    det_after_out = sv.Detections(
        xyxy=np.array([[100, 150, 200, 230]], dtype=np.float32),
        confidence=np.array([0.9], dtype=np.float32),
        class_id=np.array([0]),
        tracker_id=np.array([2]),
        data={"class_name": np.array(["person"])},
    )
    ev3 = counter.update(det_after_out, frame_idx=3, timestamp=0.3)
    assert len(ev3) == 1
    assert ev3[0].type == "line_crossed_out"
    assert counter.out_count == 1
    assert counter.class_counts["person"]["out"] == 1


def test_polygon_zone_enter_dwell_and_exit() -> None:
    """Verify zone enter, dwell-time accumulation, alert cooldown, and exit events."""
    config = ZoneConfig(
        name="secure_zone",
        polygon=[(100, 100), (300, 100), (300, 300), (100, 300)],
        alert_cooldown_sec=2.0,
        min_dwell_time_sec=1.0,
    )
    zone_tracker = SingleZoneTracker(config)

    # Frame 0 (t=0.0): Track 1 is outside the zone (bottom center foot at x=50, y=50)
    det_outside = sv.Detections(
        xyxy=np.array([[30, 20, 70, 50]], dtype=np.float32),
        confidence=np.array([0.95]),
        class_id=np.array([0]),
        tracker_id=np.array([10]),
        data={"class_name": np.array(["person"])},
    )
    ev0 = zone_tracker.update(det_outside, frame_idx=0, timestamp=0.0)
    assert len(ev0) == 0
    assert zone_tracker.current_count == 0

    # Frame 1 (t=1.0): Track 1 enters zone (foot at x=200, y=200)
    det_inside_1 = sv.Detections(
        xyxy=np.array([[180, 120, 220, 200]], dtype=np.float32),
        confidence=np.array([0.95]),
        class_id=np.array([0]),
        tracker_id=np.array([10]),
        data={"class_name": np.array(["person"])},
    )
    ev1 = zone_tracker.update(det_inside_1, frame_idx=1, timestamp=1.0)
    assert len(ev1) == 1
    assert ev1[0].type == "zone_enter"
    assert zone_tracker.current_count == 1

    # Frame 2 (t=1.5): Track 1 still inside, dwell = 0.5s (< min_dwell of 1.0s)
    ev2 = zone_tracker.update(det_inside_1, frame_idx=2, timestamp=1.5)
    assert len(ev2) == 0

    # Frame 3 (t=2.2): Track 1 still inside, dwell = 1.2s (>= 1.0s). Should fire intrusion alert!
    ev3 = zone_tracker.update(det_inside_1, frame_idx=3, timestamp=2.2)
    assert len(ev3) == 1
    assert ev3[0].type == "zone_intrusion"
    assert ev3[0].dwell_time_sec == 1.2

    # Frame 4 (t=3.0): Track 1 still inside. Dwell = 2.0s, but only 0.8s since last alert (< cooldown 2.0s).
    # Alert should be suppressed by cooldown!
    ev4 = zone_tracker.update(det_inside_1, frame_idx=4, timestamp=3.0)
    assert len(ev4) == 0

    # Frame 5 (t=4.5): Track 1 still inside. 2.3s since last alert (>= cooldown 2.0s).
    # Second alert should fire!
    ev5 = zone_tracker.update(det_inside_1, frame_idx=5, timestamp=4.5)
    assert len(ev5) == 1
    assert ev5[0].type == "zone_intrusion"
    assert ev5[0].dwell_time_sec == 3.5

    # Frame 6 (t=5.0): Track 1 leaves the zone (foot at x=400, y=400)
    det_left = sv.Detections(
        xyxy=np.array([[380, 320, 420, 400]], dtype=np.float32),
        confidence=np.array([0.95]),
        class_id=np.array([0]),
        tracker_id=np.array([10]),
        data={"class_name": np.array(["person"])},
    )
    ev6 = zone_tracker.update(det_left, frame_idx=6, timestamp=5.0)
    assert len(ev6) == 1
    assert ev6[0].type == "zone_exit"
    assert ev6[0].dwell_time_sec == 4.0
    assert zone_tracker.current_count == 0


def test_pipeline_process_frame_e2e(tmp_path: Path) -> None:
    """Verify AnalyticsPipeline processes a frame and produces metrics and annotations."""
    from visionflow.config import PipelineConfig
    from visionflow.pipeline import AnalyticsPipeline

    config = PipelineConfig()
    config.analytics.zones = [
        ZoneConfig(
            name="test_zone",
            polygon=[(10, 10), (100, 10), (100, 100), (10, 100)],
            alert_cooldown_sec=1.0,
            min_dwell_time_sec=0.5,
        )
    ]
    log_file = tmp_path / "pipeline_events.jsonl"
    pipeline = AnalyticsPipeline(config=config, event_log_path=log_file)

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    annotated, metrics, events = pipeline.process_frame(frame, frame_idx=0)

    assert annotated.shape == (480, 640, 3)
    assert metrics.frame_idx == 0
    assert metrics.timings.total_ms > 0
    assert "test_zone" in metrics.zone_occupancy
