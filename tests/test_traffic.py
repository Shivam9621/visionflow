"""Tests for multi-line counting and vehicle traffic analytics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import supervision as sv

from visionflow.analytics.line_counter import LineCounterAnalytics, SingleLineCounter
from visionflow.config import LineCounterConfig, load_config


def test_load_traffic_config() -> None:
    """Validate loading and parsing of the traffic analytics configuration."""
    config_path = Path("configs/traffic.yaml")
    assert config_path.exists()

    cfg = load_config(config_path)
    assert 2 in cfg.detector.target_classes  # car
    assert 7 in cfg.detector.target_classes  # truck
    assert len(cfg.analytics.lines) == 2
    assert cfg.analytics.lines[0].name == "inbound_lane"
    assert cfg.analytics.lines[1].name == "outbound_lane"
    assert cfg.analytics.heatmap.colormap == "inferno"


def test_single_line_counter_class_filtering() -> None:
    """Test that a line configured for vehicles only triggers on vehicle class IDs."""
    line_cfg = LineCounterConfig(
        name="vehicle_only",
        enabled=True,
        start_point=(0, 100),
        end_point=(200, 100),
        target_classes=[2, 7],  # car and truck only
    )
    counter = SingleLineCounter(line_cfg)

    # Frame 1: Person (class 0) at y=80 and Car (class 2) at y=80
    det1 = sv.Detections(
        xyxy=np.array([[50, 70, 70, 80], [150, 70, 170, 80]], dtype=np.float32),
        confidence=np.array([0.9, 0.9], dtype=np.float32),
        class_id=np.array([0, 2], dtype=int),
        tracker_id=np.array([1, 2], dtype=int),
        data={"class_name": np.array(["person", "car"])},
    )
    events1 = counter.update(det1, frame_idx=1, timestamp=0.1)
    assert len(events1) == 0

    # Frame 2: Person (class 0) at y=120 and Car (class 2) at y=120
    # Both crossed the line y=100. But only the car should trigger!
    det2 = sv.Detections(
        xyxy=np.array([[50, 110, 70, 120], [150, 110, 170, 120]], dtype=np.float32),
        confidence=np.array([0.9, 0.9], dtype=np.float32),
        class_id=np.array([0, 2], dtype=int),
        tracker_id=np.array([1, 2], dtype=int),
        data={"class_name": np.array(["person", "car"])},
    )
    events2 = counter.update(det2, frame_idx=2, timestamp=0.2)
    assert len(events2) == 1
    assert events2[0].class_name == "car"
    assert events2[0].track_id == 2
    assert counter.in_count == 1 or counter.out_count == 1


def test_multi_line_analytics_aggregation() -> None:
    """Test managing multiple named lines and aggregating per-line and per-class metrics."""
    line1 = LineCounterConfig(
        name="lane_a",
        enabled=True,
        start_point=(0, 100),
        end_point=(200, 100),
    )
    line2 = LineCounterConfig(
        name="lane_b",
        enabled=True,
        start_point=(0, 300),
        end_point=(200, 300),
    )

    manager = LineCounterAnalytics([line1, line2])
    assert len(manager.lines) == 2
    assert "lane_a" in manager.lines
    assert "lane_b" in manager.lines

    # Target 1 crosses lane_a (y=80 -> y=120)
    det_f1 = sv.Detections(
        xyxy=np.array([[50, 70, 70, 80]], dtype=np.float32),
        confidence=np.array([0.9], dtype=np.float32),
        class_id=np.array([2], dtype=int),
        tracker_id=np.array([10], dtype=int),
        data={"class_name": np.array(["car"])},
    )
    manager.update(det_f1, frame_idx=1, timestamp=0.1)

    det_f2 = sv.Detections(
        xyxy=np.array([[50, 110, 70, 120]], dtype=np.float32),
        confidence=np.array([0.9], dtype=np.float32),
        class_id=np.array([2], dtype=int),
        tracker_id=np.array([10], dtype=int),
        data={"class_name": np.array(["car"])},
    )
    events = manager.update(det_f2, frame_idx=2, timestamp=0.2)
    assert len(events) == 1
    assert events[0].zone == "lane_a"

    # Verify line counts dict
    lc = manager.line_counts
    assert "lane_a" in lc
    assert "lane_b" in lc
    assert (lc["lane_a"]["in"] + lc["lane_a"]["out"]) == 1
    assert (lc["lane_b"]["in"] + lc["lane_b"]["out"]) == 0

    # Total in/out counts
    assert manager.in_count + manager.out_count == 1
    assert manager.class_counts["car"]["in"] + manager.class_counts["car"]["out"] == 1
