"""Tests for ByteTrack multi-object tracking and ID persistence."""

import numpy as np
import supervision as sv

from visionflow.config import TrackerConfig
from visionflow.track.tracker import ByteTrackTracker


def test_tracker_empty_detections() -> None:
    """Verify tracker handles empty detections gracefully."""
    config = TrackerConfig(track_thresh=0.25, match_thresh=0.8, track_buffer=30)
    tracker = ByteTrackTracker(config)

    empty_dets = sv.Detections.empty()
    res = tracker.update(empty_dets)

    assert isinstance(res, sv.Detections)
    assert len(res) == 0


def test_tracker_id_persistence_single_object() -> None:
    """Verify that an object moving across sequential frames retains a stable track ID."""
    config = TrackerConfig(track_thresh=0.25, match_thresh=0.8, track_buffer=30)
    tracker = ByteTrackTracker(config)

    # Simulate an object moving steadily to the right over 5 frames
    assigned_ids: list[int] = []

    for i in range(5):
        x1 = 100.0 + i * 5.0
        y1 = 100.0
        x2 = 150.0 + i * 5.0
        y2 = 200.0

        dets = sv.Detections(
            xyxy=np.array([[x1, y1, x2, y2]], dtype=np.float32),
            confidence=np.array([0.92], dtype=np.float32),
            class_id=np.array([0], dtype=int),
            data={"class_name": np.array(["person"])},
        )

        tracked = tracker.update(dets)
        assert len(tracked) == 1
        assert tracked.tracker_id is not None
        assigned_ids.append(int(tracked.tracker_id[0]))

    # All assigned IDs must be identical (persistent ID)
    assert len(set(assigned_ids)) == 1
    assert assigned_ids[0] > 0


def test_tracker_distinct_objects_persist() -> None:
    """Verify two distinct separated objects maintain distinct persistent IDs."""
    config = TrackerConfig(track_thresh=0.25, match_thresh=0.8, track_buffer=30)
    tracker = ByteTrackTracker(config)

    id_history: list[tuple[int, int]] = []

    for i in range(6):
        # Object A moving near top-left
        obj_a = [50.0 + i * 4.0, 50.0, 90.0 + i * 4.0, 120.0]
        # Object B moving near bottom-right
        obj_b = [300.0 + i * 3.0, 300.0, 350.0 + i * 3.0, 380.0]

        dets = sv.Detections(
            xyxy=np.array([obj_a, obj_b], dtype=np.float32),
            confidence=np.array([0.91, 0.88], dtype=np.float32),
            class_id=np.array([0, 0], dtype=int),
            data={"class_name": np.array(["person", "person"])},
        )

        tracked = tracker.update(dets)
        assert len(tracked) == 2
        assert tracked.tracker_id is not None

        # Sort by x1 to consistently order obj_a and obj_b
        order = np.argsort(tracked.xyxy[:, 0])
        id_a = int(tracked.tracker_id[order[0]])
        id_b = int(tracked.tracker_id[order[1]])
        id_history.append((id_a, id_b))

    # Distinct IDs
    first_a, first_b = id_history[0]
    assert first_a != first_b

    # All subsequent frames match the original IDs
    for a, b in id_history:
        assert a == first_a
        assert b == first_b


def test_tracker_metadata_preservation() -> None:
    """Verify class_name metadata is preserved through tracking."""
    config = TrackerConfig(track_thresh=0.25, match_thresh=0.8, track_buffer=30)
    tracker = ByteTrackTracker(config)

    dets = sv.Detections(
        xyxy=np.array([[50, 50, 100, 100]], dtype=np.float32),
        confidence=np.array([0.95], dtype=np.float32),
        class_id=np.array([0], dtype=int),
        data={"class_name": np.array(["pedestrian_alpha"])},
    )

    tracked = tracker.update(dets)
    assert "class_name" in tracked.data
    assert tracked.data["class_name"][0] == "pedestrian_alpha"
