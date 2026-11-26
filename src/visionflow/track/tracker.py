"""ByteTrack multi-object tracking implementation."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
import supervision as sv
from ultralytics.trackers.byte_tracker import BYTETracker

from visionflow.config import TrackerConfig

logger = logging.getLogger(__name__)


class _DetectionsAdapter:
    """Internal adapter adapting sv.Detections for BYTETracker consumption."""

    def __init__(
        self,
        xyxy: np.ndarray,
        conf: np.ndarray,
        cls: np.ndarray,
    ) -> None:
        self.xyxy = np.asarray(xyxy, dtype=np.float32)
        self.conf = np.asarray(conf, dtype=np.float32)
        self.cls = np.asarray(cls, dtype=np.float32)

        if len(self.xyxy) > 0:
            w = self.xyxy[:, 2] - self.xyxy[:, 0]
            h = self.xyxy[:, 3] - self.xyxy[:, 1]
            cx = self.xyxy[:, 0] + w / 2.0
            cy = self.xyxy[:, 1] + h / 2.0
            self.xywh = np.stack([cx, cy, w, h], axis=1)
        else:
            self.xywh = np.empty((0, 4), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.xyxy)

    def __getitem__(self, mask: np.ndarray) -> _DetectionsAdapter:
        return _DetectionsAdapter(
            self.xyxy[mask],
            self.conf[mask],
            self.cls[mask],
        )


class ByteTrackTracker:
    """ByteTrack multi-object tracker wrapping Ultralytics BYTETracker engine.

    Associates detections across frames using a two-stage association strategy
    (high-score and low-score matching) with a Kalman filter motion model.
    """

    def __init__(self, config: TrackerConfig) -> None:
        """Initialize the ByteTrack tracker.

        Args:
            config: TrackerConfig with track_thresh, match_thresh, and track_buffer.
        """
        self.config = config
        self._init_tracker()

    def _init_tracker(self) -> None:
        """Instantiate BYTETracker with current configuration parameters."""
        args = SimpleNamespace(
            track_high_thresh=self.config.track_thresh,
            track_low_thresh=max(0.05, self.config.track_thresh / 2.0),
            new_track_thresh=self.config.track_thresh,
            track_buffer=self.config.track_buffer,
            match_thresh=self.config.match_thresh,
            fuse_score=True,
            proximity_thresh=0.5,
            appearance_thresh=0.25,
            with_reid=False,
        )
        self._tracker = BYTETracker(args)

    def reset(self) -> None:
        """Reset internal tracker state and IDs."""
        self._init_tracker()

    def update(self, detections: sv.Detections) -> sv.Detections:
        """Update tracker with frame detections and assign persistent track IDs.

        Args:
            detections: supervision.Detections from detector.

        Returns:
            supervision.Detections with assigned tracker_id field.
        """
        if len(detections) == 0:
            empty_adapter = _DetectionsAdapter(
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
            )
            self._tracker.update(empty_adapter)
            return sv.Detections.empty()

        conf = (
            detections.confidence
            if detections.confidence is not None
            else np.ones(len(detections), dtype=np.float32)
        )
        cls = (
            detections.class_id
            if detections.class_id is not None
            else np.zeros(len(detections), dtype=np.float32)
        )

        adapter = _DetectionsAdapter(
            xyxy=detections.xyxy,
            conf=conf,
            cls=cls,
        )

        # Output shape: (M, 8) with columns: [x1, y1, x2, y2, track_id, score, cls, idx]
        tracked_array = self._tracker.update(adapter)

        if len(tracked_array) == 0:
            return sv.Detections.empty()

        tracked_xyxy = tracked_array[:, :4]
        tracked_ids = tracked_array[:, 4].astype(int)
        tracked_scores = tracked_array[:, 5]
        tracked_classes = tracked_array[:, 6].astype(int)
        orig_indices = tracked_array[:, 7].astype(int)

        # Preserve class_name metadata if present
        data: dict[str, np.ndarray] = {}
        if "class_name" in detections.data and len(detections.data["class_name"]) > 0:
            orig_names = detections.data["class_name"]
            data["class_name"] = np.array([orig_names[i] for i in orig_indices])

        return sv.Detections(
            xyxy=tracked_xyxy,
            confidence=tracked_scores,
            class_id=tracked_classes,
            tracker_id=tracked_ids,
            data=data,
        )
