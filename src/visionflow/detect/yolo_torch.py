"""Ultralytics PyTorch backend for YOLO object detection."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import supervision as sv
from ultralytics import YOLO

from visionflow.config import DetectorConfig
from visionflow.detect.base import BaseDetector

logger = logging.getLogger(__name__)


class YOLOTorchDetector(BaseDetector):
    """YOLO detector using the official Ultralytics PyTorch runtime."""

    def __init__(self, config: DetectorConfig) -> None:
        """Initialize the Ultralytics YOLO detector.

        Args:
            config: Detector configuration specifying weights, thresholds, classes, device.
        """
        self.config = config
        logger.info(
            "Loading Ultralytics YOLO model from %s on device %s",
            config.model_path,
            config.device,
        )
        self.model = YOLO(config.model_path)
        self._class_names: dict[int, str] = {int(k): str(v) for k, v in self.model.names.items()}

    @property
    def class_names(self) -> dict[int, str]:
        """Dictionary mapping class IDs to class names."""
        return self._class_names

    def detect(self, frame: np.ndarray) -> sv.Detections:
        """Perform object detection on a BGR video frame.

        Args:
            frame: uint8 numpy image array in BGR format.

        Returns:
            supervision.Detections object filtered by confidence, IoU, and target classes.
        """
        predict_kwargs: dict[str, Any] = {
            "source": frame,
            "conf": self.config.confidence_threshold,
            "iou": self.config.iou_threshold,
            "imgsz": self.config.input_size,
            "device": self.config.device,
            "verbose": False,
        }

        # Filter classes if specified in config
        if self.config.target_classes is not None and len(self.config.target_classes) > 0:
            predict_kwargs["classes"] = self.config.target_classes

        results = self.model.predict(**predict_kwargs)
        if not results:
            return sv.Detections.empty()

        detections = sv.Detections.from_ultralytics(results[0])

        # Attach class names into detection metadata
        if detections.class_id is not None and len(detections.class_id) > 0:
            detections.data["class_name"] = np.array(
                [self._class_names.get(int(cid), str(cid)) for cid in detections.class_id]
            )
        else:
            detections.data["class_name"] = np.array([])

        return detections
