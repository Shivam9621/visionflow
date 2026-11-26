"""Base abstract interface for object detectors."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import supervision as sv


class BaseDetector(ABC):
    """Abstract base class for all object detection backends."""

    @abstractmethod
    def detect(self, frame: np.ndarray) -> sv.Detections:
        """Run object detection on a single video frame.

        Args:
            frame: uint8 numpy image array in BGR format.

        Returns:
            supervision.Detections object with bounding boxes, confidences,
            class IDs, and optional tracker IDs / class names.
        """
        pass

    @property
    @abstractmethod
    def class_names(self) -> dict[int, str]:
        """Dictionary mapping integer class IDs to string class names."""
        pass
