"""Spatial foot-traffic density heatmap analytics."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import cv2
import numpy as np

from visionflow.config import HeatmapConfig

logger = logging.getLogger(__name__)

COLORMAP_REGISTRY: dict[str, int] = {
    "jet": cv2.COLORMAP_JET,
    "inferno": cv2.COLORMAP_INFERNO,
    "turbo": cv2.COLORMAP_TURBO,
    "viridis": cv2.COLORMAP_VIRIDIS,
}


class HeatmapAnalytics:
    """Tracks and renders spatial foot-traffic density over time."""

    def __init__(self, config: HeatmapConfig) -> None:
        """Initialize heatmap analytics engine.

        Args:
            config: HeatmapConfig settings.
        """
        self.config = config
        self._grid: np.ndarray | None = None  # Shape (H, W), dtype float32
        self._colormap_code = COLORMAP_REGISTRY.get(config.colormap.lower(), cv2.COLORMAP_JET)

        # Ensure kernel size is odd
        k = config.kernel_size
        self._kernel_size = k if k % 2 == 1 else k + 1

    def update(
        self,
        frame_shape: tuple[int, int],
        coordinates: Sequence[tuple[int, int]],
    ) -> None:
        """Accumulate new target coordinate observations with temporal decay.

        Args:
            frame_shape: (height, width) of the video frame.
            coordinates: Sequence of (x, y) ground contact / centroid coordinates.
        """
        h, w = frame_shape[:2]

        if self._grid is None or self._grid.shape != (h, w):
            self._grid = np.zeros((h, w), dtype=np.float32)

        # 1. Apply temporal decay
        if self.config.decay < 1.0:
            self._grid *= np.float32(self.config.decay)

        # 2. Accumulate observations
        for x, y in coordinates:
            ix = int(round(x))
            iy = int(round(y))
            if 0 <= ix < w and 0 <= iy < h:
                self._grid[iy, ix] += 1.0

    def get_colored_heatmap(self) -> tuple[np.ndarray, np.ndarray]:
        """Compute Gaussian-blurred, normalized heatmap and colormapped representation.

        Returns:
            Tuple of (colored_bgr_image, normalized_mask_uint8).
        """
        if self._grid is None:
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            mask = np.zeros((480, 640), dtype=np.uint8)
            return blank, mask

        h, w = self._grid.shape

        # Gaussian blur smoothing
        blurred = cv2.GaussianBlur(
            self._grid,
            (self._kernel_size, self._kernel_size),
            sigmaX=self.config.sigma,
            sigmaY=self.config.sigma,
        )

        max_val = float(np.max(blurred))
        if max_val > 1e-6:
            norm = np.clip((blurred / max_val) * 255.0, 0, 255).astype(np.uint8)
        else:
            norm = np.zeros((h, w), dtype=np.uint8)

        colored = cv2.applyColorMap(norm, self._colormap_code)
        return colored, norm

    def render_overlay(self, frame: np.ndarray) -> np.ndarray:
        """Overlay the foot-traffic heatmap onto an existing video frame.

        Args:
            frame: uint8 BGR video frame.

        Returns:
            Annotated frame blended with the heatmap.
        """
        if self._grid is None:
            return frame

        colored, norm = self.get_colored_heatmap()
        if colored.shape[:2] != frame.shape[:2]:
            return frame

        # Only blend where density is above a minimum threshold (ignore cold/empty zones)
        mask = norm > 5
        if not np.any(mask):
            return frame

        output = frame.copy()
        alpha = self.config.alpha
        beta = 1.0 - alpha

        # Vectorized alpha blending only over active heat cells
        blended = cv2.addWeighted(colored, alpha, frame, beta, 0)
        output[mask] = blended[mask]

        return output

    def get_standalone_image(self) -> np.ndarray:
        """Generate a standalone visualization of the heatmap on a black canvas.

        Returns:
            uint8 BGR image representing cumulative foot-traffic density.
        """
        if self._grid is None:
            return np.zeros((480, 640, 3), dtype=np.uint8)

        colored, norm = self.get_colored_heatmap()
        mask = norm > 2

        # Standalone: Darken background where there is no heat
        output = np.zeros_like(colored)
        output[mask] = colored[mask]

        return output

    def reset(self) -> None:
        """Clear the accumulation grid."""
        if self._grid is not None:
            self._grid.fill(0.0)
