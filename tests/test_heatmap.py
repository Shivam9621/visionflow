"""Tests for spatial foot-traffic density heatmap analytics."""

from __future__ import annotations

import numpy as np

from visionflow.analytics.heatmap import HeatmapAnalytics
from visionflow.config import HeatmapConfig


def test_heatmap_initialization() -> None:
    """Test HeatmapAnalytics initialization and kernel adjustment."""
    config = HeatmapConfig(enabled=True, kernel_size=30)  # Even number
    analytics = HeatmapAnalytics(config)
    # Must be forced to odd number for OpenCV Gaussian blur
    assert analytics._kernel_size % 2 == 1
    assert analytics._kernel_size == 31


def test_heatmap_accumulation_and_decay() -> None:
    """Test point accumulation and temporal decay."""
    config = HeatmapConfig(enabled=True, decay=0.5, kernel_size=15, sigma=5.0)
    analytics = HeatmapAnalytics(config)

    shape = (100, 100)
    coords = [(50, 50), (50, 50)]  # Two points at same coordinate

    analytics.update(shape, coords)
    assert analytics._grid is not None
    assert analytics._grid[50, 50] == 2.0

    # Second update with no new points should apply decay
    analytics.update(shape, [])
    assert np.isclose(analytics._grid[50, 50], 1.0)


def test_heatmap_colored_and_standalone() -> None:
    """Test colormap rendering and standalone image generation."""
    config = HeatmapConfig(enabled=True, kernel_size=15, sigma=5.0)
    analytics = HeatmapAnalytics(config)

    shape = (120, 160)
    coords = [(80, 60)]
    analytics.update(shape, coords)

    colored, norm = analytics.get_colored_heatmap()
    assert colored.shape == (120, 160, 3)
    assert colored.dtype == np.uint8
    assert norm.shape == (120, 160)
    assert norm.dtype == np.uint8
    assert np.max(norm) > 0

    standalone = analytics.get_standalone_image()
    assert standalone.shape == (120, 160, 3)
    assert standalone.dtype == np.uint8
    assert np.any(standalone > 0)


def test_heatmap_render_overlay() -> None:
    """Test blending heatmap onto a video frame."""
    config = HeatmapConfig(enabled=True, kernel_size=15, sigma=5.0, alpha=0.5)
    analytics = HeatmapAnalytics(config)

    frame = np.full((100, 100, 3), 100, dtype=np.uint8)
    analytics.update((100, 100), [(50, 50)])

    blended = analytics.render_overlay(frame)
    assert blended.shape == frame.shape
    assert blended.dtype == np.uint8

    # The region around (50, 50) should be modified by the heatmap overlay
    assert not np.array_equal(blended[50, 50], frame[50, 50])
    # The far corner should remain unmodified
    assert np.array_equal(blended[0, 0], frame[0, 0])
