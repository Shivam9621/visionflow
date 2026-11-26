"""Shared pytest fixtures and synthetic data generators."""

from collections.abc import Generator
from pathlib import Path

import cv2
import numpy as np
import pytest


def create_synthetic_video(
    output_path: Path,
    num_frames: int = 30,
    width: int = 320,
    height: int = 240,
    fps: float = 10.0,
) -> Path:
    """Generate a tiny synthetic video with a moving shape for testing.

    Args:
        output_path: Destination file path.
        num_frames: Total number of frames.
        width: Frame width in pixels.
        height: Frame height in pixels.
        fps: Frame rate.

    Returns:
        Path to the generated video.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    try:
        for i in range(num_frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            # Draw moving rectangle (simulating an object moving across the frame)
            x_offset = int((i / num_frames) * (width - 60))
            y_offset = int(height // 2 - 30)
            cv2.rectangle(
                frame,
                (x_offset, y_offset),
                (x_offset + 50, y_offset + 60),
                (0, 255, 0),
                -1,
            )
            # Add text
            cv2.putText(
                frame,
                f"F:{i}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )
            writer.write(frame)
    finally:
        writer.release()

    return output_path


@pytest.fixture
def synthetic_video_path(tmp_path: Path) -> Generator[Path, None, None]:
    """Pytest fixture providing a path to a 20-frame synthetic video."""
    video_path = tmp_path / "test_synthetic.mp4"
    create_synthetic_video(video_path, num_frames=20, width=320, height=240, fps=10.0)
    yield video_path
