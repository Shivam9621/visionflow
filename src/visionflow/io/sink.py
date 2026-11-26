"""Video sink writer and frame encoding utilities."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class VideoSink:
    """Wrapper around cv2.VideoWriter for saving output streams."""

    def __init__(
        self,
        output_path: str | Path,
        fps: float,
        width: int,
        height: int,
        fourcc: str = "mp4v",
    ) -> None:
        """Initialize the video sink writer.

        Args:
            output_path: Destination file path (e.g. 'out.mp4').
            fps: Video frames per second.
            width: Frame width in pixels.
            height: Frame height in pixels.
            fourcc: 4-character codec code (default 'mp4v').
        """
        self.output_path = Path(output_path)
        self.fps = fps
        self.width = width
        self.height = height
        self.fourcc_str = fourcc

        # Ensure parent directories exist
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        codec = cv2.VideoWriter_fourcc(*self.fourcc_str)  # type: ignore[attr-defined]
        self._writer: cv2.VideoWriter | None = cv2.VideoWriter(
            str(self.output_path),
            codec,
            self.fps,
            (self.width, self.height),
        )

        if not self._writer.isOpened():
            logger.warning(
                "Failed to open cv2.VideoWriter with codec %s at %s. Attempting fallback to 'avc1'",
                fourcc,
                self.output_path,
            )
            fallback_codec = cv2.VideoWriter_fourcc(*"avc1")  # type: ignore[attr-defined]
            self._writer = cv2.VideoWriter(
                str(self.output_path),
                fallback_codec,
                self.fps,
                (self.width, self.height),
            )

    def write(self, frame: np.ndarray) -> None:
        """Write a BGR frame to the output file.

        Args:
            frame: uint8 numpy image of shape (height, width, 3).
        """
        if self._writer is None or not self._writer.isOpened():
            raise RuntimeError(f"Video writer is not open for {self.output_path}")

        # Ensure frame dimensions match writer expectations
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height))

        self._writer.write(frame)

    def release(self) -> None:
        """Close and release the video writer."""
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    def __enter__(self) -> VideoSink:
        """Context manager entry."""
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        """Context manager exit."""
        self.release()


def encode_jpeg(frame: np.ndarray, quality: int = 80) -> bytes:
    """Encode an OpenCV BGR frame into JPEG byte string.

    Args:
        frame: BGR numpy image array.
        quality: JPEG compression quality from 1 to 100.

    Returns:
        JPEG image bytes.
    """
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    ret, buf = cv2.imencode(".jpg", frame, encode_params)
    if not ret:
        raise ValueError("Failed to compress frame to JPEG")
    return buf.tobytes()
