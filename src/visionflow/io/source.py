"""Threaded video source reader supporting files, webcams, and RTSP streams."""

from __future__ import annotations

import contextlib
import logging
import queue
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

logger = logging.getLogger(__name__)

SourceType = Literal["file", "webcam", "rtsp"]


class VideoSource:
    """Threaded video stream reader with bounded queue and backpressure / frame-dropping.

    For file sources:
        Backpressure is applied so every frame is preserved without memory exhaustion.
    For live sources (webcam, RTSP):
        Stale frames are dropped when the queue fills to guarantee near-zero latency.
        RTSP sources handle automatic reconnection on network drops.
    """

    _SENTINEL = object()

    def __init__(
        self,
        source: str | int,
        source_type: SourceType = "file",
        queue_size: int = 64,
        reconnect_interval_sec: float = 2.0,
        max_reconnect_attempts: int = 5,
    ) -> None:
        """Initialize the video source.

        Args:
            source: Video file path, webcam device index (e.g. 0), or RTSP URL.
            source_type: One of 'file', 'webcam', or 'rtsp'.
            queue_size: Max capacity of the internal frame queue.
            reconnect_interval_sec: Seconds to wait between RTSP reconnection attempts.
            max_reconnect_attempts: Max RTSP reconnection attempts before giving up (0 = unlimited).
        """
        # Parse device index if string is integer
        if isinstance(source, str) and source.isdigit():
            self.source: str | int = int(source)
        else:
            self.source = source

        self.source_type: SourceType = source_type
        self.queue_size = max(1, queue_size)
        self.reconnect_interval_sec = reconnect_interval_sec
        self.max_reconnect_attempts = max_reconnect_attempts

        self._frame_queue: queue.Queue[tuple[int, np.ndarray] | object] = queue.Queue(
            maxsize=self.queue_size
        )
        self._stop_event = threading.Event()
        self._reader_thread: threading.Thread | None = None
        self._cap: cv2.VideoCapture | None = None

        # Capture stream metadata on initial probe
        self._probe_metadata()

    def _probe_metadata(self) -> None:
        """Probe stream to obtain resolution and FPS."""
        if self.source_type == "file" and isinstance(self.source, (str, Path)):
            src_path = Path(self.source)
            if not src_path.exists():
                logger.warning(
                    "Video file %s not found. Auto-generating fallback synthetic video.",
                    src_path,
                )
                self._generate_fallback_video(src_path)

        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            logger.warning("Could not open video source during probe: %s", self.source)
            self._width = 0
            self._height = 0
            self._fps = 30.0
            self._total_frames = 0
            cap.release()
            return

        self._width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        # Fall back to 30.0 if FPS is invalid or zero (common in RTSP / webcams)
        self._fps = float(fps) if fps and fps > 0 else 30.0
        self._total_frames = (
            int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if self.source_type == "file" else 0
        )
        cap.release()

    @staticmethod
    def _generate_fallback_video(
        output_path: Path,
        num_frames: int = 90,
        width: int = 640,
        height: int = 480,
        fps: float = 20.0,
    ) -> None:
        """Generate a lightweight fallback video loop for cloud deployments."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        for i in range(num_frames):
            frame = np.full((height, width, 3), 40, dtype=np.uint8)
            x_offset = int((i / num_frames) * (width - 100)) + 20
            y_offset = int(height // 2 - 50)
            cv2.rectangle(
                frame,
                (x_offset, y_offset),
                (x_offset + 60, y_offset + 100),
                (0, 220, 100),
                -1,
            )
            cv2.putText(
                frame,
                f"VisionFlow Demo Frame {i:03d}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1,
            )
            writer.write(frame)
        writer.release()

    @property
    def width(self) -> int:
        """Frame width in pixels."""
        return self._width

    @property
    def height(self) -> int:
        """Frame height in pixels."""
        return self._height

    @property
    def fps(self) -> float:
        """Reported or estimated frame rate."""
        return self._fps

    @property
    def total_frames(self) -> int:
        """Total frame count for files (0 for live streams)."""
        return self._total_frames

    @property
    def is_live(self) -> bool:
        """Whether source is a live webcam or RTSP feed."""
        return self.source_type in ("webcam", "rtsp")

    def start(self) -> VideoSource:
        """Start the background reading thread."""
        if self._reader_thread is not None and self._reader_thread.is_alive():
            return self

        self._stop_event.clear()
        self._frame_queue = queue.Queue(maxsize=self.queue_size)
        self._reader_thread = threading.Thread(
            target=self._reader_loop,
            name="VideoSourceReaderThread",
            daemon=True,
        )
        self._reader_thread.start()
        return self

    def _open_capture(self) -> cv2.VideoCapture:
        """Create and open a VideoCapture instance."""
        return cv2.VideoCapture(self.source)

    def _reader_loop(self) -> None:
        """Background thread worker reading frames into bounded queue."""
        reconnect_count = 0
        cap = self._open_capture()
        self._cap = cap
        frame_idx = 0

        try:
            while not self._stop_event.is_set():
                if not cap.isOpened():
                    if self.source_type == "rtsp":
                        if 0 < self.max_reconnect_attempts <= reconnect_count:
                            logger.error(
                                "RTSP reconnect limit reached (%d attempts)",
                                reconnect_count,
                            )
                            break
                        reconnect_count += 1
                        logger.warning(
                            "RTSP disconnected. Attempting reconnect %d in %.1fs...",
                            reconnect_count,
                            self.reconnect_interval_sec,
                        )
                        time.sleep(self.reconnect_interval_sec)
                        cap.release()
                        cap = self._open_capture()
                        self._cap = cap
                        continue
                    else:
                        logger.error("Failed to open source: %s", self.source)
                        break

                ret, frame = cap.read()
                if not ret or frame is None:
                    if self.source_type == "rtsp":
                        logger.warning("RTSP stream read returned empty frame. Reconnecting...")
                        cap.release()
                        continue
                    # For file or disconnected webcam: EOF reached
                    break

                # Frame successfully read; reset reconnect counter
                reconnect_count = 0
                payload = (frame_idx, frame)
                frame_idx += 1

                if self.is_live:
                    # Drop stale frames to maintain zero latency
                    while not self._stop_event.is_set():
                        try:
                            self._frame_queue.put_nowait(payload)
                            break
                        except queue.Full:
                            with contextlib.suppress(queue.Empty):
                                # Discard oldest frame
                                self._frame_queue.get_nowait()
                else:
                    # File source: apply backpressure without dropping frames
                    while not self._stop_event.is_set():
                        try:
                            self._frame_queue.put(payload, block=True, timeout=0.1)
                            break
                        except queue.Full:
                            continue

        finally:
            if cap is not None and cap.isOpened():
                cap.release()
            # Push sentinel to unblock any consumer waiting
            with contextlib.suppress(queue.Full):
                self._frame_queue.put(self._SENTINEL, block=True, timeout=1.0)

    def __iter__(self) -> Iterator[tuple[int, np.ndarray]]:
        """Yield (frame_idx, frame) tuples until stream ends or stopped."""
        self.start()
        while not self._stop_event.is_set():
            try:
                item = self._frame_queue.get(block=True, timeout=0.2)
            except queue.Empty:
                if self._reader_thread and not self._reader_thread.is_alive():
                    break
                continue

            if item is self._SENTINEL:
                break

            yield item  # type: ignore[misc]

    def stop(self) -> None:
        """Signal thread to stop and clean up resources."""
        self._stop_event.set()
        if self._reader_thread is not None and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=1.0)
        self._reader_thread = None

        if self._cap is not None and self._cap.isOpened():
            self._cap.release()
            self._cap = None

        # Drain remaining items
        while not self._frame_queue.empty():
            with contextlib.suppress(queue.Empty):
                self._frame_queue.get_nowait()

    def __enter__(self) -> VideoSource:
        """Context manager entry."""
        self.start()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        """Context manager exit."""
        self.stop()
