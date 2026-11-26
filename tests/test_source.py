"""Tests for VideoSource and VideoSink."""

from pathlib import Path

import cv2
import numpy as np

from visionflow.io.sink import VideoSink, encode_jpeg
from visionflow.io.source import VideoSource


def test_video_source_file_reading(synthetic_video_path: Path) -> None:
    """Verify that VideoSource reads all frames from a synthetic video file without dropping."""
    source = VideoSource(str(synthetic_video_path), source_type="file", queue_size=10)

    assert source.width == 320
    assert source.height == 240
    assert source.fps > 0
    assert source.total_frames == 20
    assert not source.is_live

    frames_read: list[tuple[int, np.ndarray]] = []
    with source:
        for frame_idx, frame in source:
            frames_read.append((frame_idx, frame))
            assert isinstance(frame, np.ndarray)
            assert frame.shape == (240, 320, 3)

    assert len(frames_read) == 20
    assert [idx for idx, _ in frames_read] == list(range(20))


def test_video_sink_writing(tmp_path: Path) -> None:
    """Verify VideoSink writes frames to an output video file that can be reopened."""
    out_file = tmp_path / "sink_out.mp4"
    sink = VideoSink(output_path=out_file, fps=10.0, width=320, height=240)

    test_frame = np.full((240, 320, 3), 128, dtype=np.uint8)
    with sink:
        for _ in range(15):
            sink.write(test_frame)

    assert out_file.is_file()
    assert out_file.stat().st_size > 0

    cap = cv2.VideoCapture(str(out_file))
    assert cap.isOpened()
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert count == 15


def test_encode_jpeg() -> None:
    """Verify JPEG frame encoding."""
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    jpeg_bytes = encode_jpeg(frame, quality=75)
    assert isinstance(jpeg_bytes, bytes)
    assert len(jpeg_bytes) > 0
    # JPEG magic bytes header: FF D8
    assert jpeg_bytes[:2] == b"\xff\xd8"
