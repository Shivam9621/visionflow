"""Background service managing the video analytics pipeline and MJPEG streaming."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING

import cv2
import numpy as np

from visionflow.analytics.zones import ZoneAnalyticsManager
from visionflow.api.schemas import HealthResponse, MetricsResponse, TimingsSchema
from visionflow.config import PipelineConfig, ZoneConfig
from visionflow.io.sink import encode_jpeg
from visionflow.io.source import VideoSource
from visionflow.pipeline import AnalyticsPipeline, PipelineMetrics

if TYPE_CHECKING:
    from visionflow.analytics.events import AnalyticsEvent

logger = logging.getLogger(__name__)


class PipelineService:
    """Manages the lifecycle of an AnalyticsPipeline in a background worker thread."""

    def __init__(
        self,
        config: PipelineConfig,
        loop_file_stream: bool = True,
    ) -> None:
        """Initialize the pipeline service.

        Args:
            config: Pipeline configuration.
            loop_file_stream: If True, loops video file sources indefinitely for continuous streaming.
        """
        self.config = config
        self.loop_file_stream = loop_file_stream

        self.pipeline = AnalyticsPipeline(config=self.config)
        self.source = self._create_source()

        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._new_frame_event = threading.Event()

        self._latest_jpeg: bytes | None = None
        self._latest_metrics: PipelineMetrics | None = None
        self._frame_count = 0
        self._start_time = time.time()

    def _create_source(self) -> VideoSource:
        """Instantiate a new VideoSource from current configuration."""
        return VideoSource(
            source=self.config.source.path,
            source_type=self.config.source.type,
            queue_size=self.config.source.queue_size,
            reconnect_interval_sec=self.config.source.reconnect_interval_sec,
            max_reconnect_attempts=self.config.source.max_reconnect_attempts,
        )

    def start(self) -> None:
        """Start the background processing thread."""
        if self._thread is not None and self._thread.is_alive():
            return

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._worker_loop,
            name="VisionFlowPipelineWorker",
            daemon=True,
        )
        self._thread.start()
        logger.info("PipelineService background worker started.")

    def stop(self) -> None:
        """Signal the worker to stop and release resources."""
        self._stop_event.set()
        self.source.stop()

        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        self.pipeline.close()
        logger.info("PipelineService background worker stopped.")

    def _worker_loop(self) -> None:
        """Main background loop processing frames from VideoSource."""
        while not self._stop_event.is_set():
            try:
                with self.source:
                    for frame_idx, frame in self.source:
                        if self._stop_event.is_set():
                            break

                        annotated, metrics, _events = self.pipeline.process_frame(
                            frame=frame,
                            frame_idx=frame_idx,
                        )

                        jpeg_bytes = encode_jpeg(annotated, quality=75)

                        with self._lock:
                            self._latest_jpeg = jpeg_bytes
                            self._latest_metrics = metrics
                            self._frame_count += 1
                            self._new_frame_event.set()

            except Exception as e:
                logger.error("Exception in PipelineService worker: %s", e, exc_info=True)

            # Stream finished or disconnected
            if self._stop_event.is_set():
                break

            # If file stream and loop requested, re-open source and restart
            if self.loop_file_stream and self.config.source.type == "file":
                logger.info("File stream reached EOF. Looping from start...")
                time.sleep(0.1)
                self.source.stop()
                self.source = self._create_source()
            else:
                logger.info("Video stream completed.")
                break

    def get_health(self) -> HealthResponse:
        """Return current service health and uptime."""
        is_alive = self._thread is not None and self._thread.is_alive()
        uptime = time.time() - self._start_time

        with self._lock:
            processed = self._frame_count

        return HealthResponse(
            status="healthy" if is_alive else "idle",
            uptime_seconds=round(uptime, 2),
            source=str(self.config.source.path),
            source_is_alive=is_alive,
            processed_frames=processed,
        )

    def get_metrics(self) -> MetricsResponse:
        """Return latest snapshot of pipeline performance and analytics metrics."""
        with self._lock:
            m = self._latest_metrics
            frame_idx = self._frame_count

        if m is None:
            return MetricsResponse(
                frame_idx=frame_idx,
                fps=0.0,
                timings=TimingsSchema(
                    detect_ms=0.0,
                    track_ms=0.0,
                    analytics_ms=0.0,
                    viz_ms=0.0,
                    total_ms=0.0,
                ),
                active_tracks=0,
                in_count=self.pipeline.line_counter.in_count,
                out_count=self.pipeline.line_counter.out_count,
                class_counts=dict(self.pipeline.line_counter.class_counts),
                line_counts=dict(self.pipeline.line_counter.line_counts),
                zone_occupancy=self.pipeline.zone_manager.get_occupancy(),
                zone_dwell_times={},
            )

        return MetricsResponse(
            frame_idx=m.frame_idx,
            fps=round(m.fps, 1),
            timings=TimingsSchema(
                detect_ms=round(m.timings.detect_ms, 2),
                track_ms=round(m.timings.track_ms, 2),
                analytics_ms=round(m.timings.analytics_ms, 2),
                viz_ms=round(m.timings.viz_ms, 2),
                total_ms=round(m.timings.total_ms, 2),
            ),
            active_tracks=m.active_tracks,
            in_count=m.in_count,
            out_count=m.out_count,
            class_counts=m.class_counts,
            line_counts=m.line_counts,
            zone_occupancy=m.zone_occupancy,
            zone_dwell_times=m.zone_dwell_times,
        )

    def get_events(self, limit: int = 50) -> list[AnalyticsEvent]:
        """Return recent discrete analytics events."""
        return self.pipeline.event_manager.get_recent(limit=limit)

    def update_zones(self, new_zones: list[ZoneConfig]) -> list[str]:
        """Update polygon zones dynamically at runtime.

        Args:
            new_zones: List of updated ZoneConfig objects.

        Returns:
            List of updated zone names.
        """
        with self._lock:
            self.config.analytics.zones = new_zones
            self.pipeline.zone_manager = ZoneAnalyticsManager(new_zones)
            names = [z.name for z in new_zones]

        logger.info("Dynamically updated zones: %s", names)
        return names

    def get_heatmap_jpeg(self, quality: int = 85) -> bytes | None:
        """Encode and return current standalone foot-traffic heatmap as JPEG bytes."""
        with self._lock:
            heatmap_img = self.pipeline.get_heatmap_image()

        if heatmap_img is None:
            return None
        return encode_jpeg(heatmap_img, quality=quality)

    async def stream_mjpeg(self, target_fps: int = 25) -> AsyncIterator[bytes]:
        """Yield multipart/x-mixed-replace JPEG frames for live browser streaming."""
        interval = 1.0 / max(1, target_fps)

        while not self._stop_event.is_set():
            with self._lock:
                frame_bytes = self._latest_jpeg

            if frame_bytes is None:
                # Yield placeholder frame while inference engine initializes
                placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(
                    placeholder,
                    "VisionFlow Initializing Stream...",
                    (120, 240),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (200, 200, 200),
                    2,
                )
                frame_bytes = encode_jpeg(placeholder, quality=60)

            header = (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: " + str(len(frame_bytes)).encode() + b"\r\n\r\n"
            )
            yield header + frame_bytes + b"\r\n"

            await asyncio.sleep(interval)
