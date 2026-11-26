"""FastAPI application providing MJPEG streaming and live video telemetry APIs."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Response, status
from fastapi.responses import HTMLResponse, StreamingResponse

from visionflow.api.schemas import (
    EventResponse,
    HealthResponse,
    MetricsResponse,
    ZoneUpdateRequest,
    ZoneUpdateResponse,
)
from visionflow.api.service import PipelineService
from visionflow.config import PipelineConfig, load_config

logger = logging.getLogger(__name__)


def create_app(config: PipelineConfig | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance.

    Args:
        config: Optional pre-loaded PipelineConfig. If None, loaded from configs/default.yaml.

    Returns:
        Configured FastAPI application instance.
    """
    if config is None:
        try:
            config = load_config()
        except Exception as e:
            logger.warning("Could not load default config (%s). Using fallback defaults.", e)
            config = PipelineConfig()

    service = PipelineService(config=config, loop_file_stream=True)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Lifespan context manager handling startup and graceful shutdown."""
        logger.info("Starting VisionFlow API service background pipeline...")
        service.start()
        yield
        logger.info("Shutting down VisionFlow API service background pipeline...")
        service.stop()

    app = FastAPI(
        title="VisionFlow Video Analytics API",
        description="Real-time computer vision pipeline serving video streams, metrics, and spatial analytics.",
        version="0.1.0",
        lifespan=lifespan,
    )
    # Store service reference on state
    app.state.service = service

    @app.get(
        "/health",
        response_model=HealthResponse,
        summary="Service Health",
        tags=["System"],
    )
    async def get_health() -> HealthResponse:
        """Return operational health status and uptime."""
        return service.get_health()

    @app.get(
        "/metrics",
        response_model=MetricsResponse,
        summary="Pipeline Metrics",
        tags=["Analytics"],
    )
    async def get_metrics() -> MetricsResponse:
        """Return latest performance timings, line counts, and zone dwell metrics."""
        return service.get_metrics()

    @app.get(
        "/events",
        response_model=list[EventResponse],
        summary="Recent Analytics Events",
        tags=["Analytics"],
    )
    async def get_events(
        limit: int = Query(default=50, ge=1, le=500, description="Max events to return"),
    ) -> list[EventResponse]:
        """Return recent discrete crossing and intrusion events."""
        events = service.get_events(limit=limit)
        return [
            EventResponse(
                type=e.type,
                track_id=e.track_id,
                frame_idx=e.frame_idx,
                timestamp=round(e.timestamp, 2),
                class_name=e.class_name,
                zone=e.zone,
                dwell_time_sec=e.dwell_time_sec,
                created_at=e.created_at,
                extra=e.extra,
            )
            for e in events
        ]

    @app.post(
        "/config/zones",
        response_model=ZoneUpdateResponse,
        summary="Update Zones Dynamically",
        tags=["Configuration"],
    )
    async def update_zones(payload: ZoneUpdateRequest) -> ZoneUpdateResponse:
        """Update polygon zones at runtime without restarting the service."""
        try:
            updated_names = service.update_zones(payload.zones)
            return ZoneUpdateResponse(
                status="success",
                message=f"Successfully updated {len(updated_names)} zones.",
                active_zones=updated_names,
            )
        except Exception as e:
            logger.error("Failed to update zones: %s", e)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Zone configuration update failed: {e}",
            ) from e

    @app.get(
        "/stream",
        summary="MJPEG Video Stream",
        tags=["Streaming"],
    )
    async def get_stream() -> StreamingResponse:
        """Stream annotated live video frames as multipart/x-mixed-replace MJPEG."""
        return StreamingResponse(
            service.stream_mjpeg(target_fps=config.api.stream_fps),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    @app.get(
        "/heatmap",
        summary="Foot-Traffic Density Heatmap",
        tags=["Analytics"],
        responses={200: {"content": {"image/jpeg": {}}}},
    )
    async def get_heatmap() -> Response:
        """Return the current cumulative foot-traffic density heatmap as a JPEG image."""
        jpeg_bytes = service.get_heatmap_jpeg()
        if jpeg_bytes is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Heatmap not available.",
            )
        return Response(content=jpeg_bytes, media_type="image/jpeg")

    @app.get(
        "/",
        response_class=HTMLResponse,
        include_in_schema=False,
    )
    async def index() -> str:
        """Simple HTML web console displaying stream and metrics."""
        return """<!DOCTYPE html>
<html>
<head>
    <title>VisionFlow Live Stream</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
        body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 24px; }
        .container { max-width: 1200px; margin: 0 auto; }
        h1 { margin-top: 0; font-size: 1.8rem; display: flex; align-items: center; gap: 12px; }
        .badge { background: #22c55e; color: #000; font-size: 0.8rem; padding: 4px 8px; border-radius: 4px; font-weight: bold; }
        .grid { display: grid; grid-template-columns: 2fr 1fr; gap: 24px; }
        @media (max-width: 800px) { .grid { grid-template-columns: 1fr; } }
        .video-box { background: #1e293b; border-radius: 8px; overflow: hidden; box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.5); }
        .video-box img { width: 100%; height: auto; display: block; }
        .panel { background: #1e293b; border-radius: 8px; padding: 20px; box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.5); }
        .card { background: #0f172a; padding: 12px; border-radius: 6px; margin-bottom: 12px; }
        .card h3 { margin: 0 0 4px 0; font-size: 0.85rem; color: #94a3b8; text-transform: uppercase; }
        .card p { margin: 0; font-size: 1.5rem; font-weight: bold; color: #38bdf8; }
        a { color: #38bdf8; text-decoration: none; }
    </style>
</head>
<body>
    <div class="container">
        <h1>VisionFlow Video Analytics <span class="badge">LIVE</span></h1>
        <div class="grid">
            <div class="video-box">
                <img src="/stream" alt="Live Annotated Stream">
            </div>
            <div class="panel">
                <div class="card">
                    <h3>API Endpoints</h3>
                    <p style="font-size: 1rem;"><a href="/metrics" target="_blank">/metrics</a> &bull; <a href="/events" target="_blank">/events</a> &bull; <a href="/heatmap" target="_blank">/heatmap</a> &bull; <a href="/docs" target="_blank">/docs</a></p>
                </div>
                <div class="card">
                    <h3>Pipeline Status</h3>
                    <p id="status-text">Streaming</p>
                </div>
            </div>
        </div>
    </div>
</body>
</html>"""

    return app


# Default app entrypoint for uvicorn (e.g. uvicorn visionflow.api.app:app)
app = create_app()
