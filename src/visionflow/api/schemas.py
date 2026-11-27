"""Pydantic schemas for the FastAPI service."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from visionflow.config import ZoneConfig


class HealthResponse(BaseModel):
    """Health check response schema."""

    status: str = Field(default="healthy", description="Service health state")
    uptime_seconds: float = Field(description="Service uptime in seconds")
    source: str = Field(description="Active input video source identifier")
    source_is_alive: bool = Field(description="Whether background video pipeline thread is active")
    processed_frames: int = Field(description="Total frames processed since service startup")


class TimingsSchema(BaseModel):
    """Stage latencies in milliseconds."""

    detect_ms: float
    track_ms: float
    analytics_ms: float
    viz_ms: float
    total_ms: float


class MetricsResponse(BaseModel):
    """Consolidated pipeline performance and analytics metrics."""

    frame_idx: int = Field(description="Current frame sequence number")
    fps: float = Field(description="Current processed frames per second")
    timings: TimingsSchema = Field(description="Per-stage latency breakdown (ms)")
    active_tracks: int = Field(description="Number of currently active tracked objects")
    in_count: int = Field(description="Cumulative line crossing count inward")
    out_count: int = Field(description="Cumulative line crossing count outward")
    class_counts: dict[str, dict[str, int]] = Field(
        default_factory=dict, description="In/out count breakdown per object class"
    )
    line_counts: dict[str, dict[str, int]] = Field(
        default_factory=dict, description="In/out count breakdown per named line"
    )
    zone_occupancy: dict[str, int] = Field(
        default_factory=dict, description="Current object occupancy count per zone"
    )
    zone_dwell_times: dict[str, dict[int, float]] = Field(
        default_factory=dict, description="Active dwell time in seconds per track ID per zone"
    )


class EventResponse(BaseModel):
    """Discrete analytics event response schema."""

    type: str
    track_id: int
    frame_idx: int
    timestamp: float
    class_name: str
    zone: str | None = None
    dwell_time_sec: float | None = None
    created_at: str
    extra: dict[str, Any] = Field(default_factory=dict)


class ZoneUpdateRequest(BaseModel):
    """Request body for updating polygon zones at runtime."""

    zones: list[ZoneConfig] = Field(
        description="List of updated polygon zone definitions",
        min_length=0,
    )


class ZoneUpdateResponse(BaseModel):
    """Response returned upon dynamic zone configuration updates."""

    status: str = "success"
    message: str
    active_zones: list[str]
