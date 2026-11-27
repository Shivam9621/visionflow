"""Configuration management for VisionFlow using Pydantic and PyYAML."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field


class SourceConfig(BaseModel):
    """Configuration for video input sources."""

    path: str = Field(
        default="data/sample.mp4", description="Path to video file, webcam index (0), or RTSP URL"
    )
    type: Literal["file", "webcam", "rtsp"] = Field(
        default="file", description="Source stream type"
    )
    queue_size: int = Field(default=64, gt=0, description="Max bounded queue size for frame reader")
    reconnect_interval_sec: float = Field(
        default=2.0, ge=0.1, description="Interval between RTSP reconnect attempts"
    )
    max_reconnect_attempts: int = Field(
        default=5, ge=0, description="Max RTSP reconnection attempts (0 for infinite)"
    )


class DetectorConfig(BaseModel):
    """Configuration for object detection backends."""

    backend: Literal["yolo_torch", "yolo_onnx"] = Field(
        default="yolo_torch", description="Inference engine backend"
    )
    model_path: str = Field(
        default="yolo11n.pt", description="Path or identifier for YOLO weights/model"
    )
    confidence_threshold: float = Field(
        default=0.35, ge=0.0, le=1.0, description="Confidence threshold"
    )
    iou_threshold: float = Field(default=0.45, ge=0.0, le=1.0, description="NMS IoU threshold")
    target_classes: list[int] = Field(
        default_factory=lambda: [0], description="Target COCO class IDs (0=person)"
    )
    input_size: int = Field(default=640, gt=0, description="Model input image dimension")
    device: str = Field(default="cpu", description="Compute device ('cpu', 'cuda', 'cuda:0')")


class TrackerConfig(BaseModel):
    """Configuration for ByteTrack tracker."""

    track_thresh: float = Field(
        default=0.25, ge=0.0, le=1.0, description="Detection threshold for tracking"
    )
    match_thresh: float = Field(
        default=0.8, ge=0.0, le=1.0, description="Matching threshold for tracking"
    )
    track_buffer: int = Field(default=30, gt=0, description="Frames to keep lost tracks alive")


class LineCounterConfig(BaseModel):
    """Configuration for bidirectional line crossing analytics."""

    name: str = Field(default="main_line", description="Unique line identifier")
    enabled: bool = Field(default=True, description="Whether line counter analytics is enabled")
    start_point: tuple[int, int] = Field(
        default=(100, 500), description="Starting (x, y) coordinates of the line"
    )
    end_point: tuple[int, int] = Field(
        default=(1800, 500), description="Ending (x, y) coordinates of the line"
    )
    target_classes: list[int] | None = Field(
        default=None, description="Optional class IDs to filter specifically for this line"
    )


class ZoneConfig(BaseModel):
    """Configuration for a single polygon zone."""

    name: str = Field(description="Unique human-readable zone identifier")
    polygon: list[tuple[int, int]] = Field(
        description="List of (x, y) vertices defining the zone polygon"
    )
    alert_cooldown_sec: float = Field(
        default=5.0, ge=0.0, description="Cooldown between repeated alerts for an ID"
    )
    min_dwell_time_sec: float = Field(
        default=2.0, ge=0.0, description="Minimum dwell duration to trigger an alert"
    )


class HeatmapConfig(BaseModel):
    """Configuration for spatial foot-traffic density heatmap."""

    enabled: bool = Field(default=False, description="Whether heatmap accumulation is enabled")
    decay: float = Field(
        default=0.995, ge=0.0, le=1.0, description="Temporal decay multiplier applied per frame"
    )
    kernel_size: int = Field(
        default=31, ge=3, description="Gaussian blur kernel size (must be odd)"
    )
    sigma: float = Field(default=15.0, gt=0.0, description="Gaussian blur standard deviation")
    alpha: float = Field(
        default=0.45,
        ge=0.0,
        le=1.0,
        description="Heatmap overlay opacity when rendering onto frames",
    )
    colormap: str = Field(
        default="jet", description="OpenCV colormap name ('jet', 'inferno', 'turbo', 'viridis')"
    )


class WebhookConfig(BaseModel):
    """Configuration for automated webhook event dispatching."""

    enabled: bool = Field(default=False, description="Enable webhook notification dispatching")
    url: str = Field(
        default="http://localhost:9000/webhook", description="Target webhook HTTP POST URL"
    )
    events: list[str] = Field(
        default_factory=lambda: [
            "line_crossed_in",
            "line_crossed_out",
            "zone_intrusion",
        ],
        description="Event types that trigger a webhook dispatch",
    )
    timeout_sec: float = Field(default=3.0, gt=0.0, description="HTTP request timeout in seconds")
    max_retries: int = Field(default=2, ge=0, description="Maximum retry attempts on network error")
    secret_header: str | None = Field(
        default=None, description="Optional custom header name for authorization"
    )
    secret_token: str | None = Field(
        default=None, description="Optional secret token / bearer token"
    )


class AnalyticsConfig(BaseModel):
    """Configuration for pipeline spatial and temporal analytics."""

    line_counter: LineCounterConfig = Field(default_factory=LineCounterConfig)
    lines: list[LineCounterConfig] = Field(default_factory=list)
    zones: list[ZoneConfig] = Field(default_factory=list)
    heatmap: HeatmapConfig = Field(default_factory=HeatmapConfig)
    webhook: WebhookConfig = Field(default_factory=WebhookConfig)


class APIConfig(BaseModel):
    """Configuration for the FastAPI streaming service."""

    host: str = Field(default="0.0.0.0", description="Bind host for web server")
    port: int = Field(default=8000, gt=0, le=65535, description="Port for web server")
    stream_fps: int = Field(default=25, gt=0, description="Max streaming frame rate")


class PipelineConfig(BaseModel):
    """Root configuration holding all pipeline subsystems."""

    source: SourceConfig = Field(default_factory=SourceConfig)
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    tracker: TrackerConfig = Field(default_factory=TrackerConfig)
    analytics: AnalyticsConfig = Field(default_factory=AnalyticsConfig)
    api: APIConfig = Field(default_factory=APIConfig)


def load_config(config_path: str | Path | None = None) -> PipelineConfig:
    """Load and validate pipeline configuration from a YAML file.

    Args:
        config_path: Path to the YAML file. If None, defaults to `configs/default.yaml`.

    Returns:
        Validated PipelineConfig instance.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If the config cannot be parsed or validated.
    """
    config_path = Path("configs/default.yaml") if config_path is None else Path(config_path)

    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, encoding="utf-8") as f:
        data: Any = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError(
            f"Configuration root in {config_path} must be a dictionary, got {type(data).__name__}"
        )

    return PipelineConfig.model_validate(data)
