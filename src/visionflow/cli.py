"""Command Line Interface for VisionFlow using argparse."""

from __future__ import annotations

import argparse
import contextlib
import logging
import os
import sys
from pathlib import Path

import cv2

from visionflow.config import PipelineConfig, load_config
from visionflow.io.sink import VideoSink
from visionflow.io.source import VideoSource
from visionflow.pipeline import AnalyticsPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("visionflow.cli")


def run_pipeline(args: argparse.Namespace) -> int:
    """Execute the analytics pipeline on the specified source."""
    config_path = Path(args.config) if args.config else Path("configs/default.yaml")
    config: PipelineConfig = load_config(config_path)

    # CLI overrides
    if args.source:
        config.source.path = args.source
    if args.device:
        config.detector.device = args.device
    if args.conf is not None:
        config.detector.confidence_threshold = args.conf
    if getattr(args, "heatmap", False):
        config.analytics.heatmap.enabled = True

    logger.info("Initializing VideoSource from: %s", config.source.path)
    source = VideoSource(
        source=config.source.path,
        source_type=config.source.type,
        queue_size=config.source.queue_size,
        reconnect_interval_sec=config.source.reconnect_interval_sec,
        max_reconnect_attempts=config.source.max_reconnect_attempts,
    )

    logger.info("Initializing AnalyticsPipeline...")
    event_log = args.event_log if args.event_log else "logs/events.jsonl"
    pipeline = AnalyticsPipeline(
        config=config,
        event_log_path=event_log,
        enable_trails=not args.no_trails,
    )

    sink: VideoSink | None = None
    if args.save:
        save_path = Path(args.save)
        logger.info("Saving output video to: %s", save_path)
        sink = VideoSink(
            output_path=save_path,
            fps=source.fps if source.fps > 0 else 30.0,
            width=source.width if source.width > 0 else 640,
            height=source.height if source.height > 0 else 480,
        )

    logger.info("Starting processing loop. Press 'q' or 'ESC' in display window to exit.")
    frame_count = 0

    try:
        with source:
            for frame_idx, frame in source:
                annotated, metrics, _events = pipeline.process_frame(
                    frame=frame,
                    frame_idx=frame_idx,
                )
                frame_count += 1

                if sink is not None:
                    sink.write(annotated)

                if args.show:
                    cv2.imshow("VisionFlow Stream", annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):  # 'q' or ESC
                        logger.info("Exit requested by user keypress.")
                        break

                if frame_count % 30 == 0:
                    logger.info(
                        "Frame %d | FPS: %.1f | Latency: %.1fms (det: %.1f, trk: %.1f) | IN: %d, OUT: %d | Tracks: %d",
                        frame_count,
                        metrics.fps,
                        metrics.timings.total_ms,
                        metrics.timings.detect_ms,
                        metrics.timings.track_ms,
                        metrics.in_count,
                        metrics.out_count,
                        metrics.active_tracks,
                    )

    except KeyboardInterrupt:
        logger.info("Pipeline interrupted by user.")
    finally:
        if sink is not None:
            sink.release()
            logger.info("Saved annotated video to: %s", args.save)
        if args.show:
            cv2.destroyAllWindows()

    logger.info("Completed processing %d frames.", frame_count)
    return 0


def run_server(args: argparse.Namespace) -> int:
    """Start the FastAPI web streaming service with Uvicorn."""
    import uvicorn

    config_path = Path(args.config) if args.config else Path("configs/default.yaml")
    config = load_config(config_path)

    if args.host:
        config.api.host = args.host
    elif "HOST" in os.environ:
        config.api.host = os.environ["HOST"]

    if args.port:
        config.api.port = args.port
    elif "PORT" in os.environ:
        with contextlib.suppress(ValueError):
            config.api.port = int(os.environ["PORT"])

    if args.source:
        config.source.path = args.source
    if getattr(args, "heatmap", False):
        config.analytics.heatmap.enabled = True

    logger.info("Starting VisionFlow API server on %s:%d", config.api.host, config.api.port)
    from visionflow.api.app import create_app

    server_app = create_app(config=config)
    uvicorn.run(server_app, host=config.api.host, port=config.api.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Main CLI entrypoint."""
    parser = argparse.ArgumentParser(
        prog="visionflow",
        description="VisionFlow: Real-time video analytics pipeline",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # `serve` command
    serve_parser = subparsers.add_parser("serve", help="Start the FastAPI streaming web server")
    serve_parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to pipeline configuration YAML",
    )
    serve_parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Input video source override",
    )
    serve_parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Host address override (default from config: 0.0.0.0)",
    )
    serve_parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Port number override (default from config: 8000)",
    )
    serve_parser.add_argument(
        "--heatmap",
        action="store_true",
        help="Enable real-time foot-traffic density heatmap overlay",
    )

    # `run` command
    run_parser = subparsers.add_parser("run", help="Run the video analytics pipeline")
    run_parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Input video source (file path, webcam index, or RTSP URL)",
    )
    run_parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to pipeline configuration YAML",
    )
    run_parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Output path to save the annotated video (e.g. out.mp4)",
    )
    run_parser.add_argument(
        "--event-log",
        type=str,
        default="logs/events.jsonl",
        help="Path to write JSONL analytics events",
    )
    run_parser.add_argument(
        "--show",
        action="store_true",
        help="Display the annotated stream in a local GUI window",
    )
    run_parser.add_argument(
        "--no-trails",
        action="store_true",
        help="Disable motion trail drawing behind tracked objects",
    )
    run_parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Compute device override (e.g. 'cpu', 'cuda')",
    )
    run_parser.add_argument(
        "--conf",
        type=float,
        default=None,
        help="Confidence threshold override",
    )
    run_parser.add_argument(
        "--heatmap",
        action="store_true",
        help="Enable real-time foot-traffic density heatmap overlay",
    )

    args = parser.parse_args(argv)

    if args.command == "run":
        return run_pipeline(args)
    elif args.command == "serve":
        return run_server(args)

    return 0


if __name__ == "__main__":
    sys.exit(main())
