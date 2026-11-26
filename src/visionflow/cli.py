"""Command Line Interface for VisionFlow using argparse."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import cv2

from visionflow.config import PipelineConfig, load_config
from visionflow.detect.yolo_torch import YOLOTorchDetector
from visionflow.io.sink import VideoSink
from visionflow.io.source import VideoSource
from visionflow.track.tracker import ByteTrackTracker
from visionflow.viz import Visualizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("visionflow.cli")


def run_pipeline(args: argparse.Namespace) -> int:
    """Execute the detection and tracking pipeline on the specified source."""
    config_path = Path(args.config) if args.config else Path("configs/default.yaml")
    config: PipelineConfig = load_config(config_path)

    # CLI overrides
    if args.source:
        config.source.path = args.source
    if args.device:
        config.detector.device = args.device
    if args.conf is not None:
        config.detector.confidence_threshold = args.conf

    logger.info("Initializing VideoSource from: %s", config.source.path)
    source = VideoSource(
        source=config.source.path,
        source_type=config.source.type,
        queue_size=config.source.queue_size,
        reconnect_interval_sec=config.source.reconnect_interval_sec,
        max_reconnect_attempts=config.source.max_reconnect_attempts,
    )

    logger.info("Initializing YOLO detector (model: %s)", config.detector.model_path)
    detector = YOLOTorchDetector(config.detector)

    logger.info(
        "Initializing ByteTrack tracker (buffer: %d, match_thresh: %.2f)",
        config.tracker.track_buffer,
        config.tracker.match_thresh,
    )
    tracker = ByteTrackTracker(config.tracker)
    visualizer = Visualizer(enable_trails=not args.no_trails)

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

    prev_time = time.perf_counter()
    fps = 0.0
    alpha_fps = 0.9  # Exponential smoothing for FPS
    frame_count = 0

    logger.info("Starting processing loop. Press 'q' or 'ESC' in display window to exit.")

    try:
        with source:
            for _frame_idx, frame in source:
                t0 = time.perf_counter()

                # Stage 1: Detection
                detections = detector.detect(frame)

                # Stage 2: Tracking
                tracked = tracker.update(detections)

                # Stage 3: Annotation (boxes, IDs, trails)
                annotated = visualizer.annotate(frame, tracked)

                # Compute latency and FPS
                latency_ms = (time.perf_counter() - t0) * 1000.0
                curr_time = time.perf_counter()
                instant_fps = 1.0 / max(curr_time - prev_time, 1e-6)
                fps = (
                    instant_fps
                    if frame_count == 0
                    else alpha_fps * fps + (1 - alpha_fps) * instant_fps
                )
                prev_time = curr_time
                frame_count += 1

                # Draw telemetry HUD
                annotated = visualizer.draw_hud(
                    annotated,
                    fps=fps,
                    latency_ms=latency_ms,
                    active_tracks=len(tracked),
                )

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
                        "Processed frame %d | FPS: %.1f | Latency: %.1fms | Tracks: %d",
                        frame_count,
                        fps,
                        latency_ms,
                        len(tracked),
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


def main(argv: list[str] | None = None) -> int:
    """Main CLI entrypoint."""
    parser = argparse.ArgumentParser(
        prog="visionflow",
        description="VisionFlow: Real-time video analytics pipeline",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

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

    args = parser.parse_args(argv)

    if args.command == "run":
        return run_pipeline(args)

    return 0


if __name__ == "__main__":
    sys.exit(main())
