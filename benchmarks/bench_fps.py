"""Comprehensive benchmarking suite for FPS and per-stage latency profiling."""

from __future__ import annotations

import argparse
import csv
import logging
import platform
import subprocess
import time
from pathlib import Path

import cv2
import psutil

from visionflow.analytics.line_counter import LineCounterAnalytics
from visionflow.analytics.zones import ZoneAnalyticsManager
from visionflow.config import DetectorConfig, LineCounterConfig, TrackerConfig, ZoneConfig
from visionflow.detect.base import BaseDetector
from visionflow.detect.yolo_onnx import YOLOONNXDetector
from visionflow.detect.yolo_torch import YOLOTorchDetector
from visionflow.track.tracker import ByteTrackTracker
from visionflow.viz import Visualizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("bench_fps")


def get_hardware_info() -> dict[str, str]:
    """Retrieve detailed host hardware and runtime environment specs."""
    cpu_name = platform.processor()
    if platform.system() == "Windows":
        try:
            cmd = "Get-CimInstance Win32_Processor | Select-Object -ExpandProperty Name"
            res = subprocess.run(
                ["powershell", "-Command", cmd], capture_output=True, text=True, check=False
            )
            if res.returncode == 0 and res.stdout.strip():
                cpu_name = res.stdout.strip()
        except Exception:
            pass

    gpu_name = "N/A (CPU execution)"
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            gpu_name = res.stdout.strip().splitlines()[0]
    except Exception:
        pass

    ram_gb = round(psutil.virtual_memory().total / (1024**3), 2)

    return {
        "os": platform.platform(),
        "cpu": cpu_name,
        "ram_gb": str(ram_gb),
        "gpu": gpu_name,
        "python": platform.python_version(),
    }


def benchmark_configuration(
    backend: str,
    imgsz: int,
    frame_skip: int,
    source_path: str | Path,
    num_frames: int = 60,
) -> dict[str, float | str | int]:
    """Benchmark a single pipeline configuration over a fixed frame window."""
    # Ensure ONNX model exists if testing ONNX backend
    model_path = "yolo11n.pt" if backend == "yolo_torch" else "yolo11n.onnx"
    if backend == "yolo_onnx" and not Path(model_path).is_file():
        from scripts.export_onnx import export_model

        export_model("yolo11n.pt", imgsz=imgsz, dynamic=False)

    det_cfg = DetectorConfig(
        backend=backend,  # type: ignore[arg-type]
        model_path=model_path,
        input_size=imgsz,
        confidence_threshold=0.35,
        target_classes=[0],
        device="cpu",
    )

    detector: BaseDetector = (
        YOLOTorchDetector(det_cfg) if backend == "yolo_torch" else YOLOONNXDetector(det_cfg)
    )

    tracker = ByteTrackTracker(TrackerConfig(track_thresh=0.25, match_thresh=0.8, track_buffer=30))
    line_counter = LineCounterAnalytics(
        LineCounterConfig(enabled=True, start_point=(50, 240), end_point=(550, 240))
    )
    zone_mgr = ZoneAnalyticsManager(
        [ZoneConfig(name="bench_zone", polygon=[(100, 100), (400, 100), (400, 400), (100, 400)])]
    )
    visualizer = Visualizer(enable_trails=True)

    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {source_path}")

    # Warmup
    for _ in range(5):
        ret, frame = cap.read()
        if not ret or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = cap.read()
        dets = detector.detect(frame)
        _ = tracker.update(dets)

    t_decode_list: list[float] = []
    t_detect_list: list[float] = []
    t_track_list: list[float] = []
    t_analytics_list: list[float] = []
    t_viz_list: list[float] = []
    t_total_list: list[float] = []

    last_tracked = None
    frame_idx = 0

    while frame_idx < num_frames:
        t_frame_start = time.perf_counter()

        # 1. Decode
        t0 = time.perf_counter()
        ret, frame = cap.read()
        if not ret or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = cap.read()
            if not ret:
                break
        t_decode_list.append((time.perf_counter() - t0) * 1000.0)

        # 2. Detect (with frame skipping logic)
        t0 = time.perf_counter()
        if frame_idx % frame_skip == 0:
            dets = detector.detect(frame)
            t_detect = (time.perf_counter() - t0) * 1000.0
            # 3. Track
            t0 = time.perf_counter()
            tracked = tracker.update(dets)
            t_track = (time.perf_counter() - t0) * 1000.0
            last_tracked = tracked
        else:
            t_detect = 0.0
            t_track = 0.0
            tracked = (
                last_tracked if last_tracked is not None else tracker.update(detector.detect(frame))
            )

        t_detect_list.append(t_detect)
        t_track_list.append(t_track)

        # 4. Analytics
        t0 = time.perf_counter()
        sim_time = frame_idx / 30.0
        line_counter.update(tracked, frame_idx, sim_time)
        zone_mgr.update(tracked, frame_idx, sim_time)
        t_analytics_list.append((time.perf_counter() - t0) * 1000.0)

        # 5. Visualizer HUD
        t0 = time.perf_counter()
        annotated = visualizer.annotate(frame, tracked)
        annotated = line_counter.annotate(annotated)
        annotated = zone_mgr.annotate(annotated)
        annotated = visualizer.draw_hud(
            annotated, fps=30.0, latency_ms=sum(t_total_list[-1:]) if t_total_list else 0.0
        )
        t_viz_list.append((time.perf_counter() - t0) * 1000.0)

        t_total_list.append((time.perf_counter() - t_frame_start) * 1000.0)
        frame_idx += 1

    cap.release()

    mean_total = float(sum(t_total_list) / max(1, len(t_total_list)))
    fps = 1000.0 / max(1e-4, mean_total)

    return {
        "backend": backend,
        "input_size": imgsz,
        "frame_skip": frame_skip,
        "fps": round(fps, 2),
        "decode_ms": round(sum(t_decode_list) / len(t_decode_list), 2),
        "detect_ms": round(sum(t_detect_list) / len(t_detect_list), 2),
        "track_ms": round(sum(t_track_list) / len(t_track_list), 2),
        "analytics_ms": round(sum(t_analytics_list) / len(t_analytics_list), 2),
        "viz_ms": round(sum(t_viz_list) / len(t_viz_list), 2),
        "total_latency_ms": round(mean_total, 2),
    }


def run_benchmarks(
    source_path: str | Path,
    output_csv: str | Path = "benchmarks/fps_results.csv",
    frames: int = 50,
) -> list[dict[str, float | str | int]]:
    """Run full benchmark grid over backends, resolutions, and frame skipping."""
    backends = ["yolo_torch", "yolo_onnx"]
    input_sizes = [320, 480, 640]
    frame_skips = [1, 2]

    results: list[dict[str, float | str | int]] = []
    logger.info("Starting benchmark suite (%d frames per run)...", frames)

    for backend in backends:
        for imgsz in input_sizes:
            for skip in frame_skips:
                logger.info("Benchmarking backend=%s, imgsz=%d, skip=%d...", backend, imgsz, skip)
                try:
                    res = benchmark_configuration(
                        backend=backend,
                        imgsz=imgsz,
                        frame_skip=skip,
                        source_path=source_path,
                        num_frames=frames,
                    )
                    results.append(res)
                    logger.info(
                        "--> FPS: %.2f | Latency: %.2f ms", res["fps"], res["total_latency_ms"]
                    )
                except Exception as e:
                    logger.error("Failed on %s-%d-skip%d: %s", backend, imgsz, skip, e)

    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "backend",
        "input_size",
        "frame_skip",
        "fps",
        "total_latency_ms",
        "decode_ms",
        "detect_ms",
        "track_ms",
        "analytics_ms",
        "viz_ms",
    ]
    with open(output_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    logger.info("Saved benchmark CSV to: %s", output_csv)
    return results


def print_markdown_table(results: list[dict[str, float | str | int]], hw: dict[str, str]) -> str:
    """Format benchmark results into a clean markdown table."""
    md = []
    md.append("### Hardware & Environment Specifications")
    md.append(f"- **CPU:** {hw['cpu']}")
    md.append(f"- **RAM:** {hw['ram_gb']} GB")
    md.append(f"- **GPU:** {hw['gpu']}")
    md.append(f"- **OS:** {hw['os']}")
    md.append(f"- **Python:** {hw['python']}\n")

    md.append("### Pipeline FPS & Per-Stage Latency Benchmarks")
    md.append(
        "| Backend | Input Size | Frame Skip | FPS | Total Latency (ms) | Decode (ms) | Detect (ms) | Track (ms) | Analytics (ms) | Viz (ms) |"
    )
    md.append("|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")

    for r in results:
        md.append(
            f"| `{r['backend']}` | {r['input_size']}px | {r['frame_skip']} | "
            f"**{r['fps']}** | {r['total_latency_ms']} | {r['decode_ms']} | "
            f"{r['detect_ms']} | {r['track_ms']} | {r['analytics_ms']} | {r['viz_ms']} |"
        )

    table_str = "\n".join(md)
    print("\n" + table_str + "\n")
    return table_str


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for benchmark runner."""
    parser = argparse.ArgumentParser(description="VisionFlow FPS and stage latency benchmark suite")
    parser.add_argument(
        "--source", type=str, default="data/walking_targets.mp4", help="Input video source"
    )
    parser.add_argument("--frames", type=int, default=40, help="Frames per benchmark config")
    parser.add_argument(
        "--output-csv",
        type=str,
        default="benchmarks/fps_results.csv",
        help="CSV output destination",
    )

    args = parser.parse_args(argv)

    hw = get_hardware_info()
    results = run_benchmarks(
        source_path=args.source, output_csv=args.output_csv, frames=args.frames
    )
    print_markdown_table(results, hw)
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
