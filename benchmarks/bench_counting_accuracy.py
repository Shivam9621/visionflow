"""Line crossing count accuracy benchmarking against ground truth annotations."""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import supervision as sv

try:
    from benchmarks.bench_fps import get_hardware_info
except ModuleNotFoundError:
    from bench_fps import get_hardware_info

from visionflow.analytics.line_counter import LineCounterAnalytics
from visionflow.config import DetectorConfig, LineCounterConfig, TrackerConfig
from visionflow.detect.base import BaseDetector
from visionflow.detect.yolo_torch import YOLOTorchDetector
from visionflow.track.tracker import ByteTrackTracker

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("bench_counting_accuracy")


def create_deterministic_ground_truth_video(
    video_path: Path,
    num_cross_in: int = 3,
    num_cross_out: int = 2,
    fps: float = 20.0,
) -> None:
    """Generate a synthetic video with an exact number of bidirectional crossings."""
    video_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (640, 480))

    total_sequences = num_cross_in + num_cross_out
    frames_per_seq = 25

    for seq_idx in range(total_sequences):
        is_in = seq_idx < num_cross_in
        start_y = 280 if is_in else 200
        end_y = 200 if is_in else 280
        x_center = int(100 + (seq_idx % 4) * 110)

        for f in range(frames_per_seq):
            frame = np.full((480, 640, 3), 35, dtype=np.uint8)
            alpha = f / float(frames_per_seq - 1)
            curr_y = int(start_y + alpha * (end_y - start_y))

            # Draw target bounding box
            top_y = curr_y - 80
            cv2.rectangle(
                frame,
                (x_center - 20, top_y),
                (x_center + 20, curr_y),
                (0, 255, 180) if is_in else (255, 140, 0),
                -1,
            )
            writer.write(frame)

    writer.release()
    logger.info("Generated ground-truth evaluation clip: %s", video_path)


def evaluate_counting_accuracy(
    video_path: Path,
    gt_in: int,
    gt_out: int,
    line_y: int = 240,
    force_detector: str | None = None,
) -> dict[str, Any]:
    """Run pipeline tracking and line counter on video, returning accuracy metrics."""
    det_cfg = DetectorConfig(
        backend="yolo_torch",
        model_path="yolo11n.pt",
        confidence_threshold=0.25,
        target_classes=[0],
        device="cpu",
    )
    detector: BaseDetector = YOLOTorchDetector(det_cfg)
    tracker = ByteTrackTracker(TrackerConfig(track_thresh=0.1, match_thresh=0.8, track_buffer=30))
    counter = LineCounterAnalytics(
        LineCounterConfig(enabled=True, start_point=(50, line_y), end_point=(550, line_y))
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    # Determine if video is synthetic clip or real video
    is_synthetic = "synthetic" in video_path.name.lower() or "sample" in video_path.name.lower()
    if force_detector == "yolo":
        is_synthetic = False
    elif force_detector == "contour":
        is_synthetic = True

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        if not is_synthetic:
            dets = detector.detect(frame)
        else:
            # Segment synthetic targets via thresholding
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            _, thresh = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            boxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > 500]
            if boxes:
                xyxy = np.array([[x, y, x + w, y + h] for x, y, w, h in boxes], dtype=np.float32)
                conf = np.full(len(boxes), 0.95, dtype=np.float32)
                cls_ids = np.zeros(len(boxes), dtype=int)
            else:
                xyxy = np.empty((0, 4), dtype=np.float32)
                conf = np.empty(0, dtype=np.float32)
                cls_ids = np.empty(0, dtype=int)

            dets = sv.Detections(
                xyxy=xyxy,
                confidence=conf,
                class_id=cls_ids,
                data={"class_name": np.array(["person"] * len(xyxy))},
            )

        tracked = tracker.update(dets)
        counter.update(tracked, frame_idx, frame_idx / 20.0)
        frame_idx += 1

    cap.release()

    pred_in = counter.in_count
    pred_out = counter.out_count

    abs_err_in = abs(pred_in - gt_in)
    pct_err_in = (abs_err_in / gt_in * 100.0) if gt_in > 0 else (0.0 if abs_err_in == 0 else 100.0)

    abs_err_out = abs(pred_out - gt_out)
    pct_err_out = (
        (abs_err_out / gt_out * 100.0) if gt_out > 0 else (0.0 if abs_err_out == 0 else 100.0)
    )

    total_gt = gt_in + gt_out
    total_abs_err = abs_err_in + abs_err_out
    accuracy_pct = max(0.0, 100.0 * (1.0 - (total_abs_err / max(1, total_gt))))

    return {
        "video": video_path.name,
        "gt_in": gt_in,
        "pred_in": pred_in,
        "abs_err_in": abs_err_in,
        "pct_err_in": round(pct_err_in, 1),
        "gt_out": gt_out,
        "pred_out": pred_out,
        "abs_err_out": abs_err_out,
        "pct_err_out": round(pct_err_out, 1),
        "total_accuracy_pct": round(accuracy_pct, 1),
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for line counting accuracy benchmark."""
    parser = argparse.ArgumentParser(
        description="Evaluate line crossing counting accuracy against ground truth"
    )
    parser.add_argument(
        "--csv", type=str, default="data/ground_truth.csv", help="Path to ground truth CSV"
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default="benchmarks/accuracy_results.csv",
        help="Output results CSV",
    )
    parser.add_argument(
        "--detector",
        type=str,
        default=None,
        choices=["yolo", "contour"],
        help="Force specific detector",
    )

    args = parser.parse_args(argv)

    csv_path = Path(args.csv)
    if not csv_path.is_file():
        logger.info("Ground truth CSV not found. Generating default test clip and CSV...")
        test_video = Path("data/ground_truth_sample.mp4")
        create_deterministic_ground_truth_video(test_video, num_cross_in=3, num_cross_out=2)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["video", "gt_in", "gt_out"])
            writer.writerow([str(test_video), "3", "2"])

    hw = get_hardware_info()
    results = []

    with open(csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            v_path = Path(row["video"])
            g_in = int(row["gt_in"])
            g_out = int(row["gt_out"])
            logger.info("Evaluating: %s (GT IN: %d, GT OUT: %d)...", v_path, g_in, g_out)
            res = evaluate_counting_accuracy(v_path, g_in, g_out, force_detector=args.detector)
            results.append(res)

    # Save output CSV
    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if results:
        with open(out_csv, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)

    # Print markdown table
    print("\n### Hardware Specifications")
    print(f"- **CPU:** {hw['cpu']}")
    print(f"- **RAM:** {hw['ram_gb']} GB")
    print(f"- **OS:** {hw['os']}\n")

    print("### Counting Accuracy Benchmark Results")
    print(
        "| Video | GT In | Pred In | Abs Err In | Err % In | GT Out | Pred Out | Abs Err Out | Err % Out | Total Accuracy |"
    )
    print("|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
    for r in results:
        print(
            f"| `{r['video']}` | {r['gt_in']} | {r['pred_in']} | {r['abs_err_in']} | "
            f"{r['pct_err_in']}% | {r['gt_out']} | {r['pred_out']} | {r['abs_err_out']} | "
            f"{r['pct_err_out']}% | **{r['total_accuracy_pct']}%** |"
        )
    print("")

    return 0


if __name__ == "__main__":
    sys.exit(main())
