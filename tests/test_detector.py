"""Tests for YOLO detector backend."""

import numpy as np
import supervision as sv

from visionflow.config import DetectorConfig
from visionflow.detect.yolo_torch import YOLOTorchDetector


def test_yolo_torch_detector_init() -> None:
    """Verify YOLOTorchDetector initializes and loads class names."""
    config = DetectorConfig(
        backend="yolo_torch",
        model_path="yolo11n.pt",
        confidence_threshold=0.35,
        iou_threshold=0.45,
        target_classes=[0],
        device="cpu",
    )
    detector = YOLOTorchDetector(config)
    assert 0 in detector.class_names
    assert detector.class_names[0] == "person"


def test_yolo_torch_detector_detect_blank_frame() -> None:
    """Verify inference on a blank frame returns sv.Detections without crashing."""
    config = DetectorConfig(
        backend="yolo_torch",
        model_path="yolo11n.pt",
        confidence_threshold=0.5,
        target_classes=[0],
        device="cpu",
    )
    detector = YOLOTorchDetector(config)

    blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    detections = detector.detect(blank_frame)

    assert isinstance(detections, sv.Detections)
    assert len(detections) == 0


def test_yolo_onnx_detector_init_and_blank_frame() -> None:
    """Verify YOLOONNXDetector initializes, runs inference, and handles blank frames."""
    from visionflow.detect.yolo_onnx import YOLOONNXDetector

    config = DetectorConfig(
        backend="yolo_onnx",
        model_path="yolo11n.onnx",
        confidence_threshold=0.35,
        iou_threshold=0.45,
        target_classes=[0],
        device="cpu",
    )
    detector = YOLOONNXDetector(config)
    assert 0 in detector.class_names
    assert detector.class_names[0] == "person"

    blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    dets = detector.detect(blank_frame)
    assert isinstance(dets, sv.Detections)
    assert len(dets) == 0
