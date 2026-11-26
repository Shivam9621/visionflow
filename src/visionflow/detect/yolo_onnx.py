"""ONNX Runtime backend for YOLO object detection."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import supervision as sv

from visionflow.config import DetectorConfig
from visionflow.detect.base import BaseDetector

logger = logging.getLogger(__name__)

# Standard COCO 80 class list
COCO_CLASSES: list[str] = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
]


class YOLOONNXDetector(BaseDetector):
    """Object detector powered by ONNX Runtime with CPU and CUDA acceleration support."""

    def __init__(self, config: DetectorConfig) -> None:
        """Initialize the ONNX Runtime YOLO detector.

        Args:
            config: DetectorConfig specifying model_path, confidence, and IoU thresholds.
        """
        self.config = config
        model_path = Path(config.model_path)
        if not model_path.is_file():
            # If default .pt is passed, try .onnx equivalent
            candidate = model_path.with_suffix(".onnx")
            if candidate.is_file():
                model_path = candidate
            else:
                raise FileNotFoundError(f"ONNX model file not found: {model_path}")

        # Choose execution providers
        available_providers = ort.get_available_providers()
        requested_providers: list[str] = []

        if "cuda" in config.device.lower() and "CUDAExecutionProvider" in available_providers:
            requested_providers.append("CUDAExecutionProvider")
        requested_providers.append("CPUExecutionProvider")

        logger.info(
            "Loading ONNX model from %s with providers: %s",
            model_path,
            requested_providers,
        )

        session_options = ort.SessionOptions()
        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=session_options,
            providers=requested_providers,
        )

        # Retrieve model IO signatures
        inputs = self.session.get_inputs()
        self.input_name = inputs[0].name
        self.input_shape = inputs[0].shape  # e.g. [1, 3, 640, 640]
        self.expected_h = (
            self.input_shape[2] if isinstance(self.input_shape[2], int) else config.input_size
        )
        self.expected_w = (
            self.input_shape[3] if isinstance(self.input_shape[3], int) else config.input_size
        )

        outputs = self.session.get_outputs()
        self.output_name = outputs[0].name

        self._class_names = dict(enumerate(COCO_CLASSES))

    @property
    def class_names(self) -> dict[int, str]:
        """Dictionary mapping class IDs to class names."""
        return self._class_names

    def _letterbox(
        self,
        img: np.ndarray,
        new_shape: tuple[int, int],
        color: tuple[int, int, int] = (114, 114, 114),
    ) -> tuple[np.ndarray, float, tuple[float, float]]:
        """Resize image to new_shape with padding to preserve aspect ratio."""
        shape = img.shape[:2]  # current shape [height, width]
        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])

        # Compute padding
        new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
        dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
        dw /= 2.0  # divide padding into 2 sides
        dh /= 2.0

        if shape[::-1] != new_unpad:
            img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
        return img, r, (dw, dh)

    def _preprocess(self, frame: np.ndarray) -> tuple[np.ndarray, float, tuple[float, float]]:
        """Preprocess BGR image into normalized NCHW float32 tensor."""
        padded_img, scale, (pad_w, pad_h) = self._letterbox(
            frame, (self.expected_h, self.expected_w)
        )
        # BGR to RGB, normalize [0, 1], transpose HWC to CHW
        rgb = cv2.cvtColor(padded_img, cv2.COLOR_BGR2RGB)
        tensor = rgb.transpose((2, 0, 1)).astype(np.float32) / 255.0
        tensor = np.expand_dims(tensor, axis=0)  # Add batch dimension -> (1, 3, H, W)
        return tensor, scale, (pad_w, pad_h)

    def _postprocess(
        self,
        output: np.ndarray,
        scale: float,
        pad: tuple[float, float],
        orig_shape: tuple[int, int],
    ) -> sv.Detections:
        """Decode raw ONNX tensor output into filtered supervision.Detections."""
        # Output shape is (1, 84, 8400) -> transpose to (8400, 84)
        preds = np.squeeze(output, axis=0).T  # (8400, 84)

        boxes_cxcywh = preds[:, :4]
        class_scores = preds[:, 4:]  # (8400, 80)

        # Get top class and score per box
        class_ids = np.argmax(class_scores, axis=1)
        confidences = np.max(class_scores, axis=1)

        # Filter by confidence threshold
        mask = confidences >= self.config.confidence_threshold

        # Filter by target classes if specified
        if self.config.target_classes:
            target_mask = np.isin(class_ids, self.config.target_classes)
            mask = mask & target_mask

        boxes_cxcywh = boxes_cxcywh[mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]

        if len(confidences) == 0:
            return sv.Detections.empty()

        # Convert [cx, cy, w, h] to [x1, y1, x2, y2]
        cx, cy = boxes_cxcywh[:, 0], boxes_cxcywh[:, 1]
        w, h = boxes_cxcywh[:, 2], boxes_cxcywh[:, 3]
        x1 = cx - w / 2.0
        y1 = cy - h / 2.0
        x2 = cx + w / 2.0
        y2 = cy + h / 2.0

        # Un-pad and un-scale coordinates back to original frame space
        pad_w, pad_h = pad
        x1 = (x1 - pad_w) / scale
        y1 = (y1 - pad_h) / scale
        x2 = (x2 - pad_w) / scale
        y2 = (y2 - pad_h) / scale

        # Clip boxes to original frame dimensions
        orig_h, orig_w = orig_shape
        x1 = np.clip(x1, 0, orig_w)
        y1 = np.clip(y1, 0, orig_h)
        x2 = np.clip(x2, 0, orig_w)
        y2 = np.clip(y2, 0, orig_h)

        xyxy = np.stack([x1, y1, x2, y2], axis=1)

        # Non-Maximum Suppression (NMS)
        # cv2.dnn.NMSBoxes expects boxes as [x, y, w, h] integers or floats
        nms_boxes = [
            [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in xyxy
        ]
        nms_scores = [float(c) for c in confidences]

        indices = cv2.dnn.NMSBoxes(
            bboxes=nms_boxes,
            scores=nms_scores,
            score_threshold=self.config.confidence_threshold,
            nms_threshold=self.config.iou_threshold,
        )

        if len(indices) == 0:
            return sv.Detections.empty()

        indices = np.array(indices).flatten()

        filtered_xyxy = xyxy[indices]
        filtered_conf = confidences[indices]
        filtered_classes = class_ids[indices]

        class_names = [self._class_names.get(int(cid), str(cid)) for cid in filtered_classes]

        data: dict[str, Any] = {"class_name": np.array(class_names)}

        return sv.Detections(
            xyxy=filtered_xyxy,
            confidence=filtered_conf,
            class_id=filtered_classes,
            data=data,
        )

    def detect(self, frame: np.ndarray) -> sv.Detections:
        """Run object detection inference via ONNX Runtime on a video frame.

        Args:
            frame: uint8 BGR image array.

        Returns:
            supervision.Detections with bounding boxes, scores, and class labels.
        """
        tensor, scale, pad = self._preprocess(frame)
        outputs = self.session.run([self.output_name], {self.input_name: tensor})
        return self._postprocess(
            output=outputs[0],
            scale=scale,
            pad=pad,
            orig_shape=frame.shape[:2],
        )
