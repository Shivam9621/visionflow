"""Visual annotations and HUD telemetry rendering."""

from __future__ import annotations

import cv2
import numpy as np
import supervision as sv


class Visualizer:
    """Handles rendering bounding boxes, labels, and telemetry HUD on video frames."""

    def __init__(
        self,
        box_thickness: int = 2,
        text_scale: float = 0.5,
        text_thickness: int = 1,
    ) -> None:
        """Initialize the annotators."""
        self.box_annotator = sv.BoxAnnotator(
            thickness=box_thickness,
            color=sv.ColorPalette.DEFAULT,
        )
        self.label_annotator = sv.LabelAnnotator(
            text_scale=text_scale,
            text_thickness=text_thickness,
            text_position=sv.Position.TOP_LEFT,
        )

    def annotate(
        self,
        frame: np.ndarray,
        detections: sv.Detections,
        labels: list[str] | None = None,
    ) -> np.ndarray:
        """Annotate bounding boxes and labels onto a copy of the frame.

        Args:
            frame: uint8 BGR image array.
            detections: supervision.Detections object.
            labels: Optional custom label strings. If None, builds default labels.

        Returns:
            Annotated BGR image array.
        """
        annotated = frame.copy()

        if len(detections) == 0:
            return annotated

        # Generate default labels if not provided
        if labels is None:
            labels = []
            for idx in range(len(detections)):
                class_name = (
                    detections.data["class_name"][idx]
                    if "class_name" in detections.data and len(detections.data["class_name"]) > idx
                    else str(detections.class_id[idx] if detections.class_id is not None else "")
                )
                conf = detections.confidence[idx] if detections.confidence is not None else 0.0

                track_id = detections.tracker_id[idx] if detections.tracker_id is not None else None

                if track_id is not None:
                    labels.append(f"#{track_id} {class_name} {conf:.2f}")
                else:
                    labels.append(f"{class_name} {conf:.2f}")

        annotated = self.box_annotator.annotate(scene=annotated, detections=detections)
        annotated = self.label_annotator.annotate(
            scene=annotated,
            detections=detections,
            labels=labels,
        )
        return annotated

    @staticmethod
    def draw_hud(
        frame: np.ndarray,
        fps: float,
        latency_ms: float | None = None,
        counts: dict[str, int] | None = None,
        active_tracks: int | None = None,
    ) -> np.ndarray:
        """Draw an informational HUD banner onto the top-left of the frame.

        Args:
            frame: uint8 BGR image array.
            fps: Current processed frames per second.
            latency_ms: Inference/pipeline latency in milliseconds.
            counts: Optional dictionary of count metrics (e.g. {'in': 5, 'out': 3}).
            active_tracks: Optional number of currently active tracked objects.

        Returns:
            Frame with HUD drawn.
        """
        hud_lines = [f"FPS: {fps:.1f}"]
        if latency_ms is not None:
            hud_lines.append(f"Latency: {latency_ms:.1f}ms")
        if active_tracks is not None:
            hud_lines.append(f"Tracks: {active_tracks}")
        if counts:
            count_str = " | ".join(f"{k.upper()}: {v}" for k, v in counts.items())
            hud_lines.append(count_str)

        text = "  |  ".join(hud_lines)
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.55
        thickness = 1
        (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)

        # Draw semi-transparent background rectangle
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (8, 8),
            (text_w + 24, text_h + 20),
            (20, 20, 20),
            -1,
        )
        alpha = 0.75
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        # Draw white text
        cv2.putText(
            frame,
            text,
            (16, text_h + 14),
            font,
            scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )
        return frame
