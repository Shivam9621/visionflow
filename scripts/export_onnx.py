"""Export PyTorch YOLO weights to optimized ONNX models."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from ultralytics import YOLO

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("export_onnx")


def export_model(
    model_path: str | Path,
    imgsz: int = 640,
    dynamic: bool = False,
    simplify: bool = True,
    half: bool = False,
) -> Path:
    """Export YOLO PyTorch checkpoint to ONNX format.

    Args:
        model_path: Path to .pt model weights.
        imgsz: Target square input dimension.
        dynamic: Whether to enable dynamic batch and image axes.
        simplify: Whether to apply onnxslim graph optimization.
        half: Whether to export FP16 half precision.

    Returns:
        Path to exported .onnx model.
    """
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    logger.info("Loading PyTorch model from: %s", model_path)
    model = YOLO(str(model_path))

    logger.info(
        "Exporting to ONNX (imgsz=%d, dynamic=%s, simplify=%s, half=%s)...",
        imgsz,
        dynamic,
        simplify,
        half,
    )
    exported_file = model.export(
        format="onnx",
        imgsz=imgsz,
        dynamic=dynamic,
        simplify=simplify,
        half=half,
    )

    exported_path = Path(exported_file)
    logger.info(
        "Export successful: %s (%.2f MB)",
        exported_path,
        exported_path.stat().st_size / (1024 * 1024),
    )
    return exported_path


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ONNX model exporter."""
    parser = argparse.ArgumentParser(description="Export YOLO model weights to ONNX")
    parser.add_argument(
        "--model",
        type=str,
        default="yolo11n.pt",
        help="Path to YOLO weights (.pt file)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Input dimension (default: 640)",
    )
    parser.add_argument(
        "--dynamic",
        action="store_true",
        help="Enable dynamic batch and spatial dimensions",
    )
    parser.add_argument(
        "--half",
        action="store_true",
        help="Export FP16 half-precision weights (GPU only)",
    )

    args = parser.parse_args(argv)

    try:
        export_model(
            model_path=args.model,
            imgsz=args.imgsz,
            dynamic=args.dynamic,
            simplify=True,
            half=args.half,
        )
        return 0
    except Exception as e:
        logger.error("Export failed: %s", e, exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
