# Development Log (`docs/LOG.md`)

This document tracks technical decisions, architecture rationale, experiments, benchmark observations, and failure analyses throughout the development of `visionflow`.

---

## Phase 0: Project Setup & Environment Baseline

- **Date:** 2026-11-26
- **Python Version:** 3.11.x (selected to ensure rock-solid wheel compatibility across PyTorch, OpenCV, ONNX Runtime, and Supervision).
- **Git & Repository Initialization:**
  - Initialized repository at `C:\dev\visionflow`.
  - Configured `.gitignore` to strictly exclude virtual environments, media files (`*.mp4`, `data/`), model weights (`*.pt`, `*.onnx`), cache directories, and temporary test artifacts.
- **Hardware & PyTorch Runtime Decision:**
  - System hardware check: NVIDIA GeForce RTX 3050 Laptop GPU (4GB VRAM) detected (Driver 592.82, CUDA 13.1).
  - PyTorch installation decision: Installed standard PyPI official distribution (`torch==2.15.0+cpu` wheel).
  - Rationale:
    1. Maximizes strict reproducibility between local development, GitHub Actions CI (Ubuntu CPU runner), and multi-stage Docker builds.
    2. Avoids relying on external wheel repositories or non-standard `--index-url` flags in `requirements.txt`.
    3. Lightweight YOLO11n models run at low latency on modern CPUs, establishing an honest, direct baseline against ONNX Runtime CPU before testing hardware-specific acceleration.
- **Tooling & Environment Observations:**
  - Ruff configured for linting and code formatting (`line-length = 100`, `target-version = "py311"`).
  - Pre-commit configured with standard hygiene hooks + ruff.
  - Windows Application Control (`WinError 4551`) observation: When pre-commit isolates environments into `~/.cache/pre-commit`, ephemeral `.exe` wrappers created for secondary python hooks (`check-yaml`, `check-merge-conflict`) trigger Windows AppLocker / WDAC file execution policies. Meanwhile, tools run directly through `.venv\Scripts` (`ruff`, `pytest`) execute without policy friction.
  - Pytest configured with `pythonpath = ["src"]`.
  - GitHub Actions CI workflow added for automated lint and unit test checks on push / PR.

---

## Phase 1: Video I/O and Baseline Detection

- **Date:** 2026-11-26
- **Architecture & Components Implemented:**
  - `visionflow.config`: Pydantic v2 configuration models for `SourceConfig`, `DetectorConfig`, `TrackerConfig`, `AnalyticsConfig`, `APIConfig`, and root `PipelineConfig`. Includes type-safe YAML loader `load_config()`.
  - `visionflow.io.source.VideoSource`: Threaded video reader supporting files, webcams, and RTSP streams.
    - Uses a bounded queue (`queue.Queue(maxsize=queue_size)`).
    - For file inputs: applies backpressure without frame-dropping to guarantee deterministic and complete processing.
    - For live inputs (webcams, RTSP): automatically drops the oldest unconsumed frames when the queue is full, ensuring real-time zero-latency playback.
    - RTSP fault tolerance: incorporates automatic reconnection with configurable retry intervals and backoff when streams disconnect or yield empty frames.
  - `visionflow.io.sink.VideoSink`: Encapsulates `cv2.VideoWriter` for saving annotated MP4 streams (`mp4v` codec with `avc1` fallback), plus `encode_jpeg` for FastAPI MJPEG serving.
  - `visionflow.detect.base.BaseDetector` & `visionflow.detect.yolo_torch.YOLOTorchDetector`:
    - Clean abstract interface decoupling detection engines from the pipeline.
    - Ultralytics PyTorch backend leveraging pretrained `yolo11n.pt` with COCO class filtering (`person` = 0), configurable confidence/IoU thresholds, and output conversion to `supervision.Detections`.
  - `visionflow.viz.Visualizer`: Supervision-powered bounding box and label rendering, combined with a telemetry HUD overlay reporting current smoothed FPS, per-frame inference latency (ms), and active detection counts.
  - `visionflow.cli`: Standard library `argparse` CLI supporting `run` command with `--source`, `--config`, `--show`, `--save`, `--device`, and `--conf` flags.
- **Verification & Tests:**
  - Added unit and integration tests across 4 test modules:
    - `tests/test_config.py`: Default loading, non-existent file checks, and schema validation error handling.
    - `tests/test_source.py`: Synthetic video generation, threaded sequential file reading without dropped frames, `VideoSink` file creation/playback validation, and JPEG compression header check.
    - `tests/test_detector.py`: YOLO model initialization, class mapping verification, and blank frame inference.
    - `tests/test_cli.py`: CLI `--help` parsing and end-to-end `run` on synthetic video fixture producing output video.
  - All 11 unit tests passed.
  - Verified CLI execution on 60-frame sample video: processed 60 frames at ~14.3 FPS on CPU, saving `data/out.mp4` (115 KB).
  - Ruff linter (`ruff check .`) and formatter (`ruff format --check .`) fully passing.

