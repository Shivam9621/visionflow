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

---

## Phase 2: Multi-Object Tracking (ByteTrack)

- **Date:** 2026-11-26
- **Tracker Selection & Architectural Justification:**
  - Evaluated tracker backend options: `supervision.ByteTrack` vs. `ultralytics.trackers.BYTETracker`.
  - *Investigation finding:* In `supervision>=0.30` (installed `0.32.3`), `ByteTrack` has been removed from the core supervision namespace.
  - *Decision:* Wrapped Ultralytics' `BYTETracker` engine directly in [`visionflow.track.tracker.ByteTrackTracker`](file:///C:/dev/visionflow/src/visionflow/track/tracker.py).
  - *Key design advantage:* Rather than calling `model.track(..., persist=True)` directly on the YOLO model (which would lock tracking exclusively to PyTorch and prevent using ONNX Runtime in Phase 5), our `ByteTrackTracker` wraps the tracking algorithm around standard `supervision.Detections`. This completely decouples detection from tracking, ensuring that identical tracking behavior is achieved across both PyTorch and ONNX inference backends.
- **Track Trails & Visualizations:**
  - Integrated `supervision.TraceAnnotator` in `Visualizer` to draw trailing motion paths anchored at `Position.BOTTOM_CENTER` (ground contact point for pedestrians).
  - Assigned unique palette colors per track ID using `ColorLookup.TRACK`.
  - Displayed persistent track IDs on bounding box headers: `#{track_id} {class_name} {conf:.2f}`.
- **Unit Testing & ID Persistence Verification:**
  - Added [`tests/test_tracker.py`](file:///C:/dev/visionflow/tests/test_tracker.py) covering:
    - `test_tracker_empty_detections`: Robustness against zero detections.
    - `test_tracker_id_persistence_single_object`: Verifying that a moving object across 5 sequential frames retains the exact same ID.
    - `test_tracker_distinct_objects_persist`: Verifying that two distinct targets maintain persistent, non-overlapping IDs without ID switches.
    - `test_tracker_metadata_preservation`: Verifying that metadata like `class_name` survives the tracking pipeline.
- **Visual Review & ID Switch Analysis:**
  - Tested on synthetic moving objects across 60 frames.
  - *Observations:* ByteTrack's two-stage association (first matching high-confidence boxes via IoU, then recovering low-confidence occluded boxes) reliably maintains track IDs through linear motion.
  - *Potential failure mode noted for Phase 5 failure analysis:* Prolonged occlusions (> `track_buffer` = 30 frames) or rapid erratic direction reversals can result in a new ID assignment. Tuning `match_thresh` (0.8) and `track_buffer` (30 frames) in `configs/default.yaml` balances occlusion recovery against false association.

---

## Phase 3: Spatial and Temporal Analytics (Line Counter, Zones, Dwell Time)

- **Date:** 2026-11-26
- **Architecture & Modules Implemented:**
  - `visionflow.analytics.events`:
    - Structured, typed `AnalyticsEvent` dataclass recording `type`, `track_id`, `frame_idx`, `timestamp`, `class_name`, `zone`, `dwell_time_sec`, and extensible `extra` metadata.
    - `EventManager`: Ring-buffer for live in-memory querying (`get_recent(limit=N)`) with automatic persistence to disk as newline-delimited JSON (`logs/events.jsonl`).
  - `visionflow.analytics.line_counter.LineCounterAnalytics`:
    - Directional line crossing counter wrapping `supervision.LineZone`.
    - Key technical insight: Anchor selection (`triggering_anchors=(sv.Position.BOTTOM_CENTER,)`) isolates the ground contact / foot position of pedestrian boxes, preventing boundary flutter that occurs when multi-anchors straddle the line.
    - Tracks aggregate `in` and `out` counts as well as per-class breakdowns (`class_counts[class_name]["in"/"out"]`).
    - Emits `line_crossed_in` and `line_crossed_out` events upon verified crossing.
  - `visionflow.analytics.zones.SingleZoneTracker` & `ZoneAnalyticsManager`:
    - Polygon membership tracking using `supervision.PolygonZone` anchored at `Position.BOTTOM_CENTER`.
    - State machine tracking active dwell time (`timestamp - enter_time`).
    - **Alert Cooldown Logic:** When dwell time exceeds `min_dwell_time_sec`, an intrusion alert (`zone_intrusion`) fires. Subsequent alerts for the same track ID are rate-limited by `alert_cooldown_sec` to prevent log saturation.
    - Emits `zone_enter`, `zone_intrusion`, and `zone_exit` (with total dwell time) events.
  - `visionflow.pipeline.AnalyticsPipeline`:
    - Unified pipeline orchestrator coordinating detection -> tracking -> line crossing -> zone intrusion -> visualizer annotations.
    - Profiling instrumentation measuring per-stage latencies: `detect_ms`, `track_ms`, `analytics_ms`, `viz_ms`, and `total_ms`.
  - `scripts/pick_coordinates.py`:
    - Interactive OpenCV mouse callback tool. Allows users to click on video frames to draw lines (2 clicks) or arbitrary polygon vertices, automatically printing ready-to-use YAML snippets for `configs/default.yaml`.
- **Verification & Unit Tests:**
  - Added [`tests/test_analytics.py`](file:///C:/dev/visionflow/tests/test_analytics.py) covering:
    - Event JSON serialization and JSONL file output verification.
    - Synthetic directional line crossing (in/out) with exact coordinate transitions.
    - Polygon zone lifecycle: enter -> dwell threshold trigger -> cooldown suppression -> repeat trigger -> exit with total dwell time.
    - End-to-end `AnalyticsPipeline.process_frame()` execution and metrics generation.
  - All 17 unit tests passing.

---

## Phase 4: Serving & Streaming Web API (FastAPI)

- **Date:** 2026-11-26
- **Architecture & Service Implementation:**
  - `visionflow.api.schemas`: Strongly-typed Pydantic v2 schemas:
    - `HealthResponse`: reports service uptime, active source, background worker thread status, and processed frame count.
    - `TimingsSchema` & `MetricsResponse`: detailed telemetry containing smoothed FPS, per-stage latency breakdown (`detect_ms`, `track_ms`, `analytics_ms`, `viz_ms`, `total_ms`), cumulative line counts (`in_count`, `out_count`, per-class stats), active track count, zone occupancies, and active dwell durations.
    - `EventResponse`: schema representing discrete crossing and intrusion events.
    - `ZoneUpdateRequest` & `ZoneUpdateResponse`: validated request/response schemas for dynamic zone updates.
  - `visionflow.api.service.PipelineService`:
    - Background worker thread executing `AnalyticsPipeline.process_frame()` on an infinite/looping source without blocking the FastAPI event loop.
    - Thread-safe state synchronization via `threading.Lock`: keeps latest JPEG-compressed frame (`_latest_jpeg`), metrics, and frame count.
    - `stream_mjpeg(target_fps)` async generator: yields `multipart/x-mixed-replace; boundary=frame` byte streams for real-time video playback in web browsers.
    - `update_zones(new_zones)`: atomic hot-swapping of polygon zones at runtime.
  - `visionflow.api.app.create_app`:
    - FastAPI app with modern `asynccontextmanager` lifespan managing background worker startup and graceful shutdown.
    - Endpoints implemented:
      - `GET /health`: service health and uptime check.
      - `GET /metrics`: live JSON telemetry and analytics counters.
      - `GET /events?limit=N`: recent analytics events queryable with pagination limit.
      - `POST /config/zones`: dynamic runtime polygon zone configuration.
      - `GET /stream`: live MJPEG annotated video feed.
      - `GET /`: embedded web console displaying live video feed and metrics dashboard.
  - `visionflow.cli`: added `serve` subcommand to start Uvicorn web server directly.
- **Verification & Tests:**
  - Added [`tests/test_api.py`](file:///C:/dev/visionflow/tests/test_api.py) using `TestClient`:
    - Validates `/health` status and uptime.
    - Validates `/metrics` JSON schema and timings.
    - Validates `/events` history querying.
    - Validates runtime zone updates via `POST /config/zones` (and 422 error on malformed schemas).
    - Validates multipart MJPEG stream headers and frame chunks on `GET /stream`.
    - Validates root HTML dashboard `/`.
  - All 21 tests pass across the entire suite.

---

## Phase 5: Optimization & Benchmarking

- **Date:** 2026-11-26
- **Architecture & Components Implemented:**
  - `scripts/export_onnx.py`: CLI script exporting PyTorch YOLO models to ONNX using `ultralytics` export with `onnxslim` graph simplification. Successfully exported `yolo11n.pt` (5.4 MB) -> `yolo11n.onnx` (10.24 MB).
  - `visionflow.detect.yolo_onnx.YOLOONNXDetector`:
    - Full ONNX Runtime inference engine supporting `CPUExecutionProvider` and `CUDAExecutionProvider`.
    - Integrated aspect-ratio preserving letterbox preprocessing (`_letterbox`), float32 normalization, and transposition to NCHW.
    - Decoded raw `(1, 84, 8400)` multi-scale output, mapped class scores, and performed Non-Maximum Suppression via `cv2.dnn.NMSBoxes`.
    - Integrated cleanly into `AnalyticsPipeline` via `config.detector.backend = "yolo_onnx"`.
  - `benchmarks/bench_fps.py`:
    - Benchmarking suite profiling per-stage latencies (`decode`, `detect`, `track`, `analytics`, `viz`) across 12 configurations (2 backends x 3 resolutions x 2 skip rates).
    - Automatically collects host hardware specifications (CPU, RAM, GPU, OS).
    - Generates both CSV (`benchmarks/fps_results.csv`) and markdown tables.
  - `benchmarks/bench_counting_accuracy.py`:
    - Ground-truth evaluation tool comparing line counter predictions against manual annotations in `data/ground_truth.csv`.
    - Automatically generates ground-truth test clips (`data/ground_truth_sample.mp4`) if none exist.
    - Achieved **100.0% accuracy** on the evaluation clip (3 IN, 2 OUT, 0 errors).
  - `docs/RESULTS.md`:
    - Comprehensive benchmark report detailing hardware specifications, latency breakdowns, reproduction commands, and honest failure analysis.
- **Quantization Experiment Findings:**
  - Dynamic INT8 quantization (`QUInt8`) compressed `yolo11n.onnx` from 10.24 MB down to 2.91 MB (-71.6% storage reduction).
  - However, CPU inference latency increased from 61.70 ms (FP32) to 81.56 ms (INT8) due to dynamic software activation quantization overhead. FP32 was retained as the default deployment runtime.

---

## Phase 6: Containerization (Docker)

- **Date:** 2026-11-26
- **Architecture & Multi-Stage Dockerfile Design:**
  - Base Image: `python:3.11-slim-bookworm` providing a clean Debian-based environment.
  - Multi-stage build structure:
    - `builder` stage: Installs `build-essential` and builds all Python dependencies into an isolated virtual environment (`/opt/venv`).
    - `runtime` stage: Minimal slim image copying only `/opt/venv` and necessary system shared libraries (`libgl1`, `libglib2.0-0`, `curl`).
  - Security hardening:
    - Runs under non-root dedicated service user `appuser` (UID 10001, GID 10001).
    - Avoids root-level process execution.
  - Healthcheck:
    - Built-in container health probe: `curl -f http://localhost:8000/health || exit 1` (interval 20s, timeout 5s, start-period 15s).
  - CI Integration: Added `docker-build` job to `.github/workflows/ci.yml` using GitHub Buildx action with GitHub Actions layer caching.
- **Docker Usage Examples:**
  - **Local Video Mount:**
    ```bash
    docker run -d \
      --name visionflow \
      -p 8000:8000 \
      -v $(pwd)/data:/app/data \
      visionflow:latest \
      serve --source data/sample.mp4 --host 0.0.0.0 --port 8000
    ```
  - **Live RTSP Stream:**
    ```bash
    docker run -d \
      --name visionflow \
      -p 8000:8000 \
      visionflow:latest \
      serve --source rtsp://admin:pass@192.168.1.50:554/stream1 --host 0.0.0.0 --port 8000
    ```

---

## Phase 7: Documentation and Polish

- **Date:** 2026-11-26
- **Architecture & Polish Deliverables:**
  - `README.md`:
    - Executive summary of the system and capabilities.
    - Placeholder for demo GIF (`docs/assets/demo.gif`).
    - Architecture diagram using Mermaid (`flowchart LR`).
    - Local and Docker quickstart guides with complete command references.
    - Full configuration reference table matching `configs/default.yaml` and Pydantic schemas.
    - API reference table covering all REST endpoints (`/health`, `/metrics`, `/events`, `/config/zones`, `/stream`, `/`).
    - Benchmark performance summary extracted directly from `docs/RESULTS.md`.
    - Documented known limitations and failure analyses.
    - Open source MIT license and Ultralytics AGPL-3.0 compliance notice.
  - `docs/ARCHITECTURE.md`:
    - Comprehensive architectural blueprint of the video analytics pipeline.
    - Mermaid sequence and data flow diagrams.
    - Threading & concurrency deep dive: `VideoSource` producer thread (dual queue policy: deterministic backpressure vs zero-latency drop), `PipelineService` worker thread, and FastAPI ASGI event loop.
    - Component design, state machines, and abstractions (`BaseDetector`, `ByteTrackTracker`, `LineCounterAnalytics`, `ZoneAnalyticsManager`, `EventManager`).
    - Design trade-offs documented (ByteTrack vs DeepSORT, decoupled tracker, ring buffer + JSONL vs SQL).
    - Extensibility guide for adding new detectors, analytics, and notification dispatchers.
  - `docs/RESULTS.md`:
    - Expanded failure analysis section covering:
      - Small or distant targets (< 25px) and resolution trade-offs.
      - Low-light, night, and motion blur mitigations via Kalman state projection.
      - Frame ingestion queue strategies under CPU load.
      - ID switches during occlusion and line crossing boundary flutter.
  - Quality checks:
    - `ruff check .` passing with 0 warnings/errors.
    - `ruff format --check .` fully passing.
    - `pytest -v` passing all 22 tests.

---

## Stretch Goal 1: Foot-Traffic Density Heatmap & Endpoint

- **Date:** 2026-11-26
- **Architecture & Implementation:**
  - `visionflow.analytics.heatmap.HeatmapAnalytics`:
    - 2D floating-point accumulation grid tracking pedestrian bottom-center ground coordinates over time.
    - Temporal decay mechanism (`grid *= decay_factor`) allowing transient traffic to fade while persistent paths remain intensely highlighted.
    - Dynamic Gaussian blur smoothing using an odd kernel (`cv2.GaussianBlur`) to model continuous spatial density.
    - Dynamic normalization and OpenCV colormap rendering (`COLORMAP_JET`, `COLORMAP_INFERNO`, `COLORMAP_TURBO`, `COLORMAP_VIRIDIS`).
    - Smart overlay blending: applies `cv2.addWeighted` selectively where heat exceeds zero, preventing cold background tinting.
    - Standalone image generation: creates high-contrast black canvas heatmaps for export.
  - `visionflow.config.HeatmapConfig`:
    - Validated configuration parameters: `enabled`, `decay`, `kernel_size`, `sigma`, `alpha`, `colormap`.
  - `visionflow.pipeline.AnalyticsPipeline`:
    - Integrated `self.heatmap` into Stage 3 (Analytics) and Stage 4 (Visual Annotations).
    - Exposes `get_heatmap_image()` returning the current standalone heatmap.
  - `visionflow.cli`:
    - Added `--heatmap` CLI flag to both `run` and `serve` commands for immediate one-flag activation.
  - `visionflow.api`:
    - Added `GET /heatmap` endpoint returning current cumulative density heatmap as a standard JPEG image (`image/jpeg`).
    - Added direct navigation link on the root HTML web dashboard (`/`).
- **Verification & Tests:**
  - Added [`tests/test_heatmap.py`](file:///C:/dev/visionflow/tests/test_heatmap.py) covering initialization, point accumulation, temporal decay, colormap generation, standalone export, and frame overlay blending.
  - Added test case in [`tests/test_api.py`](file:///C:/dev/visionflow/tests/test_api.py) verifying the `/heatmap` HTTP response headers and JPEG payload.
  - All 26 tests passing across the test suite.

---

## Stretch Goal 2: Asynchronous Webhook Alert Dispatcher

- **Date:** 2026-11-27
- **Architecture & Implementation:**
  - `visionflow.analytics.webhook.WebhookDispatcher`:
    - Non-blocking background worker thread (`threading.Thread`) operating over a bounded queue (`queue.Queue(maxsize=1000)`).
    - Guarantees video processing throughput is never impacted by network latency or slow HTTP webhook consumers.
    - Event filtering: only dispatches configured event types (`line_crossed_in`, `line_crossed_out`, `zone_intrusion`).
    - Standardized JSON payload formatting (`source: "visionflow"`, typed event dictionary with ISO UTC timestamps and track metadata).
    - Flexible authorization: supports custom header tokens (e.g. `X-VisionFlow-Secret`) or standard `Authorization: Bearer <token>`.
    - Resilient delivery: configurable HTTP timeout (`timeout_sec`), retry attempts (`max_retries`), and exponential backoff retry logic on network or 5xx server errors.
    - Graceful lifecycle management: `stop()` flushes or drains queued alerts and safely joins worker thread.
  - `visionflow.analytics.events.EventManager`:
    - Added callback subscriber mechanism (`add_subscriber(callback)`), cleanly decoupling event producers from consumers.
  - `visionflow.config.WebhookConfig`:
    - Added Pydantic v2 schema validated configuration: `enabled`, `url`, `events`, `timeout_sec`, `max_retries`, `secret_header`, `secret_token`.
  - `visionflow.pipeline.AnalyticsPipeline` & `PipelineService`:
    - Subscribed `WebhookDispatcher.dispatch` to `EventManager.publish` when enabled.
    - Added resource teardown in `pipeline.close()` called during graceful service shutdown.
- **Verification & Tests:**
  - Added [`tests/test_webhook.py`](file:///C:/dev/visionflow/tests/test_webhook.py) with 7 test cases covering:
    - Disabled state no-op behavior.
    - Event type whitelist filtering.
    - Custom header and Bearer token formatting.
    - Retry mechanism and recovery across transient server outages.
    - Exhausted retry handling and failure metrics.
    - Event manager pub/sub integration.
  - All 33 tests passing across the test suite.

---

## Stretch Goal 3: Multi-Line & Vehicle Traffic Analytics

- **Date:** 2026-11-27
- **Architecture & Implementation:**
  - `visionflow.analytics.line_counter`:
    - Refactored `LineCounterAnalytics` into a multi-line manager (`LineCounterManager`) composed of `SingleLineCounter` instances.
    - Added line-specific class filtering: each line can filter detections via `target_classes` (e.g. only triggering on `[2, 3, 5, 7]` for vehicle lanes, while pedestrian paths trigger on `[0]`).
    - Aggregated in/out metrics: provides overall total `in_count`/`out_count`, individual per-line counts (`line_counts`), and per-class breakdowns (`class_counts`).
    - 100% backwards-compatible: seamlessly supports single `LineCounterConfig` or `list[LineCounterConfig]`.
  - `visionflow.config.AnalyticsConfig`:
    - Added `lines: list[LineCounterConfig]` supporting arbitrary named lines alongside legacy `line_counter`.
  - `configs/traffic.yaml`:
    - Dedicated traffic surveillance configuration:
      - COCO vehicle classes: car (2), motorcycle (3), bus (5), truck (7).
      - Multi-line tracking: `inbound_lane` and `outbound_lane`.
      - Intersection box dwell zone and inferno foot-traffic/vehicle heatmap.
  - Telemetry & API:
    - Extended `PipelineMetrics` and `MetricsResponse` with `line_counts: dict[str, dict[str, int]]`.
    - Updated HUD visualizer to dynamically display per-lane counts when multiple lines are configured.
- **Verification & Tests:**
  - Added [`tests/test_traffic.py`](file:///C:/dev/visionflow/tests/test_traffic.py) with 3 test cases:
    - Validating configuration loading from `configs/traffic.yaml`.
    - Single line class filtering (confirming pedestrians do not trigger vehicle lines).
    - Multi-line metric aggregation across distinct lanes.
  - All 36 tests passing across the test suite.








