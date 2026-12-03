# VisionFlow: Real-Time Video Analytics Pipeline

VisionFlow is an end-to-end, production-ready computer vision and video analytics pipeline engineered for edge and cloud surveillance infrastructure. It ingests video streams from local video files, webcams, or live RTSP camera feeds, performs multi-class object detection using YOLO (supporting both native PyTorch and high-performance ONNX Runtime engines), maintains persistent object identities using ByteTrack, calculates real-time spatial analytics (bidirectional line crossing counts, polygon zone intrusions, and dwell times), and serves annotated video streams and telemetry over a high-performance FastAPI service.

> [!IMPORTANT]
> **Open Source License Notice:** VisionFlow application source code is provided under the MIT License. The object detection module incorporates the Ultralytics YOLO framework, which is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**. Any commercial deployment or downstream distribution combining these components must adhere to AGPL-3.0 copyleft requirements or secure an enterprise license from Ultralytics.

---

## Demo

![VisionFlow Live Analytics Demo](docs/assets/demo.gif)
*Live VisionFlow pipeline running YOLOv11 (`yolo11n.pt`) + ByteTrack multi-object tracking, motion trails, bidirectional line crossing (`IN` / `OUT`), polygon intrusion zone dwell alerts, and real-time telemetry HUD.*

---

## Key Features

- **Multi-Source Ingestion:** Threaded frame ingestion supporting offline video files (`.mp4`, `.avi`, `.mkv`), local USB/V4L2 webcams (`/dev/video0` or device index `0`), and live surveillance IP cameras via RTSP (`rtsp://...`) with automated reconnection.
- **Dual Inference Backends:** Hot-swappable detection backends supporting Ultralytics PyTorch (`yolo_torch`) and ONNX Runtime (`yolo_onnx`) with CPU and CUDA execution provider support.
- **Robust Multi-Object Tracking:** Decoupled ByteTrack tracking engine preserving target IDs through occlusions, temporary detection dropouts, and crowded scenes without requiring heavy Re-ID convolutional models.
- **Spatial & Temporal Analytics:**
  - **Bidirectional Line Counter & Multi-Lane Tracking:** Directional vector crossing (`in` / `out`) anchored at target foot contact points (`Position.BOTTOM_CENTER`). Supports multiple named counting lines with lane-specific class filters (e.g. `configs/traffic.yaml`).
  - **Polygon Zone Intrusion & Dwell Time:** Point-in-polygon containment detection with configurable minimum dwell thresholds and alert cooldown suppression.
  - **Foot-Traffic Density Heatmap:** Cumulative 2D spatial density matrix with Gaussian smoothing, temporal decay, live video overlay blending, and standalone export.
  - **Asynchronous Webhook Alerts:** Non-blocking background worker dispatching HTTP POST notifications on crossing and intrusion events with Bearer/custom token auth and retries.
  - **Audit Logging:** In-memory ring buffer for sub-millisecond API queries combined with persistent structured JSON Lines logging (`logs/events.jsonl`).
- **Real-Time Telemetry & Streaming:** Built-in FastAPI application providing an MJPEG video stream (`/stream`), real-time JSON metrics (`/metrics`), event query feeds (`/events`), dynamic runtime zone updates (`POST /config/zones`), and an HTML5 web dashboard (`/`).
- **Production Hardened & Containerized:** Multi-stage Docker image built on Debian slim, non-root unprivileged execution (`appuser:10001`), and container healthcheck probes.

---

## Architecture Overview

```mermaid
flowchart LR
    subgraph Ingest["Ingestion"]
        Src["Source (File / Webcam / RTSP)"] --> Q["Bounded Queue (size=32)"]
    end

    subgraph Core["Pipeline Worker"]
        Q --> Det["YOLO Detector (PyTorch / ONNX)"]
        Det --> Track["ByteTrack Tracker"]
        Track --> Analytics["Spatial Analytics (Line & Zones)"]
        Analytics --> Viz["HUD & Visual Annotator"]
    end

    subgraph Delivery["Serving & Delivery"]
        Viz --> Cache["Thread-Safe State Cache"]
        Cache --> API["FastAPI Web Server"]
        API --> MJPEG["GET /stream (MJPEG)"]
        API --> Metrics["GET /metrics (JSON)"]
        API --> Events["GET /events (JSON)"]
    end
```

For an in-depth breakdown of the data flow, threading architecture, and design decisions, see [docs/ARCHITECTURE.md](file:///C:/dev/visionflow/docs/ARCHITECTURE.md).

---

## Benchmark Summary

The following empirical benchmarks were measured directly on an **AMD Ryzen 5 5600H CPU** (6 Cores, 12 Threads, 7.34 GB RAM) running Python 3.11.9 on Windows 11. Full methodology and failure analysis are documented in [docs/RESULTS.md](file:///C:/dev/visionflow/docs/RESULTS.md).

| Backend | Input Size | Frame Skip | FPS | Total Latency (ms) | Decode (ms) | Detect (ms) | Track (ms) | Analytics (ms) | Viz / HUD (ms) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `yolo_torch` | 320px | 1 | **39.80** | 25.12 | 0.78 | 23.03 | 0.16 | 0.02 | 1.13 |
| `yolo_torch` | 320px | 2 | **75.82** | 13.19 | 0.63 | 11.48 | 0.08 | 0.03 | 0.97 |
| `yolo_torch` | 480px | 1 | **26.42** | 37.84 | 0.81 | 35.59 | 0.16 | 0.02 | 1.26 |
| `yolo_torch` | 480px | 2 | **51.42** | 19.45 | 0.66 | 17.65 | 0.08 | 0.03 | 1.03 |
| `yolo_torch` | 640px | 1 | **18.53** | 53.95 | 0.82 | 51.92 | 0.16 | 0.02 | 1.02 |
| `yolo_torch` | 640px | 2 | **35.64** | 28.06 | 0.68 | 26.19 | 0.08 | 0.03 | 1.07 |
| `yolo_onnx` | 320px | 1 | **13.76** | 72.66 | 0.75 | 70.65 | 0.14 | 0.02 | 1.10 |
| `yolo_onnx` | 640px | 2 | **28.32** | 35.31 | 0.59 | 33.75 | 0.08 | 0.02 | 0.87 |

- **Line Counting Accuracy:** Achieved **100.0% accuracy** on ground-truth video evaluation (`data/ground_truth.csv`, 3 IN, 2 OUT, 0 errors).
- **INT8 Quantization:** Dynamic `QUInt8` quantization reduced model file size by **71.6%** (10.24 MB -> 2.91 MB), but increased CPU latency by **32%** (61.70 ms -> 81.56 ms) due to runtime activation quantization overhead on x86 CPUs. FP32 is maintained as the default.

---

## Quickstart

### 1. Local Setup

#### Prerequisites
- Python 3.11+
- Git

```bash
# Clone the repository
git clone https://github.com/your-username/visionflow.git
cd visionflow

# Create and activate a Python 3.11 virtual environment
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows:
.venv\Scripts\activate

# Install dependencies and editable package
pip install -r requirements.txt
pip install -e .
```

#### Running the Standalone Pipeline
Process a video file or webcam directly to screen or disk:
```bash
# Process video file and save annotated output
python -m visionflow.cli run --source data/sample.mp4 --output runs/annotated.mp4

# Run on live webcam without motion trails
python -m visionflow.cli run --source 0 --no-trails
```

#### Running the API Service
Start the FastAPI server with live video streaming and telemetry:
```bash
python -m visionflow.cli serve --config configs/default.yaml --host 0.0.0.0 --port 8000
```
Open your browser at `http://localhost:8000` to view the live dashboard and MJPEG stream.

---

### 2. Docker & Compose Setup

VisionFlow provides a production-grade multi-stage `Dockerfile` with non-root security privileges and healthcheck monitoring, plus a `docker-compose.yml` for 1-click deployment.

#### Quickstart with Docker Compose (Recommended)
```bash
docker compose up -d --build
```
Open `http://localhost:8000` to access the live web console.

For comprehensive edge device guides (NVIDIA Jetson, Raspberry Pi, Cloud VMs, and Linux systemd services), see [docs/DEPLOYMENT.md](file:///C:/dev/visionflow/docs/DEPLOYMENT.md).

#### Standalone Docker Build & Run
```bash
# Build the image
docker build -t visionflow:latest .

# Run with local video file mount
docker run -d \
  --name visionflow \
  -p 8000:8000 \
  -v $(pwd)/data:/app/data \
  visionflow:latest \
  serve --source data/sample.mp4 --host 0.0.0.0 --port 8000
```

#### Run with Live RTSP Stream
```bash
docker run -d \
  --name visionflow \
  -p 8000:8000 \
  visionflow:latest \
  serve --source rtsp://admin:password@192.168.1.50:554/live --host 0.0.0.0 --port 8000
```

---

## Interactive Coordinate Picker

To configure line crossing and polygon intrusion zones on your custom camera perspective, use the included interactive coordinate picker:

```bash
python scripts/pick_coordinates.py --source data/sample.mp4
```
- **Left Click:** Place points along the frame.
- **`l` Key:** Print points formatted as YAML `line_counter`.
- **`p` Key:** Print points formatted as YAML `zones` polygon.
- **`c` Key:** Clear selected points.
- **`q` Key:** Exit.

---

## Configuration Reference

The pipeline is configured via `configs/default.yaml` and validated strictly at runtime using Pydantic schemas:

| Section | Parameter | Type | Default | Description |
|:---|:---|:---:|:---:|:---|
| **`source`** | `path` | string | `"data/sample.mp4"` | File path, webcam index (`0`), or RTSP URL (`rtsp://...`). |
| | `type` | string | `"file"` | Source ingestion type: `"file"`, `"webcam"`, or `"rtsp"`. |
| | `queue_size` | int | `64` | Frame buffer capacity. |
| | `reconnect_interval_sec` | float | `2.0` | Interval before attempting RTSP reconnection. |
| **`detector`** | `backend` | string | `"yolo_torch"` | Detection engine: `"yolo_torch"` or `"yolo_onnx"`. |
| | `model_path` | string | `"yolo11n.pt"` | Path to model weights (`.pt` or `.onnx`). |
| | `confidence_threshold` | float | `0.35` | Minimum bounding box confidence score (0.0 to 1.0). |
| | `iou_threshold` | float | `0.45` | Non-Maximum Suppression (NMS) IoU threshold. |
| | `target_classes` | list[int] | `[0]` | Filtered COCO class IDs (`0` = person, `2` = car, etc.). |
| | `input_size` | int | `640` | Square inference resolution (e.g. `320`, `480`, `640`). |
| **`tracker`** | `track_thresh` | float | `0.25` | Minimum detection confidence to initialize new tracks. |
| | `match_thresh` | float | `0.8` | IoU association threshold for matching existing tracks. |
| | `track_buffer` | int | `30` | Number of lost frames before terminating a track identity. |
| **`analytics.line_counter`** | `enabled` | bool | `true` | Toggle single bidirectional line crossing counting. |
| | `start_point` | list[int] | `[100, 500]` | Starting `[x, y]` coordinates of the directed line. |
| | `end_point` | list[int] | `[1800, 500]` | Ending `[x, y]` coordinates of the directed line. |
| **`analytics.lines`** | `name` | string | `"inbound_lane"`| Optional list of multiple named counting lines. |
| | `enabled` | bool | `true` | Toggle line counter for this specific lane/line. |
| | `start_point` | list[int] | `[x, y]` | Starting coordinates for this specific line. |
| | `end_point` | list[int] | `[x, y]` | Ending coordinates for this specific line. |
| | `target_classes` | list[int] | `[2, 3, 5, 7]` | Optional class IDs filter for this line (e.g. vehicles only). |
| **`analytics.zones`** | `name` | string | `"entrance_zone"` | Unique identifier for the polygon zone. |
| | `polygon` | list[list[int]]| `[...]` | Ordered vertices `[[x1, y1], [x2, y2], ...]` defining zone. |
| | `min_dwell_time_sec` | float | `2.0` | Dwell duration before firing a `ZONE_DWELL` alert. |
| | `alert_cooldown_sec` | float | `5.0` | Minimum interval before re-alerting for the same track. |
| **`analytics.heatmap`** | `enabled` | bool | `false` | Toggle cumulative foot-traffic density heatmap. |
| | `decay` | float | `0.995` | Temporal decay factor applied per frame (0.0 to 1.0). |
| | `kernel_size` | int | `31` | Gaussian smoothing kernel size (odd integer). |
| | `sigma` | float | `15.0` | Gaussian smoothing standard deviation. |
| | `alpha` | float | `0.45` | Overlay blending transparency against the video frame. |
| | `colormap` | string | `"jet"` | OpenCV colormap name (`"jet"`, `"inferno"`, `"turbo"`). |
| **`analytics.webhook`** | `enabled` | bool | `false` | Toggle asynchronous HTTP POST webhook alerts. |
| | `url` | string | `"http://.../webhook"` | Destination webhook HTTP POST URL. |
| | `events` | list[str] | `["line_crossed_in", ...]` | Target events triggering webhook delivery. |
| | `timeout_sec` | float | `3.0` | HTTP request timeout in seconds. |
| | `max_retries` | int | `2` | Number of retry attempts on network or 5xx errors. |
| | `secret_header` | string | `"X-VisionFlow-Secret"` | Optional custom header name for authorization. |
| | `secret_token` | string | `null` | Optional secret authorization token. |
| **`api`** | `host` | string | `"0.0.0.0"` | Network interface to bind HTTP server. |
| | `port` | int | `8000` | Network port for HTTP and MJPEG streaming. |
| | `stream_fps` | int | `25` | Maximum FPS rate for MJPEG stream output. |

---

## API Reference

The FastAPI service exposes the following endpoints:

| Endpoint | Method | Response | Description |
|:---|:---:|:---:|:---|
| `/` | `GET` | HTML | Interactive web console displaying live stream and status. |
| `/health` | `GET` | JSON | Service health status, uptime, and thread liveness. |
| `/stream` | `GET` | MJPEG | Multipart `multipart/x-mixed-replace` annotated video stream. |
| `/heatmap` | `GET` | JPEG | Standalone cumulative foot-traffic density heatmap image. |
| `/metrics` | `GET` | JSON | Real-time FPS, per-stage latencies (ms), counts, and active tracks. |
| `/events` | `GET` | JSON | Recent line crossing and zone intrusion events (supports `?limit=N`). |
| `/config/zones` | `POST` | JSON | Dynamically update polygon zones at runtime without restarting. |

### Example API Requests

#### Get Current Pipeline Metrics
```bash
curl http://localhost:8000/metrics
```
```json
{
  "fps": 38.45,
  "latencies_ms": {
    "decode": 0.74,
    "detect": 22.80,
    "track": 0.15,
    "analytics": 0.02,
    "viz": 1.10,
    "total": 24.81
  },
  "line_counts": {
    "in_count": 3,
    "out_count": 2
  },
  "active_tracks_count": 4,
  "zone_occupancies": {
    "entrance_zone": 1
  }
}
```

#### Update Polygon Zones at Runtime
```bash
curl -X POST http://localhost:8000/config/zones \
  -H "Content-Type: application/json" \
  -d '{
    "zones": [
      {
        "name": "restricted_area",
        "polygon": [[100, 100], [500, 100], [500, 500], [100, 500]],
        "min_dwell_time_sec": 3.0,
        "alert_cooldown_sec": 10.0
      }
    ]
  }'
```

---

## Limitations & Known Edge Cases

1. **Severe Occlusions Exceeding Track Buffer:** ByteTrack associates tracks across momentary occlusions up to `track_buffer` frames (default 30 frames). If a target is completely hidden behind an obstacle for > 1 second at 30 FPS, a new track ID will be assigned upon reappearance.
2. **Extreme Low Light and Motion Blur:** Fast pedestrian motion in low-light environments with high exposure times produces motion blur that can degrade detection confidence. ByteTrack's Kalman filter predicts trajectories across 1-3 dropped frames, but high shutter-speed cameras or IR lighting are recommended.
3. **Small or Distant Objects:** Targets occupying fewer than 25x25 pixels downsampled to 320px can fall below detection thresholds. For deep perspective scenes, configure `input_size: 640`.
4. **CPU Resource Allocation:** High-resolution inference (640px) on resource-constrained CPUs without frame skipping can reach saturation. Setting `frame_skip: 2` delivers a 2x throughput boost while maintaining smooth tracking.

---

## Development & Testing

Run linting, formatting checks, and the full automated test suite:

```bash
# Check code style with Ruff
ruff check .
ruff format --check .

# Run test suite with Pytest
pytest -v
```

---

## License

This project is licensed under the terms of the **MIT License**.

**Ultralytics YOLO Notice:** This project uses the YOLO models from Ultralytics. Ultralytics software is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**. Users must comply with AGPL-3.0 obligations when using, modifying, or distributing YOLO components.
