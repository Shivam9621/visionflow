# VisionFlow System Architecture

This document describes the architectural design, threading model, data flow, component abstractions, and engineering trade-offs of the `visionflow` video analytics pipeline.

---

## 1. High-Level System Architecture

`visionflow` is engineered around a modular, decoupled pipeline architecture where ingestion, detection, tracking, spatial analytics, visualization, and serving operate as composable, self-contained stages.

```mermaid
flowchart TD
    subgraph Ingestion["1. Video Ingestion Layer"]
        Source["Video Source (File / Webcam / RTSP)"]
        Reader["Threaded VideoSource (Producer)"]
        Queue["Bounded Frame Queue (size=32)"]
        Source --> Reader
        Reader -->|enqueue| Queue
    end

    subgraph Core["2. Video Processing Pipeline (Worker Thread)"]
        Queue -->|dequeue| Pipeline["AnalyticsPipeline.process_frame()"]
        
        subgraph Stage1["Detection Stage"]
            Detector["BaseDetector (PyTorch / ONNX)"]
            FrameSkip{"Frame Skip\nCounter?"}
            Pipeline --> FrameSkip
            FrameSkip -->|Every Nth frame| Detector
            FrameSkip -->|Skipped frame| CachedDetections["Reuse Prior Tracks"]
        end

        subgraph Stage2["Tracking Stage"]
            Detector --> Tracker["ByteTrackTracker (Supervision/Ultralytics)"]
            CachedDetections --> Tracker
        end

        subgraph Stage3["Spatial Analytics Stage"]
            Tracker --> LineZone["LineCounterAnalytics (supervision.LineZone)"]
            Tracker --> PolygonZones["ZoneAnalyticsManager (supervision.PolygonZone)"]
            LineZone --> Events["EventManager (Ring Buffer & JSONL)"]
            PolygonZones --> Events
        end

        subgraph Stage4["Visualization Stage"]
            Viz["Visualizer (Boxes, Labels, Motion Trails, HUD)"]
            LineZone --> Viz
            PolygonZones --> Viz
        end
    end

    subgraph Serving["3. Serving & Delivery Layer"]
        Pipeline --> Lock["Thread-Safe Cache (threading.Lock)"]
        Lock --> Service["PipelineService"]
        Service --> FastAPI["FastAPI Application (Uvicorn ASGI)"]
        
        FastAPI --> Stream["GET /stream (MJPEG Multipart Stream)"]
        FastAPI --> Metrics["GET /metrics (Real-Time Latency & Counts)"]
        FastAPI --> EventFeed["GET /events (Filtered Analytics Events)"]
        FastAPI --> DynamicZone["POST /config/zones (Runtime Zone Mutation)"]
        FastAPI --> Dashboard["GET / (Real-Time HTML5 Web Dashboard)"]
    end
```

---

## 2. Threading & Concurrency Model

Vision pipelines commonly suffer from two primary concurrency pitfalls:
1. **I/O Blocking:** Slow video decoders or network RTSP packet stalls starve GPU/CPU inference engines.
2. **Buffer Bloat / Lag:** When inference runs slower than camera FPS, unbound queues accumulate stale frames, causing multi-second visualization lag.

To resolve these challenges, `visionflow` implements a three-tier concurrent execution model:

```mermaid
sequenceDiagram
    autonumber
    participant HW as Video Source (RTSP / File)
    participant Reader as VideoSource (Producer Thread)
    participant Q as Bounded Queue (size=32)
    participant Worker as PipelineService (Worker Thread)
    participant Cache as Thread-Safe State Cache
    participant ASGI as FastAPI / Uvicorn (Async Event Loop)
    participant Client as Web Browser / API Consumer

    Note over Reader: Dedicated I/O Thread
    loop Continuous Frame Capture
        HW->>Reader: cv2.VideoCapture.read()
        alt Offline Video File (Deterministic)
            Reader->>Q: queue.put(frame, block=True)
        else Live Stream (Zero-Latency RTSP/Webcam)
            Reader->>Q: queue.put_nowait(frame) [drop oldest if full]
        end
    end

    Note over Worker: Dedicated Pipeline Thread
    loop Pipeline Execution Loop
        Q->>Worker: queue.get(timeout=1.0)
        Worker->>Worker: Detect -> Track -> Spatial Analytics -> Annotate
        Worker->>Cache: with lock: update JPEG buffer & metrics
    end

    Note over ASGI: Async Event Loop
    Client->>ASGI: GET /stream
    loop MJPEG Generator
        ASGI->>Cache: with lock: read latest JPEG
        ASGI-->>Client: HTTP multipart/x-mixed-replace frame
    end
    Client->>ASGI: GET /metrics
    ASGI->>Cache: with lock: return current JSON metrics
```

### Ingestion Thread (`VideoSource`)
- **Isolation:** Runs a dedicated background daemon thread reading frames from OpenCV's `VideoCapture` backend.
- **Dual Queue Policies:**
  - **Deterministic Backpressure (`is_live=False`):** For offline files, the queue blocks when full. No frames are ever dropped, ensuring 100% reproducible counts and audit evaluations.
  - **Zero-Latency Drops (`is_live=True`):** For webcam and RTSP live streams, when the queue reaches capacity (default: 32 frames), the oldest frame is discarded before enqueuing the fresh frame. This guarantees that visualizer and API consumers see sub-frame real-time video without drift.
- **RTSP Auto-Reconnect:** If an RTSP stream disconnects or emits consecutive read errors, the reader initiates exponential backoff reconnect attempts without crashing the parent service.

### Pipeline Worker Thread (`PipelineService`)
- Operates on a dedicated worker thread decoupled from the FastAPI ASGI web server.
- Executes `AnalyticsPipeline.process_frame()`, profiling per-stage execution times (`detect_ms`, `track_ms`, `analytics_ms`, `viz_ms`, `total_ms`).
- Updates thread-safe state caches (`_current_jpeg`, `_latest_metrics`) protected by `threading.Lock()`.
- Supports dynamic zone reconfiguration at runtime without restarting the worker thread.

### Web Server (`FastAPI` & `Uvicorn`)
- Runs an asynchronous event loop serving HTTP endpoints.
- `/stream` utilizes an `async` generator delivering `multipart/x-mixed-replace` streams. It reads the latest encoded JPEG from the thread-safe cache, yielding at target frame rates without locking the inference thread.
- Metrics, events, and health queries are served instantly from memory in sub-millisecond response times.

---

## 3. Pipeline Stages & Component Design

### 3.1. Detector Abstraction (`BaseDetector`)
All detection backends inherit from the abstract interface `BaseDetector`:

```python
class BaseDetector(ABC):
    @abstractmethod
    def detect(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns: (xyxy_boxes, confidences, class_ids)"""
```

- **Ultralytics PyTorch (`yolo_torch.py`):** Loads `.pt` weights into PyTorch. Supports automated COCO class filtering and input image scaling (`imgsz`).
- **ONNX Runtime (`yolo_onnx.py`):** Executes optimized ONNX computation graph. Implements letterbox preprocessing, output tensor normalization, and `cv2.dnn.NMSBoxes` non-maximum suppression. Automatically detects CUDA execution provider if available, falling back cleanly to CPU.

### 3.2. Tracking Layer (`ByteTrackTracker`)
- **Decoupled Architecture:** Tracking is decoupled from detection. Detections from any backend (PyTorch or ONNX) are passed through an internal `_DetectionsAdapter` to the tracking engine.
- **Two-Stage Association:** ByteTrack maintains trajectories by matching high-confidence detections first, followed by associating low-confidence detections against unmatched tracks. This prevents temporary occlusions or motion blur from terminating track IDs.
- **Motion History Trails:** Integrated with `supervision.TraceAnnotator` to retain a historical coordinate queue of target centroids for path visualization.

### 3.3. Spatial Analytics Engine
Spatial reasoning is computed using two primary constructs:

1. **Bidirectional Line Counter (`LineCounterAnalytics`):**
   - Configured with directed vector endpoints `[(x1, y1), (x2, y2)]`.
   - Anchored at `Position.BOTTOM_CENTER` to track the exact ground-contact foot position of pedestrians, eliminating jitter caused by bounding box height variations.
   - Emits structured `LINE_CROSSED` events with direction (`in` or `out`), track ID, and class name.

2. **Polygon Zone Manager (`ZoneAnalyticsManager`):**
   - Evaluates point-in-polygon containment using `supervision.PolygonZone`.
   - Manages an internal state machine per track:
     - `ZONE_ENTER`: Target enters polygon boundary.
     - `ZONE_DWELL`: Target remains inside polygon past `dwell_threshold_sec`.
     - `ZONE_EXIT`: Target departs polygon boundary, recording total dwell duration.
   - **Alert Cooldown:** Enforces `alert_cooldown_sec` per target ID to prevent alert spamming and log saturation during prolonged dwell events.

### 3.4. Event Storage & Persistence (`EventManager`)
- **In-Memory Ring Buffer:** Stores recent events in a thread-safe `collections.deque(maxlen=1000)` for sub-millisecond retrieval via `GET /events?limit=N`.
- **JSON Lines Audit Log:** Concurrently appends every emitted event to `logs/events.jsonl` in structured JSON format for downstream auditing, SIEM ingestion, or offline analysis.

---

## 4. Key Design Decisions & Trade-Offs

| Decision | Alternative Considered | Selected Rationale |
|:---|:---|:---|
| **ByteTrack** | SORT / DeepSORT | DeepSORT requires running a separate convolutional feature extraction network for every detected bounding box (Re-ID), capping CPU performance at < 10 FPS. ByteTrack achieves superior tracking accuracy and occlusion recovery at > 75 FPS on CPU using pure motion and IoU association. |
| **Decoupled Detector & Tracker** | Monolithic framework (e.g. `model.track()`) | Decoupling the tracker allows hot-swapping detection engines (PyTorch, ONNX Runtime, TensorRT, OpenVINO) without altering tracking or analytics logic. |
| **`Position.BOTTOM_CENTER` Line Anchor** | `Position.CENTER` or Multi-Anchor | Using center or multiple corners causes boundary flapping when a tall object crosses a line obliquely. Bottom-center tracks the feet on the ground plane, producing strictly monotonic crossing transitions. |
| **Dual Ingestion Queue Policy** | Single unbound queue or simple drop | File inputs require 100% deterministic processing without missing a single frame (audit trail). Live RTSP inputs require zero latency and must drop stale frames under CPU pressure. Dual queue policies provide both guarantees. |
| **Ring Buffer + JSONL** | External SQL / NoSQL Database | Eliminates external infrastructure dependencies (PostgreSQL, Redis), keeping deployment lightweight, containerized, and zero-maintenance while maintaining full audit logging to JSONL. |
| **Argparse over Typer/Click** | Typer / Click | Uses Python standard library `argparse`, eliminating third-party CLI dependencies, ensuring zero version conflict risks, and complying with user architectural constraints. |

---

## 5. Extensibility Guide

1. **Adding a New Detector Backend (e.g., TensorRT, OpenVINO):**
   - Subclass `BaseDetector` in `src/visionflow/detect/`.
   - Implement `detect(frame)` returning `(boxes_xyxy, confidences, class_ids)`.
   - Register the backend name in `configs/default.yaml` and `PipelineConfig`.
2. **Adding a New Spatial Analytic (e.g., Heatmaps, Velocity Estimation):**
   - Subclass or wrap using `supervision` primitives in `src/visionflow/analytics/`.
   - Hook into `AnalyticsPipeline.process_frame()` and publish typed `AnalyticsEvent`s to `self.event_manager`.
3. **Adding Alert Dispatchers (e.g., Webhook, Telegram, MQTT):**
   - Add a listener subscriber callback to `EventManager.record_event()` in `src/visionflow/analytics/events.py`.
