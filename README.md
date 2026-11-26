# VisionFlow: Real-Time Video Analytics Pipeline

VisionFlow is a real-time computer vision pipeline engineered to ingest multi-source video streams (file, webcam, RTSP), perform deep object detection (YOLO) and multi-object tracking (ByteTrack), compute spatial and temporal analytics (bidirectional line-crossing count, polygon zone intrusion alerts, dwell time), and serve live telemetry and MJPEG feeds over a FastAPI web interface.

> **License Notice:** VisionFlow utilizes the Ultralytics YOLO framework, which is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**. Any distributed software integrating or modifying these components must comply with AGPL-3.0 copyleft obligations.

---

## Architecture Overview

```mermaid
flowchart LR
    Source["Video Source (File / Webcam / RTSP)"] --> Reader["Threaded VideoSource (Bounded Queue)"]
    Reader --> Det["YOLO Detector (PyTorch / ONNX)"]
    Det --> Track["ByteTrack Tracker (Supervision)"]
    Track --> Analytics["Spatial Analytics (Line Counter & Zones)"]
    Analytics --> Viz["HUD & Visual Annotator"]
    Viz --> API["FastAPI Service (/stream, /metrics, /events)"]
```

---

## Quickstart

### 1. Prerequisites
- Python 3.11+
- Git

### 2. Installation
```bash
# Clone the repository
git clone https://github.com/your-username/visionflow.git
cd visionflow

# Set up virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Running Lint and Tests
```bash
ruff check .
pytest
```
