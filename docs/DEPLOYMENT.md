# VisionFlow Deployment Guide: Docker, Edge & Cloud

This guide covers deployment workflows for `visionflow`, ranging from local and cloud Docker environments to embedded edge devices (NVIDIA Jetson, Raspberry Pi) and production Linux systemd services.

---

## 1. Docker Compose Deployment (Recommended)

The simplest way to deploy VisionFlow in a production or edge environment with Docker installed:

```bash
# Clone the repository
git clone https://github.com/Shivam9621/visionflow.git
cd visionflow

# Build and start in detached mode
docker compose up -d --build

# View real-time container logs
docker compose logs -f

# Check container health status
docker compose ps

# Stop service
docker compose down
```

The container automatically maps:
- `./data`: read-only mount for local video footage.
- `./logs`: persistent read-write mount for `events.jsonl` audit logs.
- `./configs`: persistent mount allowing configuration changes without rebuilding the image.

---

## 2. Standalone Docker Run Commands

### 2.1. Processing an Offline Video File
```bash
docker run -d \
  --name visionflow \
  --restart unless-stopped \
  -p 8000:8000 \
  -v $(pwd)/data:/app/data:ro \
  -v $(pwd)/logs:/app/logs:rw \
  visionflow:latest \
  serve --source data/sample.mp4 --host 0.0.0.0 --port 8000
```

### 2.2. Ingesting Live RTSP Surveillance Streams
For IP cameras running RTSP feeds:
```bash
docker run -d \
  --name visionflow \
  --restart unless-stopped \
  -p 8000:8000 \
  -v $(pwd)/logs:/app/logs:rw \
  visionflow:latest \
  serve --source rtsp://admin:password@192.168.1.50:554/stream1 --host 0.0.0.0 --port 8000
```

---

## 3. Edge Hardware Deployments

### 3.1. NVIDIA Jetson (Orin Nano, Orin NX, Xavier)
NVIDIA Jetson devices run specialized ARM64 Linux kernels with hardware Tensor Cores.

1. **Prerequisites:** Ensure JetPack 5.x or 6.x is installed with NVIDIA Container Toolkit.
2. **Enable GPU Passthrough:**
   Run the container with `--runtime nvidia`:
   ```bash
   docker run -d \
     --name visionflow \
     --runtime nvidia \
     --gpus all \
     -p 8000:8000 \
     visionflow:latest \
     serve --source rtsp://192.168.1.100:554/live --device cuda:0
   ```
3. **Inference Acceleration:** Export your model to TensorRT or ONNX with CUDA provider:
   ```bash
   python scripts/export_onnx.py --weights yolo11n.pt --output yolo11n.onnx
   ```

### 3.2. Raspberry Pi 4 / 5 (ARM64)
1. **Operating System:** Use 64-bit Raspberry Pi OS (Debian Bookworm aarch64).
2. **Resource Optimization:**
   - In `configs/default.yaml`, configure `input_size: 320` and `frame_skip: 2`.
   - Use the ONNX Runtime CPU backend or PyTorch CPU backend.
   - Run without GUI motion trails (`--no-trails`) to minimize CPU rendering load.

---

## 4. Bare-Metal Linux Deployment with Systemd

For edge appliances where Docker overhead is not desired, configure a systemd daemon service:

1. **Create systemd service file:**
   `/etc/systemd/system/visionflow.service`:
   ```ini
   [Unit]
   Description=VisionFlow Real-Time Video Analytics Pipeline
   After=network.target

   [Service]
   Type=simple
   User=appuser
   WorkingDirectory=/opt/visionflow
   ExecStart=/opt/visionflow/.venv/bin/python -m visionflow.cli serve --config /opt/visionflow/configs/default.yaml --host 0.0.0.0 --port 8000
   Restart=always
   RestartSec=5s
   Environment=PYTHONUNBUFFERED=1

   [Install]
   WantedBy=multi-user.target
   ```

2. **Enable and start service:**
   ```bash
   sudo systemctl daemon-reload
   sudo systemctl enable visionflow
   sudo systemctl start visionflow
   sudo systemctl status visionflow
   ```

---

## 5. Cloud Deployment (AWS, GCP, Azure, DigitalOcean)

- **AWS EC2:** Launch a `t3.medium` (CPU) or `g4dn.xlarge` (NVIDIA T4 GPU).
- **Security Groups:** Open inbound port `8000` (or place behind an Nginx reverse proxy with SSL termination on port `443`).
- **Health Check Endpoint:** Configure AWS Target Group or Cloud Load Balancer to probe `GET /health` with `200 OK` expectation.

---

## 6. Render.com 1-Click Deployment (Blueprint)

VisionFlow includes a native [`render.yaml`](../render.yaml) blueprint for automated cloud deployment:

1. Sign in to **[dashboard.render.com](https://dashboard.render.com)** with your GitHub account.
2. Click **New +** &rarr; **Blueprint**.
3. Select your repository: **`Shivam9621/visionflow`**.
4. Render will parse `render.yaml`, build the multi-stage Docker container, and deploy the service with a public HTTPS URL (e.g., `https://visionflow.onrender.com`).
5. Open your live stream at `https://visionflow.onrender.com/` and stream at `/stream`.
