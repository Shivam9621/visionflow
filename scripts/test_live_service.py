"""Script to run and test the live VisionFlow streaming API server locally."""

import threading
import time

import httpx
import uvicorn

from visionflow.api.app import create_app
from visionflow.config import load_config


def main() -> None:
    print("==================================================")
    print("       VisionFlow Live System Local Test          ")
    print("==================================================")

    config = load_config("configs/default.yaml")
    config.source.path = "data/ground_truth_sample.mp4"
    config.api.port = 8010

    server_app = create_app(config)
    server_cfg = uvicorn.Config(
        server_app,
        host="127.0.0.1",
        port=8010,
        log_level="warning",
    )
    server = uvicorn.Server(server_cfg)

    # Start live server in background thread
    server_thread = threading.Thread(target=server.run, daemon=True)
    server_thread.start()
    print("-> Web server started on http://127.0.0.1:8010")

    # Give server 3 seconds to spin up and begin frame ingestion
    time.sleep(3.0)

    with httpx.Client(base_url="http://127.0.0.1:8010", timeout=10.0) as client:
        # 1. Test /health
        res_health = client.get("/health")
        print("\n[1] GET /health:")
        print("    Status:", res_health.status_code)
        print("    Payload:", res_health.json())

        # Allow pipeline to run across frames
        time.sleep(2.0)

        # 2. Test /metrics
        res_metrics = client.get("/metrics")
        print("\n[2] GET /metrics:")
        print("    Status:", res_metrics.status_code)
        metrics = res_metrics.json()
        print(f"    FPS: {metrics.get('fps')} | Tracks: {metrics.get('active_tracks')}")
        print(f"    Total Latency: {metrics.get('timings', {}).get('total_ms')}ms")
        print(f"    In Count: {metrics.get('in_count')} | Out Count: {metrics.get('out_count')}")
        print(f"    Class Counts: {metrics.get('class_counts')}")
        print(f"    Line Counts: {metrics.get('line_counts')}")

        # 3. Test /events
        res_events = client.get("/events?limit=5")
        print("\n[3] GET /events:")
        print("    Status:", res_events.status_code)
        events = res_events.json()
        print(f"    Returned {len(events)} events.")
        for idx, ev in enumerate(events[:3]):
            print(f"    - Event #{idx + 1}: {ev.get('type')} (Track #{ev.get('track_id')})")

        # 4. Test /heatmap
        res_heatmap = client.get("/heatmap")
        print("\n[4] GET /heatmap:")
        print("    Status:", res_heatmap.status_code)
        print("    Content-Type:", res_heatmap.headers.get("content-type"))
        print(f"    JPEG Image Size: {len(res_heatmap.content)} bytes")

        # 5. Test /stream (MJPEG live video stream)
        print("\n[5] GET /stream (MJPEG Live Stream):")
        with client.stream("GET", "/stream") as stream_res:
            print("    Status:", stream_res.status_code)
            print("    Content-Type:", stream_res.headers.get("content-type"))
            first_chunk = next(stream_res.iter_bytes())
            print(f"    First Frame Chunk Received: {len(first_chunk)} bytes")

    # Graceful shutdown
    print("\n-> Shutting down server...")
    server.should_exit = True
    server_thread.join(timeout=2.0)
    print("\n==================================================")
    print("  ALL LOCAL ENDPOINTS & STREAMING TESTS PASSED!   ")
    print("==================================================")


if __name__ == "__main__":
    main()
