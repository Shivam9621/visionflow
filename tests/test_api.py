"""Tests for FastAPI endpoints using TestClient."""

from pathlib import Path

from fastapi.testclient import TestClient

from visionflow.api.app import create_app
from visionflow.config import PipelineConfig


def test_api_endpoints(synthetic_video_path: Path) -> None:
    """Test full suite of API endpoints using synthetic video source."""
    # Build test configuration pointing to synthetic video
    config = PipelineConfig()
    config.source.path = str(synthetic_video_path)
    config.source.type = "file"
    config.detector.confidence_threshold = 0.2

    app = create_app(config=config)

    with TestClient(app) as client:
        # 1. Health check
        res_health = client.get("/health")
        assert res_health.status_code == 200
        health_data = res_health.json()
        assert health_data["status"] in ("healthy", "idle")
        assert health_data["source"] == str(synthetic_video_path)
        assert "uptime_seconds" in health_data

        # 2. Metrics endpoint
        res_metrics = client.get("/metrics")
        assert res_metrics.status_code == 200
        metrics_data = res_metrics.json()
        assert "fps" in metrics_data
        assert "timings" in metrics_data
        assert "total_ms" in metrics_data["timings"]
        assert "in_count" in metrics_data
        assert "out_count" in metrics_data

        # 3. Events endpoint
        res_events = client.get("/events?limit=10")
        assert res_events.status_code == 200
        assert isinstance(res_events.json(), list)

        # 4. Dynamic zone configuration update
        update_payload = {
            "zones": [
                {
                    "name": "api_test_zone",
                    "polygon": [[50, 50], [250, 50], [250, 250], [50, 250]],
                    "alert_cooldown_sec": 4.0,
                    "min_dwell_time_sec": 1.5,
                }
            ]
        }
        res_update = client.post("/config/zones", json=update_payload)
        assert res_update.status_code == 200
        update_data = res_update.json()
        assert update_data["status"] == "success"
        assert "api_test_zone" in update_data["active_zones"]

        # Verify new zone is present in subsequent metrics
        res_metrics_after = client.get("/metrics")
        assert "api_test_zone" in res_metrics_after.json()["zone_occupancy"]

        # 5. Invalid zone update payload returns 422
        bad_payload = {"zones": [{"name": "bad_zone"}]}  # missing polygon
        res_bad = client.post("/config/zones", json=bad_payload)
        assert res_bad.status_code == 422

        # 6. Web console root page
        res_root = client.get("/")
        assert res_root.status_code == 200
        assert "VisionFlow" in res_root.text

        # 7. Stream endpoint headers verification
        with client.stream("GET", "/stream") as stream_res:
            assert stream_res.status_code == 200
            assert "multipart/x-mixed-replace" in stream_res.headers["content-type"]
            chunk = next(stream_res.iter_bytes())
            assert b"--frame" in chunk or len(chunk) > 0

        # 8. Heatmap image endpoint verification
        res_heatmap = client.get("/heatmap")
        assert res_heatmap.status_code == 200
        assert res_heatmap.headers["content-type"] == "image/jpeg"
        assert len(res_heatmap.content) > 0
