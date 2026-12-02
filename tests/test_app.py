"""Pruebas de integración para los endpoints de imágenes, videos y WebSocket."""

from __future__ import annotations

import io
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.main import ASSETS_DIR, app


def _make_sample_video_bytes() -> bytes:
    """Genera un video corto en memoria usando frames de bus.jpg para probar detección."""
    img = cv2.imread(str(ASSETS_DIR / "bus.jpg"))
    assert img is not None
    h, w = img.shape[:2]
    tmp_path = Path("/tmp/test_person_clip.mp4")
    writer = cv2.VideoWriter(str(tmp_path), cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (w, h))
    assert writer.isOpened()
    for _ in range(8):
        writer.write(img)
    writer.release()
    data = tmp_path.read_bytes()
    tmp_path.unlink(missing_ok=True)
    return data


def test_app_endpoints() -> None:
    with TestClient(app) as client:
        # 1. Interfaz y salud
        r_home = client.get("/")
        assert r_home.status_code == 200
        assert "VisionPerson YOLO" in r_home.text

        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        health_data = r_health.json()
        assert health_data["status"] == "ok"
        assert len(health_data["models"]) >= 1

        # 2. Ejemplos
        r_samples = client.get("/api/samples")
        assert r_samples.status_code == 200
        sample_names = [s["name"] for s in r_samples.json()["samples"]]
        assert "bus.jpg" in sample_names

        # 3. Detección en imagen (ejemplo bus.jpg y upload)
        r_img_sample = client.post("/api/detect/image", data={"sample_name": "bus.jpg", "conf": "0.35"})
        assert r_img_sample.status_code == 200
        img_res = r_img_sample.json()
        assert img_res["person_count"] >= 3
        assert img_res["annotated_image"].startswith("data:image/jpeg;base64,")
        r_out_img = client.get(img_res["download_url"])
        assert r_out_img.status_code == 200
        assert len(r_out_img.content) > 1000

        bus_bytes = (ASSETS_DIR / "bus.jpg").read_bytes()
        r_img_upload = client.post(
            "/api/detect/image",
            files={"file": ("bus.jpg", io.BytesIO(bus_bytes), "image/jpeg")},
            data={"conf": "0.35"},
        )
        assert r_img_upload.status_code == 200
        assert r_img_upload.json()["person_count"] >= 3

        # 4. Detección en video con tracking
        vid_bytes = _make_sample_video_bytes()
        r_vid = client.post(
            "/api/detect/video",
            files={"file": ("clip.mp4", io.BytesIO(vid_bytes), "video/mp4")},
            data={"conf": "0.35", "stride": "2", "track": "true"},
        )
        assert r_vid.status_code == 200
        job_id = r_vid.json()["job_id"]

        job_data = {}
        for _ in range(60):
            r_job = client.get(f"/api/jobs/{job_id}")
            assert r_job.status_code == 200
            job_data = r_job.json()
            if job_data["status"] in ("completed", "failed"):
                break
            time.sleep(0.25)

        assert job_data["status"] == "completed", job_data.get("error")
        assert job_data["max_persons"] >= 3
        assert job_data["total_frames"] == 8
        assert job_data["output_url"] is not None

        r_out_vid = client.get(job_data["output_url"])
        assert r_out_vid.status_code == 200
        assert len(r_out_vid.content) > 1000

        # 5. Tiempo real por WebSocket
        with client.websocket_connect("/ws/detect?model=yolo26n.pt&conf=0.35&track=true") as ws:
            ws.send_json({"conf": 0.3, "track": True})
            ack = ws.receive_json()
            assert ack["type"] == "config_ack"

            ws.send_bytes(bus_bytes)
            det_msg = ws.receive_json()
            assert det_msg["type"] == "detections"
            assert det_msg["person_count"] >= 3
            assert len(det_msg["detections"]) == det_msg["person_count"]


if __name__ == "__main__":
    test_app_endpoints()
    print("ALL TESTS PASSED")
