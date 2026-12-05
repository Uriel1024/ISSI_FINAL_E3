"""Pruebas de integración para los endpoints de imágenes, videos y WebSocket con VisionModel."""

from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import cv2
from fastapi.testclient import TestClient

from app.detector import CHEMA_MODEL_DIR, resolve_model_path
from app.main import ASSETS_DIR, app


def _make_sample_video_bytes() -> bytes:
    """Genera un video corto en memoria usando frames de sample.jpg para probar detección."""
    img = cv2.imread(str(ASSETS_DIR / "sample.jpg"))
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
    assert "ultralytics" not in sys.modules
    assert CHEMA_MODEL_DIR.name == "chema_model"
    assert ASSETS_DIR.parent == CHEMA_MODEL_DIR
    assert resolve_model_path("vision_model.pth").parent == CHEMA_MODEL_DIR
    assert Path(sys.modules["model"].__file__).resolve().parent == CHEMA_MODEL_DIR

    with TestClient(app) as client:
        # 1. Interfaz y salud
        r_home = client.get("/")
        assert r_home.status_code == 200
        assert "VisionPerson" in r_home.text
        assert "VisionPerson YOLO" not in r_home.text

        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        health_data = r_health.json()
        assert health_data["status"] == "ok"
        assert health_data["default_model"] == "vision_model.pth"
        assert health_data["engine"] == "VisionModel (PyTorch)"
        assert len(health_data["models"]) >= 1
        assert health_data["models"][0]["downloaded"] is True

        # 2. Ejemplos
        r_samples = client.get("/api/samples")
        assert r_samples.status_code == 200
        sample_names = [s["name"] for s in r_samples.json()["samples"]]
        assert "sample.jpg" in sample_names

        # 3. Detección en imagen (ejemplo sample.jpg y upload)
        r_img_sample = client.post("/api/detect/image", data={"sample_name": "sample.jpg", "conf": "0.35"})
        assert r_img_sample.status_code == 200
        img_res = r_img_sample.json()
        assert img_res["model"] == "vision_model.pth"
        assert img_res["person_count"] >= 3
        assert img_res["annotated_image"].startswith("data:image/jpeg;base64,")
        r_out_img = client.get(img_res["download_url"])
        assert r_out_img.status_code == 200
        assert len(r_out_img.content) > 1000

        sample_bytes = (ASSETS_DIR / "sample.jpg").read_bytes()
        r_img_upload = client.post(
            "/api/detect/image",
            files={"file": ("sample.jpg", io.BytesIO(sample_bytes), "image/jpeg")},
            data={"conf": "0.35", "imgsz": "400"},
        )
        assert r_img_upload.status_code == 200
        assert r_img_upload.json()["person_count"] >= 3

        # 4. Detección en video con tracking (PersonTracker)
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
        assert job_data["unique_track_ids"] >= 3
        assert job_data["total_frames"] == 8
        assert job_data["output_url"] is not None

        r_out_vid = client.get(job_data["output_url"])
        assert r_out_vid.status_code == 200
        assert len(r_out_vid.content) > 1000

        # 5. Tiempo real por WebSocket
        with client.websocket_connect("/ws/detect?model=vision_model.pth&conf=0.35&track=true") as ws:
            ws.send_json({"conf": 0.3, "track": True})
            ack = ws.receive_json()
            assert ack["type"] == "config_ack"

            ws.send_bytes(sample_bytes)
            det_msg = ws.receive_json()
            assert det_msg["type"] == "detections"
            assert det_msg["model"] == "vision_model.pth"
            assert det_msg["person_count"] >= 3
            assert len(det_msg["detections"]) == det_msg["person_count"]
            assert all(d["track_id"] is not None for d in det_msg["detections"])

    assert "ultralytics" not in sys.modules


if __name__ == "__main__":
    test_app_endpoints()
    print("ALL TESTS PASSED")
