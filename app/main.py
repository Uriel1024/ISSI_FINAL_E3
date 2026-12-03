"""Aplicación FastAPI + Uvicorn para detección de personas con VisionModel (PyTorch)."""

from __future__ import annotations

import asyncio
import base64
import json
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.detector import (
    ASSETS_DIR,
    BASE_DIR,
    DEFAULT_MODEL,
    PersonDetector,
    VideoJob,
    annotate_frame,
    create_browser_video_writer,
    list_available_models,
    process_video_job,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
OUTPUTS_DIR = DATA_DIR / "outputs"

ALLOWED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

detector = PersonDetector()
video_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="vision-video")
video_jobs: dict[str, VideoJob] = {}
jobs_lock = threading.Lock()


class CameraStartRequest(BaseModel):
    """Parámetros para iniciar una cámara local del servidor o stream RTSP/HTTP."""

    source: str = Field(default="0", description="Índice de cámara (0, 1...) o URL RTSP/HTTP")
    model_name: str = Field(default=DEFAULT_MODEL)
    conf: float = Field(default=0.35, ge=0.05, le=0.95)
    iou: float = Field(default=0.45, ge=0.05, le=0.95)
    imgsz: int = Field(default=640, ge=160, le=1280)
    track: bool = Field(default=True)


class ServerCameraManager:
    """Gestiona una captura en tiempo real desde cámara local del servidor o RTSP."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None
        self._source: str = "0"
        self._model_name: str = DEFAULT_MODEL
        self._conf: float = 0.35
        self._iou: float = 0.45
        self._imgsz: int = 640
        self._track: bool = True

        self._latest_jpeg: bytes | None = None
        self._latest_stats: dict[str, Any] = {
            "running": False,
            "recording": False,
            "person_count": 0,
            "inference_ms": 0.0,
            "fps": 0.0,
            "detections": [],
            "error": None,
            "recording_url": None,
        }
        self._writer: cv2.VideoWriter | None = None
        self._recording_path: Path | None = None
        self._recording_started_at: float | None = None

    def start(self, req: CameraStartRequest) -> dict[str, Any]:
        """Inicia el hilo de captura en vivo."""
        self.stop()
        with self._lock:
            self._source = req.source.strip() or "0"
            self._model_name = req.model_name
            self._conf = req.conf
            self._iou = req.iou
            self._imgsz = req.imgsz
            self._track = req.track
            self._latest_jpeg = None
            self._latest_stats = {
                "running": True,
                "recording": False,
                "source": self._source,
                "model": self._model_name,
                "person_count": 0,
                "inference_ms": 0.0,
                "fps": 0.0,
                "detections": [],
                "error": None,
                "recording_url": None,
            }
            self._running = True
            self._thread = threading.Thread(target=self._run_loop, daemon=True, name="server-camera")
            self._thread.start()
        return self.status()

    def stop(self) -> dict[str, Any]:
        """Detiene la captura y cualquier grabación activa."""
        with self._lock:
            self._running = False
            thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)
        self.stop_recording()
        with self._lock:
            self._latest_stats["running"] = False
            self._latest_stats["recording"] = False
        return self.status()

    def start_recording(self) -> dict[str, Any]:
        """Inicia la grabación del stream anotado en data/outputs/."""
        with self._lock:
            if not self._running:
                raise HTTPException(status_code=400, detail="Primero inicia la cámara del servidor.")
            if self._writer is not None:
                return self.status()
            self._recording_started_at = time.time()
            self._latest_stats["recording"] = True
            self._latest_stats["recording_url"] = None
        return self.status()

    def stop_recording(self) -> dict[str, Any]:
        """Finaliza la grabación activa y devuelve la URL descargable."""
        with self._lock:
            writer = self._writer
            rec_path = self._recording_path
            self._writer = None
            self._recording_path = None
            self._recording_started_at = None
            self._latest_stats["recording"] = False
            if writer is not None:
                writer.release()
            if rec_path is not None and rec_path.exists():
                self._latest_stats["recording_url"] = f"/api/outputs/{rec_path.name}"
        return self.status()

    def status(self) -> dict[str, Any]:
        """Devuelve una copia del estado actual."""
        with self._lock:
            data = dict(self._latest_stats)
            if self._recording_started_at is not None:
                data["recording_sec"] = round(time.time() - self._recording_started_at, 1)
            else:
                data["recording_sec"] = 0.0
            return data

    def latest_frame_jpeg(self) -> bytes | None:
        """Devuelve el último frame anotado en JPEG."""
        with self._lock:
            return self._latest_jpeg

    def _run_loop(self) -> None:
        source_val: int | str = int(self._source) if self._source.isdigit() else self._source
        cap = cv2.VideoCapture(source_val)
        session_model = None

        try:
            if not cap.isOpened():
                with self._lock:
                    self._latest_stats["error"] = f"No se pudo abrir la fuente de cámara: {self._source}"
                    self._latest_stats["running"] = False
                    self._running = False
                return

            if self._track:
                session_model, _ = detector.create_session_model(self._model_name)

            last_ts = time.perf_counter()
            fps_smooth = 0.0

            while True:
                with self._lock:
                    if not self._running:
                        break
                    conf = self._conf
                    iou = self._iou
                    imgsz = self._imgsz
                    track = self._track
                    model_name = self._model_name
                    wants_record = bool(self._latest_stats.get("recording"))

                ok, frame = cap.read()
                if not ok or frame is None:
                    time.sleep(0.03)
                    continue

                res = detector.detect_frame(
                    frame,
                    model_name=model_name,
                    conf=conf,
                    iou=iou,
                    imgsz=imgsz,
                    track=track,
                    session_model=session_model,
                )
                annotated = annotate_frame(frame, res.detections, show_labels=True, show_conf=True, show_hud=True)

                if wants_record:
                    with self._lock:
                        if self._writer is None:
                            stem = f"camera_{uuid.uuid4().hex[:8]}"
                            h, w = annotated.shape[:2]
                            self._writer, self._recording_path = create_browser_video_writer(
                                OUTPUTS_DIR, stem, 15.0, w, h
                            )
                        self._writer.write(annotated)

                ok_jpg, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 82])
                now = time.perf_counter()
                inst_fps = 1.0 / max(1e-4, now - last_ts)
                last_ts = now
                fps_smooth = inst_fps if fps_smooth == 0.0 else (fps_smooth * 0.8 + inst_fps * 0.2)

                with self._lock:
                    if ok_jpg:
                        self._latest_jpeg = buf.tobytes()
                    self._latest_stats.update(
                        {
                            "person_count": res.person_count,
                            "inference_ms": res.inference_ms,
                            "fps": round(fps_smooth, 1),
                            "detections": res.detections,
                            "width": res.width,
                            "height": res.height,
                            "error": None,
                        }
                    )
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._latest_stats["error"] = str(exc)
        finally:
            cap.release()
            self.stop_recording()
            with self._lock:
                self._running = False
                self._latest_stats["running"] = False


camera_manager = ServerCameraManager()


def sanitize_filename(name: str) -> str:
    """Normaliza un nombre de archivo eliminando rutas y caracteres inseguros."""
    base = Path(name or "archivo").name
    return re.sub(r"[^A-Za-z0-9._-]", "_", base)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Inicializa directorios y precarga el modelo por defecto."""
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    await asyncio.to_thread(detector.warmup, DEFAULT_MODEL)
    yield
    camera_manager.stop()
    video_executor.shutdown(wait=False)


app = FastAPI(
    title="Detector de Personas · VisionModel",
    description="Detección de personas en imágenes, videos y tiempo real con VisionModel (PyTorch) y Uvicorn.",
    version="1.0.0",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
async def index() -> FileResponse:
    """Sirve la interfaz web principal."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict[str, Any]:
    """Estado del servicio, versión de PyTorch y modelos disponibles."""
    return {
        "status": "ok",
        "engine": "VisionModel (PyTorch)",
        "torch_version": torch.__version__,
        "default_model": DEFAULT_MODEL,
        "models": list_available_models(),
    }


@app.get("/api/samples")
async def list_samples() -> dict[str, Any]:
    """Lista imágenes de ejemplo incluidas en vision_model/assets."""
    samples = []
    if ASSETS_DIR.exists():
        for file_path in sorted(ASSETS_DIR.iterdir()):
            if file_path.suffix.lower() in ALLOWED_IMAGE_EXTS:
                samples.append(
                    {
                        "name": file_path.name,
                        "url": f"/api/samples/{file_path.name}",
                    }
                )
    return {"samples": samples}


@app.get("/api/samples/{sample_name}")
async def get_sample(sample_name: str) -> FileResponse:
    """Devuelve una imagen de ejemplo del repositorio local."""
    safe_name = Path(sample_name).name
    sample_path = ASSETS_DIR / safe_name
    if not sample_path.exists() or sample_path.suffix.lower() not in ALLOWED_IMAGE_EXTS:
        raise HTTPException(status_code=404, detail="Imagen de ejemplo no encontrada.")
    return FileResponse(sample_path)


@app.post("/api/detect/image")
async def detect_image(
    file: UploadFile | None = File(default=None),
    sample_name: str | None = Form(default=None),
    model_name: str = Form(default=DEFAULT_MODEL),
    conf: float = Form(default=0.35),
    iou: float = Form(default=0.45),
    imgsz: int = Form(default=640),
    show_labels: bool = Form(default=True),
    show_conf: bool = Form(default=True),
) -> dict[str, Any]:
    """Detecta personas en una imagen subida o en una imagen de ejemplo."""
    if file is not None and file.filename:
        raw_bytes = await file.read()
        source_name = sanitize_filename(file.filename)
    elif sample_name:
        safe_sample = Path(sample_name).name
        sample_path = ASSETS_DIR / safe_sample
        if not sample_path.exists():
            raise HTTPException(status_code=404, detail="Imagen de ejemplo no encontrada.")
        raw_bytes = sample_path.read_bytes()
        source_name = safe_sample
    else:
        raise HTTPException(status_code=400, detail="Debes subir una imagen o elegir un ejemplo.")

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="No se pudo decodificar la imagen enviada.")

    conf_clamped = max(0.05, min(0.95, float(conf)))
    iou_clamped = max(0.05, min(0.95, float(iou)))
    imgsz_clamped = max(160, min(1280, int(imgsz)))

    result = await asyncio.to_thread(
        detector.detect_frame,
        image,
        model_name,
        conf_clamped,
        iou_clamped,
        imgsz_clamped,
    )
    annotated = annotate_frame(
        image,
        result.detections,
        show_labels=show_labels,
        show_conf=show_conf,
        show_hud=False,
    )

    out_name = f"img_{uuid.uuid4().hex[:10]}.jpg"
    out_path = OUTPUTS_DIR / out_name
    ok_enc, encoded = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok_enc:
        raise HTTPException(status_code=500, detail="Error al codificar la imagen anotada.")
    out_bytes = encoded.tobytes()
    out_path.write_bytes(out_bytes)

    b64_img = base64.b64encode(out_bytes).decode("ascii")
    return {
        "filename": source_name,
        "model": result.model,
        "person_count": result.person_count,
        "detections": result.detections,
        "inference_ms": result.inference_ms,
        "width": result.width,
        "height": result.height,
        "annotated_image": f"data:image/jpeg;base64,{b64_img}",
        "download_url": f"/api/outputs/{out_name}",
    }


@app.post("/api/detect/video")
async def detect_video(
    file: UploadFile = File(...),
    model_name: str = Form(default=DEFAULT_MODEL),
    conf: float = Form(default=0.35),
    iou: float = Form(default=0.45),
    imgsz: int = Form(default=640),
    stride: int = Form(default=1),
    track: bool = Form(default=True),
) -> dict[str, Any]:
    """Recibe un video, lanza su procesamiento en segundo plano y devuelve job_id."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Nombre de archivo inválido.")

    safe_name = sanitize_filename(file.filename)
    ext = Path(safe_name).suffix.lower() or ".mp4"
    if ext not in ALLOWED_VIDEO_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Formato de video no soportado ({ext}). Usa MP4, WebM, MOV, AVI o MKV.",
        )

    job_id = f"vid_{uuid.uuid4().hex[:10]}"
    upload_path = UPLOADS_DIR / f"{job_id}_{safe_name}"

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="El archivo de video está vacío.")
    upload_path.write_bytes(content)

    job = VideoJob(
        job_id=job_id,
        filename=safe_name,
        model=model_name,
        conf=max(0.05, min(0.95, float(conf))),
        iou=max(0.05, min(0.95, float(iou))),
        imgsz=max(160, min(1280, int(imgsz))),
        stride=max(1, min(10, int(stride))),
        track=bool(track),
    )
    with jobs_lock:
        video_jobs[job_id] = job

    video_executor.submit(process_video_job, job, upload_path, OUTPUTS_DIR, detector)
    return {"job_id": job_id, "status": job.status}


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str) -> dict[str, Any]:
    """Consulta el progreso y resultados de un trabajo de video."""
    with jobs_lock:
        job = video_jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Trabajo no encontrado.")

    return {
        "job_id": job.job_id,
        "filename": job.filename,
        "model": job.model,
        "status": job.status,
        "progress": job.progress,
        "total_frames": job.total_frames,
        "processed_frames": job.processed_frames,
        "fps": job.fps,
        "width": job.width,
        "height": job.height,
        "duration_sec": job.duration_sec,
        "max_persons": job.max_persons,
        "avg_persons": job.avg_persons,
        "total_person_detections": job.total_person_detections,
        "unique_track_ids": job.unique_track_ids,
        "track": job.track,
        "stride": job.stride,
        "elapsed_sec": job.elapsed_sec,
        "timeline": job.timeline,
        "output_url": f"/api/outputs/{job.output_filename}" if job.output_filename else None,
        "thumbnail_url": f"/api/outputs/{job.thumbnail_filename}" if job.thumbnail_filename else None,
        "error": job.error,
    }


@app.get("/api/outputs/{filename}")
async def get_output(filename: str) -> FileResponse:
    """Sirve imágenes o videos anotados generados por la aplicación."""
    safe_name = Path(filename).name
    target = OUTPUTS_DIR / safe_name
    if not target.exists():
        raise HTTPException(status_code=404, detail="Archivo de salida no encontrado.")

    ext = target.suffix.lower()
    media_map = {
        ".webm": "video/webm",
        ".mp4": "video/mp4",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
    }
    return FileResponse(target, media_type=media_map.get(ext, "application/octet-stream"), filename=safe_name)


@app.websocket("/ws/detect")
async def ws_detect(websocket: WebSocket) -> None:
    """WebSocket para detección de personas en tiempo real desde cámara web o grabación."""
    await websocket.accept()

    params = websocket.query_params
    config = {
        "model": params.get("model", DEFAULT_MODEL),
        "conf": max(0.05, min(0.95, float(params.get("conf", 0.35)))),
        "iou": max(0.05, min(0.95, float(params.get("iou", 0.45)))),
        "imgsz": max(160, min(1280, int(params.get("imgsz", 640)))),
        "track": params.get("track", "false").lower() == "true",
        "return_image": params.get("return_image", "false").lower() == "true",
    }

    session_model = None
    session_model_name = None

    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break

            if message.get("text") is not None:
                try:
                    payload = json.loads(message["text"])
                except json.JSONDecodeError:
                    continue
                if "model" in payload:
                    config["model"] = str(payload["model"])
                    session_model = None
                if "conf" in payload:
                    config["conf"] = max(0.05, min(0.95, float(payload["conf"])))
                if "iou" in payload:
                    config["iou"] = max(0.05, min(0.95, float(payload["iou"])))
                if "imgsz" in payload:
                    config["imgsz"] = max(160, min(1280, int(payload["imgsz"])))
                if "track" in payload:
                    new_track = bool(payload["track"])
                    if new_track != config["track"]:
                        session_model = None
                    config["track"] = new_track
                if "return_image" in payload:
                    config["return_image"] = bool(payload["return_image"])
                await websocket.send_json({"type": "config_ack", "config": config})
                continue

            frame_bytes = message.get("bytes")
            if not frame_bytes:
                continue

            arr = np.frombuffer(frame_bytes, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue

            if config["track"] and (session_model is None or session_model_name != config["model"]):
                session_model, session_model_name = await asyncio.to_thread(
                    detector.create_session_model, config["model"]
                )

            res = await asyncio.to_thread(
                detector.detect_frame,
                frame,
                config["model"],
                config["conf"],
                config["iou"],
                config["imgsz"],
                config["track"],
                session_model if config["track"] else None,
            )

            reply: dict[str, Any] = {
                "type": "detections",
                "person_count": res.person_count,
                "detections": res.detections,
                "inference_ms": res.inference_ms,
                "width": res.width,
                "height": res.height,
                "model": res.model,
            }

            if config["return_image"]:
                annotated = annotate_frame(frame, res.detections, show_labels=True, show_conf=True, show_hud=True)
                ok_enc, enc = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok_enc:
                    reply["annotated_image"] = "data:image/jpeg;base64," + base64.b64encode(enc.tobytes()).decode("ascii")

            await websocket.send_json(reply)
    except WebSocketDisconnect:
        pass


@app.post("/api/camera/start")
async def camera_start(req: CameraStartRequest) -> dict[str, Any]:
    """Inicia la captura de cámara local del servidor o stream RTSP."""
    return await asyncio.to_thread(camera_manager.start, req)


@app.post("/api/camera/stop")
async def camera_stop() -> dict[str, Any]:
    """Detiene la captura de cámara del servidor."""
    return await asyncio.to_thread(camera_manager.stop)


@app.get("/api/camera/status")
async def camera_status() -> dict[str, Any]:
    """Obtiene métricas en vivo de la cámara del servidor."""
    return camera_manager.status()


@app.post("/api/camera/record/start")
async def camera_record_start() -> dict[str, Any]:
    """Comienza a grabar el stream anotado de la cámara del servidor."""
    return camera_manager.start_recording()


@app.post("/api/camera/record/stop")
async def camera_record_stop() -> dict[str, Any]:
    """Detiene la grabación y genera el enlace de descarga."""
    return camera_manager.stop_recording()


@app.get("/api/camera/stream")
async def camera_stream() -> StreamingResponse:
    """Entrega el stream MJPEG anotado de la cámara del servidor."""

    async def frame_generator():
        while True:
            status = camera_manager.status()
            if not status.get("running"):
                break
            jpg = camera_manager.latest_frame_jpeg()
            if jpg is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                )
            await asyncio.sleep(0.04)

    return StreamingResponse(frame_generator(), media_type="multipart/x-mixed-replace; boundary=frame")
