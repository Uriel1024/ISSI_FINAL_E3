"""Módulo de detección y seguimiento de personas con Ultralytics YOLO."""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = BASE_DIR / "weights"

# Evita errores si ~/.config/Ultralytics no es escribible en entornos restringidos.
os.environ.setdefault("YOLO_CONFIG_DIR", str(BASE_DIR / ".ultralytics"))

import ultralytics  # noqa: E402
from ultralytics import YOLO  # noqa: E402

_LOCAL_ASSETS_DIR = BASE_DIR / "modelo" / "ultralytics" / "assets"
ASSETS_DIR = (
    _LOCAL_ASSETS_DIR
    if _LOCAL_ASSETS_DIR.exists()
    else Path(ultralytics.__file__).resolve().parent / "assets"
)

PERSON_CLASS_ID = 0
DEFAULT_MODEL = "yolo26n.pt"
AVAILABLE_MODELS = [
    {"id": "yolo26n.pt", "label": "YOLO26 Nano (Rápido · Recomendado)"},
    {"id": "yolo26s.pt", "label": "YOLO26 Small (Mayor precisión)"},
    {"id": "yolo11n.pt", "label": "YOLO11 Nano (Ligero)"},
]

# Paleta de colores BGR para personas / IDs de seguimiento.
BOX_PALETTE = [
    (116, 232, 34),   # verde neón
    (255, 200, 56),   # cyan/celeste
    (80, 175, 255),   # naranja cálido
    (235, 130, 255),  # magenta suave
    (120, 255, 210),  # menta
    (255, 145, 110),  # azul cielo
]


@dataclass
class DetectionResult:
    """Resultado estructurado de detección de personas en un frame o imagen."""

    person_count: int
    detections: list[dict[str, Any]]
    inference_ms: float
    width: int
    height: int
    model: str


@dataclass
class VideoJob:
    """Estado y métricas de un trabajo de procesamiento de video."""

    job_id: str
    filename: str
    model: str
    conf: float
    iou: float
    imgsz: int
    stride: int
    track: bool
    status: str = "queued"
    progress: float = 0.0
    total_frames: int = 0
    processed_frames: int = 0
    fps: float = 0.0
    width: int = 0
    height: int = 0
    duration_sec: float = 0.0
    max_persons: int = 0
    avg_persons: float = 0.0
    total_person_detections: int = 0
    unique_track_ids: int = 0
    timeline: list[dict[str, Any]] = field(default_factory=list)
    output_filename: str | None = None
    thumbnail_filename: str | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    elapsed_sec: float = 0.0


def resolve_model_path(model_name: str) -> Path:
    """Valida y resuelve la ruta de un archivo de pesos dentro de weights/."""
    clean_name = Path(model_name or DEFAULT_MODEL).name
    if not clean_name.endswith(".pt"):
        clean_name = DEFAULT_MODEL
    candidate = WEIGHTS_DIR / clean_name
    if candidate.exists():
        return candidate
    fallback = WEIGHTS_DIR / DEFAULT_MODEL
    if fallback.exists():
        return fallback
    return Path(clean_name)


def list_available_models() -> list[dict[str, Any]]:
    """Devuelve los modelos disponibles en weights/ junto con su metadata."""
    models: list[dict[str, Any]] = []
    known_ids = {item["id"]: item["label"] for item in AVAILABLE_MODELS}

    for item in AVAILABLE_MODELS:
        path = WEIGHTS_DIR / item["id"]
        models.append(
            {
                "id": item["id"],
                "label": item["label"],
                "downloaded": path.exists(),
                "size_mb": round(path.stat().st_size / (1024 * 1024), 2) if path.exists() else None,
            }
        )

    if WEIGHTS_DIR.exists():
        for extra in sorted(WEIGHTS_DIR.glob("*.pt")):
            if extra.name not in known_ids:
                models.append(
                    {
                        "id": extra.name,
                        "label": extra.name,
                        "downloaded": True,
                        "size_mb": round(extra.stat().st_size / (1024 * 1024), 2),
                    }
                )
    return models


def extract_person_detections(result: Any, width: int, height: int) -> list[dict[str, Any]]:
    """Extrae las detecciones de personas de un objeto Results de Ultralytics."""
    detections: list[dict[str, Any]] = []
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return detections

    xyxy_list = boxes.xyxy.cpu().tolist()
    conf_list = boxes.conf.cpu().tolist()
    cls_list = boxes.cls.cpu().tolist()
    id_list = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(xyxy_list)

    for idx, (xyxy, conf, cls_id, track_id) in enumerate(zip(xyxy_list, conf_list, cls_list, id_list)):
        if int(cls_id) != PERSON_CLASS_ID:
            continue
        x1, y1, x2, y2 = [float(v) for v in xyxy]
        x1_c = max(0.0, min(float(width), x1))
        y1_c = max(0.0, min(float(height), y1))
        x2_c = max(0.0, min(float(width), x2))
        y2_c = max(0.0, min(float(height), y2))

        detections.append(
            {
                "index": idx + 1,
                "track_id": int(track_id) if track_id is not None else None,
                "label": "persona",
                "confidence": round(float(conf), 4),
                "bbox": [round(x1_c, 1), round(y1_c, 1), round(x2_c, 1), round(y2_c, 1)],
                "bbox_norm": [
                    round(x1_c / width, 5) if width else 0.0,
                    round(y1_c / height, 5) if height else 0.0,
                    round(x2_c / width, 5) if width else 0.0,
                    round(y2_c / height, 5) if height else 0.0,
                ],
                "area_px": round(max(0.0, x2_c - x1_c) * max(0.0, y2_c - y1_c), 1),
            }
        )
    return detections


def annotate_frame(
    frame: np.ndarray,
    detections: list[dict[str, Any]],
    show_labels: bool = True,
    show_conf: bool = True,
    show_hud: bool = False,
) -> np.ndarray:
    """Dibuja cajas delimitadoras y etiquetas limpias de personas sobre un frame BGR."""
    canvas = frame.copy()
    height, width = canvas.shape[:2]
    scale = max(width, height)
    thickness = max(2, int(round(scale / 420)))
    font_scale = max(0.5, min(1.0, scale / 1100))
    font_thickness = max(1, int(round(font_scale * 2)))

    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
        track_id = det.get("track_id")
        color_idx = track_id if track_id is not None else det["index"]
        color = BOX_PALETTE[color_idx % len(BOX_PALETTE)]

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)

        # Acentos en esquinas para legibilidad visual.
        corner_len = max(8, min(22, (x2 - x1) // 5, (y2 - y1) // 5))
        c_thick = thickness + 1
        for cx, cy, dx, dy in [
            (x1, y1, 1, 1),
            (x2, y1, -1, 1),
            (x1, y2, 1, -1),
            (x2, y2, -1, -1),
        ]:
            cv2.line(canvas, (cx, cy), (cx + dx * corner_len, cy), color, c_thick, cv2.LINE_AA)
            cv2.line(canvas, (cx, cy), (cx, cy + dy * corner_len), color, c_thick, cv2.LINE_AA)

        if not show_labels and not show_conf:
            continue

        parts: list[str] = []
        if show_labels:
            if track_id is not None:
                parts.append(f"ID {track_id}")
            else:
                parts.append(f"Persona #{det['index']}")
        if show_conf:
            parts.append(f"{det['confidence'] * 100:.0f}%")
        label_text = " · ".join(parts)

        (tw, th), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
        pad_x = 6
        pad_y = 5
        box_w = tw + pad_x * 2
        box_h = th + baseline + pad_y * 2

        label_y2 = y1 if y1 - box_h >= 0 else min(height, y1 + box_h)
        label_y1 = max(0, label_y2 - box_h)
        label_x1 = max(0, min(width - box_w, x1))
        label_x2 = min(width, label_x1 + box_w)

        cv2.rectangle(canvas, (label_x1, label_y1), (label_x2, label_y2), color, -1)
        text_y = label_y2 - baseline - pad_y
        cv2.putText(
            canvas,
            label_text,
            (label_x1 + pad_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (15, 18, 24),
            font_thickness,
            cv2.LINE_AA,
        )

    if show_hud:
        hud_text = f"Personas detectadas: {len(detections)}"
        hud_scale = max(0.6, font_scale)
        (hw, hh), hb = cv2.getTextSize(hud_text, cv2.FONT_HERSHEY_SIMPLEX, hud_scale, 2)
        cv2.rectangle(canvas, (14, 14), (14 + hw + 22, 14 + hh + hb + 18), (15, 20, 30), -1)
        cv2.rectangle(canvas, (14, 14), (14 + hw + 22, 14 + hh + hb + 18), (116, 232, 34), 2)
        cv2.putText(
            canvas,
            hud_text,
            (25, 14 + hh + 9),
            cv2.FONT_HERSHEY_SIMPLEX,
            hud_scale,
            (240, 246, 252),
            2,
            cv2.LINE_AA,
        )

    return canvas


def create_browser_video_writer(
    output_dir: Path, stem: str, fps: float, width: int, height: int
) -> tuple[cv2.VideoWriter, Path]:
    """Crea un VideoWriter priorizando codecs compatibles con <video> en navegadores."""
    safe_fps = fps if fps and 1.0 <= fps <= 120.0 else 25.0
    candidates = [
        ("VP80", ".webm"),
        ("VP90", ".webm"),
        ("avc1", ".mp4"),
        ("mp4v", ".mp4"),
    ]
    for fourcc_str, ext in candidates:
        out_path = output_dir / f"{stem}{ext}"
        writer = cv2.VideoWriter(
            str(out_path),
            cv2.VideoWriter_fourcc(*fourcc_str),
            safe_fps,
            (width, height),
        )
        if writer.isOpened():
            return writer, out_path
        writer.release()
        if out_path.exists():
            out_path.unlink(missing_ok=True)
    raise RuntimeError("No se pudo inicializar ningún codec de video compatible en OpenCV.")


class PersonDetector:
    """Gestor de modelos YOLO para detección de personas sin estado y por sesión."""

    def __init__(self) -> None:
        self._models: dict[str, YOLO] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._registry_lock = threading.Lock()

    def _get_shared_model(self, model_name: str) -> tuple[YOLO, threading.Lock, str]:
        resolved = resolve_model_path(model_name)
        key = resolved.name
        with self._registry_lock:
            if key not in self._models:
                self._models[key] = YOLO(str(resolved))
                self._locks[key] = threading.Lock()
            return self._models[key], self._locks[key], key

    def create_session_model(self, model_name: str) -> tuple[YOLO, str]:
        """Crea una instancia independiente de YOLO para sesiones con tracking persistente."""
        resolved = resolve_model_path(model_name)
        return YOLO(str(resolved)), resolved.name

    def warmup(self, model_name: str = DEFAULT_MODEL) -> str:
        """Precarga el modelo por defecto al arrancar el servidor."""
        model, lock, key = self._get_shared_model(model_name)
        dummy = np.zeros((320, 320, 3), dtype=np.uint8)
        with lock:
            model.predict(dummy, classes=[PERSON_CLASS_ID], imgsz=320, verbose=False)
        return key

    def detect_frame(
        self,
        frame: np.ndarray,
        model_name: str = DEFAULT_MODEL,
        conf: float = 0.35,
        iou: float = 0.45,
        imgsz: int = 640,
        track: bool = False,
        session_model: YOLO | None = None,
    ) -> DetectionResult:
        """Ejecuta detección (o tracking si session_model está activo) de personas."""
        height, width = frame.shape[:2]
        t0 = time.perf_counter()

        if session_model is not None:
            model = session_model
            key = Path(getattr(model, "ckpt_path", model_name) or model_name).name
            if track:
                results = model.track(
                    frame,
                    classes=[PERSON_CLASS_ID],
                    conf=conf,
                    iou=iou,
                    imgsz=imgsz,
                    persist=True,
                    tracker="bytetrack.yaml",
                    verbose=False,
                )
            else:
                results = model.predict(
                    frame,
                    classes=[PERSON_CLASS_ID],
                    conf=conf,
                    iou=iou,
                    imgsz=imgsz,
                    verbose=False,
                )
        else:
            model, lock, key = self._get_shared_model(model_name)
            with lock:
                results = model.predict(
                    frame,
                    classes=[PERSON_CLASS_ID],
                    conf=conf,
                    iou=iou,
                    imgsz=imgsz,
                    verbose=False,
                )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        detections = extract_person_detections(results[0], width, height)
        return DetectionResult(
            person_count=len(detections),
            detections=detections,
            inference_ms=round(elapsed_ms, 2),
            width=width,
            height=height,
            model=key,
        )


def process_video_job(
    job: VideoJob,
    input_path: Path,
    output_dir: Path,
    detector: PersonDetector,
) -> None:
    """Procesa un archivo de video completo frame a frame y escribe el video anotado."""
    t_start = time.perf_counter()
    job.status = "processing"
    cap = cv2.VideoCapture(str(input_path))
    writer: cv2.VideoWriter | None = None

    try:
        if not cap.isOpened():
            raise RuntimeError("No se pudo abrir el archivo de video.")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if fps <= 0 or fps > 120:
            fps = 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        job.fps = round(fps, 2)
        job.width = width
        job.height = height
        job.total_frames = total_frames
        if total_frames > 0:
            job.duration_sec = round(total_frames / fps, 2)

        writer, out_path = create_browser_video_writer(output_dir, job.job_id, fps, width, height)
        job.output_filename = out_path.name

        session_model: YOLO | None = None
        if job.track:
            session_model, _ = detector.create_session_model(job.model)

        last_detections: list[dict[str, Any]] = []
        person_counts: list[int] = []
        unique_ids: set[int] = set()
        raw_timeline: list[dict[str, Any]] = []
        peak_count = -1
        peak_frame: np.ndarray | None = None

        frame_idx = 0
        stride = max(1, int(job.stride))

        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            if frame_idx % stride == 0:
                res = detector.detect_frame(
                    frame,
                    model_name=job.model,
                    conf=job.conf,
                    iou=job.iou,
                    imgsz=job.imgsz,
                    track=job.track,
                    session_model=session_model,
                )
                last_detections = res.detections

            for det in last_detections:
                if det.get("track_id") is not None:
                    unique_ids.add(int(det["track_id"]))

            count = len(last_detections)
            person_counts.append(count)
            annotated = annotate_frame(frame, last_detections, show_labels=True, show_conf=True, show_hud=True)
            writer.write(annotated)

            if count > peak_count:
                peak_count = count
                peak_frame = annotated

            raw_timeline.append(
                {
                    "frame": frame_idx + 1,
                    "time_sec": round((frame_idx + 1) / fps, 2),
                    "persons": count,
                }
            )

            frame_idx += 1
            job.processed_frames = frame_idx
            if total_frames > 0:
                job.progress = round(min(99.0, (frame_idx / total_frames) * 100.0), 1)

        if frame_idx == 0:
            raise RuntimeError("El video no contiene frames legibles.")

        if peak_frame is not None:
            thumb_name = f"{job.job_id}_thumb.jpg"
            cv2.imwrite(str(output_dir / thumb_name), peak_frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
            job.thumbnail_filename = thumb_name

        # Compactar timeline a máximo 120 puntos para respuestas ligeras.
        if len(raw_timeline) > 120:
            step = max(1, len(raw_timeline) // 120)
            job.timeline = raw_timeline[::step]
        else:
            job.timeline = raw_timeline

        job.total_frames = frame_idx
        job.duration_sec = round(frame_idx / fps, 2)
        job.max_persons = max(person_counts) if person_counts else 0
        job.avg_persons = round(sum(person_counts) / len(person_counts), 2) if person_counts else 0.0
        job.total_person_detections = sum(person_counts)
        job.unique_track_ids = len(unique_ids)
        job.progress = 100.0
        job.elapsed_sec = round(time.perf_counter() - t_start, 2)
        job.status = "completed"
    except Exception as exc:  # noqa: BLE001
        job.status = "failed"
        job.error = str(exc)
        job.elapsed_sec = round(time.perf_counter() - t_start, 2)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        input_path.unlink(missing_ok=True)
