"""Módulo de detección y seguimiento de personas con VisionModel (PyTorch)."""

from __future__ import annotations

import math
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
VISION_MODEL_DIR = BASE_DIR / "vision_model"
WEIGHTS_DIR = BASE_DIR / "weights"
ASSETS_DIR = VISION_MODEL_DIR / "assets"

if str(VISION_MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_MODEL_DIR))

from live_detect import preprocess_frame_bgr  # noqa: E402
from model import VisionModel  # noqa: E402
from postprocess import non_max_suppression, scale_boxes  # noqa: E402
from tracker import PersonTracker  # noqa: E402

PERSON_CLASS_ID = 0
DEFAULT_MODEL = "vision_model.pth"
AVAILABLE_MODELS = [
    {"id": "vision_model.pth", "label": "VisionModel PyTorch (5 clases · Personas)"},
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
class TrackingSession:
    """Estado de seguimiento por sesión (video, WebSocket o cámara del servidor)."""

    model_name: str
    tracker: PersonTracker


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


def align_imgsz(imgsz: int, stride: int = 32) -> int:
    """Ajusta el tamaño de entrada al múltiplo superior de `stride` requerido por el neck FPN/PAN."""
    return max(stride, math.ceil(int(imgsz) / stride) * stride)


def resolve_model_path(model_name: str) -> Path:
    """Valida y resuelve la ruta de un archivo de pesos .pth en vision_model/ o weights/."""
    clean_name = Path(model_name or DEFAULT_MODEL).name
    if not clean_name.endswith(".pth"):
        clean_name = DEFAULT_MODEL

    for directory in (VISION_MODEL_DIR, WEIGHTS_DIR):
        candidate = directory / clean_name
        if candidate.exists():
            return candidate

    fallback = VISION_MODEL_DIR / DEFAULT_MODEL
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"No se encontraron pesos de VisionModel en {VISION_MODEL_DIR / DEFAULT_MODEL}.")


def list_available_models() -> list[dict[str, Any]]:
    """Devuelve los modelos PyTorch disponibles en vision_model/ y weights/ junto con su metadata."""
    models: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for item in AVAILABLE_MODELS:
        path = VISION_MODEL_DIR / item["id"]
        if not path.exists() and WEIGHTS_DIR.exists():
            alt = WEIGHTS_DIR / item["id"]
            if alt.exists():
                path = alt
        seen_ids.add(item["id"])
        models.append(
            {
                "id": item["id"],
                "label": item["label"],
                "downloaded": path.exists(),
                "size_mb": round(path.stat().st_size / (1024 * 1024), 2) if path.exists() else None,
            }
        )

    for directory in (VISION_MODEL_DIR, WEIGHTS_DIR):
        if directory.exists():
            for extra in sorted(directory.glob("*.pth")):
                if extra.name not in seen_ids:
                    seen_ids.add(extra.name)
                    models.append(
                        {
                            "id": extra.name,
                            "label": extra.name,
                            "downloaded": True,
                            "size_mb": round(extra.stat().st_size / (1024 * 1024), 2),
                        }
                    )
    return models


def extract_person_detections(
    dets_tensor: torch.Tensor,
    width: int,
    height: int,
    track_ids: Sequence[int | None] | None = None,
) -> list[dict[str, Any]]:
    """Extrae las detecciones de personas de un tensor (K, 6) [x1, y1, x2, y2, conf, cls_id]."""
    detections: list[dict[str, Any]] = []
    if dets_tensor.numel() == 0:
        return detections

    rows = dets_tensor.detach().cpu().tolist()
    person_idx = 0
    for i, (x1, y1, x2, y2, conf, cls_id) in enumerate(rows):
        if int(cls_id) != PERSON_CLASS_ID:
            continue
        person_idx += 1
        track_id = track_ids[i] if track_ids is not None and i < len(track_ids) else None

        x1_c = max(0.0, min(float(width), float(x1)))
        y1_c = max(0.0, min(float(height), float(y1)))
        x2_c = max(0.0, min(float(width), float(x2)))
        y2_c = max(0.0, min(float(height), float(y2)))

        detections.append(
            {
                "index": person_idx,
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
    """Gestor de modelos VisionModel (PyTorch) para detección y seguimiento de personas."""

    def __init__(self) -> None:
        self._device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self._models: dict[str, VisionModel] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._registry_lock = threading.Lock()

    def _load_vision_model(self, weights_path: Path) -> VisionModel:
        """Instancia `VisionModel` y carga los pesos `.pth` en modo evaluación."""
        payload = torch.load(weights_path, map_location=self._device, weights_only=True)
        if isinstance(payload, dict) and "state_dict" in payload:
            nc = int(payload.get("nc", 5))
            scale = str(payload.get("scale", "n"))
            cls_channels = int(payload.get("cls_channels", 80))
            state_dict = payload["state_dict"]
        elif isinstance(payload, dict):
            nc, scale, cls_channels = 5, "n", 80
            state_dict = payload
        else:
            raise TypeError(f"Formato de checkpoint no soportado en {weights_path}.")

        model = VisionModel(nc=nc, scale=scale, cls_channels=cls_channels).to(self._device)
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        return model

    def _get_shared_model(self, model_name: str) -> tuple[VisionModel, threading.Lock, str]:
        resolved = resolve_model_path(model_name)
        key = resolved.name
        with self._registry_lock:
            if key not in self._models:
                self._models[key] = self._load_vision_model(resolved)
                self._locks[key] = threading.Lock()
            return self._models[key], self._locks[key], key

    def create_session_model(self, model_name: str) -> tuple[TrackingSession, str]:
        """Crea una sesión independiente con `PersonTracker` manteniendo el modelo compartido."""
        _, _, key = self._get_shared_model(model_name)
        session = TrackingSession(
            model_name=key,
            tracker=PersonTracker(iou_threshold=0.25, max_age=30, person_class_id=PERSON_CLASS_ID),
        )
        return session, key

    def warmup(self, model_name: str = DEFAULT_MODEL) -> str:
        """Precarga el modelo por defecto al arrancar el servidor."""
        model, lock, key = self._get_shared_model(model_name)
        dummy = np.zeros((320, 320, 3), dtype=np.uint8)
        tensor, _ = preprocess_frame_bgr(dummy, imgsz=320, device=self._device, use_fp16=False)
        with lock, torch.inference_mode():
            model(tensor)
        return key

    def detect_frame(
        self,
        frame: np.ndarray,
        model_name: str = DEFAULT_MODEL,
        conf: float = 0.35,
        iou: float = 0.45,
        imgsz: int = 640,
        track: bool = False,
        session_model: TrackingSession | None = None,
    ) -> DetectionResult:
        """Ejecuta detección (y tracking con `PersonTracker` si la sesión está activa) de personas."""
        height, width = frame.shape[:2]
        t0 = time.perf_counter()

        target_name = session_model.model_name if session_model is not None else model_name
        model, lock, key = self._get_shared_model(target_name)
        aligned_imgsz = align_imgsz(imgsz)
        tensor, ratio_pad = preprocess_frame_bgr(
            frame,
            imgsz=aligned_imgsz,
            device=self._device,
            use_fp16=False,
        )

        with lock, torch.inference_mode():
            preds, _ = model(tensor)
            dets = non_max_suppression(preds, conf_thres=conf, iou_thres=iou)[0]
            if dets.shape[0] > 0:
                dets[:, :4] = scale_boxes((aligned_imgsz, aligned_imgsz), dets[:, :4], (height, width), ratio_pad)

        if dets.shape[0] > 0:
            person_mask = dets[:, 5].long() == PERSON_CLASS_ID
            person_dets = dets[person_mask]
        else:
            person_dets = dets

        track_ids: list[int | None] | None = None
        if track and session_model is not None:
            track_ids = session_model.tracker.update(person_dets)

        detections = extract_person_detections(person_dets, width, height, track_ids=track_ids)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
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

        session_model: TrackingSession | None = None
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
