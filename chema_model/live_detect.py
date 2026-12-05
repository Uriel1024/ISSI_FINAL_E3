# -*- coding: utf-8 -*-
"""
Deteccion en vivo en tiempo real con vision_model (camara web, videos e imagenes).

Soporta 5 clases: persona, carro, camion, autobus y telefono celular.
  - Camara web en vivo (`--source 0`, `1`, ...)
  - Archivos de video (`.mp4`, `.avi`, `.mkv`, `.mov`, URL RTSP)
  - Imagenes individuales (`.jpg`, `.png`, `.webp`)
  - Ventana nativa OpenCV o transmision en vivo en el navegador (`--web`)
  - Guardado del video o imagen anotada (`--save salida.mp4`)
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import sys
import threading
import time
import unicodedata
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from model import VisionModel
from postprocess import CLASS_NAMES_EN, CLASS_NAMES_ES, non_max_suppression, scale_boxes
from tracker import PersonTracker
from visualize import color_for_detection

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _default_weights_path() -> Path | None:
    candidate = _HERE / "vision_model.pth"
    return candidate if candidate.exists() else None


def _select_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _ascii_label(text: str) -> str:
    """Elimina acentos para compatibilidad limpia con cv2.putText (fuente Hershey)."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def _load_model(
    weights_path: Path | None,
    device: torch.device,
    lang: str,
    fp16: bool,
    allow_untrained: bool,
) -> tuple[VisionModel, list[str], bool]:
    model = VisionModel(nc=5, scale="n", cls_channels=80).to(device)
    class_names = list(CLASS_NAMES_ES if lang == "es" else CLASS_NAMES_EN)
    pretrained = False

    if weights_path is None:
        if not allow_untrained:
            raise FileNotFoundError(
                "No se encontraron pesos preentrenados (vision_model.pth).\n"
                "Verifica que vision_model.pth exista en la carpeta o pasa --allow-untrained."
            )
    else:
        if not weights_path.exists():
            raise FileNotFoundError(f"Archivo de pesos no encontrado: {weights_path}")
        payload = torch.load(weights_path, map_location=device, weights_only=True)
        if isinstance(payload, dict) and "state_dict" in payload:
            nc = int(payload.get("nc", 5))
            scale = str(payload.get("scale", "n"))
            cls_channels = int(payload.get("cls_channels", 80))
            if nc != model.nc or scale != model.scale or cls_channels != model.cls_channels:
                model = VisionModel(nc=nc, scale=scale, cls_channels=cls_channels).to(device)
            if nc == len(CLASS_NAMES_ES):
                class_names = list(CLASS_NAMES_ES if lang == "es" else CLASS_NAMES_EN)
            else:
                names_key = "names_en" if lang == "en" and "names_en" in payload else "names"
                names_raw = payload.get(names_key)
                if isinstance(names_raw, dict):
                    class_names = [str(names_raw[i]) for i in sorted(names_raw)]
                elif isinstance(names_raw, (list, tuple)):
                    class_names = [str(x) for x in names_raw]
            state_dict = payload["state_dict"]
        elif isinstance(payload, dict):
            state_dict = payload
        else:
            raise TypeError(f"Formato de checkpoint no soportado en {weights_path}")
        model.load_state_dict(state_dict, strict=True)
        pretrained = True

    model.eval()
    if fp16 and device.type == "cuda":
        model.half()
    return model, class_names, pretrained


def preprocess_frame_bgr(
    frame_bgr: np.ndarray,
    imgsz: int,
    device: torch.device,
    use_fp16: bool,
) -> tuple[torch.Tensor, tuple[tuple[float, float], tuple[int, int]]]:
    """Preprocesa un frame BGR de OpenCV con LetterBox rapido y lo pasa a GPU/CPU."""
    orig_h, orig_w = frame_bgr.shape[:2]
    r = min(imgsz / orig_h, imgsz / orig_w)
    new_w, new_h = max(round(orig_w * r), 1), max(round(orig_h * r), 1)
    dw = (imgsz - new_w) / 2.0
    dh = (imgsz - new_h) / 2.0

    top = round(dh - 0.1)
    left = round(dw - 0.1)

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    if (orig_w, orig_h) != (new_w, new_h):
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    top = max(0, top)
    left = max(0, left)
    bottom = max(0, imgsz - new_h - top)
    right = max(0, imgsz - new_w - left)
    padded = cv2.copyMakeBorder(rgb, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    if padded.shape[:2] != (imgsz, imgsz):
        padded = padded[:imgsz, :imgsz]

    tensor = torch.from_numpy(np.ascontiguousarray(padded.transpose(2, 0, 1))).to(device)
    tensor = tensor.half() if use_fp16 else tensor.float()
    tensor /= 255.0
    ratio_pad = ((new_h / orig_h, new_w / orig_w), (left, top))
    return tensor.unsqueeze(0), ratio_pad


def draw_boxes_cv2(
    frame_bgr: np.ndarray,
    detections: torch.Tensor,
    class_names: Sequence[str],
    fps: float,
    device_label: str,
    person_ids: Sequence[int | None] | None = None,
    total_persons: int | None = None,
    show_hints: bool = True,
) -> np.ndarray:
    """Dibuja recuadros, etiquetas de clase y HUD informativo sobre el frame BGR."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    lw = max(round(max(h, w) * 0.0028), 2)
    font_scale = max(min(max(h, w) / 1100.0, 0.9), 0.52)
    thickness = max(lw - 1, 1)

    dets = detections.detach().cpu().numpy() if len(detections) > 0 else np.empty((0, 6))
    for i, row in enumerate(dets):
        x1, y1, x2, y2, conf, cls_id_f = row[:6]
        cls_id = int(cls_id_f)
        ix1, iy1, ix2, iy2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))

        pid = person_ids[i] if person_ids is not None else None
        r, g, b = color_for_detection(cls_id, pid)
        color_bgr = (b, g, r)
        luma = 0.299 * r + 0.587 * g + 0.114 * b
        txt_bgr = (104, 31, 17) if luma > 150 else (255, 255, 255)

        raw_name = class_names[cls_id] if 0 <= cls_id < len(class_names) else f"cls_{cls_id}"
        label_raw = f"{raw_name} #{pid} {conf:.2f}" if pid is not None else f"{raw_name} {conf:.2f}"
        label = _ascii_label(label_raw)

        cv2.rectangle(out, (ix1, iy1), (ix2, iy2), color_bgr, lw, lineType=cv2.LINE_AA)

        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        pad = 4
        outside = iy1 - th - 2 * pad - baseline >= 0
        box_y1 = iy1 - th - 2 * pad - baseline if outside else iy1
        box_y2 = iy1 if outside else iy1 + th + 2 * pad + baseline
        box_x2 = min(ix1 + tw + 2 * pad, w - 1)
        cv2.rectangle(out, (ix1, box_y1), (box_x2, box_y2), color_bgr, -1)
        text_y = box_y2 - pad - baseline if outside else box_y1 + th + pad
        cv2.putText(
            out,
            label,
            (ix1 + pad, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            txt_bgr,
            thickness,
            lineType=cv2.LINE_AA,
        )

    hud_text = f"vision_model | {device_label} | FPS: {fps:4.1f} | Objetos: {len(dets)}"
    if total_persons is not None:
        hud_text += f" | Personas vistas: {total_persons}"
    (hw, hh), hb = cv2.getTextSize(hud_text, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 1)
    overlay = out.copy()
    cv2.rectangle(overlay, (10, 10), (24 + hw, 24 + hh + hb), (20, 24, 32), -1)
    cv2.addWeighted(overlay, 0.72, out, 0.28, 0, out)
    cv2.putText(out, hud_text, (16, 17 + hh), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 245, 255), 1, cv2.LINE_AA)

    if show_hints:
        hint = "q: salir | s: captura | espacio: pausa"
        (kw, kh), kb = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        y_top = max(0, h - kh - kb - 16)
        overlay2 = out.copy()
        cv2.rectangle(overlay2, (10, y_top), (22 + kw, h - 8), (20, 24, 32), -1)
        cv2.addWeighted(overlay2, 0.65, out, 0.35, 0, out)
        cv2.putText(out, hint, (16, h - 12 - kb), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (215, 225, 240), 1, cv2.LINE_AA)

    return out


class _StreamBuffer:
    """Buffer protegido por condicion para transmitir frames JPEG a clientes HTTP."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._jpeg: bytes | None = None
        self._seq = 0

    def update(self, frame_bgr: np.ndarray) -> None:
        ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok:
            with self._cond:
                self._jpeg = buf.tobytes()
                self._seq += 1
                self._cond.notify_all()

    def wait_next(self, last_seq: int, timeout: float = 2.0) -> tuple[bytes | None, int]:
        with self._cond:
            if self._seq == last_seq:
                self._cond.wait(timeout=timeout)
            return self._jpeg, self._seq


def _start_mjpeg_server(buffer: _StreamBuffer, port: int) -> ThreadingHTTPServer:
    html_bytes = (
        "<!doctype html><html lang='es'><head><meta charset='utf-8'>"
        "<title>vision_model En Vivo</title>"
        "<style>body{margin:0;background:#11141a;color:#e8eef8;font-family:sans-serif;"
        "display:flex;flex-direction:column;align-items:center;justify-content:center;min-height:100vh;}"
        "h2{margin:12px 0 8px;font-weight:600;}img{max-width:96vw;max-height:86vh;border-radius:8px;"
        "border:2px solid #2b3344;}</style></head><body>"
        "<h2>vision_model — Detección en Vivo</h2>"
        "<img src='/stream.mjpg' alt='Stream vision_model'/></body></html>"
    ).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            if self.path.startswith("/stream.mjpg"):
                self.send_response(200)
                self.send_header("Age", "0")
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
                self.end_headers()
                last_seq = -1
                try:
                    while True:
                        jpeg, seq = buffer.wait_next(last_seq, timeout=2.0)
                        if jpeg is None or seq == last_seq:
                            continue
                        last_seq = seq
                        self.wfile.write(b"--FRAME\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii"))
                        self.wfile.write(jpeg)
                        self.wfile.write(b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    return
            self.send_error(404)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deteccion de objetos en vivo con vision_model (camara, video o imagen)."
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Fuente: indice de camara ('0'), archivo de video (.mp4), URL RTSP o imagen.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=str(_default_weights_path()) if _default_weights_path() else None,
        help="Ruta a pesos .pth (por defecto vision_model.pth si existe).",
    )
    parser.add_argument("--allow-untrained", action="store_true", help="Permite ejecutar sin pesos preentrenados.")
    parser.add_argument("--imgsz", type=int, default=640, help="Tamano cuadrado de inferencia (por defecto 640).")
    parser.add_argument("--conf", type=float, default=0.25, help="Umbral de confianza.")
    parser.add_argument("--iou", type=float, default=0.45, help="Umbral IoU de NMS.")
    parser.add_argument("--device", type=str, default="auto", help="Dispositivo ('auto', 'cpu', 'cuda:0').")
    parser.add_argument("--fp16", action="store_true", help="Usa media precision FP16 en CUDA para mayor FPS.")
    parser.add_argument("--lang", choices=("es", "en"), default="es", help="Idioma de las etiquetas (es/en).")
    parser.add_argument("--save", type=Path, default=None, help="Ruta opcional para guardar video (.mp4) o imagen.")
    parser.add_argument("--no-show", action="store_true", help="No abre ventana grafica (util para procesar videos).")
    parser.add_argument("--web", action="store_true", help="Transmite en vivo via navegador (ideal en Wayland).")
    parser.add_argument("--port", type=int, default=8000, help="Puerto HTTP para modo --web (por defecto 8000).")
    return parser.parse_args()


def _detect_frame(
    model: VisionModel,
    frame_bgr: np.ndarray,
    imgsz: int,
    conf: float,
    iou: float,
    device: torch.device,
    use_fp16: bool,
) -> torch.Tensor:
    tensor, ratio_pad = preprocess_frame_bgr(frame_bgr, imgsz=imgsz, device=device, use_fp16=use_fp16)
    with torch.inference_mode():
        preds, _ = model(tensor)
        dets = non_max_suppression(preds, conf_thres=conf, iou_thres=iou)[0]
        if dets.shape[0] > 0:
            dets[:, :4] = scale_boxes((imgsz, imgsz), dets[:, :4], frame_bgr.shape[:2], ratio_pad)
    return dets


def main() -> None:
    args = parse_args()
    device = _select_device(args.device)
    use_fp16 = bool(args.fp16 and device.type == "cuda")
    weights_path = Path(args.weights) if args.weights else None

    model, class_names, pretrained = _load_model(
        weights_path=weights_path,
        device=device,
        lang=args.lang,
        fp16=use_fp16,
        allow_untrained=args.allow_untrained,
    )
    if not pretrained:
        print("[AVISO] Ejecutando con pesos aleatorios (--allow-untrained). Las cajas no seran reales.")

    source_str = args.source.strip()
    source_path = Path(source_str)
    is_image = source_path.is_file() and source_path.suffix.lower() in _IMAGE_EXTS

    if is_image:
        frame = cv2.imread(str(source_path))
        if frame is None:
            raise RuntimeError(f"No se pudo leer la imagen: {source_path}")
        t0 = time.perf_counter()
        dets = _detect_frame(model, frame, args.imgsz, args.conf, args.iou, device, use_fp16)
        dt = max(time.perf_counter() - t0, 1e-6)
        person_ids = PersonTracker().update(dets)
        annotated = draw_boxes_cv2(
            frame,
            dets,
            class_names,
            1.0 / dt,
            str(device),
            person_ids=person_ids,
            show_hints=False,
        )
        if args.save:
            args.save.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(args.save), annotated)
            print(f"Imagen guardada en: {args.save}")
        print(f"Objetos detectados: {len(dets)} ({1000.0 * dt:.1f} ms)")
        if not args.no_show:
            try:
                cv2.imshow("vision_model", annotated)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
            except cv2.error:
                print("[AVISO] No hay soporte de ventana grafica disponible. Usa --save o --no-show.")
        return

    cap_source: int | str = int(source_str) if source_str.isdigit() else source_str
    cap = cv2.VideoCapture(cap_source)
    if not cap.isOpened():
        raise RuntimeError(
            f"No se pudo abrir la fuente de video/camara: {args.source}\n"
            "Verifica que /dev/video0 exista o que la ruta del archivo de video sea correcta."
        )

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    out_fps = src_fps if src_fps and 1.0 <= src_fps <= 120.0 else 30.0
    writer: cv2.VideoWriter | None = None
    stream_buf: _StreamBuffer | None = None
    http_server: ThreadingHTTPServer | None = None

    if args.web:
        stream_buf = _StreamBuffer()
        http_server = _start_mjpeg_server(stream_buf, args.port)
        print(f"Transmision en vivo disponible en: http://127.0.0.1:{args.port}")
        print("Presiona Ctrl+C para detener.")

    window_name = "vision_model - Deteccion en Vivo"
    paused = False
    smooth_fps = 0.0
    frame_idx = 0
    last_annotated: np.ndarray | None = None
    snapshots_dir = _HERE / "outputs"
    tracker = PersonTracker(iou_threshold=0.25, max_age=30, person_class_id=0)

    try:
        while True:
            if not paused or last_annotated is None:
                ok, frame = cap.read()
                if not ok:
                    break

                t0 = time.perf_counter()
                dets = _detect_frame(model, frame, args.imgsz, args.conf, args.iou, device, use_fp16)
                person_ids = tracker.update(dets)
                dt = max(time.perf_counter() - t0, 1e-6)
                inst_fps = 1.0 / dt
                smooth_fps = inst_fps if smooth_fps == 0.0 else 0.9 * smooth_fps + 0.1 * inst_fps

                annotated = draw_boxes_cv2(
                    frame,
                    dets,
                    class_names,
                    smooth_fps,
                    str(device),
                    person_ids=person_ids,
                    total_persons=tracker.total_seen,
                    show_hints=not args.no_show and not args.web,
                )
                last_annotated = annotated
                frame_idx += 1

                if args.save is not None:
                    if writer is None:
                        args.save.parent.mkdir(parents=True, exist_ok=True)
                        fh, fw = annotated.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(str(args.save), fourcc, out_fps, (fw, fh))
                    writer.write(annotated)

                if stream_buf is not None:
                    stream_buf.update(annotated)

                if frame_idx % 30 == 0:
                    print(f"[Frame {frame_idx}] FPS: {smooth_fps:.1f} | Objetos detectados: {len(dets)}")
            else:
                annotated = last_annotated

            if not args.no_show and not args.web:
                try:
                    cv2.imshow(window_name, annotated)
                    key = cv2.waitKey(20 if paused else 1) & 0xFF
                except cv2.error as exc:
                    print(
                        "\n[AVISO] No se pudo abrir la ventana de OpenCV en este entorno grafico.\n"
                        f"Detalle: {exc}\n"
                        "Ejecuta con --web para verlo en tu navegador (http://127.0.0.1:8000),\n"
                        "o usa --no-show --save outputs/resultado.mp4 para guardar un video."
                    )
                    break

                if key in (ord("q"), 27):
                    break
                if key == ord(" "):
                    paused = not paused
                elif key == ord("s"):
                    snapshots_dir.mkdir(parents=True, exist_ok=True)
                    snap_path = snapshots_dir / f"captura_{int(time.time())}.png"
                    cv2.imwrite(str(snap_path), annotated)
                    print(f"Captura guardada en: {snap_path}")
    except KeyboardInterrupt:
        print("\nDeteniendo deteccion en vivo...")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
            print(f"Video anotado guardado en: {args.save}")
        if http_server is not None:
            http_server.shutdown()
            http_server.server_close()
        if not args.no_show and not args.web:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass


if __name__ == "__main__":
    main()
