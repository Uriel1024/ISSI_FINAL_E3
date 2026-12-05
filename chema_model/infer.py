# -*- coding: utf-8 -*-
"""
Script de inferencia y visualizacion academica para vision_model (5 clases).

Ejecuta todo el pipeline en PyTorch puro:
  1. Instancia `VisionModel(nc=5, scale="n")` y carga `vision_model.pth`.
  2. Imprime el resumen de parametros (Backbone / Neck / Head) y la traza de
     formas tensoriales capa por capa.
  3. Preprocesa la imagen con LetterBox, ejecuta inferencia y aplica NMS.
  4. Guarda `detections.png` y `feature_maps_p3_p4_p5.png`.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from model import VisionModel
from postprocess import CLASS_NAMES_EN, CLASS_NAMES_ES, non_max_suppression, preprocess_image, scale_boxes
from visualize import draw_detections, save_feature_maps


def _default_image_path() -> Path | None:
    candidate = _HERE / "assets" / "sample.jpg"
    return candidate if candidate.exists() else None


def _default_weights_path() -> Path | None:
    candidate = _HERE / "vision_model.pth"
    return candidate if candidate.exists() else None


def _make_synthetic_image(width: int = 640, height: int = 480) -> np.ndarray:
    """Genera una imagen geometrica sintetica si no se proporciona una imagen real."""
    img = Image.new("RGB", (width, height), color=(32, 42, 58))
    draw = ImageDraw.Draw(img)
    draw.rectangle([60, 120, 260, 380], fill=(210, 110, 60), outline=(255, 230, 180), width=4)
    draw.ellipse([340, 90, 560, 310], fill=(70, 175, 195), outline=(230, 250, 255), width=4)
    draw.polygon([(220, 420), (330, 280), (440, 420)], fill=(180, 215, 85))
    return np.asarray(img, dtype=np.uint8)


def _select_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _load_weights(model: VisionModel, weights_path: Path, device: torch.device, lang: str = "es") -> tuple[VisionModel, list[str]]:
    payload = torch.load(weights_path, map_location=device, weights_only=True)
    class_names = list(CLASS_NAMES_ES if lang == "es" else CLASS_NAMES_EN)

    if isinstance(payload, dict) and "state_dict" in payload:
        nc = int(payload.get("nc", model.nc))
        scale = str(payload.get("scale", model.scale))
        cls_channels = int(payload.get("cls_channels", model.cls_channels))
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
        raise TypeError(f"Formato de checkpoint no soportado en {weights_path}.")

    model.load_state_dict(state_dict, strict=True)
    return model, class_names


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inferencia y visualizacion academica de vision_model en PyTorch puro."
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=_default_image_path(),
        help="Ruta de la imagen de entrada (por defecto assets/sample.jpg si existe).",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=str(_default_weights_path()) if _default_weights_path() else None,
        help="Ruta a pesos .pth (por defecto vision_model.pth si existe; usa 'none' para pesos aleatorios).",
    )
    parser.add_argument("--lang", choices=("es", "en"), default="es", help="Idioma de las etiquetas (es/en).")
    parser.add_argument("--imgsz", type=int, default=640, help="Tamano cuadrado de inferencia (por defecto 640).")
    parser.add_argument("--conf", type=float, default=0.25, help="Umbral de confianza para detecciones.")
    parser.add_argument("--iou", type=float, default=0.45, help="Umbral de IoU para NMS.")
    parser.add_argument("--device", type=str, default="auto", help="Dispositivo ('auto', 'cpu', 'cuda:0').")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_HERE / "outputs",
        help="Carpeta donde se guardan las imagenes de salida.",
    )
    parser.add_argument(
        "--no-features",
        action="store_true",
        help="Desactiva el guardado de la cuadricula de mapas de caracteristicas P3/P4/P5.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = _select_device(args.device)

    model = VisionModel(nc=5, scale="n", cls_channels=80).to(device)
    class_names = list(CLASS_NAMES_ES if args.lang == "es" else CLASS_NAMES_EN)
    pretrained_loaded = False

    if args.weights is not None and str(args.weights).lower() != "none":
        model, class_names = _load_weights(model, Path(args.weights), device, lang=args.lang)
        pretrained_loaded = True

    model.eval()
    info = model.summary()

    print("=" * 72)
    print(f"Modelo: {info['model']} (PyTorch standalone, 5 clases)")
    print(f"Clases activas: {', '.join(class_names)}")
    print(f"Dispositivo: {device}")
    print(
        f"Parametros totales: {info['total_params']:,} | "
        f"Entrenables: {info['trainable_params']:,} | Capas hoja: {info['leaf_layers']}"
    )
    for stage_name, counts in info["stages"].items():
        print(f"  - {stage_name.capitalize():<10}: {counts['total']:,} params ({counts['trainable']:,} entrenables)")
    print("=" * 72)

    if args.image is not None and args.image.exists():
        image_rgb = np.asarray(Image.open(args.image).convert("RGB"), dtype=np.uint8)
        image_desc = str(args.image)
    else:
        image_rgb = _make_synthetic_image()
        image_desc = "imagen sintetica geometrica (640x480)"

    x, padded_rgb, ratio_pad = preprocess_image(image_rgb, imgsz=args.imgsz)
    x = x.to(device)
    print(f"Imagen de entrada: {image_desc} | shape original={image_rgb.shape} -> tensor={tuple(x.shape)}")

    print("\nTraza de dimensiones de tensores (Backbone -> Neck -> Head):")
    for stage_label, shape in model.inspect_forward(x):
        print(f"  {stage_label:<36} -> {shape}")

    t0 = time.perf_counter()
    with torch.no_grad():
        preds, raw = model(x)
        detections = non_max_suppression(preds, conf_thres=args.conf, iou_thres=args.iou)[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if detections.shape[0] > 0:
        detections[:, :4] = scale_boxes((args.imgsz, args.imgsz), detections[:, :4], image_rgb.shape[:2], ratio_pad)

    print(f"\nTiempo de inferencia + NMS: {elapsed_ms:.2f} ms")
    print(f"Detecciones sobre umbral conf={args.conf}: {len(detections)}")

    if not pretrained_loaded:
        print("\n[AVISO ACADEMICO] El modelo se ejecuto con pesos aleatorios (sin entrenar).")

    person_ids: list[int | None] = []
    next_pid = 1
    for row in detections.tolist():
        if int(row[5]) == 0:
            person_ids.append(next_pid)
            next_pid += 1
        else:
            person_ids.append(None)

    if len(detections) > 0:
        print("\nTop detecciones:")
        for i, row in enumerate(detections[:15].tolist()):
            x1, y1, x2, y2, conf, cls_id_f = row
            cls_id = int(cls_id_f)
            name = class_names[cls_id] if 0 <= cls_id < len(class_names) else f"cls_{cls_id}"
            pid = person_ids[i]
            display_name = f"{name} #{pid}" if pid is not None else name
            print(f"  - {display_name:<18} conf={conf:.3f}  bbox=[{x1:6.1f}, {y1:6.1f}, {x2:6.1f}, {y2:6.1f}]")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    det_path = args.output_dir / "detections.png"
    annotated = draw_detections(image_rgb, detections, class_names=class_names, person_ids=person_ids)
    annotated.save(det_path)
    print(f"\nImagen anotada guardada en: {det_path}")

    if not args.no_features:
        feats = raw["feats"]
        assert isinstance(feats, list)
        feat_path = args.output_dir / "feature_maps_p3_p4_p5.png"
        save_feature_maps(padded_rgb, feats, feat_path)
        print(f"Mapas de caracteristicas guardados en: {feat_path}")


if __name__ == "__main__":
    main()
