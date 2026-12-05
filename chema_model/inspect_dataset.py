# -*- coding: utf-8 -*-
"""
Utilidad academica para inspeccionar el mini-dataset de 5 clases (`dataset/`)
y comparar visualmente las etiquetas reales (Ground Truth) contra las
predicciones de `vision_model`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from model import VisionModel
from postprocess import CLASS_NAMES_EN, CLASS_NAMES_ES, non_max_suppression, preprocess_image, scale_boxes
from visualize import _ascii_fallback, _load_font, draw_detections


def _load_gt_boxes(label_path: Path, width: int, height: int) -> np.ndarray:
    """Lee un archivo `labels/<stem>.txt` normalizado y devuelve cajas [x1, y1, x2, y2, 1.0, cls]."""
    if not label_path.exists():
        return np.zeros((0, 6), dtype=np.float32)
    rows: list[list[float]] = []
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw.strip().split()
        if len(parts) != 5:
            continue
        cls_id = float(int(parts[0]))
        cx, cy, bw, bh = (float(v) for v in parts[1:])
        x1 = (cx - bw / 2.0) * width
        y1 = (cy - bh / 2.0) * height
        x2 = (cx + bw / 2.0) * width
        y2 = (cy + bh / 2.0) * height
        rows.append([x1, y1, x2, y2, 1.0, cls_id])
    return np.array(rows, dtype=np.float32) if rows else np.zeros((0, 6), dtype=np.float32)


def _print_summary(dataset_dir: Path) -> list[Path]:
    images_dir = dataset_dir / "images"
    labels_dir = dataset_dir / "labels"
    image_paths = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})

    counts = {i: 0 for i in range(len(CLASS_NAMES_ES))}
    total_boxes = 0
    sample_file: Path | None = None

    for img_path in image_paths:
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        if sample_file is None:
            sample_file = lbl_path
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) == 5:
                cid = int(parts[0])
                counts[cid] = counts.get(cid, 0) + 1
                total_boxes += 1

    print("=" * 72)
    print(f"Mini-dataset: {dataset_dir}")
    print(f"Imagenes: {len(image_paths)} | Cajas anotadas (5 clases): {total_boxes}")
    for cid, cname in enumerate(CLASS_NAMES_ES):
        print(f"  - [{cid}] {cname:<18} ({CLASS_NAMES_EN[cid]:<10}): {counts[cid]} cajas")
    if sample_file is not None:
        first_lines = sample_file.read_text(encoding="utf-8").splitlines()[:3]
        print(f"\nEjemplo de formato ({sample_file.name} -> class_id cx cy w h):")
        for ln in first_lines:
            print(f"  {ln}")
    print("=" * 72)

    stats_path = dataset_dir / "stats.json"
    if stats_path.exists():
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        tr = stats.get("coco_train2017", {})
        va = stats.get("coco_val2017", {})
        if tr and va:
            print(f"Referencia completa COCO 2017: train={tr['total_images']:,} imgs | val={va['total_images']:,} imgs")
    return image_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspecciona el mini-dataset y compara GT vs predicciones.")
    parser.add_argument("--dataset", type=Path, default=_HERE / "dataset", help="Ruta al directorio dataset/.")
    parser.add_argument("--weights", type=Path, default=_HERE / "vision_model.pth", help="Ruta a pesos .pth.")
    parser.add_argument("--image", type=str, default=None, help="Nombre de imagen en dataset/images/ a comparar.")
    parser.add_argument("--index", type=int, default=0, help="Indice de imagen (0..24) para --compare.")
    parser.add_argument("--compare", action="store_true", help="Genera comparacion lado a lado GT vs vision_model.")
    parser.add_argument("--conf", type=float, default=0.25, help="Umbral de confianza para vision_model.")
    parser.add_argument("--iou", type=float, default=0.45, help="Umbral IoU de NMS.")
    parser.add_argument("--lang", choices=("es", "en"), default="es", help="Idioma de etiquetas.")
    parser.add_argument(
        "--output",
        type=Path,
        default=_HERE / "outputs" / "compare_gt_vs_pred.png",
        help="Ruta de salida de la comparacion visual.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_paths = _print_summary(args.dataset)
    if not image_paths:
        raise FileNotFoundError(f"No hay imagenes en {args.dataset / 'images'}")

    if not args.compare and args.image is None:
        return

    if args.image is not None:
        matches = [p for p in image_paths if p.name == args.image or p.stem == args.image]
        if not matches:
            raise FileNotFoundError(f"No se encontro '{args.image}' en {args.dataset / 'images'}")
        target_img = matches[0]
    else:
        if not (0 <= args.index < len(image_paths)):
            raise IndexError(f"Indice fuera de rango: {args.index} (0..{len(image_paths) - 1})")
        target_img = image_paths[args.index]

    class_names = list(CLASS_NAMES_ES if args.lang == "es" else CLASS_NAMES_EN)
    img_rgb = np.asarray(Image.open(target_img).convert("RGB"), dtype=np.uint8)
    h, w = img_rgb.shape[:2]

    gt_boxes = _load_gt_boxes(args.dataset / "labels" / f"{target_img.stem}.txt", width=w, height=h)
    gt_img = draw_detections(img_rgb, gt_boxes, class_names=class_names)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.weights, map_location=device, weights_only=True)
    model = VisionModel(
        nc=int(ckpt.get("nc", 5)),
        scale=str(ckpt.get("scale", "n")),
        cls_channels=int(ckpt.get("cls_channels", 80)),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()

    x, _, ratio_pad = preprocess_image(img_rgb, imgsz=640)
    with torch.inference_mode():
        preds, _ = model(x.to(device))
        dets = non_max_suppression(preds, conf_thres=args.conf, iou_thres=args.iou)[0]
        if dets.shape[0] > 0:
            dets[:, :4] = scale_boxes((640, 640), dets[:, :4], (h, w), ratio_pad)

    pred_img = draw_detections(img_rgb, dets, class_names=class_names)

    gap, header_h = 16, 36
    canvas = Image.new("RGB", (w * 2 + gap * 3, h + header_h + gap * 2), color=(22, 24, 30))
    draw = ImageDraw.Draw(canvas)
    font, supports_unicode = _load_font(16)

    panels = [
        (f"Ground Truth ({len(gt_boxes)} cajas) - {target_img.name}", gt_img),
        (f"Prediccion vision_model ({len(dets)} cajas) - {device}", pred_img),
    ]
    for i, (title, panel) in enumerate(panels):
        x0 = gap + i * (w + gap)
        y0 = gap
        txt = title if supports_unicode else _ascii_fallback(title)
        draw.rectangle([x0, y0, x0 + w, y0 + header_h], fill=(38, 42, 54))
        draw.text((x0 + 10, y0 + 8), txt, fill=(235, 240, 250), font=font)
        canvas.paste(panel, (x0, y0 + header_h))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output)
    print(f"\nComparacion guardada en: {args.output}")
    print(f"Imagen: {target_img.name} | Ground Truth: {len(gt_boxes)} cajas | Prediccion: {len(dets)} cajas")


if __name__ == "__main__":
    main()

