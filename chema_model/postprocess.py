# -*- coding: utf-8 -*-
"""
Preprocesamiento (LetterBox) y postprocesamiento (NMS en PyTorch puro + reescalado)
para vision_model (5 clases).
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image

__all__ = (
    "CLASS_NAMES",
    "CLASS_NAMES_ES",
    "CLASS_NAMES_EN",
    "letterbox",
    "preprocess_image",
    "xywh2xyxy",
    "nms_pytorch",
    "non_max_suppression",
    "clip_boxes",
    "scale_boxes",
)

# 5 clases soportadas por vision_model (indices 0..4)
CLASS_NAMES_ES: tuple[str, ...] = (
    "persona",
    "carro",
    "camión",
    "autobús",
    "teléfono celular",
)

CLASS_NAMES_EN: tuple[str, ...] = (
    "person",
    "car",
    "truck",
    "bus",
    "cell phone",
)

CLASS_NAMES: tuple[str, ...] = CLASS_NAMES_ES


def letterbox(
    image_rgb: np.ndarray,
    new_shape: int | tuple[int, int] = (640, 640),
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, tuple[tuple[float, float], tuple[int, int]]]:
    """Redimensiona manteniendo la relacion de aspecto y rellena con bordes (LetterBox)."""
    orig_h, orig_w = image_rgb.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    target_h, target_w = new_shape

    r = min(target_h / orig_h, target_w / orig_w)
    new_w, new_h = max(round(orig_w * r), 1), max(round(orig_h * r), 1)
    dw = (target_w - new_w) / 2.0
    dh = (target_h - new_h) / 2.0

    top = round(dh - 0.1)
    left = round(dw - 0.1)

    if (orig_w, orig_h) != (new_w, new_h):
        pil_resized = Image.fromarray(image_rgb).resize((new_w, new_h), resample=Image.Resampling.BILINEAR)
        resized = np.asarray(pil_resized, dtype=np.uint8)
    else:
        resized = image_rgb

    canvas = np.full((target_h, target_w, 3), color, dtype=np.uint8)
    canvas[top : top + new_h, left : left + new_w] = resized

    ratio_pad = ((new_h / orig_h, new_w / orig_w), (left, top))
    return canvas, ratio_pad


def preprocess_image(
    image_rgb: np.ndarray,
    imgsz: int = 640,
) -> tuple[torch.Tensor, np.ndarray, tuple[tuple[float, float], tuple[int, int]]]:
    """Prepara una imagen RGB uint8 para inferencia con vision_model."""
    padded_rgb, ratio_pad = letterbox(image_rgb, new_shape=(imgsz, imgsz))
    tensor = torch.from_numpy(np.ascontiguousarray(padded_rgb.transpose(2, 0, 1))).float() / 255.0
    return tensor.unsqueeze(0), padded_rgb, ratio_pad


def xywh2xyxy(x: torch.Tensor) -> torch.Tensor:
    """Convierte cajas de formato (cx, cy, w, h) a (x1, y1, x2, y2)."""
    y = x.clone()
    dw = x[..., 2] / 2
    dh = x[..., 3] / 2
    y[..., 0] = x[..., 0] - dw
    y[..., 1] = x[..., 1] - dh
    y[..., 2] = x[..., 0] + dw
    y[..., 3] = x[..., 1] + dh
    return y


def nms_pytorch(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float) -> torch.Tensor:
    """Non-Maximum Suppression (NMS) implementado en PyTorch puro."""
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.int64, device=boxes.device)

    x1, y1, x2, y2 = boxes.unbind(1)
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort(0, descending=True)

    keep = torch.zeros(order.numel(), dtype=torch.int64, device=boxes.device)
    keep_idx = 0
    while order.numel() > 0:
        i = order[0]
        keep[keep_idx] = i
        keep_idx += 1
        if order.numel() == 1:
            break

        rest = order[1:]
        xx1 = torch.maximum(x1[i], x1[rest])
        yy1 = torch.maximum(y1[i], y1[rest])
        xx2 = torch.minimum(x2[i], x2[rest])
        yy2 = torch.minimum(y2[i], y2[rest])

        w = (xx2 - xx1).clamp_(min=0)
        h = (yy2 - yy1).clamp_(min=0)
        inter = w * h
        if inter.sum() == 0:
            order = rest
            continue
        iou = inter / (areas[i] + areas[rest] - inter)
        order = rest[iou <= iou_threshold]

    return keep[:keep_idx]


def non_max_suppression(
    prediction: torch.Tensor | tuple | list,
    conf_thres: float = 0.25,
    iou_thres: float = 0.45,
    agnostic: bool = False,
    max_det: int = 300,
    max_nms: int = 30000,
    max_wh: int = 7680,
) -> list[torch.Tensor]:
    """Filtra detecciones por confianza y aplica NMS por clase (o agnostico)."""
    if isinstance(prediction, (tuple, list)):
        prediction = prediction[0]

    bs = prediction.shape[0]
    nc = prediction.shape[1] - 4
    xc = prediction[:, 4 : 4 + nc].amax(1) > conf_thres
    prediction = prediction.transpose(-1, -2)  # (B, N, 4 + nc)

    output = [torch.zeros((0, 6), device=prediction.device)] * bs
    for xi, x in enumerate(prediction):
        x = x[xc[xi]]
        if not x.shape[0]:
            continue

        box, cls = x.split((4, nc), 1)
        box = xywh2xyxy(box)

        conf, j = cls.max(1, keepdim=True)
        filt = conf.view(-1) > conf_thres
        x = torch.cat((box, conf, j.float()), 1)[filt]

        n = x.shape[0]
        if not n:
            continue
        if n > max_nms:
            x = x[x[:, 4].argsort(descending=True)[:max_nms]]

        c = x[:, 5:6] * (0 if agnostic else max_wh)
        boxes_for_nms = x[:, :4] + c
        keep = nms_pytorch(boxes_for_nms, x[:, 4], iou_thres)[:max_det]
        output[xi] = x[keep]

    return output


def clip_boxes(boxes: torch.Tensor | np.ndarray, shape: tuple[int, ...]) -> torch.Tensor | np.ndarray:
    """Recorta cajas (x1, y1, x2, y2) a los limites [0, W] x [0, H]."""
    h, w = shape[:2]
    if isinstance(boxes, torch.Tensor):
        boxes[..., 0].clamp_(0, w)
        boxes[..., 1].clamp_(0, h)
        boxes[..., 2].clamp_(0, w)
        boxes[..., 3].clamp_(0, h)
    else:
        boxes[..., [0, 2]] = boxes[..., [0, 2]].clip(0, w)
        boxes[..., [1, 3]] = boxes[..., [1, 3]].clip(0, h)
    return boxes


def scale_boxes(
    img1_shape: tuple[int, int],
    boxes: torch.Tensor | np.ndarray,
    img0_shape: tuple[int, int],
    ratio_pad: tuple[tuple[float, float], tuple[int, int]] | None = None,
) -> torch.Tensor | np.ndarray:
    """Reescala cajas (x1, y1, x2, y2) del espacio letterbox `img1_shape` al original `img0_shape`."""
    if ratio_pad is None:
        gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])
        new_h, new_w = max(round(img0_shape[0] * gain), 1), max(round(img0_shape[1] * gain), 1)
        gain_y, gain_x = new_h / img0_shape[0], new_w / img0_shape[1]
        pad_x = round((img1_shape[1] - new_w) / 2 - 0.1)
        pad_y = round((img1_shape[0] - new_h) / 2 - 0.1)
    else:
        gain_y, gain_x = ratio_pad[0]
        pad_x, pad_y = ratio_pad[1]

    boxes[..., 0] -= pad_x
    boxes[..., 1] -= pad_y
    boxes[..., 2] -= pad_x
    boxes[..., 3] -= pad_y
    boxes[..., 0] /= gain_x
    boxes[..., 1] /= gain_y
    boxes[..., 2] /= gain_x
    boxes[..., 3] /= gain_y
    return clip_boxes(boxes, img0_shape)
