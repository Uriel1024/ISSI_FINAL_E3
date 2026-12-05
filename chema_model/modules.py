# -*- coding: utf-8 -*-
"""
Bloques constructivos fundamentales de vision_model en PyTorch puro.

Incluye las capas base para deteccion de objetos multiescala:
  - `autopad`, `Conv`, `Bottleneck`, `C2f`, `SPPF`
  - `DFL`, `make_anchors`, `dist2bbox`, `Detect`
"""

from __future__ import annotations

import math

import torch
from torch import nn

__all__ = (
    "autopad",
    "Conv",
    "Bottleneck",
    "C2f",
    "SPPF",
    "DFL",
    "make_anchors",
    "dist2bbox",
    "Detect",
)


def autopad(k: int | tuple[int, ...], p: int | tuple[int, ...] | None = None, d: int = 1) -> int | list[int]:
    """Calcula el padding necesario para conservar la resolucion espacial ('same' padding)."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class Conv(nn.Module):
    """Bloque convolucional estandar de vision_model: Conv2d + BatchNorm2d + SiLU."""

    default_act = nn.SiLU()

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 1,
        s: int = 1,
        p: int | None = None,
        g: int = 1,
        d: int = 1,
        act: bool | nn.Module = True,
    ) -> None:
        """Inicializa el bloque Conv."""
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Aplica Conv2d -> BatchNorm2d -> Activacion."""
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    """Bloque residual estandar de dos convoluciones 3x3 (con o sin conexion skip)."""

    def __init__(
        self,
        c1: int,
        c2: int,
        shortcut: bool = True,
        g: int = 1,
        k: tuple[int, int] = (3, 3),
        e: float = 0.5,
    ) -> None:
        """Inicializa el Bottleneck."""
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Ejecuta el flujo residual del Bottleneck."""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class C2f(nn.Module):
    """Bloque CSP Bottleneck con 2 convoluciones y concatenacion de estados intermedios."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        shortcut: bool = False,
        g: int = 1,
        e: float = 0.5,
    ) -> None:
        """Inicializa C2f."""
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=(3, 3), e=1.0) for _ in range(n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Divide canales, procesa secuencialmente por `m` y concatena."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast (SPPF) con 3 MaxPool2d en cascada."""

    def __init__(self, c1: int, c2: int, k: int = 5) -> None:
        """Inicializa SPPF."""
        super().__init__()
        c_ = c1 // 2
        self.cv1 = Conv(c1, c_, 1, 1, act=True)
        self.cv2 = Conv(c_ * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Concatena la proyeccion inicial con 3 pasos sucesivos de MaxPool2d."""
        y = [self.cv1(x)]
        y.extend(self.m(y[-1]) for _ in range(3))
        return self.cv2(torch.cat(y, 1))


class DFL(nn.Module):
    """Modulo integral de Distribution Focal Loss (DFL)."""

    def __init__(self, c1: int = 16) -> None:
        """Inicializa DFL con `c1` bins por lado de caja."""
        super().__init__()
        self.conv = nn.Conv2d(c1, 1, 1, bias=False).requires_grad_(False)
        x = torch.arange(c1, dtype=torch.float32)
        self.conv.weight.data[:] = x.view(1, c1, 1, 1)
        self.c1 = c1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Decodifica tensores (B, 4 * c1, A) en distancias esperadas (B, 4, A)."""
        b, _, a = x.shape
        return self.conv(x.view(b, 4, self.c1, a).transpose(2, 1).softmax(1)).view(b, 4, a)


def make_anchors(
    feats: list[torch.Tensor],
    strides: torch.Tensor | list[float],
    grid_cell_offset: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Genera los centros de celda (anchor points) y su stride asociado por nivel."""
    anchor_points, stride_tensor = [], []
    dtype = feats[0].dtype
    device = feats[0].device
    for i, feat in enumerate(feats):
        _, _, h, w = feat.shape
        stride = float(strides[i])
        sx = torch.arange(w, device=device, dtype=dtype) + grid_cell_offset
        sy = torch.arange(h, device=device, dtype=dtype) + grid_cell_offset
        sy, sx = torch.meshgrid(sy, sx, indexing="ij")
        anchor_points.append(torch.stack((sx, sy), dim=-1).view(-1, 2))
        stride_tensor.append(torch.full((h * w, 1), stride, device=device, dtype=dtype))
    return torch.cat(anchor_points), torch.cat(stride_tensor)


def dist2bbox(
    distance: torch.Tensor,
    anchor_points: torch.Tensor,
    xywh: bool = True,
    dim: int = -1,
) -> torch.Tensor:
    """Convierte distancias (left, top, right, bottom) relativas al punto de ancla en cajas."""
    lt, rb = distance.chunk(2, dim)
    x1y1 = anchor_points - lt
    x2y2 = anchor_points + rb
    if xywh:
        c_xy = (x1y1 + x2y2) / 2
        wh = x2y2 - x1y1
        return torch.cat((c_xy, wh), dim)
    return torch.cat((x1y1, x2y2), dim)


class Detect(nn.Module):
    """Cabeza de deteccion desacoplada y libre de anclas para vision_model.

    Separa la regresion de cajas (`cv2`, 4 * reg_max salidas con DFL) de la
    clasificacion multiclase (`cv3`, `nc` logits de salida).
    """

    def __init__(
        self,
        nc: int = 5,
        ch: tuple[int, ...] = (64, 128, 256),
        reg_max: int = 16,
        cls_channels: int = 80,
    ) -> None:
        """Inicializa la cabeza Detect.

        Args:
            nc: Numero de clases de salida (por defecto 5).
            ch: Canales de entrada de las escalas P3/8, P4/16, P5/32.
            reg_max: Bins para Distribution Focal Loss (16 por defecto).
            cls_channels: Ancho interno de la rama de clasificacion `cv3`.
        """
        super().__init__()
        self.nc = nc
        self.nl = len(ch)
        self.reg_max = reg_max
        self.cls_channels = cls_channels
        self.no = nc + self.reg_max * 4

        c2 = max((16, ch[0] // 4, self.reg_max * 4))
        c3 = max(ch[0], cls_channels)

        self.cv2 = nn.ModuleList(
            nn.Sequential(Conv(x, c2, 3), Conv(c2, c2, 3), nn.Conv2d(c2, 4 * self.reg_max, 1))
            for x in ch
        )
        self.cv3 = nn.ModuleList(
            nn.Sequential(Conv(x, c3, 3), Conv(c3, c3, 3), nn.Conv2d(c3, self.nc, 1))
            for x in ch
        )
        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()

        self.register_buffer("stride", torch.tensor([8.0, 16.0, 32.0], dtype=torch.float32), persistent=False)
        self._anchor_cache_key: tuple[tuple[int, ...], torch.device, torch.dtype] | None = None
        self._anchors = torch.empty(0)
        self._strides = torch.empty(0)

    def bias_init(self) -> None:
        """Inicializa los sesgos finales de caja y clasificacion (asumiendo entrada 640x640)."""
        for i, (box_branch, cls_branch) in enumerate(zip(self.cv2, self.cv3)):
            box_branch[-1].bias.data[:] = 2.0
            stride_val = float(self.stride[i])
            cls_branch[-1].bias.data[: self.nc] = math.log(5 / self.nc / (640.0 / stride_val) ** 2)

    def forward(
        self, x: list[torch.Tensor]
    ) -> dict[str, object] | tuple[torch.Tensor, dict[str, object]]:
        """Ejecuta la cabeza sobre [P3, P4, P5]."""
        bs = x[0].shape[0]
        boxes = torch.cat([self.cv2[i](x[i]).view(bs, 4 * self.reg_max, -1) for i in range(self.nl)], dim=-1)
        scores = torch.cat([self.cv3[i](x[i]).view(bs, self.nc, -1) for i in range(self.nl)], dim=-1)
        raw: dict[str, object] = {"boxes": boxes, "scores": scores, "feats": x}

        if self.training:
            return raw

        cache_key = (tuple(x[0].shape), x[0].device, x[0].dtype)
        if self._anchor_cache_key != cache_key or self._anchors.numel() == 0:
            anchors, strides = make_anchors(x, self.stride, 0.5)
            self._anchors = anchors.transpose(0, 1)  # (2, N)
            self._strides = strides.transpose(0, 1)  # (1, N)
            self._anchor_cache_key = cache_key

        dbox = dist2bbox(self.dfl(boxes), self._anchors.unsqueeze(0), xywh=True, dim=1) * self._strides
        preds = torch.cat((dbox, scores.sigmoid()), dim=1)
        return preds, raw
