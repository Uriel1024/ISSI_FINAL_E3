# -*- coding: utf-8 -*-
"""
Arquitectura completa de vision_model en PyTorch puro para deteccion de 5 clases:
persona, carro, camion, autobus y telefono celular.

Se organiza en tres macro-componentes:
  1. `VisionBackbone`: extractor de caracteristicas CSPDarknet + SPPF -> (P3/8, P4/16, P5/32).
  2. `VisionNeck`: piramide FPN (top-down) + PAN (bottom-up) para fusion multiescala.
  3. `Detect`: cabeza desacoplada Anchor-Free con Distribution Focal Loss (DFL).
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from modules import C2f, Conv, Detect, SPPF

__all__ = (
    "SCALES",
    "make_divisible",
    "VisionBackbone",
    "VisionNeck",
    "VisionModel",
    "vision_model",
)

# Constantes de escalado compuesto: (depth_multiple, width_multiple, max_channels)
SCALES: dict[str, tuple[float, float, int]] = {
    "n": (0.33, 0.25, 1024),
    "s": (0.33, 0.50, 1024),
    "m": (0.67, 0.75, 768),
    "l": (1.00, 1.00, 512),
    "x": (1.00, 1.25, 512),
}


def make_divisible(x: float, divisor: int = 8) -> int:
    """Devuelve el menor entero >= x divisible por `divisor`."""
    return math.ceil(x / divisor) * divisor


def _scale_ch(c: int, width: float, max_channels: int) -> int:
    return make_divisible(min(c, max_channels) * width, 8)


def _scale_depth(n: int, depth: float) -> int:
    return max(round(n * depth), 1) if n > 1 else n


class VisionBackbone(nn.Module):
    """Backbone extractor de caracteristicas de vision_model con salidas P3/8, P4/16 y P5/32."""

    def __init__(
        self,
        in_channels: int = 3,
        depth: float = 0.33,
        width: float = 0.25,
        max_channels: int = 1024,
    ) -> None:
        super().__init__()
        c1 = _scale_ch(64, width, max_channels)    # 16 en escala n
        c2 = _scale_ch(128, width, max_channels)   # 32 en escala n
        c3 = _scale_ch(256, width, max_channels)   # 64 en escala n
        c4 = _scale_ch(512, width, max_channels)   # 128 en escala n
        c5 = _scale_ch(1024, width, max_channels)  # 256 en escala n

        n2 = _scale_depth(3, depth)  # 1
        n3 = _scale_depth(6, depth)  # 2
        n4 = _scale_depth(6, depth)  # 2
        n5 = _scale_depth(3, depth)  # 1

        self.stem = Conv(in_channels, c1, k=3, s=2)               # P1/2
        self.stage2_conv = Conv(c1, c2, k=3, s=2)                 # P2/4
        self.stage2_c2f = C2f(c2, c2, n=n2, shortcut=True)
        self.stage3_conv = Conv(c2, c3, k=3, s=2)                 # P3/8
        self.stage3_c2f = C2f(c3, c3, n=n3, shortcut=True)        # salida P3
        self.stage4_conv = Conv(c3, c4, k=3, s=2)                 # P4/16
        self.stage4_c2f = C2f(c4, c4, n=n4, shortcut=True)        # salida P4
        self.stage5_conv = Conv(c4, c5, k=3, s=2)                 # P5/32
        self.stage5_c2f = C2f(c5, c5, n=n5, shortcut=True)
        self.sppf = SPPF(c5, c5, k=5)                             # salida P5

        self.out_channels = (c3, c4, c5)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extrae mapas multiescala (P3/8, P4/16, P5/32)."""
        x = self.stem(x)
        x = self.stage2_c2f(self.stage2_conv(x))
        p3 = self.stage3_c2f(self.stage3_conv(x))
        p4 = self.stage4_c2f(self.stage4_conv(p3))
        p5 = self.sppf(self.stage5_c2f(self.stage5_conv(p4)))
        return p3, p4, p5


class VisionNeck(nn.Module):
    """Cuello PANet (FPN top-down + PAN bottom-up) para fusionar P3, P4 y P5."""

    def __init__(
        self,
        ch: tuple[int, int, int] = (64, 128, 256),
        depth: float = 0.33,
    ) -> None:
        super().__init__()
        c3, c4, c5 = ch
        n = _scale_depth(3, depth)  # 1 en escala n

        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")

        # Camino descendente (Top-Down FPN)
        self.fpn_p4_c2f = C2f(c5 + c4, c4, n=n, shortcut=False)
        self.fpn_p3_c2f = C2f(c4 + c3, c3, n=n, shortcut=False)

        # Camino ascendente (Bottom-Up PAN)
        self.pan_p3_down = Conv(c3, c3, k=3, s=2)
        self.pan_p4_c2f = C2f(c3 + c4, c4, n=n, shortcut=False)
        self.pan_p4_down = Conv(c4, c4, k=3, s=2)
        self.pan_p5_c2f = C2f(c4 + c5, c5, n=n, shortcut=False)

        self.out_channels = (c3, c4, c5)

    def forward(self, feats: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> list[torch.Tensor]:
        """Fusiona (P3, P4, P5) del backbone y devuelve [out_P3, out_P4, out_P5]."""
        p3, p4, p5 = feats

        fpn_p4 = self.fpn_p4_c2f(torch.cat((self.upsample(p5), p4), dim=1))
        out_p3 = self.fpn_p3_c2f(torch.cat((self.upsample(fpn_p4), p3), dim=1))

        out_p4 = self.pan_p4_c2f(torch.cat((self.pan_p3_down(out_p3), fpn_p4), dim=1))
        out_p5 = self.pan_p5_c2f(torch.cat((self.pan_p4_down(out_p4), p5), dim=1))

        return [out_p3, out_p4, out_p5]


class VisionModel(nn.Module):
    """Modelo completo vision_model para deteccion de 5 clases en tiempo real."""

    def __init__(
        self,
        nc: int = 5,
        scale: str = "n",
        in_channels: int = 3,
        reg_max: int = 16,
        cls_channels: int = 80,
    ) -> None:
        """Inicializa vision_model.

        Args:
            nc: Numero de clases de salida (5 por defecto).
            scale: Tamano compuesto ('n', 's', 'm', 'l', 'x').
            in_channels: Canales de entrada (3 para RGB).
            reg_max: Bins de DFL por coordenada de caja.
            cls_channels: Canales ocultos de la rama de clasificacion en `Detect`.
        """
        super().__init__()
        if scale not in SCALES:
            raise ValueError(f"Escala desconocida '{scale}'. Opciones validas: {tuple(SCALES)}")

        self.nc = nc
        self.scale = scale
        self.cls_channels = cls_channels
        depth, width, max_channels = SCALES[scale]

        self.backbone = VisionBackbone(
            in_channels=in_channels,
            depth=depth,
            width=width,
            max_channels=max_channels,
        )
        self.neck = VisionNeck(ch=self.backbone.out_channels, depth=depth)
        self.head = Detect(nc=nc, ch=self.neck.out_channels, reg_max=reg_max, cls_channels=cls_channels)

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Configura hiperparametros de BatchNorm2d y sesgos iniciales de Detect."""
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eps = 1e-3
                m.momentum = 0.03
        self.head.bias_init()

    def forward(self, x: torch.Tensor) -> dict[str, object] | tuple[torch.Tensor, dict[str, object]]:
        """Paso hacia adelante completo: Backbone -> Neck -> Head."""
        backbone_feats = self.backbone(x)
        neck_feats = self.neck(backbone_feats)
        return self.head(neck_feats)

    @torch.no_grad()
    def inspect_forward(self, x: torch.Tensor) -> list[tuple[str, tuple[int, ...]]]:
        """Traza y devuelve la forma (shape) del tensor en cada bloque relevante."""
        trace: list[tuple[str, tuple[int, ...]]] = [("Input", tuple(x.shape))]

        x0 = self.backbone.stem(x)
        trace.append(("Backbone/0  stem (P1/2)", tuple(x0.shape)))
        x1 = self.backbone.stage2_conv(x0)
        x2 = self.backbone.stage2_c2f(x1)
        trace.append(("Backbone/2  stage2_c2f (P2/4)", tuple(x2.shape)))
        x3 = self.backbone.stage3_conv(x2)
        p3 = self.backbone.stage3_c2f(x3)
        trace.append(("Backbone/4  stage3_c2f (P3/8)", tuple(p3.shape)))
        x5 = self.backbone.stage4_conv(p3)
        p4 = self.backbone.stage4_c2f(x5)
        trace.append(("Backbone/6  stage4_c2f (P4/16)", tuple(p4.shape)))
        x7 = self.backbone.stage5_conv(p4)
        x8 = self.backbone.stage5_c2f(x7)
        p5 = self.backbone.sppf(x8)
        trace.append(("Backbone/9  sppf (P5/32)", tuple(p5.shape)))

        fpn_p4 = self.neck.fpn_p4_c2f(torch.cat((self.neck.upsample(p5), p4), dim=1))
        trace.append(("Neck/12     fpn_p4_c2f", tuple(fpn_p4.shape)))
        out_p3 = self.neck.fpn_p3_c2f(torch.cat((self.neck.upsample(fpn_p4), p3), dim=1))
        trace.append(("Neck/15     fpn_p3_c2f (out P3/8)", tuple(out_p3.shape)))
        out_p4 = self.neck.pan_p4_c2f(torch.cat((self.neck.pan_p3_down(out_p3), fpn_p4), dim=1))
        trace.append(("Neck/18     pan_p4_c2f (out P4/16)", tuple(out_p4.shape)))
        out_p5 = self.neck.pan_p5_c2f(torch.cat((self.neck.pan_p4_down(out_p4), p5), dim=1))
        trace.append(("Neck/21     pan_p5_c2f (out P5/32)", tuple(out_p5.shape)))

        was_training = self.training
        self.eval()
        preds, raw = self.head([out_p3, out_p4, out_p5])
        if was_training:
            self.train()
        boxes_t = raw["boxes"]
        scores_t = raw["scores"]
        assert isinstance(boxes_t, torch.Tensor) and isinstance(scores_t, torch.Tensor)
        trace.append(("Head/22     raw boxes (DFL)", tuple(boxes_t.shape)))
        trace.append(("Head/22     raw scores (logits)", tuple(scores_t.shape)))
        trace.append(("Head/22     decoded preds [xywh+cls]", tuple(preds.shape)))
        return trace

    def summary(self) -> dict[str, Any]:
        """Calcula conteos totales, entrenables y por etapa del modelo."""
        def _count(mod: nn.Module) -> tuple[int, int]:
            total = sum(p.numel() for p in mod.parameters())
            trainable = sum(p.numel() for p in mod.parameters() if p.requires_grad)
            return total, trainable

        bb_tot, bb_tr = _count(self.backbone)
        nk_tot, nk_tr = _count(self.neck)
        hd_tot, hd_tr = _count(self.head)
        tot, tr = _count(self)
        leaf_layers = sum(1 for m in self.modules() if len(m._modules) == 0)
        return {
            "model": f"vision_model-{self.scale}",
            "nc": self.nc,
            "leaf_layers": leaf_layers,
            "total_params": tot,
            "trainable_params": tr,
            "stages": {
                "backbone": {"total": bb_tot, "trainable": bb_tr},
                "neck": {"total": nk_tot, "trainable": nk_tr},
                "head": {"total": hd_tot, "trainable": hd_tr},
            },
        }


def vision_model(
    nc: int = 5,
    scale: str = "n",
    in_channels: int = 3,
    reg_max: int = 16,
    cls_channels: int = 80,
) -> VisionModel:
    """Constructor rapido para vision_model."""
    return VisionModel(nc=nc, scale=scale, in_channels=in_channels, reg_max=reg_max, cls_channels=cls_channels)
