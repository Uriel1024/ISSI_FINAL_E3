# -*- coding: utf-8 -*-
"""
Rastreador ligero de personas en NumPy puro para `vision_model`.

Asigna identificadores secuenciales persistentes (`#1`, `#2`, `#3`, ...) a cada
persona detectada en video o camara web, manteniendo el mismo numero mientras
la persona permanezca en escena o reaparezca tras oclusiones breves.
"""

from __future__ import annotations

import math

import numpy as np
import torch

__all__ = ("PersonTracker",)


def _bbox_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Calcula el IoU entre dos cajas [x1, y1, x2, y2]."""
    xx1 = max(float(box_a[0]), float(box_b[0]))
    yy1 = max(float(box_a[1]), float(box_b[1]))
    xx2 = min(float(box_a[2]), float(box_b[2]))
    yy2 = min(float(box_a[3]), float(box_b[3]))

    w = max(0.0, xx2 - xx1)
    h = max(0.0, yy2 - yy1)
    inter = w * h
    if inter <= 0.0:
        return 0.0

    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
    area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _center_and_diag(box: np.ndarray) -> tuple[float, float, float]:
    """Devuelve el centro (cx, cy) y la diagonal de una caja [x1, y1, x2, y2]."""
    w = max(1.0, float(box[2] - box[0]))
    h = max(1.0, float(box[3] - box[1]))
    cx = float(box[0] + box[2]) * 0.5
    cy = float(box[1] + box[3]) * 0.5
    return cx, cy, math.hypot(w, h)


class PersonTracker:
    """Asigna y mantiene IDs numericos unicos por cada persona detectada."""

    def __init__(
        self,
        iou_threshold: float = 0.25,
        max_age: int = 30,
        person_class_id: int = 0,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.person_class_id = person_class_id
        self._tracks: dict[int, dict[str, object]] = {}
        self._next_id = 1

    @property
    def total_seen(self) -> int:
        """Cantidad total de personas distintas registradas hasta el momento."""
        return self._next_id - 1

    def reset(self) -> None:
        """Reinicia los rastros y el contador secuencial."""
        self._tracks.clear()
        self._next_id = 1

    def update(self, detections: np.ndarray | torch.Tensor) -> list[int | None]:
        """Asocia detecciones actuales con rastros activos y asigna IDs a personas.

        Args:
            detections: Arreglo o tensor (K, 6) con filas `[x1, y1, x2, y2, conf, cls_id]`.

        Returns:
            Lista de longitud K con el ID entero (`1, 2, ...`) para cada persona y
            `None` para las demas clases.
        """
        if isinstance(detections, torch.Tensor):
            dets = detections.detach().cpu().numpy()
        else:
            dets = np.asarray(detections)

        n_dets = len(dets)
        result: list[int | None] = [None] * n_dets
        person_indices = [i for i in range(n_dets) if int(dets[i, 5]) == self.person_class_id]

        if not person_indices:
            self._age_and_prune(matched_tids=set())
            return result

        if not self._tracks:
            for idx in person_indices:
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = {"bbox": dets[idx, :4].astype(np.float32).copy(), "missed": 0}
                result[idx] = tid
            return result

        track_ids = list(self._tracks.keys())
        matched_tids: set[int] = set()
        matched_dets: set[int] = set()

        # 1. Emparejamiento voraz por mayor IoU
        iou_pairs: list[tuple[float, int, int]] = []
        for tid in track_ids:
            t_box = self._tracks[tid]["bbox"]
            assert isinstance(t_box, np.ndarray)
            for idx in person_indices:
                iou = _bbox_iou(t_box, dets[idx, :4])
                if iou >= self.iou_threshold:
                    iou_pairs.append((iou, tid, idx))

        iou_pairs.sort(key=lambda item: item[0], reverse=True)
        for _, tid, idx in iou_pairs:
            if tid in matched_tids or idx in matched_dets:
                continue
            matched_tids.add(tid)
            matched_dets.add(idx)
            self._tracks[tid]["bbox"] = dets[idx, :4].astype(np.float32).copy()
            self._tracks[tid]["missed"] = 0
            result[idx] = tid

        # 2. Respaldo por distancia normalizada entre centros para movimiento rapido
        rem_tids = [tid for tid in track_ids if tid not in matched_tids]
        rem_dets = [idx for idx in person_indices if idx not in matched_dets]
        if rem_tids and rem_dets:
            dist_pairs: list[tuple[float, int, int]] = []
            for tid in rem_tids:
                t_box = self._tracks[tid]["bbox"]
                assert isinstance(t_box, np.ndarray)
                tcx, tcy, tdiag = _center_and_diag(t_box)
                for idx in rem_dets:
                    d_box = dets[idx, :4]
                    dcx, dcy, ddiag = _center_and_diag(d_box)
                    norm_dist = math.hypot(dcx - tcx, dcy - tcy) / max(tdiag, ddiag, 1.0)
                    iou = _bbox_iou(t_box, d_box)
                    if (norm_dist <= 0.45 and iou > 0.05) or norm_dist <= 0.35:
                        dist_pairs.append((norm_dist, tid, idx))

            dist_pairs.sort(key=lambda item: item[0])
            for _, tid, idx in dist_pairs:
                if tid in matched_tids or idx in matched_dets:
                    continue
                matched_tids.add(tid)
                matched_dets.add(idx)
                self._tracks[tid]["bbox"] = dets[idx, :4].astype(np.float32).copy()
                self._tracks[tid]["missed"] = 0
                result[idx] = tid

        # 3. Envejecer rastros no vistos y registrar nuevas personas
        self._age_and_prune(matched_tids)
        for idx in person_indices:
            if idx in matched_dets:
                continue
            tid = self._next_id
            self._next_id += 1
            self._tracks[tid] = {"bbox": dets[idx, :4].astype(np.float32).copy(), "missed": 0}
            result[idx] = tid

        return result

    def _age_and_prune(self, matched_tids: set[int]) -> None:
        to_delete: list[int] = []
        for tid, state in self._tracks.items():
            if tid in matched_tids:
                continue
            missed = int(state["missed"]) + 1
            state["missed"] = missed
            if missed > self.max_age:
                to_delete.append(tid)
        for tid in to_delete:
            del self._tracks[tid]

