from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


ArrayLike = list[float] | tuple[float, ...] | np.ndarray


def clamp_bbox_xyxy(bbox: ArrayLike, width: int, height: int) -> list[float]:
    x1, y1, x2, y2 = [float(v) for v in bbox]
    x1 = max(0.0, min(float(width - 1), x1))
    y1 = max(0.0, min(float(height - 1), y1))
    x2 = max(0.0, min(float(width - 1), x2))
    y2 = max(0.0, min(float(height - 1), y2))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return [x1, y1, x2, y2]


def xyxy_to_tlwh(bbox: ArrayLike) -> list[float]:
    x1, y1, x2, y2 = [float(v) for v in bbox]
    return [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]


def tlwh_to_xyxy(bbox: ArrayLike) -> list[float]:
    x, y, w, h = [float(v) for v in bbox]
    return [x, y, x + w, y + h]


def bbox_center(bbox: ArrayLike) -> tuple[float, float]:
    x1, y1, x2, y2 = [float(v) for v in bbox]
    return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)


def bbox_head_point(bbox: ArrayLike, head_ratio: float = 0.16) -> tuple[float, float]:
    x1, y1, x2, y2 = [float(v) for v in bbox]
    return ((x1 + x2) * 0.5, y1 + max(0.0, y2 - y1) * head_ratio)


def bbox_top_center(bbox: ArrayLike) -> tuple[float, float]:
    x1, y1, x2, _ = [float(v) for v in bbox]
    return ((x1 + x2) * 0.5, y1)


def bbox_target_point(
    bbox: ArrayLike,
    mode: str = "upper_body",
    head_ratio: float = 0.16,
) -> tuple[float, float]:
    normalized = mode.lower().replace("-", "_")
    if normalized in {"center", "bbox_center", "head_center"}:
        return bbox_center(bbox)
    if normalized in {"top", "top_center"}:
        return bbox_top_center(bbox)
    if normalized in {"upper_body", "body_head", "head_ratio"}:
        return bbox_head_point(bbox, head_ratio=head_ratio)
    raise ValueError(f"Unknown target point mode: {mode}")


def bbox_iou(a: ArrayLike, b: ArrayLike) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in a]
    bx1, by1, bx2, by2 = [float(v) for v in b]
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return float(inter / union)


@dataclass(slots=True)
class Detection:
    bbox: list[float]
    confidence: float
    class_id: int
    label: str = "target"
    metadata: dict[str, Any] | None = None

    @property
    def tlwh(self) -> list[float]:
        return xyxy_to_tlwh(self.bbox)

    @property
    def center(self) -> tuple[float, float]:
        return bbox_center(self.bbox)

    def to_json(self) -> dict[str, Any]:
        return {
            "bbox": [round(float(v), 3) for v in self.bbox],
            "confidence": round(float(self.confidence), 4),
            "class_id": int(self.class_id),
            "label": self.label,
        }


@dataclass(slots=True)
class TrackResult:
    track_id: int
    bbox: list[float]
    confidence: float
    class_id: int
    label: str
    confirmed: bool = True
    age: int = 0
    missed: int = 0
    head: tuple[float, float] | None = None

    @property
    def center(self) -> tuple[float, float]:
        return bbox_center(self.bbox)

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "track_id": int(self.track_id),
            "bbox": [round(float(v), 3) for v in self.bbox],
            "confidence": round(float(self.confidence), 4),
            "class_id": int(self.class_id),
            "label": self.label,
            "confirmed": bool(self.confirmed),
            "age": int(self.age),
            "missed": int(self.missed),
        }
        if self.head is not None:
            payload["head"] = [round(float(v), 3) for v in self.head]
        return payload
