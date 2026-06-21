from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from .types import Detection, clamp_bbox_xyxy


class Detector(Protocol):
    def detect(self, frame: np.ndarray) -> list[Detection]:
        ...


@dataclass(slots=True)
class YoloPersonDetector:
    model_path: str
    confidence: float = 0.35
    iou: float = 0.5
    image_size: int = 640
    device: str | int | None = None
    class_ids: tuple[int, ...] = (0,)
    model: object = field(init=False, repr=False)
    names: dict = field(init=False, repr=False)

    def __post_init__(self) -> None:
        from ultralytics import YOLO

        path = Path(self.model_path)
        if not path.exists():
            raise FileNotFoundError(
                f"YOLO model not found at {path}. Run scripts/download_models.py first."
            )
        self.model = YOLO(str(path))
        self.names = getattr(self.model, "names", {}) or {}

    def detect(self, frame: np.ndarray) -> list[Detection]:
        results = self.model.predict(
            frame,
            imgsz=self.image_size,
            conf=self.confidence,
            iou=self.iou,
            device=self.device,
            verbose=False,
        )
        if not results:
            return []

        h, w = frame.shape[:2]
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        classes = boxes.cls.detach().cpu().numpy().astype(int)

        detections: list[Detection] = []
        for bbox, conf, cls_id in zip(xyxy, confs, classes, strict=False):
            if self.class_ids and int(cls_id) not in self.class_ids:
                continue
            detections.append(
                Detection(
                    bbox=clamp_bbox_xyxy(bbox, w, h),
                    confidence=float(conf),
                    class_id=int(cls_id),
                    label=str(self.names.get(int(cls_id), "person")),
                )
            )
        return detections


def build_detector(config: dict) -> Detector:
    name = str(config.get("name", "yolo")).lower()
    if name == "yolo":
        return YoloPersonDetector(
            model_path=str(config.get("model_path", "models/yolov8n.pt")),
            confidence=float(config.get("confidence", 0.35)),
            iou=float(config.get("iou", 0.5)),
            image_size=int(config.get("image_size", 640)),
            device=config.get("device"),
            class_ids=tuple(int(v) for v in config.get("class_ids", [0])),
        )
    raise ValueError(f"Unknown detector: {name}")
