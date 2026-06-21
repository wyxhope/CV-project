from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol

import numpy as np

from .types import Detection, TrackResult


class MultiObjectTracker(Protocol):
    def update(self, detections: list[Detection], frame: np.ndarray) -> list[TrackResult]:
        ...


@dataclass(slots=True)
class DeepSortTargetTracker:
    max_age: int = 30
    n_init: int = 2
    min_confidence: float = 0.25
    max_iou_distance: float = 0.7
    max_cosine_distance: float = 0.3
    embedder: str = "mobilenet"
    embedder_wts: str | None = None
    embedder_gpu: bool = True
    half: bool = True
    tracker: object = field(init=False, repr=False)

    def __post_init__(self) -> None:
        from deep_sort_realtime.deepsort_tracker import DeepSort

        self.tracker = DeepSort(
            max_age=self.max_age,
            n_init=self.n_init,
            max_iou_distance=self.max_iou_distance,
            max_cosine_distance=self.max_cosine_distance,
            embedder=self.embedder,
            embedder_wts=self.embedder_wts,
            embedder_gpu=self.embedder_gpu,
            half=self.half,
            bgr=True,
        )

    def update(self, detections: list[Detection], frame: np.ndarray) -> list[TrackResult]:
        kept = [det for det in detections if det.confidence >= self.min_confidence]
        raw = [(det.tlwh, float(det.confidence), det.label) for det in kept]
        class_by_label = {det.label: det.class_id for det in kept}
        tracks = self.tracker.update_tracks(raw, frame=frame)
        outputs: list[TrackResult] = []
        for track in tracks:
            if not track.is_confirmed() or getattr(track, "time_since_update", 0) > 0:
                continue
            bbox = [float(v) for v in track.to_ltrb()]
            conf = track.get_det_conf()
            label = track.get_det_class() or "head"
            outputs.append(
                TrackResult(
                    track_id=int(track.track_id),
                    bbox=bbox,
                    confidence=float(conf if conf is not None else 0.0),
                    class_id=class_by_label.get(str(label), 0),
                    label=str(label),
                    confirmed=True,
                    age=int(getattr(track, "age", 0)),
                    missed=int(getattr(track, "time_since_update", 0)),
                )
            )
        return outputs


class _UltralyticsDetections:
    """Small Results-like adapter required by Ultralytics tracking classes."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.asarray(cls, dtype=np.float32).reshape(-1)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, index) -> _UltralyticsDetections:
        return _UltralyticsDetections(self.xyxy[index], self.conf[index], self.cls[index])

    @property
    def xywh(self) -> np.ndarray:
        boxes = self.xyxy.copy()
        boxes[:, 2] -= boxes[:, 0]
        boxes[:, 3] -= boxes[:, 1]
        boxes[:, 0] += boxes[:, 2] * 0.5
        boxes[:, 1] += boxes[:, 3] * 0.5
        return boxes


@dataclass(slots=True)
class UltralyticsTargetTracker:
    tracker_name: str
    track_high_thresh: float = 0.25
    track_low_thresh: float = 0.1
    new_track_thresh: float = 0.25
    track_buffer: int = 30
    match_thresh: float = 0.8
    fuse_score: bool = True
    gmc_method: str = "sparseOptFlow"
    proximity_thresh: float = 0.5
    appearance_thresh: float = 0.8
    with_reid: bool = False
    reid_model: str = "models/yolo11n-cls.pt"
    tracker: object = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not 0.0 <= self.track_low_thresh <= self.track_high_thresh <= 1.0:
            raise ValueError("Expected 0 <= track_low_thresh <= track_high_thresh <= 1")

        args = SimpleNamespace(
            tracker_type=self.tracker_name,
            track_high_thresh=self.track_high_thresh,
            track_low_thresh=self.track_low_thresh,
            new_track_thresh=self.new_track_thresh,
            track_buffer=self.track_buffer,
            match_thresh=self.match_thresh,
            fuse_score=self.fuse_score,
            gmc_method=self.gmc_method,
            proximity_thresh=self.proximity_thresh,
            appearance_thresh=self.appearance_thresh,
            with_reid=self.with_reid,
            model=self.reid_model,
        )
        if self.tracker_name == "bytetrack":
            from ultralytics.trackers.byte_tracker import BYTETracker

            self.tracker = BYTETracker(args)
            return
        if self.tracker_name == "botsort":
            if self.with_reid and not Path(self.reid_model).is_file():
                raise FileNotFoundError(
                    f"BoT-SORT ReID model not found: {self.reid_model}. "
                    "Run scripts/download_models.py first."
                )
            from ultralytics.trackers.bot_sort import BOTSORT

            self.tracker = BOTSORT(args)
            return
        raise ValueError(f"Unsupported Ultralytics tracker: {self.tracker_name}")

    def update(self, detections: list[Detection], frame: np.ndarray) -> list[TrackResult]:
        adapted = _UltralyticsDetections(
            xyxy=np.asarray([det.bbox for det in detections], dtype=np.float32),
            conf=np.asarray([det.confidence for det in detections], dtype=np.float32),
            cls=np.asarray([det.class_id for det in detections], dtype=np.float32),
        )
        raw_tracks = self.tracker.update(adapted, img=frame)
        label_by_class = {det.class_id: det.label for det in detections}
        outputs: list[TrackResult] = []
        for row in raw_tracks:
            class_id = int(row[6])
            outputs.append(
                TrackResult(
                    track_id=int(row[4]),
                    bbox=[float(v) for v in row[:4]],
                    confidence=float(row[5]),
                    class_id=class_id,
                    label=label_by_class.get(class_id, "head"),
                    confirmed=True,
                )
            )
        return sorted(outputs, key=lambda item: item.track_id)


def resolve_tracker_config(config: dict) -> dict:
    name = str(config.get("name", "deepsort")).lower().replace("_", "")
    specific = config.get(name)
    if isinstance(specific, dict):
        return {"name": name, **specific}
    return {**config, "name": name}


def build_tracker(config: dict) -> MultiObjectTracker:
    config = resolve_tracker_config(config)
    name = str(config["name"])
    if name == "deepsort":
        return DeepSortTargetTracker(
            max_age=int(config.get("max_age", 30)),
            n_init=int(config.get("n_init", 2)),
            min_confidence=float(config.get("min_confidence", 0.25)),
            max_iou_distance=float(config.get("max_iou_distance", 0.7)),
            max_cosine_distance=float(config.get("max_cosine_distance", 0.3)),
            embedder=str(config.get("embedder", "mobilenet")),
            embedder_wts=config.get("embedder_wts"),
            embedder_gpu=bool(config.get("embedder_gpu", True)),
            half=bool(config.get("half", True)),
        )
    if name in {"bytetrack", "botsort"}:
        return UltralyticsTargetTracker(
            tracker_name=name,
            track_high_thresh=float(config.get("track_high_thresh", 0.25)),
            track_low_thresh=float(config.get("track_low_thresh", 0.1)),
            new_track_thresh=float(config.get("new_track_thresh", 0.25)),
            track_buffer=int(config.get("track_buffer", 30)),
            match_thresh=float(config.get("match_thresh", 0.8)),
            fuse_score=bool(config.get("fuse_score", True)),
            gmc_method=str(config.get("gmc_method", "sparseOptFlow")),
            proximity_thresh=float(config.get("proximity_thresh", 0.5)),
            appearance_thresh=float(config.get("appearance_thresh", 0.8)),
            with_reid=bool(config.get("with_reid", name == "botsort")),
            reid_model=str(config.get("reid_model", "models/yolo11n-cls.pt")),
        )
    raise ValueError(f"Unknown tracker: {name}")
