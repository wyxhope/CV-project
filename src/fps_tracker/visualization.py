from __future__ import annotations

import math

import cv2
import numpy as np

from .types import Detection, TrackResult


GREEN = (80, 220, 120)
AMBER = (40, 210, 255)
BLUE = (255, 165, 55)
WHITE = (245, 245, 245)
BLACK = (20, 20, 20)


def draw_detections(frame: np.ndarray, detections: list[Detection]) -> None:
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det.bbox]
        cv2.rectangle(frame, (x1, y1), (x2, y2), BLUE, 1, cv2.LINE_AA)
        label = f"{det.label} {det.confidence:.2f}"
        cv2.putText(frame, label, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, BLUE, 1, cv2.LINE_AA)


def draw_tracks(frame: np.ndarray, tracks: list[TrackResult], selected_track_id: int | None) -> None:
    for track in tracks:
        x1, y1, x2, y2 = [int(round(v)) for v in track.bbox]
        color = AMBER if track.track_id == selected_track_id else GREEN
        thickness = 2 if track.track_id == selected_track_id else 1
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
        tag = f"ID {track.track_id}"
        cv2.putText(frame, tag, (x1, min(frame.shape[0] - 6, y2 + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)
        if track.head is not None:
            hx, hy = [int(round(v)) for v in track.head]
            cv2.circle(frame, (hx, hy), 3, color, -1, cv2.LINE_AA)


def draw_reticle(frame: np.ndarray, point: tuple[float, float] | None) -> None:
    if point is None:
        return
    x, y = [int(round(v)) for v in point]
    radius = 15
    cv2.circle(frame, (x, y), radius, AMBER, 1, cv2.LINE_AA)
    cv2.line(frame, (x - radius - 8, y), (x - 5, y), AMBER, 1, cv2.LINE_AA)
    cv2.line(frame, (x + 5, y), (x + radius + 8, y), AMBER, 1, cv2.LINE_AA)
    cv2.line(frame, (x, y - radius - 8), (x, y - 5), AMBER, 1, cv2.LINE_AA)
    cv2.line(frame, (x, y + 5), (x, y + radius + 8), AMBER, 1, cv2.LINE_AA)
    cv2.circle(frame, (x, y), 2, WHITE, -1, cv2.LINE_AA)


def draw_center_reference(frame: np.ndarray) -> None:
    h, w = frame.shape[:2]
    cx, cy = w // 2, h // 2
    cv2.circle(frame, (cx, cy), 12, (120, 120, 120), 1, cv2.LINE_AA)
    cv2.line(frame, (cx - 20, cy), (cx - 6, cy), (120, 120, 120), 1, cv2.LINE_AA)
    cv2.line(frame, (cx + 6, cy), (cx + 20, cy), (120, 120, 120), 1, cv2.LINE_AA)
    cv2.line(frame, (cx, cy - 20), (cx, cy - 6), (120, 120, 120), 1, cv2.LINE_AA)
    cv2.line(frame, (cx, cy + 6), (cx, cy + 20), (120, 120, 120), 1, cv2.LINE_AA)


def draw_hud(
    frame: np.ndarray,
    frame_index: int,
    fps: float,
    latency_ms: float,
    num_detections: int,
    num_tracks: int,
    detector_name: str,
    tracker_name: str,
) -> None:
    lines = [
        f"frame {frame_index:04d}",
        f"{detector_name} + {tracker_name}",
        f"FPS {fps:5.1f} | latency {latency_ms:5.1f} ms",
        f"detections {num_detections} | tracks {num_tracks}",
    ]
    x, y = 12, 24
    for i, line in enumerate(lines):
        yy = y + i * 22
        cv2.putText(frame, line, (x + 1, yy + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.56, BLACK, 2, cv2.LINE_AA)
        cv2.putText(frame, line, (x, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.56, WHITE, 1, cv2.LINE_AA)


def select_closest_track(tracks: list[TrackResult], frame_shape: tuple[int, int, int]) -> TrackResult | None:
    if not tracks:
        return None
    h, w = frame_shape[:2]
    center = (w * 0.5, h * 0.5)

    def distance(track: TrackResult) -> float:
        point = track.head or track.center
        return math.hypot(point[0] - center[0], point[1] - center[1])

    return min(tracks, key=distance)
