from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

from .detectors import build_detector
from .trackers import build_tracker, resolve_tracker_config
from .types import Detection, TrackResult, bbox_target_point
from .visualization import (
    draw_center_reference,
    draw_detections,
    draw_hud,
    draw_reticle,
    draw_tracks,
    select_closest_track,
)


@dataclass(slots=True)
class PipelineOutputs:
    video_path: Path | None
    predictions_path: Path
    summary_path: Path
    frames_processed: int
    mean_fps: float
    mean_latency_ms: float


def _ensure_parent(path: Path | None) -> None:
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)


def _open_writer(output_path: Path | None, fps: float, width: int, height: int) -> cv2.VideoWriter | None:
    if output_path is None:
        return None
    _ensure_parent(output_path)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, max(1.0, fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open output video writer: {output_path}")
    return writer


def _write_jsonl_record(
    handle,
    frame_index: int,
    detections: list[Detection],
    tracks: list[TrackResult],
    selected_track_id: int | None,
    timings_ms: dict[str, float],
) -> None:
    record = {
        "frame_index": int(frame_index),
        "detections": [det.to_json() for det in detections],
        "tracks": [track.to_json() for track in tracks],
        "selected_track_id": selected_track_id,
        "timings_ms": {key: round(float(value), 4) for key, value in timings_ms.items()},
    }
    handle.write(json.dumps(record) + "\n")


def run_video_pipeline(
    config: dict[str, Any],
    input_path: str | Path,
    output_path: str | Path | None,
    predictions_path: str | Path,
    summary_path: str | Path,
    start_frame: int = 0,
    max_frames: int | None = None,
    display: bool = False,
) -> PipelineOutputs:
    detector_config = dict(config.get("detector", {}))
    tracker_config = resolve_tracker_config(dict(config.get("tracker", {})))
    visualization_config = dict(config.get("visualization", {}))

    detector = build_detector(detector_config)
    tracker = build_tracker(tracker_config)

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open input video: {input_path}")
    if start_frame < 0:
        raise ValueError("start_frame must be non-negative")
    if start_frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    video_out = Path(output_path) if output_path else None
    writer = _open_writer(video_out, source_fps, width, height)

    predictions = Path(predictions_path)
    summary = Path(summary_path)
    _ensure_parent(predictions)
    _ensure_parent(summary)

    frame_index = start_frame
    frames_processed = 0
    latencies: list[float] = []
    detector_latencies: list[float] = []
    tracker_latencies: list[float] = []
    start_all = time.perf_counter()
    targeting_config = dict(config.get("targeting", {}))
    head_ratio = float(targeting_config.get("head_ratio", 0.16))
    target_point_mode = str(targeting_config.get("point_mode", "upper_body"))
    draw_raw_detections = bool(visualization_config.get("draw_detections", True))
    draw_reference = bool(visualization_config.get("draw_center_reference", True))

    try:
        with predictions.open("w", encoding="utf-8") as pred_file:
            while True:
                if max_frames is not None and frames_processed >= max_frames:
                    break
                ok, frame = cap.read()
                if not ok:
                    break

                t0 = time.perf_counter()
                detections = detector.detect(frame)
                t1 = time.perf_counter()
                tracks = tracker.update(detections, frame)
                t2 = time.perf_counter()

                for track in tracks:
                    track.head = bbox_target_point(
                        track.bbox,
                        mode=target_point_mode,
                        head_ratio=head_ratio,
                    )

                selected = select_closest_track(tracks, frame.shape)
                selected_id = selected.track_id if selected else None
                reticle_point = selected.head if selected is not None else None

                t3 = time.perf_counter()
                timings_ms = {
                    "detector": (t1 - t0) * 1000.0,
                    "tracker": (t2 - t1) * 1000.0,
                    "postprocess": (t3 - t2) * 1000.0,
                    "total": (t3 - t0) * 1000.0,
                }
                latencies.append(timings_ms["total"])
                detector_latencies.append(timings_ms["detector"])
                tracker_latencies.append(timings_ms["tracker"])
                current_fps = 1000.0 / max(timings_ms["total"], 1e-6)

                rendered = frame.copy()
                if draw_reference:
                    draw_center_reference(rendered)
                if draw_raw_detections:
                    draw_detections(rendered, detections)
                draw_tracks(rendered, tracks, selected_id)
                draw_reticle(rendered, reticle_point)
                draw_hud(
                    rendered,
                    frame_index=frame_index,
                    fps=current_fps,
                    latency_ms=timings_ms["total"],
                    num_detections=len(detections),
                    num_tracks=len(tracks),
                    detector_name=str(detector_config.get("name", "detector")),
                    tracker_name=str(tracker_config.get("name", "tracker")),
                )

                _write_jsonl_record(pred_file, frame_index, detections, tracks, selected_id, timings_ms)
                if writer is not None:
                    writer.write(rendered)
                frame_index += 1
                frames_processed += 1
                if display:
                    cv2.imshow("fps-tracker", rendered)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - start_all
    mean_latency = float(statistics.fmean(latencies)) if latencies else 0.0
    mean_fps = float(frames_processed / elapsed) if elapsed > 0 else 0.0
    summary_payload = {
        "input_video": str(input_path),
        "output_video": str(video_out) if video_out else None,
        "predictions": str(predictions),
        "start_frame": start_frame,
        "end_frame": frame_index - 1 if frames_processed else None,
        "frames_processed": frames_processed,
        "source_fps": source_fps,
        "wall_time_seconds": round(elapsed, 4),
        "mean_pipeline_fps": round(mean_fps, 3),
        "mean_latency_ms": round(mean_latency, 3),
        "median_latency_ms": round(float(statistics.median(latencies)) if latencies else 0.0, 3),
        "mean_detector_ms": round(float(statistics.fmean(detector_latencies)) if detector_latencies else 0.0, 3),
        "mean_tracker_ms": round(float(statistics.fmean(tracker_latencies)) if tracker_latencies else 0.0, 3),
        "detector": detector_config,
        "tracker": tracker_config,
        "targeting": targeting_config,
    }
    summary.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")

    return PipelineOutputs(
        video_path=video_out,
        predictions_path=predictions,
        summary_path=summary,
        frames_processed=frames_processed,
        mean_fps=mean_fps,
        mean_latency_ms=mean_latency,
    )
