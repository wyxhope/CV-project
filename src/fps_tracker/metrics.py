from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from .types import bbox_iou


@dataclass(slots=True)
class Match:
    frame_index: int
    gt_id: int
    pred_id: int | None
    iou: float


def load_annotations(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_predictions(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _match_frame(
    gt_objects: list[dict[str, Any]],
    pred_objects: list[dict[str, Any]],
    iou_threshold: float,
    pred_id_key: str | None = None,
) -> tuple[list[Match], int, int, int]:
    matches: list[Match] = []
    if gt_objects and pred_objects:
        ious = np.asarray(
            [
                [bbox_iou(gt["bbox"], pred["bbox"]) for pred in pred_objects]
                for gt in gt_objects
            ],
            dtype=np.float32,
        )
        gt_indices, pred_indices = linear_sum_assignment(1.0 - ious)
    else:
        ious = np.empty((len(gt_objects), len(pred_objects)), dtype=np.float32)
        gt_indices, pred_indices = [], []

    for gi, pi in zip(gt_indices, pred_indices):
        iou = float(ious[gi, pi])
        if iou < iou_threshold:
            continue
        pred_id = pred_objects[pi].get(pred_id_key) if pred_id_key else pi
        matches.append(
            Match(
                frame_index=-1,
                gt_id=int(gt_objects[gi]["id"]),
                pred_id=int(pred_id) if pred_id is not None else None,
                iou=float(iou),
            )
        )

    tp = len(matches)
    fp = len(pred_objects) - tp
    fn = len(gt_objects) - tp
    return matches, tp, fp, fn


def _compute_ap(scored_hits: list[tuple[float, bool]], num_gt: int) -> float:
    if num_gt <= 0 or not scored_hits:
        return 0.0
    scored_hits = sorted(scored_hits, key=lambda item: item[0], reverse=True)
    tp = 0
    fp = 0
    precision_at_recall: list[tuple[float, float]] = []
    for _, hit in scored_hits:
        if hit:
            tp += 1
        else:
            fp += 1
        recall = tp / num_gt
        precision = tp / max(tp + fp, 1)
        precision_at_recall.append((recall, precision))

    ap = 0.0
    for threshold in [i / 100 for i in range(101)]:
        precisions = [precision for recall, precision in precision_at_recall if recall >= threshold]
        ap += max(precisions) if precisions else 0.0
    return ap / 101.0


def evaluate_predictions(
    annotations: dict[str, Any],
    predictions: list[dict[str, Any]],
    iou_threshold: float = 0.5,
    include_unannotated_predictions: bool = False,
) -> dict[str, Any]:
    gt_by_frame = {
        int(frame["frame_index"]): [obj for obj in frame.get("objects", []) if obj.get("visible", True)]
        for frame in annotations.get("frames", [])
    }
    pred_by_frame = {int(frame["frame_index"]): frame for frame in predictions}
    frame_ids = sorted(
        set(gt_by_frame) | set(pred_by_frame)
        if include_unannotated_predictions
        else set(gt_by_frame)
    )

    det_tp = det_fp = det_fn = 0
    track_tp = track_fp = track_fn = 0
    scored_hits: list[tuple[float, bool]] = []
    gt_total = 0
    track_matches: list[Match] = []

    for frame_id in frame_ids:
        gt_objects = gt_by_frame.get(frame_id, [])
        pred_record = pred_by_frame.get(frame_id, {})
        detections = pred_record.get("detections", [])
        tracks = pred_record.get("tracks", [])
        gt_total += len(gt_objects)

        det_matches, tp, fp, fn = _match_frame(gt_objects, detections, iou_threshold)
        det_tp += tp
        det_fp += fp
        det_fn += fn
        matched_pred_indices = {match.pred_id for match in det_matches}
        for pred_idx, det in enumerate(detections):
            scored_hits.append((float(det.get("confidence", 0.0)), pred_idx in matched_pred_indices))

        matches, tp, fp, fn = _match_frame(gt_objects, tracks, iou_threshold, pred_id_key="track_id")
        for match in matches:
            match.frame_index = frame_id
        track_matches.extend(matches)
        track_tp += tp
        track_fp += fp
        track_fn += fn

    det_precision = det_tp / max(det_tp + det_fp, 1)
    det_recall = det_tp / max(det_tp + det_fn, 1)
    track_precision = track_tp / max(track_tp + track_fp, 1)
    track_recall = track_tp / max(track_tp + track_fn, 1)

    last_track_for_gt: dict[int, int] = {}
    association_counts: dict[tuple[int, int], int] = defaultdict(int)
    id_switches = 0
    for match in sorted(track_matches, key=lambda m: (m.gt_id, m.frame_index)):
        if match.pred_id is None:
            continue
        previous = last_track_for_gt.get(match.gt_id)
        if previous is not None and previous != match.pred_id:
            id_switches += 1
        last_track_for_gt[match.gt_id] = match.pred_id
        association_counts[(match.gt_id, match.pred_id)] += 1

    gt_ids = sorted({match.gt_id for match in track_matches})
    pred_ids = sorted({match.pred_id for match in track_matches if match.pred_id is not None})
    idtp = 0
    if gt_ids and pred_ids:
        association_matrix = np.asarray(
            [
                [association_counts.get((gt_id, pred_id), 0) for pred_id in pred_ids]
                for gt_id in gt_ids
            ],
            dtype=np.int64,
        )
        gt_indices, pred_indices = linear_sum_assignment(-association_matrix)
        idtp = int(association_matrix[gt_indices, pred_indices].sum())
    idfn = gt_total - idtp
    idfp = track_tp + track_fp - idtp
    idf1 = 2 * idtp / max(2 * idtp + idfp + idfn, 1)
    mota = 1.0 - (track_fn + track_fp + id_switches) / max(gt_total, 1)

    timings = [frame.get("timings_ms", {}) for frame in predictions]
    latency_values = [float(item.get("total", 0.0)) for item in timings if item]
    mean_latency = sum(latency_values) / len(latency_values) if latency_values else 0.0
    mean_fps = 1000.0 / mean_latency if mean_latency > 0 else 0.0

    return {
        "iou_threshold": iou_threshold,
        "frames": len(frame_ids),
        "ground_truth_objects": gt_total,
        "detection": {
            "true_positive": det_tp,
            "false_positive": det_fp,
            "false_negative": det_fn,
            "precision": round(det_precision, 4),
            "recall": round(det_recall, 4),
            "ap50": round(_compute_ap(scored_hits, gt_total), 4),
        },
        "tracking": {
            "true_positive": track_tp,
            "false_positive": track_fp,
            "false_negative": track_fn,
            "precision": round(track_precision, 4),
            "recall": round(track_recall, 4),
            "id_switches": int(id_switches),
            "mota": round(mota, 4),
            "idf1": round(idf1, 4),
            "id_true_positive": idtp,
            "id_false_positive": idfp,
            "id_false_negative": idfn,
            "match_rate": round(track_tp / max(gt_total, 1), 4),
        },
        "runtime": {
            "mean_latency_ms": round(mean_latency, 3),
            "estimated_fps_from_latency": round(mean_fps, 3),
        },
    }


def _center(bbox: list[float]) -> tuple[float, float]:
    return ((float(bbox[0]) + float(bbox[2])) * 0.5, (float(bbox[1]) + float(bbox[3])) * 0.5)


def evaluate_tracker_proxy(
    predictions: list[dict[str, Any]],
    iou_threshold: float = 0.5,
    summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Measure agreement and temporal behavior using detector boxes as pseudo labels.

    These metrics do not measure real tracking accuracy because every tracker consumes
    the same detector output. They are intended for debugging and comparison before
    continuous video ground truth is available.
    """

    matched = detection_count = track_count = 0
    matched_ious: list[float] = []
    observations: dict[int, list[tuple[int, list[float]]]] = {}
    tracker_latencies: list[float] = []
    total_latencies: list[float] = []

    for record in predictions:
        frame_index = int(record["frame_index"])
        detections = record.get("detections", [])
        tracks = record.get("tracks", [])
        detection_count += len(detections)
        track_count += len(tracks)

        candidates: list[tuple[float, int, int]] = []
        for det_index, detection in enumerate(detections):
            for track_index, track in enumerate(tracks):
                candidates.append((bbox_iou(detection["bbox"], track["bbox"]), det_index, track_index))
        used_detections: set[int] = set()
        used_tracks: set[int] = set()
        for iou, det_index, track_index in sorted(candidates, reverse=True):
            if iou < iou_threshold:
                break
            if det_index in used_detections or track_index in used_tracks:
                continue
            used_detections.add(det_index)
            used_tracks.add(track_index)
            matched += 1
            matched_ious.append(iou)

        for track in tracks:
            observations.setdefault(int(track["track_id"]), []).append((frame_index, track["bbox"]))
        timings = record.get("timings_ms", {})
        if "tracker" in timings:
            tracker_latencies.append(float(timings["tracker"]))
        if "total" in timings:
            total_latencies.append(float(timings["total"]))

    track_lengths = [len(items) for items in observations.values()]
    fragments = 0
    center_steps: list[float] = []
    accelerations: list[float] = []
    for items in observations.values():
        ordered = sorted(items)
        fragments += sum(current[0] - previous[0] > 1 for previous, current in zip(ordered, ordered[1:]))
        contiguous_centers: list[tuple[int, tuple[float, float]]] = []
        for frame_index, bbox in ordered:
            center = _center(bbox)
            if contiguous_centers and frame_index - contiguous_centers[-1][0] == 1:
                previous = contiguous_centers[-1][1]
                center_steps.append(math.hypot(center[0] - previous[0], center[1] - previous[1]))
            contiguous_centers.append((frame_index, center))
        for first, second, third in zip(contiguous_centers, contiguous_centers[1:], contiguous_centers[2:]):
            if second[0] - first[0] != 1 or third[0] - second[0] != 1:
                continue
            vx1 = second[1][0] - first[1][0]
            vy1 = second[1][1] - first[1][1]
            vx2 = third[1][0] - second[1][0]
            vy2 = third[1][1] - second[1][1]
            accelerations.append(math.hypot(vx2 - vx1, vy2 - vy1))

    precision = matched / max(track_count, 1)
    recall = matched / max(detection_count, 1)
    pseudo_f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    mean_total_latency = statistics.fmean(total_latencies) if total_latencies else 0.0
    runtime = {
        "mean_tracker_latency_ms": round(statistics.fmean(tracker_latencies), 4) if tracker_latencies else 0.0,
        "mean_compute_latency_ms": round(mean_total_latency, 4),
        "estimated_compute_fps": round(1000.0 / mean_total_latency, 3) if mean_total_latency else 0.0,
    }
    if summary:
        runtime["wall_clock_fps"] = float(summary.get("mean_pipeline_fps", 0.0))
        runtime["wall_clock_seconds"] = float(summary.get("wall_time_seconds", 0.0))

    return {
        "frames": len(predictions),
        "detector_agreement_proxy": {
            "iou_threshold": iou_threshold,
            "detections": detection_count,
            "tracks": track_count,
            "matched": matched,
            "pseudo_precision": round(precision, 4),
            "pseudo_recall": round(recall, 4),
            "pseudo_f1": round(pseudo_f1, 4),
            "mean_matched_iou": round(statistics.fmean(matched_ious), 4) if matched_ious else 0.0,
        },
        "track_continuity_proxy": {
            "unique_track_ids": len(observations),
            "mean_observed_length_frames": round(statistics.fmean(track_lengths), 3) if track_lengths else 0.0,
            "median_observed_length_frames": round(statistics.median(track_lengths), 3) if track_lengths else 0.0,
            "single_frame_track_ratio": round(
                sum(length == 1 for length in track_lengths) / max(len(track_lengths), 1), 4
            ),
            "within_id_gap_count": fragments,
            "mean_center_step_px": round(statistics.fmean(center_steps), 3) if center_steps else 0.0,
            "mean_center_acceleration_px": round(statistics.fmean(accelerations), 3) if accelerations else 0.0,
        },
        "runtime": runtime,
    }
