#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fps_tracker.metrics import (
    evaluate_predictions,
    evaluate_tracker_proxy,
    load_annotations,
    load_predictions,
)


def _add_detector_parser(subparsers) -> None:
    parser = subparsers.add_parser("detector", help="Evaluate YOLO on an annotated dataset split.")
    parser.add_argument("--model", default="models/cs_head/yolov8n_cs_head/weights/best.pt")
    parser.add_argument("--data", default="data/cs_head/yolo/data.yaml")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--output-dir", default="reports/evaluation/cs_head_test")


def _add_ground_truth_parser(subparsers) -> None:
    parser = subparsers.add_parser("ground-truth", help="Evaluate video detections and tracks against annotations.")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument(
        "--include-unannotated-predictions",
        action="store_true",
        help="Count prediction-only frames as false positives.",
    )


def _add_proxy_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "proxy",
        help="Compare trackers against shared YOLO detections when video ground truth is unavailable.",
    )
    parser.add_argument(
        "--predictions",
        action="append",
        required=True,
        metavar="NAME=PATH",
        help="Repeat once per tracker, for example deepsort=outputs/deepsort.jsonl.",
    )
    parser.add_argument(
        "--summaries",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Optional matching pipeline summary JSON for wall-clock FPS.",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--iou", type=float, default=0.5)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified detector and tracker evaluation.")
    subparsers = parser.add_subparsers(dest="mode", required=True)
    _add_detector_parser(subparsers)
    _add_ground_truth_parser(subparsers)
    _add_proxy_parser(subparsers)
    return parser.parse_args()


def _parse_named_paths(values: list[str]) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise SystemExit(f"Expected NAME=PATH, received: {value}")
        name, raw_path = value.split("=", 1)
        if not name or not raw_path:
            raise SystemExit(f"Expected NAME=PATH, received: {value}")
        paths[name] = Path(raw_path)
    return paths


def evaluate_detector(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir).resolve()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(".cache/ultralytics").resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(cache_dir))

    from ultralytics import YOLO

    metrics = YOLO(args.model).val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(output_dir.parent),
        name=output_dir.name,
        exist_ok=True,
        plots=True,
        verbose=False,
    )
    payload = {
        "model": args.model,
        "data": args.data,
        "split": args.split,
        "images": int(metrics.box.nc and metrics.nt_per_image.sum() or 0),
        "instances_per_class": [int(value) for value in metrics.nt_per_class.tolist()],
        "precision": round(float(metrics.box.mp), 6),
        "recall": round(float(metrics.box.mr), 6),
        "map50": round(float(metrics.box.map50), 6),
        "map50_95": round(float(metrics.box.map), 6),
        "speed_ms_per_image": {key: round(float(value), 6) for key, value in metrics.speed.items()},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"Results: {output_dir}")


def evaluate_ground_truth(args: argparse.Namespace) -> None:
    metrics = evaluate_predictions(
        load_annotations(args.annotations),
        load_predictions(args.predictions),
        iou_threshold=args.iou,
        include_unannotated_predictions=args.include_unannotated_predictions,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


def evaluate_proxy(args: argparse.Namespace) -> None:
    prediction_paths = _parse_named_paths(args.predictions)
    summary_paths = _parse_named_paths(args.summaries)
    results: dict[str, Any] = {}
    for name, path in prediction_paths.items():
        summary = None
        if name in summary_paths:
            summary = json.loads(summary_paths[name].read_text(encoding="utf-8"))
        results[name] = evaluate_tracker_proxy(
            load_predictions(path),
            iou_threshold=args.iou,
            summary=summary,
        )

    payload = {
        "evaluation_type": "detector-agreement proxy; not ground-truth tracking accuracy",
        "limitations": (
            "All trackers consume these YOLO detections. The metrics measure detection retention, continuity, "
            "smoothness, and runtime; they cannot measure detector errors or true ID switches."
        ),
        "trackers": results,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    csv_path = output.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "tracker",
            "pseudo_precision",
            "pseudo_recall",
            "pseudo_f1",
            "mean_matched_iou",
            "unique_track_ids",
            "mean_track_length",
            "single_frame_track_ratio",
            "within_id_gap_count",
            "mean_center_acceleration_px",
            "mean_tracker_latency_ms",
            "estimated_compute_fps",
            "wall_clock_fps",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for name, metrics in results.items():
            agreement = metrics["detector_agreement_proxy"]
            continuity = metrics["track_continuity_proxy"]
            runtime = metrics["runtime"]
            writer.writerow(
                {
                    "tracker": name,
                    "pseudo_precision": agreement["pseudo_precision"],
                    "pseudo_recall": agreement["pseudo_recall"],
                    "pseudo_f1": agreement["pseudo_f1"],
                    "mean_matched_iou": agreement["mean_matched_iou"],
                    "unique_track_ids": continuity["unique_track_ids"],
                    "mean_track_length": continuity["mean_observed_length_frames"],
                    "single_frame_track_ratio": continuity["single_frame_track_ratio"],
                    "within_id_gap_count": continuity["within_id_gap_count"],
                    "mean_center_acceleration_px": continuity["mean_center_acceleration_px"],
                    "mean_tracker_latency_ms": runtime["mean_tracker_latency_ms"],
                    "estimated_compute_fps": runtime["estimated_compute_fps"],
                    "wall_clock_fps": runtime.get("wall_clock_fps", ""),
                }
            )
    print(json.dumps(payload, indent=2))
    print(f"CSV: {csv_path}")


def main() -> None:
    args = parse_args()
    if args.mode == "detector":
        evaluate_detector(args)
    elif args.mode == "ground-truth":
        evaluate_ground_truth(args)
    else:
        evaluate_proxy(args)


if __name__ == "__main__":
    main()
