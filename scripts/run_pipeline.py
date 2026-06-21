#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fps_tracker.pipeline import run_video_pipeline


def _deep_update(base: dict[str, Any], key_path: str, value: Any) -> None:
    keys = key_path.split(".")
    cursor = base
    for key in keys[:-1]:
        cursor = cursor.setdefault(key, {})
    cursor[keys[-1]] = value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run target detection, multi-object tracking, and overlays on a video.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--input", required=True, help="Input video path.")
    parser.add_argument("--output", default="outputs/demo_overlay.mp4", help="Output rendered video path.")
    parser.add_argument("--predictions", default="outputs/demo_predictions.jsonl")
    parser.add_argument("--summary", default="outputs/demo_summary.json")
    parser.add_argument("--detector", choices=["yolo"], help="Override detector name.")
    parser.add_argument(
        "--tracker",
        choices=["deepsort", "bytetrack", "botsort"],
        help="Override tracker name while keeping the common detector configuration.",
    )
    parser.add_argument("--model-path", help="Override detector.model_path, useful after training.")
    parser.add_argument("--confidence", type=float, help="Override detector.confidence.")
    parser.add_argument("--device", help="Override detector.device, e.g. 0 or cpu.")
    parser.add_argument("--start-frame", type=int, default=0, help="Seek to this source-video frame before processing.")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--display", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with Path(args.config).open("r", encoding="utf-8") as handle:
        config: dict[str, Any] = yaml.safe_load(handle)
    if args.detector:
        _deep_update(config, "detector.name", args.detector)
    if args.tracker:
        _deep_update(config, "tracker.name", args.tracker)
    if args.model_path:
        _deep_update(config, "detector.model_path", args.model_path)
    if args.confidence is not None:
        _deep_update(config, "detector.confidence", args.confidence)
    if args.device is not None:
        value: Any = int(args.device) if args.device.isdigit() else args.device
        _deep_update(config, "detector.device", value)
    outputs = run_video_pipeline(
        config=config,
        input_path=args.input,
        output_path=args.output,
        predictions_path=args.predictions,
        summary_path=args.summary,
        start_frame=args.start_frame,
        max_frames=args.max_frames,
        display=args.display,
    )
    print(f"Processed {outputs.frames_processed} frames")
    print(f"Mean FPS: {outputs.mean_fps:.2f}")
    print(f"Mean latency: {outputs.mean_latency_ms:.2f} ms")
    print(f"Overlay video: {outputs.video_path}")
    print(f"Predictions: {outputs.predictions_path}")
    print(f"Summary: {outputs.summary_path}")


if __name__ == "__main__":
    main()
