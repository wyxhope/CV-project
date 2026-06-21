#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np


VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}


def _safe_stem(path: Path) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", path.stem).strip("_") or "video"


def _iter_videos(inputs: list[str]) -> list[Path]:
    videos: list[Path] = []
    for item in inputs:
        path = Path(item)
        if path.is_dir():
            for candidate in sorted(path.rglob("*")):
                if candidate.suffix.lower() in VIDEO_EXTENSIONS:
                    videos.append(candidate)
        elif path.suffix.lower() in VIDEO_EXTENSIONS:
            videos.append(path)
    return videos


def _scene_delta(prev_small: np.ndarray | None, frame: np.ndarray) -> tuple[float, np.ndarray]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (96, 54), interpolation=cv2.INTER_AREA)
    if prev_small is None:
        return 999.0, small
    delta = float(np.mean(cv2.absdiff(prev_small, small)))
    return delta, small


def collect_frames(
    videos: list[Path],
    output_dir: Path,
    every_n_frames: int | None,
    sample_fps: float | None,
    max_frames: int | None,
    start_sec: float,
    end_sec: float | None,
    scene_change_threshold: float,
    resize_width: int | None,
    jpeg_quality: int,
    manifest_path: Path,
) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    saved_total = 0

    with manifest_path.open("w", encoding="utf-8") as manifest:
        for video in videos:
            cap = cv2.VideoCapture(str(video))
            if not cap.isOpened():
                print(f"Skipping unreadable video: {video}")
                continue
            src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            step = every_n_frames if every_n_frames is not None else max(1, round(src_fps / max(sample_fps or 2.0, 1e-6)))
            start_frame = max(0, int(round(start_sec * src_fps)))
            end_frame = int(round(end_sec * src_fps)) if end_sec is not None else total_frames
            if start_frame:
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

            source_stem = _safe_stem(video)
            frame_index = start_frame
            prev_small: np.ndarray | None = None
            saved_for_video = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if end_frame and frame_index >= end_frame:
                    break
                if frame_index % step != 0:
                    frame_index += 1
                    continue

                delta, small = _scene_delta(prev_small, frame)
                if delta < scene_change_threshold:
                    frame_index += 1
                    continue
                prev_small = small

                if resize_width is not None and frame.shape[1] > resize_width:
                    scale = resize_width / frame.shape[1]
                    frame = cv2.resize(
                        frame,
                        (resize_width, int(round(frame.shape[0] * scale))),
                        interpolation=cv2.INTER_AREA,
                    )

                name = f"{source_stem}_f{frame_index:07d}.jpg"
                image_path = output_dir / name
                cv2.imwrite(str(image_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
                record = {
                    "image": str(image_path),
                    "source_video": str(video),
                    "frame_index": frame_index,
                    "time_sec": round(frame_index / src_fps, 4),
                    "source_fps": src_fps,
                    "scene_delta": round(delta, 4),
                }
                manifest.write(json.dumps(record) + "\n")
                saved_total += 1
                saved_for_video += 1
                if max_frames is not None and saved_total >= max_frames:
                    break
                frame_index += 1
            cap.release()
            print(f"{video}: saved {saved_for_video} frames")
            if max_frames is not None and saved_total >= max_frames:
                break
    print(f"Saved {saved_total} frames to {output_dir}")
    print(f"Manifest: {manifest_path}")
    return saved_total


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sample frames from CS/CS2 gameplay videos for manual head annotation.")
    parser.add_argument("--inputs", nargs="+", required=True, help="Video files or directories containing videos.")
    parser.add_argument("--output-dir", default="data/cs_head/raw_frames")
    parser.add_argument("--manifest", default="data/cs_head/frame_manifest.jsonl")
    parser.add_argument("--every-n-frames", type=int, help="Frame stride. Overrides --sample-fps.")
    parser.add_argument("--sample-fps", type=float, default=2.0, help="Approximate sampling rate per video.")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--start-sec", type=float, default=0.0)
    parser.add_argument("--end-sec", type=float)
    parser.add_argument("--scene-change-threshold", type=float, default=1.5, help="Mean pixel delta threshold; 0 disables duplicate filtering.")
    parser.add_argument("--resize-width", type=int, help="Downscale very large frames before annotation.")
    parser.add_argument("--jpeg-quality", type=int, default=92)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    videos = _iter_videos(args.inputs)
    if not videos:
        raise SystemExit("No video files found.")
    collect_frames(
        videos=videos,
        output_dir=Path(args.output_dir),
        every_n_frames=args.every_n_frames,
        sample_fps=args.sample_fps,
        max_frames=args.max_frames,
        start_sec=args.start_sec,
        end_sec=args.end_sec,
        scene_change_threshold=max(0.0, args.scene_change_threshold),
        resize_width=args.resize_width,
        jpeg_quality=args.jpeg_quality,
        manifest_path=Path(args.manifest),
    )


if __name__ == "__main__":
    main()
