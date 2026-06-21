#!/usr/bin/env python
from __future__ import annotations

import argparse
import os
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train/fine-tune a YOLO detector on any YOLO-format dataset.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--base-model", default="models/yolov8n.pt")
    parser.add_argument("--project", default="models/cs_head")
    parser.add_argument("--name", default="yolov8n_cs_head")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cache_dir = Path(".cache/ultralytics").resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(cache_dir))

    project_dir = Path(args.project).resolve()
    project_dir.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO

    model = YOLO(args.base_model)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(project_dir),
        name=args.name,
        exist_ok=True,
        pretrained=True,
        patience=args.patience,
        cache=args.cache,
        resume=args.resume,
        plots=True,
    )
    print(results)
    print(f"Best weights: {project_dir / args.name / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
