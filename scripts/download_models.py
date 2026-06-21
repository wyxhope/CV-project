#!/usr/bin/env python
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path


def download_yolo(model_name: str, models_dir: Path) -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    target = models_dir / model_name
    if target.exists():
        return target

    config_dir = (models_dir.parent / ".cache" / "ultralytics").resolve()
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(config_dir))
    from ultralytics import YOLO

    old_cwd = Path.cwd()
    try:
        os.chdir(models_dir)
        YOLO(model_name)
    finally:
        os.chdir(old_cwd)

    if not target.exists():
        raise FileNotFoundError(f"Ultralytics did not create {target}")
    return target


def copy_deepsort_embedder(models_dir: Path) -> Path | None:
    import deep_sort_realtime

    package_dir = Path(deep_sort_realtime.__file__).resolve().parent
    source = package_dir / "embedder" / "weights" / "mobilenetv2_bottleneck_wts.pt"
    if not source.exists():
        return None
    target = models_dir / source.name
    if not target.exists():
        shutil.copy2(source, target)
    return target


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download/copy model weights into the project models directory.")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--yolo-model", default="yolov8n.pt")
    parser.add_argument("--botsort-reid-model", default="yolo11n-cls.pt")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    models_dir = Path(args.models_dir)
    yolo_path = download_yolo(args.yolo_model, models_dir)
    reid_path = download_yolo(args.botsort_reid_model, models_dir)
    embedder_path = copy_deepsort_embedder(models_dir)
    print(f"YOLO model: {yolo_path}")
    print(f"BoT-SORT ReID model: {reid_path}")
    if embedder_path is not None:
        print(f"DeepSORT embedder: {embedder_path}")
    else:
        print("DeepSORT embedder: package default will be used")


if __name__ == "__main__":
    main()
