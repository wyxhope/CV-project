#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import yaml


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def summarize(data_yaml: Path) -> dict:
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = Path(data.get("path", data_yaml.parent))
    if not root.is_absolute():
        root = (data_yaml.parent / root).resolve()
    summary = {"data": str(data_yaml), "root": str(root), "splits": {}}
    for split in ["train", "val", "valid", "test"]:
        if split not in data:
            continue
        image_dir = _resolve(root, data[split])
        label_dir = Path(str(image_dir).replace("/images/", "/labels/"))
        images = [p for p in image_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS] if image_dir.exists() else []
        label_files = [p for p in label_dir.rglob("*.txt")] if label_dir.exists() else []
        boxes = 0
        nonempty = 0
        for label in label_files:
            lines = [line for line in label.read_text(encoding="utf-8").splitlines() if line.strip()]
            boxes += len(lines)
            nonempty += int(bool(lines))
        summary["splits"][split] = {
            "image_dir": str(image_dir),
            "label_dir": str(label_dir),
            "images": len(images),
            "label_files": len(label_files),
            "labeled_images": nonempty,
            "boxes": boxes,
        }
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Print counts for a YOLO dataset.")
    parser.add_argument("--data", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(yaml.safe_dump(summarize(Path(args.data)), sort_keys=False))


if __name__ == "__main__":
    main()
