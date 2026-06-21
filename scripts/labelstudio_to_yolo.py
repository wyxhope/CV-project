#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from urllib.parse import unquote, urlparse

import yaml


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _image_name_from_task(task: dict) -> str:
    data = task.get("data", {})
    raw = data.get("image") or data.get("img") or data.get("file_upload") or ""
    parsed = urlparse(str(raw))
    candidate = unquote(Path(parsed.path).name if parsed.path else str(raw))
    if "-" in candidate and data.get("file_upload"):
        # Label Studio often prefixes uploaded files with an internal id.
        suffix = candidate.split("-", 1)[1]
        if Path(suffix).suffix.lower() in IMAGE_EXTENSIONS:
            return suffix
    return candidate


def _iter_results(task: dict) -> list[dict]:
    annotations = task.get("annotations") or task.get("completions") or []
    if not annotations:
        return []
    results: list[dict] = []
    for annotation in annotations:
        if annotation.get("was_cancelled"):
            continue
        results.extend(annotation.get("result", []))
    return results


def _find_image(images_dir: Path, image_name: str) -> Path | None:
    direct = images_dir / image_name
    if direct.exists():
        return direct
    matches = list(images_dir.rglob(image_name))
    return matches[0] if matches else None


def convert(
    export_json: Path,
    images_dir: Path,
    output_dir: Path,
    label_name: str,
    val_fraction: float,
    keep_empty: bool,
) -> None:
    tasks = json.loads(export_json.read_text(encoding="utf-8"))
    if not isinstance(tasks, list):
        raise SystemExit("Label Studio export must be a JSON list.")

    output_dir.mkdir(parents=True, exist_ok=True)
    for split in ["train", "val"]:
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    exported = labeled = boxes = missing = 0
    for idx, task in enumerate(tasks):
        image_name = _image_name_from_task(task)
        image_path = _find_image(images_dir, image_name)
        if image_path is None:
            missing += 1
            continue

        lines: list[str] = []
        for result in _iter_results(task):
            value = result.get("value", {})
            labels = value.get("rectanglelabels") or value.get("labels") or []
            if label_name and labels and label_name.lower() not in {str(label).lower() for label in labels}:
                continue
            if not {"x", "y", "width", "height"} <= set(value):
                continue
            x = float(value["x"]) / 100.0
            y = float(value["y"]) / 100.0
            w = float(value["width"]) / 100.0
            h = float(value["height"]) / 100.0
            cx = x + w * 0.5
            cy = y + h * 0.5
            lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        if not lines and not keep_empty:
            continue

        split = "val" if val_fraction > 0 and (idx % round(1.0 / val_fraction) == 0) else "train"
        shutil.copy2(image_path, output_dir / "images" / split / image_path.name)
        (output_dir / "labels" / split / f"{image_path.stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""),
            encoding="utf-8",
        )
        exported += 1
        labeled += int(bool(lines))
        boxes += len(lines)

    data_yaml = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {0: label_name or "head"},
    }
    (output_dir / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    print(f"Exported images: {exported}")
    print(f"Labeled images: {labeled}")
    print(f"Boxes: {boxes}")
    print(f"Missing images: {missing}")
    print(f"YOLO data config: {output_dir / 'data.yaml'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert Label Studio rectangle annotations to a YOLO head dataset.")
    parser.add_argument("--input", required=True, help="Label Studio JSON export.")
    parser.add_argument("--images-dir", required=True, help="Directory containing the extracted frame images.")
    parser.add_argument("--output-dir", default="data/cs_head/yolo")
    parser.add_argument("--label-name", default="head")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--keep-empty", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    convert(
        export_json=Path(args.input),
        images_dir=Path(args.images_dir),
        output_dir=Path(args.output_dir),
        label_name=args.label_name,
        val_fraction=max(0.0, min(0.9, args.val_fraction)),
        keep_empty=args.keep_empty,
    )


if __name__ == "__main__":
    main()
