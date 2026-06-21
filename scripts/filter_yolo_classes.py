#!/usr/bin/env python
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _names_to_list(names) -> list[str]:
    if isinstance(names, dict):
        return [str(names[key]) for key in sorted(names, key=lambda value: int(value))]
    if isinstance(names, list):
        return [str(item) for item in names]
    raise ValueError("data.yaml must contain names as a list or dict.")


def _resolve_dataset_root(data_yaml: Path, data: dict) -> Path:
    if data.get("path"):
        path = Path(data["path"])
        return path if path.is_absolute() else (data_yaml.parent / path).resolve()
    return data_yaml.parent.resolve()


def _split_path(data_yaml: Path, data: dict, key: str) -> Path | None:
    value = data.get(key)
    if value is None:
        return None
    root = _resolve_dataset_root(data_yaml, data)
    path = Path(value)
    if path.is_absolute():
        return path

    candidate = (root / path).resolve()
    if candidate.exists():
        return candidate

    # Some Roboflow exports write ../train/images while placing train/ next
    # to data.yaml. Recover that common layout without editing source files.
    cleaned_parts = [part for part in path.parts if part not in {".", ".."}]
    fallback = data_yaml.parent.joinpath(*cleaned_parts).resolve()
    return fallback if fallback.exists() else candidate


def _label_path_for_image(image_path: Path) -> Path:
    parts = list(image_path.parts)
    if "images" in parts:
        idx = parts.index("images")
        parts[idx] = "labels"
        return Path(*parts).with_suffix(".txt")
    return image_path.parent.parent / "labels" / image_path.parent.name / f"{image_path.stem}.txt"


def _selected_class_ids(names: list[str], class_ids: str | None, include_names: list[str]) -> list[int]:
    if class_ids:
        return [int(item.strip()) for item in class_ids.split(",") if item.strip()]
    needles = [item.lower() for item in include_names]
    selected = [idx for idx, name in enumerate(names) if any(needle in name.lower() for needle in needles)]
    if not selected:
        raise SystemExit(
            f"No classes matched {include_names}. Available classes: {dict(enumerate(names))}. "
            "Pass --class-ids explicitly if needed."
        )
    return selected


def _iter_images(path: Path) -> list[Path]:
    if path.is_file():
        return [line for line in (Path(item.strip()) for item in path.read_text().splitlines()) if line.suffix.lower() in IMAGE_EXTENSIONS]
    return [item for item in sorted(path.rglob("*")) if item.suffix.lower() in IMAGE_EXTENSIONS]


def _link_or_copy(source: Path, target: Path) -> None:
    try:
        target.hardlink_to(source)
    except OSError:
        shutil.copy2(source, target)


def filter_dataset(
    data_yaml: Path,
    output_dir: Path,
    class_ids_arg: str | None,
    include_names: list[str],
    output_name: str,
    keep_empty: bool,
    overwrite: bool,
) -> None:
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    names = _names_to_list(data["names"])
    selected = _selected_class_ids(names, class_ids_arg, include_names)
    selected_set = set(selected)
    if output_dir.exists() and overwrite:
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    split_map = {"train": "train", "val": "val", "valid": "val", "test": "test"}
    counts: dict[str, dict[str, int]] = {}
    for source_key, output_split in split_map.items():
        image_root = _split_path(data_yaml, data, source_key)
        if image_root is None or not image_root.exists():
            continue
        images = _iter_images(image_root)
        out_images = output_dir / "images" / output_split
        out_labels = output_dir / "labels" / output_split
        out_images.mkdir(parents=True, exist_ok=True)
        out_labels.mkdir(parents=True, exist_ok=True)
        copied = labeled = boxes = 0
        for image_path in images:
            label_path = _label_path_for_image(image_path)
            new_lines: list[str] = []
            if label_path.exists():
                for raw in label_path.read_text(encoding="utf-8").splitlines():
                    fields = raw.strip().split()
                    if len(fields) < 5:
                        continue
                    cls_id = int(float(fields[0]))
                    if cls_id not in selected_set:
                        continue
                    # Merge all selected head classes into one class named "head".
                    new_lines.append("0 " + " ".join(fields[1:5]))
            if not new_lines and not keep_empty:
                continue
            _link_or_copy(image_path, out_images / image_path.name)
            (out_labels / f"{image_path.stem}.txt").write_text(
                "\n".join(new_lines) + ("\n" if new_lines else ""),
                encoding="utf-8",
            )
            copied += 1
            boxes += len(new_lines)
            labeled += int(bool(new_lines))
        counts[output_split] = {"images": copied, "labeled_images": labeled, "boxes": boxes}

    train_count = counts.get("train", {}).get("images", 0)
    val_count = counts.get("val", {}).get("images", 0)
    test_count = counts.get("test", {}).get("images", 0)
    if train_count == 0:
        raise SystemExit(
            "No training images were exported. Check source data.yaml paths and selected class ids."
        )
    if val_count == 0 and test_count == 0:
        raise SystemExit(
            "No validation or test images were exported. A validation split is required for training."
        )

    output_yaml = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/val" if val_count else "images/test",
        "names": {0: output_name},
    }
    if test_count:
        output_yaml["test"] = "images/test"
    (output_dir / "data.yaml").write_text(yaml.safe_dump(output_yaml, sort_keys=False), encoding="utf-8")
    (output_dir / "class_filter.yaml").write_text(
        yaml.safe_dump(
            {
                "source": str(data_yaml),
                "source_names": dict(enumerate(names)),
                "selected_class_ids": selected,
                "selected_class_names": [names[idx] for idx in selected],
                "counts": counts,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    print(f"Selected classes: {[(idx, names[idx]) for idx in selected]}")
    print(yaml.safe_dump(counts, sort_keys=False).strip())
    print(f"Filtered dataset: {output_dir / 'data.yaml'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Filter a YOLO dataset down to head boxes and merge them into one class.")
    parser.add_argument("--data", required=True, help="Source data.yaml.")
    parser.add_argument("--output-dir", default="data/cs_head/yolo")
    parser.add_argument("--class-ids", help="Comma-separated source class ids. Example: 1,3 for CT_HEAD,T_HEAD.")
    parser.add_argument("--include-name", action="append", default=["head"], help="Class-name substring to keep if --class-ids is omitted.")
    parser.add_argument("--output-name", default="head")
    parser.add_argument("--keep-empty", action="store_true", help="Keep images with no selected labels as negatives.")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing filtered output directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    filter_dataset(
        data_yaml=Path(args.data),
        output_dir=Path(args.output_dir),
        class_ids_arg=args.class_ids,
        include_names=args.include_name,
        output_name=args.output_name,
        keep_empty=args.keep_empty,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
