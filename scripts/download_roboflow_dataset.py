#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import shutil
import zipfile
from pathlib import Path

import requests


PRESETS = {
    "csgo-head": {
        "workspace": "csgo-head-detection",
        "project": "head-datasets",
        "version": 2,
        "note": "2.39k head images; class may be named person on Roboflow.",
    },
    "cs2-head": {
        "workspace": "main-kdbmm",
        "project": "counter-strike-2-head-detection",
        "version": 1,
        "note": "CS2 head/player dataset.",
    },
    "cs2-multiclass": {
        "workspace": "yolo-69dsa",
        "project": "cs2-xs9b3-dumd4",
        "version": 1,
        "note": "CT, CT_HEAD, T, T_HEAD classes.",
    },
    "csgo-body-head": {
        "workspace": "yiming-su-vwk5q",
        "project": "csgo-body-and-head-detection",
        "version": 2,
        "note": "Small CSGO dataset with body and head classes.",
    },
    "cs2-body-head": {
        "workspace": "cs2-vheg0",
        "project": "counter-strike-2-e99tf-hijqj",
        "version": 1,
        "note": "CS2 body/head variants such as CTBody, CTHead, TBody, THead.",
    },
}


def _resolve_args(args: argparse.Namespace) -> tuple[str, str, int]:
    if args.preset:
        preset = PRESETS[args.preset]
        return preset["workspace"], preset["project"], int(preset["version"])
    if not args.workspace or not args.project or args.version is None:
        raise SystemExit("Provide --preset or all of --workspace --project --version.")
    return args.workspace, args.project, int(args.version)


def download_dataset(
    workspace: str,
    project: str,
    version: int,
    output_dir: Path,
    api_key: str,
    fmt: str,
    overwrite: bool,
) -> None:
    output_dir = output_dir.resolve()
    if output_dir.exists() and overwrite:
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    archive = output_dir.with_suffix(".zip")

    api_url = f"https://api.roboflow.com/{workspace}/{project}/{version}/{fmt}"
    response = requests.get(api_url, params={"api_key": api_key}, timeout=60)
    if response.status_code != 200:
        raise SystemExit(
            f"Roboflow export request failed with HTTP {response.status_code}: "
            f"{response.text[:500]}"
        )

    try:
        export_payload = response.json()
    except requests.JSONDecodeError as exc:
        raise SystemExit(
            "Roboflow API returned a non-JSON response. Check the workspace, project, "
            "version, format, and API key."
        ) from exc

    download_url = (export_payload.get("export") or {}).get("link")
    if not download_url:
        available = (export_payload.get("version") or {}).get("exports", [])
        raise SystemExit(
            "Roboflow did not return export.link. "
            f"Available exports: {available or 'none'}. "
            "Open the Universe dataset page and generate/download this dataset version first."
        )

    download_response = requests.get(download_url, timeout=180, stream=True)
    if download_response.status_code != 200:
        raise SystemExit(
            f"Roboflow ZIP download failed with HTTP {download_response.status_code}: "
            f"{download_response.text[:500]}"
        )
    with archive.open("wb") as handle:
        for chunk in download_response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                handle.write(chunk)
    if not zipfile.is_zipfile(archive):
        content_type = download_response.headers.get("content-type", "unknown")
        archive.unlink(missing_ok=True)
        raise SystemExit(
            "Roboflow returned a non-ZIP download "
            f"(content-type: {content_type}). The signed export link may have expired."
        )
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(output_dir)
    archive.unlink(missing_ok=True)

    metadata = {
        "workspace": workspace,
        "project": project,
        "version": version,
        "format": fmt,
        "api_url": api_url,
    }
    (output_dir / "source_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Downloaded Roboflow dataset to {output_dir}")
    data_yaml = output_dir / "data.yaml"
    if data_yaml.exists():
        print(f"YOLO data config: {data_yaml}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download an open Roboflow Universe dataset into the project data disk.")
    parser.add_argument("--preset", choices=sorted(PRESETS), help="Known CS/CS2 dataset preset.")
    parser.add_argument("--workspace")
    parser.add_argument("--project")
    parser.add_argument("--version", type=int)
    parser.add_argument("--format", default="yolov8")
    parser.add_argument("--output-dir", default="data/external/roboflow_dataset")
    parser.add_argument("--api-key", default=os.environ.get("ROBOFLOW_API_KEY"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--list-presets", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list_presets:
        print(json.dumps(PRESETS, indent=2))
        return
    if not args.api_key:
        raise SystemExit("Set ROBOFLOW_API_KEY or pass --api-key.")
    workspace, project, version = _resolve_args(args)
    download_dataset(
        workspace=workspace,
        project=project,
        version=version,
        output_dir=Path(args.output_dir),
        api_key=args.api_key,
        fmt=args.format,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
