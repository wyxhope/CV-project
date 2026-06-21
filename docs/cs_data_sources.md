# CS/CS2 Head Data Sources

This project keeps real-game data collection offline and educational: use self-recorded videos, public datasets, or models whose licenses allow classroom use. Do not connect the pipeline to game input control.

## Local Recordings

Recommended path for the final project:

1. Record local bot matches, demo playback, or your own gameplay as `.mp4`.
2. Extract frames with `scripts/collect_video_frames.py`.
3. Annotate `head` boxes in CVAT, Label Studio, or Roboflow Annotate.
4. Export YOLOv8 format to `data/cs_head/yolo/`.
5. Train with `scripts/train_yolo_dataset.py`.

This gives the cleanest provenance and avoids licensing ambiguity.

## Public Roboflow Universe Datasets

The downloader script supports these presets:

| Preset | Source | Notes |
| --- | --- | --- |
| `csgo-head` | https://universe.roboflow.com/csgo-head-detection/head-datasets | 2,390 open-source head images; Roboflow page lists one class named `person`, but the images are intended for head detection. |
| `cs2-multiclass` | https://universe.roboflow.com/yolo-69dsa/cs2-xs9b3-dumd4 | 4,566 images with `CT`, `CT_HEAD`, `T`, `T_HEAD` classes plus an online model. |
| `cs2-head` | https://universe.roboflow.com/main-kdbmm/counter-strike-2-head-detection | 1,125 head/player images. |
| `csgo-body-head` | https://universe.roboflow.com/yiming-su-vwk5q/csgo-body-and-head-detection | 345 images with `body` and `head` classes. |
| `cs2-body-head` | https://universe.roboflow.com/cs2-vheg0/counter-strike-2-e99tf-hijqj | 5,350 images with CS2 body/head class variants. |

Roboflow exports normally require an API key:

```bash
export ROBOFLOW_API_KEY=...
python scripts/download_roboflow_dataset.py --preset cs2-multiclass --output-dir data/external/cs2_multiclass
```

If a preset version changes on Roboflow, open the dataset page in a browser, check the dataset version, and pass explicit values:

```bash
python scripts/download_roboflow_dataset.py \
  --workspace yolo-69dsa \
  --project cs2-xs9b3-dumd4 \
  --version 1 \
  --output-dir data/external/cs2_multiclass
```

Then filter to head-only labels:

```bash
python scripts/filter_yolo_classes.py \
  --data data/external/cs2_multiclass/data.yaml \
  --output-dir data/cs_head/yolo \
  --include-name HEAD
```
