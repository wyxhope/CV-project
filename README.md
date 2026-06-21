# Real-Time CS2 Head Detection and Multi-Object Tracking

This project implements an offline computer-vision pipeline for detecting and
tracking player heads in Counter-Strike 2 / Counter-Strike: Global Offensive
gameplay videos.

The same fine-tuned YOLOv8n detector can be paired with three trackers:

- **DeepSORT**: Kalman motion estimation plus MobileNet appearance embeddings;
- **ByteTrack**: fast two-stage association of high- and low-confidence boxes;
- **BoT-SORT**: ByteTrack-style association, camera-motion compensation, and ReID.

The project is intended for coursework, offline video analysis, and computer
vision research. It does not control the game or interact with online matches.

## Repository Layout

```text
configs/                         Detector and tracker configuration
data/external/                   Downloaded datasets (ignored by Git)
data/cs_head/yolo/               Head-only YOLO dataset (ignored by Git)
data/raw/                        Gameplay videos (ignored by Git)
models/                          Detector, DeepSORT, and ReID weights
outputs/comparison/              Rendered videos, JSONL predictions, summaries
reports/evaluation/              Metrics, plots, and comparison tables
scripts/run_pipeline.py          Shared inference entry point
scripts/evaluate.py              Detector, ground-truth, and proxy evaluation
scripts/train_yolo_dataset.py    Detector training
src/fps_tracker/                 Pipeline implementation
```

Large data, models, and generated videos remain under
`/root/autodl-tmp/CV-project` on the AutoDL data disk.

## Environment

The current environment was tested with Python 3.12, PyTorch 2.9.1, CUDA 12.8,
Ultralytics 8.4.71, OpenCV, and `deep-sort-realtime`.

```bash
cd /root/autodl-tmp/CV-project
PIP_CACHE_DIR="$PWD/.cache/pip" pip install -r requirements.txt
```

Download all reusable weights into `models/`:

```bash
python scripts/download_models.py \
  --models-dir models \
  --yolo-model yolov8n.pt \
  --botsort-reid-model yolo11n-cls.pt
```

This also copies the installed DeepSORT MobileNet embedder into `models/`.

## Dataset Reproduction

### Download the public CS2 dataset

Obtain a private API key from `https://app.roboflow.com/settings/api` and set it
only in the current shell:

```bash
export ROBOFLOW_API_KEY='YOUR_PRIVATE_API_KEY'
python scripts/download_roboflow_dataset.py \
  --preset cs2-multiclass \
  --output-dir data/external/cs2_multiclass \
  --overwrite
```

Merge `CT_HEAD` and `T_HEAD` into one `head` class:

```bash
python scripts/filter_yolo_classes.py \
  --data data/external/cs2_multiclass/data.yaml \
  --output-dir data/cs_head/yolo \
  --include-name HEAD \
  --overwrite

python scripts/summarize_yolo_dataset.py \
  --data data/cs_head/yolo/data.yaml
```

The reproduced dataset contains:

| Split | Images | Head boxes |
| --- | ---: | ---: |
| Train | 7,364 | 10,949 |
| Validation | 829 | 1,212 |
| Test | 130 | 197 |

### Build a dataset from local videos

```bash
python scripts/collect_video_frames.py \
  --inputs data/raw \
  --output-dir data/cs_head/raw_frames \
  --manifest data/cs_head/frame_manifest.jsonl \
  --sample-fps 2 \
  --max-frames 1500
```

After annotating `head` rectangles in Label Studio, convert the export:

```bash
python scripts/labelstudio_to_yolo.py \
  --input data/cs_head/labelstudio_export.json \
  --images-dir data/cs_head/raw_frames \
  --output-dir data/cs_head/yolo \
  --label-name head
```

## Train the Detector

```bash
python scripts/train_yolo_dataset.py \
  --data data/cs_head/yolo/data.yaml \
  --base-model models/yolov8n.pt \
  --project models/cs_head \
  --name yolov8n_cs_head \
  --epochs 40 \
  --imgsz 960 \
  --batch 8 \
  --device 0
```

The best checkpoint is written to:

```text
models/cs_head/yolov8n_cs_head/weights/best.pt
```

## Evaluate the Detector

The unified evaluator uses the `detector` subcommand for the independent test
split:

```bash
python scripts/evaluate.py detector \
  --model models/cs_head/yolov8n_cs_head/weights/best.pt \
  --data data/cs_head/yolo/data.yaml \
  --split test \
  --imgsz 960 \
  --batch 8 \
  --device 0 \
  --output-dir reports/evaluation/cs_head_test
```

Current test-set results in `reports/evaluation/cs_head_test/metrics.json`:

| Metric | Value |
| --- | ---: |
| Precision | 0.9728 |
| Recall | 0.9391 |
| mAP@0.5 | 0.9554 |
| mAP@0.5:0.95 | 0.6230 |
| YOLO inference time | 1.69 ms/image |

PR/F1 curves, confusion matrices, and prediction examples are stored in the
same directory.

## Run the Three Trackers

All methods use the same detector configuration and input frames. The detector
threshold is `0.10`, allowing ByteTrack and BoT-SORT to use low-confidence boxes
during second-stage association. DeepSORT applies its own `0.25` threshold.

The following commands reproduce the current 300-frame comparison clip,
starting at source frame 4070:

### DeepSORT

```bash
python scripts/run_pipeline.py \
  --config configs/cs_head.yaml \
  --input data/raw/csgo_gameplay.mp4 \
  --tracker deepsort \
  --start-frame 4070 \
  --max-frames 300 \
  --output outputs/comparison/csgo_deepsort.mp4 \
  --predictions outputs/comparison/csgo_deepsort.jsonl \
  --summary outputs/comparison/csgo_deepsort_summary.json
```

### ByteTrack

```bash
python scripts/run_pipeline.py \
  --config configs/cs_head.yaml \
  --input data/raw/csgo_gameplay.mp4 \
  --tracker bytetrack \
  --start-frame 4070 \
  --max-frames 300 \
  --output outputs/comparison/csgo_bytetrack.mp4 \
  --predictions outputs/comparison/csgo_bytetrack.jsonl \
  --summary outputs/comparison/csgo_bytetrack_summary.json
```

### BoT-SORT

```bash
python scripts/run_pipeline.py \
  --config configs/cs_head.yaml \
  --input data/raw/csgo_gameplay.mp4 \
  --tracker botsort \
  --start-frame 4070 \
  --max-frames 300 \
  --output outputs/comparison/csgo_botsort.mp4 \
  --predictions outputs/comparison/csgo_botsort.jsonl \
  --summary outputs/comparison/csgo_botsort_summary.json
```

Remove `--start-frame` and `--max-frames` to process the entire video. Each run
produces an overlay MP4, frame-level JSONL predictions, and a runtime summary.

The pipeline does not contain an additional reticle Kalman filter. The reticle
uses the center of the selected tracked head box. Each tracker still retains its
own motion model as part of its standard association algorithm.

## Compare Trackers Without Video Ground Truth

YOLO detections can be used as **pseudo labels**, but not as true ground truth,
because all three trackers consume those same detections. This comparison can
measure:

- how many YOLO boxes survive tracker confirmation;
- agreement IoU between tracks and detections;
- observed track length, gaps, and single-frame tracks;
- trajectory jitter/acceleration;
- tracker latency and wall-clock FPS.

It cannot measure detector false positives/negatives, real ID switches, MOTA,
or IDF1 accuracy.

Run the proxy comparison:

```bash
python scripts/evaluate.py proxy \
  --predictions deepsort=outputs/comparison/csgo_deepsort.jsonl \
  --predictions bytetrack=outputs/comparison/csgo_bytetrack.jsonl \
  --predictions botsort=outputs/comparison/csgo_botsort.jsonl \
  --summaries deepsort=outputs/comparison/csgo_deepsort_summary.json \
  --summaries bytetrack=outputs/comparison/csgo_bytetrack_summary.json \
  --summaries botsort=outputs/comparison/csgo_botsort_summary.json \
  --output reports/evaluation/tracker_proxy_comparison.json \
  --iou 0.5
```

The command also creates `tracker_proxy_comparison.csv`.

Current proxy results on the 300-frame clip:

| Tracker | Pseudo F1 | Mean observed track | Gaps | Tracker latency | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| DeepSORT | 0.5714 | 4.11 frames | 8 | 10.20 ms | 18.30 |
| ByteTrack | 0.4462 | 7.00 frames | 1 | 0.40 ms | 21.42 |
| BoT-SORT | 0.4942 | 5.33 frames | 2 | 34.65 ms | 13.10 |

These values describe behavior relative to YOLO, not real accuracy. For
example, ByteTrack is clearly fastest in this clip, but the table alone cannot
prove that its identities are more correct.

## Formal Tracking Evaluation

For defensible tracking accuracy, annotate a continuous 300-500 frame clip.
Every physical head must keep the same ID across frames:

```json
{
  "frames": [
    {
      "frame_index": 4070,
      "objects": [
        {"id": 1, "bbox": [100, 80, 140, 125], "visible": true}
      ]
    }
  ]
}
```

Evaluate each tracker separately:

```bash
python scripts/evaluate.py ground-truth \
  --annotations data/cs_head/tracking_annotations.json \
  --predictions outputs/comparison/csgo_deepsort.jsonl \
  --output reports/evaluation/deepsort_ground_truth.json \
  --iou 0.5
```

Repeat with the ByteTrack and BoT-SORT prediction files. The evaluator reports
detection AP50, tracking precision/recall, matches, ID switches, MOTA, IDF1,
and runtime. Prediction frames outside the annotation file are ignored by
default.

## Evaluation Guidance

Use the evaluation layers for different claims:

1. YOLO test split: detector accuracy (`mAP`, precision, recall).
2. Unannotated video proxy: speed, detection retention, continuity, and jitter.
3. Continuous annotated clip: actual MOTA, IDF1, and ID-switch comparison.

Do not call YOLO-per-frame detections ground truth. They are a useful shared
baseline and debugging reference, but they contain the same detector errors as
the tracker inputs.

## Git and Generated Artifacts

Datasets, gameplay videos, model weights, generated predictions, and rendered
videos are ignored by Git. Source code, configuration, documentation, and
compact evaluation results under `reports/evaluation/` remain trackable.
