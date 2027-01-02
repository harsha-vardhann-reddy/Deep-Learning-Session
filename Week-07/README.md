# Week 07 — Baseline Detector Evaluation

This folder contains the Week 07 Deep Learning with Accelerated Computing (DLAC) lab notebook and accompanying presentation deck evaluating a baseline **YOLOv8n** object detector on a COCO `val2017` traffic-scene subset.

## Contents

| File | Description |
| :--- | :--- |
| [Week_7_DLAC.ipynb](./Week_7_DLAC.ipynb) | End-to-end standalone baseline evaluation notebook: dataset split audit, `yolov8n.pt` inference, IoU (`0.50`) matching, confidence threshold sweep (`0.10`–`0.70`), missed vs. detected bounding-box area analysis, and metric/plot export. |
| [DLAC_Week7_Baseline_Detector.pptx](./DLAC_Week7_Baseline_Detector.pptx) | 10-slide presentation summarizing the evaluation setup, per-class performance, precision-recall trade-offs across confidence thresholds, small-object miss analysis (median area: `153 px²` missed vs. `1,229 px²` detected), and next steps. |

## Key Highlights

- **Dataset:** 10-image traffic subset from COCO `val2017`.
- **Model:** Pretrained `yolov8n.pt` baseline detector.
- **Evaluation:** IoU threshold `0.50` across confidence thresholds `[0.10, 0.25, 0.40, 0.55, 0.70]`.

## Lab Navigation

- **Notebook:** [Week_7_DLAC.ipynb](./Week_7_DLAC.ipynb)
- **Slides:** [DLAC_Week7_Baseline_Detector.pptx](./DLAC_Week7_Baseline_Detector.pptx)
- **Course Index:** [Back to repository README](../README.md)
