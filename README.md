# Mushroom Instance Segmentation and Visual Phenotyping Using Deep Learning

## Project Overview

This project develops and evaluates a deep-learning-based instance
segmentation pipeline for mushroom images from the M18K dataset.

The primary objective is to detect individual mushroom instances,
classify them into the dataset's two annotated categories (BB and WB),
and generate pixel-level segmentation masks using YOLO11n-seg.

The project also examines model performance, class imbalance,
segmentation quality, and the limitations of visual phenotyping
from RGB images.

## Dataset

Dataset: M18K Mushroom Dataset
Source: https://github.com/abdollahzakeri/m18k

Dataset subset used: Growth Monitoring
Images: 2,121
Annotated images: 2,057
Images without annotations: 64
Total annotated instances: 112,641

Annotation categories:
- BB: 111,655 instances
- WB: 986 instances

The 64 images without annotations were excluded from supervised
segmentation training.

The dataset includes polygon annotations, which were converted
to YOLO segmentation format.

Note: The observed class distribution is highly imbalanced.
The category mapping and class frequencies should be checked
against the exact downloaded dataset version before interpreting
the class-specific results.

## Data Preparation

- Audited image and annotation files.
- Checked polygon validity and normalized coordinates.
- Removed an extra duplicate label file from processing.
- Converted COCO polygon annotations to YOLO segmentation labels.
- Remapped category IDs to YOLO class IDs.
- Validated all 2,057 label files.

Final split:
- Training: 1,402 images
- Validation: 303 images
- Testing: 352 images

A provisional perceptual-similarity grouping approach using
pHash was used to distribute images across the splits.

Important limitation: These groups are not verified cultivation
scene identities. Therefore, the split should not be described
as a confirmed scene-independent evaluation.

## Model and Training

Model: YOLO11n-seg
Framework: Ultralytics
Pretrained weights: YOLO11n-seg
Image size: 640 × 640
Batch size: 8
Maximum epochs: 50
Early stopping patience: 15
Optimizer: AdamW (automatically selected by Ultralytics)
Random seed: 42
Hardware: NVIDIA Tesla T4 GPU
Best checkpoint: best.pt

Training stopped after 36 epochs through early stopping.
The best checkpoint was selected at epoch 21.

## Test Results

### Overall performance

| Task | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| Bounding box | 0.923 | 0.898 | 0.949 | 0.832 |
| Instance mask | 0.912 | 0.877 | 0.922 | 0.541 |

### Class-specific test performance

| Class | Task | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|
| BB | Box | 0.846 | 0.850 | 0.911 | 0.700 |
| BB | Mask | 0.842 | 0.824 | 0.881 | 0.437 |
| WB | Box | 0.999 | 0.946 | 0.986 | 0.964 |
| WB | Mask | 0.983 | 0.930 | 0.962 | 0.644 |

The WB results are based on only 186 test instances and should
be interpreted cautiously. The strong class imbalance limits
the reliability of comparisons between categories.

## Interpretation

The model achieved an overall mask mAP50 of 0.922 on the
held-out test split. However, mask mAP50-95 was 0.541,
indicating that precise mask localization across stricter
overlap thresholds remains more challenging.

The results support the feasibility of applying instance
segmentation to mushroom images. They do not establish
temporal growth tracking, mushroom yield prediction, or
biological growth rates.

## Project Outputs

The final_results directory contains:

- final_metrics_summary.csv
- figures/
  - Training and validation results
  - Confusion matrices
  - Precision-recall and F1 curves
  - Ground-truth and prediction comparisons

The training run directory contains model checkpoints
and additional evaluation outputs.

## Limitations

1. Strong class imbalance between BB and WB.
2. The perceptual-similarity groups are provisional and do not
   establish independent cultivation-scene separation.
3. Evaluation uses one YOLO11n-seg baseline configuration.
4. The current experiment does not perform temporal tracking
   or yield prediction.
5. Visual segmentation quality depends on the original
   annotation quality and image conditions.
6. The results require further validation on independently
   collected mushroom images.

## Dataset Reference

Zakeri, A., Fawakherji, M., Kang, J., Koirala, B., Balan, V.,
Zhu, W., Benhaddou, D., & Merchant, F. A. (2025).
M18K: A Multi-Purpose Real-World Dataset for Mushroom Detection,
3D Pose Estimation, and Growth Monitoring.
Computers, 14(5), 199.

https://doi.org/10.3390/computers14050199

## Acknowledgment

The M18K dataset was developed by its original authors.
Please cite the original dataset paper when using the dataset.

This repository documents an independent experimental
implementation and evaluation; it is not the official M18K
benchmark.
