# driving-perception-validation

[![Powered by Kedro](https://img.shields.io/badge/powered_by-kedro-ffc900?logo=kedro)](https://kedro.org)

## Overview

An end-to-end computer vision project for developing and evaluating object detection models on driving-scene images using the BDD100K dataset.
The project uses Kedro to build reproducible pipelines, YOLOv8 for object detection, and MLflow for experiment tracking and model management.

## Objectives

- Prepare and validate driving-scene image annotations.
- Build reproducible data preparation and model training pipelines.
- Train a YOLOv8 object detection baseline.
- Track experiments and model versions using MLflow.
- Evaluate detection performance using standard object detection metrics.
- Investigate performance across driving conditions and object categories.

## Dataset

BDD100K (Berkeley DeepDrive), The project uses the BDD100K object detection dataset with approximately 80,000 images and 9 object categories. Driving scenes with different environmental and lighting conditions.

Dataset preparation includes annotation conversion from JSON to YOLO format, data-quality checks, and train/validation/test leakage aware splitting.

Note: Dataset files are not committed to this repository.

## Baseline Model — YOLOv8n and validation results

Model: YOLOv8n retrained

Precision: 0.552

Recall: 0.390

mAP@50: 0.398

mAP@50–95: 0.214

#### Initial observations:

- mAP@50 improved from approximately 0.268 in the first epoch to 0.398 in the final epoch.
- Training and validation losses decreased during training.
- Model was not overfitting.
- Recall was lower than precision, indicating that missed detections require further investigation.
- The model continued to improve towards the final epoch.

## How to install dependencies

Declare any dependencies in `requirements.txt` for `pip` installation.

To install them, run:

```
pip install -r requirements.txt
```

## How to run your Kedro pipeline

You can run your Kedro project with:

```
kedro run
```

## How to test your Kedro project

Have a look at the file `tests/test_run.py` for instructions on how to write your tests. You can run your tests as follows:

```
pytest
```

You can configure the coverage threshold in your project's `pyproject.toml` file under the `[tool.coverage.report]` section.


