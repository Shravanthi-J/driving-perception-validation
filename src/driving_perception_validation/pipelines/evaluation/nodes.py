"""
This is a boilerplate pipeline 'evaluation'
generated using Kedro 1.7.0
"""

"""Nodes for the evaluation pipeline: validation metrics sliced by driving condition.

For each value of each condition column (time of day, weather, scene) the node
builds a list of the matching validation images, points a small dataset yaml at
it, and lets Ultralytics score the champion on just those images. This avoids
writing our own mAP code. The "all" row scores the whole split the same way, so
it should match the val_map50_95 logged during training.
"""
import logging
import re
from pathlib import Path
from typing import Any

import pandas as pd

from driving_perception_validation.pipelines.inference.nodes import _load_model

logger = logging.getLogger(__name__)


def _clean(text: Any) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_")


def _write_yaml(yaml_path: Path, list_file: Path, yolo_root: Path, names: dict[int, str]) -> None:
    lines = [f"path: {yolo_root}", f"train: {list_file}", f"val: {list_file}", f"test: {list_file}", "names:"]
    lines += [f"  {i}: {n}" for i, n in names.items()]
    yaml_path.write_text("\n".join(lines) + "\n")


def sliced_evaluation(images_manifest: pd.DataFrame, inf_params: dict[str, Any],
                      train_params: dict[str, Any], params: dict[str, Any]) -> pd.DataFrame:
    """Score the champion on each condition slice of one split."""
    device = train_params["device"]
    model, imgsz, version = _load_model(inf_params, train_params)

    split = params["split"]
    imgs = images_manifest[images_manifest["split"] == split]
    yolo_root = Path(inf_params["yolo_dir"]).resolve()
    img_root = yolo_root / "images" / split

    out = Path(params["slice_dir"]).resolve()
    out.mkdir(parents=True, exist_ok=True)

    def score(group: pd.DataFrame, attribute: str, value: str) -> dict[str, Any]:
        base = f"{_clean(attribute)}__{_clean(value)}"
        list_file = out / f"{base}.txt"
        list_file.write_text("\n".join(str(img_root / n) for n in group.name) + "\n")
        yaml_path = out / f"{base}.yaml"
        _write_yaml(yaml_path, list_file, yolo_root, model.names)
        res = model.val(
            data=str(yaml_path), imgsz=imgsz, batch=train_params["batch"], device=device,
            plots=False, verbose=False, project=str(out / "val_runs"), name=base, exist_ok=True,
        )
        return {
            "attribute": attribute, "value": value,
            "images": len(group), "boxes": int(group.n_boxes.sum()),
            "map50_95": float(res.box.map), "map50": float(res.box.map50),
            "precision": float(res.box.mp), "recall": float(res.box.mr),
            "model_version": version,
        }

    rows = [score(imgs, "all", "all")]
    for col in params["slice_columns"]:
        for value, group in imgs.groupby(col):
            if len(group) < params["min_images"]:
                logger.warning("Skipping %s=%s: only %d images", col, value, len(group))
                rows.append({"attribute": col, "value": value, "images": len(group),
                             "boxes": int(group.n_boxes.sum()), "model_version": version})
                continue
            rows.append(score(group, col, value))
            logger.info("Scored %s=%s (%d images)", col, value, len(group))

    return pd.DataFrame(rows)
