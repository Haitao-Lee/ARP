#!/usr/bin/env python3
"""Evaluation metrics for ARPFlow.

Computes the metrics reported in the paper:

    Dice, Recall, Precision, mIoU                       (unitless, higher is better)
    MSE_surface, ASD, HD95_surface, Max_surface_distance (mm, lower is better)

Surface distances are measured on surface voxels (6-connectivity) in physical
units, using the voxel spacing stored in the NIfTI header.

The expected layout is the one produced by ``predict.py``:

    <root>/<case>/pred.nii.gz
    <root>/<case>/gt.nii.gz

Example
-------
    python evaluate.py --root ./outputs/ARPFlow/internal --csv per_case.csv
"""

from __future__ import annotations

import argparse
import os

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

METRIC_ORDER = ["Dice", "Precision", "Recall", "mIoU",
                "ASD", "HD95_surface", "Max_surface_distance", "MSE_surface"]
PERCENT_METRICS = {"Dice", "Precision", "Recall", "mIoU"}


def _surface(mask: np.ndarray) -> np.ndarray:
    """Surface voxels of a binary mask using 6-connectivity."""
    padded = np.pad(mask, pad_width=1, mode="constant", constant_values=0)
    center = padded[1:-1, 1:-1, 1:-1]
    neighbours = (
        padded[:-2, 1:-1, 1:-1] + padded[2:, 1:-1, 1:-1]
        + padded[1:-1, :-2, 1:-1] + padded[1:-1, 2:, 1:-1]
        + padded[1:-1, 1:-1, :-2] + padded[1:-1, 1:-1, 2:]
    )
    return ((center == 1) & (neighbours < 6)).astype(np.uint8)


def compute_metrics(pred_path: str, gt_path: str) -> dict:
    """Compute all metrics for one prediction / ground-truth pair."""
    gt_img = nib.load(gt_path)
    pred_img = nib.load(pred_path)
    gt = gt_img.get_fdata().astype(np.uint8)
    pred = pred_img.get_fdata().astype(np.uint8)

    try:
        spacing = np.abs(gt_img.header.get_zooms()[:3])
    except Exception:
        spacing = np.array([1.0, 1.0, 1.0])

    n_pred = int(pred.sum())
    n_gt = int(gt.sum())
    inter = int(np.sum(pred * gt))

    dice = recall = precision = miou = 0.0
    if n_pred + n_gt > 0:
        dice = 2.0 * inter / (n_pred + n_gt + 1e-8)
        recall = inter / (n_gt + 1e-8)
        precision = inter / (n_pred + 1e-8)
        miou = inter / (n_pred + n_gt - inter + 1e-8)

    empty = {"Dice": float(dice), "Recall": float(recall),
             "Precision": float(precision), "mIoU": float(miou),
             "MSE_surface": 0.0, "ASD": 0.0,
             "HD95_surface": 0.0, "Max_surface_distance": 0.0}
    if n_pred == 0 or n_gt == 0:
        return empty

    pred_pts = np.argwhere(_surface(pred))
    gt_pts = np.argwhere(_surface(gt))
    if len(pred_pts) == 0 or len(gt_pts) == 0:
        pred_pts = np.argwhere(pred > 0)
        gt_pts = np.argwhere(gt > 0)
        if len(pred_pts) == 0 or len(gt_pts) == 0:
            return empty

    pred_mm = pred_pts * spacing
    gt_mm = gt_pts * spacing
    tree_pred = cKDTree(pred_mm)
    tree_gt = cKDTree(gt_mm)
    d_pred_to_gt, _ = tree_gt.query(pred_mm)
    d_gt_to_pred, _ = tree_pred.query(gt_mm)
    dist = np.concatenate([d_pred_to_gt, d_gt_to_pred])

    return {
        "Dice": float(dice),
        "Recall": float(recall),
        "Precision": float(precision),
        "mIoU": float(miou),
        "MSE_surface": float(np.mean(dist ** 2)),
        "ASD": float(np.mean(dist)),
        "HD95_surface": float(np.percentile(dist, 95)),
        "Max_surface_distance": float(np.max(dist)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score ARPFlow predictions.")
    parser.add_argument("--root", required=True,
                        help="Directory containing <case>/pred.nii.gz and <case>/gt.nii.gz.")
    parser.add_argument("--csv", default="",
                        help="Optional path for the per-case CSV file.")
    parser.add_argument("--split", default="",
                        help="Optional split name written into the summary.")
    args = parser.parse_args()

    cases = sorted(d for d in os.listdir(args.root)
                   if os.path.isdir(os.path.join(args.root, d)))
    rows = {}
    for case in cases:
        pred = os.path.join(args.root, case, "pred.nii.gz")
        gt = os.path.join(args.root, case, "gt.nii.gz")
        if not (os.path.isfile(pred) and os.path.isfile(gt)):
            continue
        rows[case] = compute_metrics(pred, gt)

    if not rows:
        raise SystemExit(f"No <case>/pred.nii.gz + gt.nii.gz pairs found under {args.root}")

    df = pd.DataFrame(rows).T[METRIC_ORDER]
    df.index.name = "case"
    if args.csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
        df.to_csv(args.csv)

    header = "| Metric | Mean | Std | Unit |"
    lines = [header, "|---|---|---|---|"]
    for key in METRIC_ORDER:
        values = df[key].astype(float).values
        scale = 100.0 if key in PERCENT_METRICS else 1.0
        unit = "%" if key in PERCENT_METRICS else "mm" if key != "MSE_surface" else "mm^2"
        digits = 2 if key in PERCENT_METRICS else 3
        lines.append(f"| {key} | {values.mean() * scale:.{digits}f} | "
                     f"{values.std() * scale:.{digits}f} | {unit} |")

    title = f"# ARPFlow evaluation — {args.split or os.path.basename(os.path.normpath(args.root))}"
    print(f"\n{title} (n={len(df)})\n")
    print("\n".join(lines))
    print()


if __name__ == "__main__":
    main()
