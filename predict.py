#!/usr/bin/env python3
"""ARPFlow inference.

Predicts the post-preservation (POST) alveolar ridge morphology from a
pre-operative (PRE) CBCT-derived binary mask.

The script only needs a PRE volume. When the matching POST volume is present it
is copied next to the prediction as ``gt.nii.gz`` so that ``evaluate.py`` can
score the case.

Example
-------
    python predict.py \
        --input  ./dataset/internal_test \
        --checkpoint ./checkpoints/optimized_flow_sampler_loss.pth \
        --output ./outputs/ARPFlow/internal \
        --steps 10

Each case directory is expected to contain one file whose name includes ``PRE``
(e.g. ``PRE_0.nii.gz``); the matching POST file is found by replacing ``PRE``
with ``POST`` in the file name.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from tqdm import tqdm

import data_preprocess
from ARPFlow.models import UNetModel
from ARPFlow.solver import ARPGrowSolver, ModelWrapper
from Loss import keep_largest_cluster

# The released checkpoint was trained on 192^3 volumes that are zero-padded to
# 192 x 256 x 256 before entering the network (the two in-plane axes get 32
# voxels of padding on each side).
# The velocity network is a 2-D UNet that treats the depth axis as the channel
# axis, so a volume is passed as (B, D, H, W) and the in-plane axes are padded.
VOLUME_SHAPE = (192, 192, 192)
PADDED_SHAPE = (192, 256, 256)      # (channels, height, width) after padding
PAD = (32, 32, 32, 32)              # left/right/top/bottom padding of (H, W)


class VelocityWrapper(ModelWrapper):
    """Adapt ``UNetModel(x, t, y)`` to the ``ModelWrapper`` call signature."""

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
        return self.model(x=x, t=t, **extras)


def build_model(device: torch.device, num_channels: int = 192,
                num_res_blocks: int = 2) -> UNetModel:
    """Instantiate the velocity network used by the released checkpoint."""
    model = UNetModel(
        list(PADDED_SHAPE),
        num_channels=num_channels,
        num_res_blocks=num_res_blocks,
        num_classes=1,
        class_cond=True,
    )
    return model.to(device)


def _load_state_dict(path: str, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:                      # torch < 2.0
        return torch.load(path, map_location=device)


def smooth_volume(volume: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing followed by a 0.5 threshold.

    Mirrors the post-processing used for the reported results. ``vtk`` is used
    when available; ``scipy`` gives an equivalent isotropic Gaussian otherwise.
    """
    if sigma <= 0:
        return volume
    from scipy.ndimage import gaussian_filter
    smoothed = gaussian_filter(volume.astype(np.float32), sigma=sigma)
    return (smoothed >= 0.5).astype(np.float32)


@torch.no_grad()
def predict_volume(model: UNetModel, volume: np.ndarray, device: torch.device,
                   steps: int = 10, lamb: float = 2.5,
                   largest_cluster: bool = False,
                   smooth_sigma: float = 1.0) -> np.ndarray:
    """Run the growth-simulated solver on one volume.

    Args:
        model: velocity network in eval mode.
        volume: binary mask of shape ``(192, 192, 192)``.
        device: torch device.
        steps: number of solver steps (10 in the paper).
        lamb: acceleration parameter of the growth schedule.
        largest_cluster: keep only the largest connected component.
        smooth_sigma: Gaussian sigma applied before the final threshold.

    Returns:
        Binary prediction with the same shape as ``volume``.
    """
    if steps < 2:
        raise ValueError("--steps must be >= 2")

    x = torch.from_numpy(volume.astype(np.float32))[None]
    x = F.pad(x, PAD, mode="constant", value=0).to(device)
    x = (x >= 0.5).float()

    step_size = 1.0 / (steps - 1)
    time_grid = torch.linspace(0, 1, steps, device=device)
    solver = ARPGrowSolver(VelocityWrapper(model))
    y = torch.zeros(x.shape[0], device=device).long()

    states = solver.sample(
        x_init=x,
        step_size=step_size,
        method="midpoint",
        time_grid=time_grid,
        return_intermediates=True,
        lamb=lamb,
        y=y,
    )
    out = (states[-1] >= 0.5).float()
    # Undo the in-plane padding: 32 voxels on each side of a 256-wide axis.
    out = out[:, :, PAD[2]:PADDED_SHAPE[1] - PAD[3],
              PAD[0]:PADDED_SHAPE[2] - PAD[1]][0].cpu().numpy()

    if largest_cluster:
        out[0] = keep_largest_cluster(torch.from_numpy(out[0])).numpy()

    return smooth_volume(out, smooth_sigma)


def find_pair(case_dir: str):
    """Return ``(pre_path, post_path_or_None)`` for one case directory."""
    pre_path = post_path = None
    for name in data_preprocess.get_file_names(case_dir, "nii.gz"):
        base = os.path.basename(name)
        if "PRE" in base:
            pre_path = name
        elif "POST" in base:
            post_path = name
    if pre_path is None:
        # Fall back to the POST-derived name convention used by the dataset.
        for name in data_preprocess.get_file_names(case_dir, "nii.gz"):
            pre_path = name.replace("POST", "PRE")
            post_path = name
            break
    return pre_path, post_path


def dice_score(pred: np.ndarray, target: np.ndarray, eps: float = 1e-8) -> float:
    """Binary Dice coefficient."""
    inter = float(np.sum((pred > 0.5) & (target > 0.5)))
    denom = float(np.sum(pred > 0.5) + np.sum(target > 0.5))
    return (2.0 * inter + eps) / (denom + eps)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ARPFlow inference: PRE mask -> predicted POST mask.")
    parser.add_argument("--input", required=True,
                        help="Directory of case folders, or a single case folder.")
    parser.add_argument("--checkpoint", default="./checkpoints/optimized_flow_sampler_loss.pth",
                        help="Path to the trained ARPFlow weights.")
    parser.add_argument("--output", default="./outputs/ARPFlow",
                        help="Directory where predictions are written.")
    parser.add_argument("--steps", type=int, default=10,
                        help="Number of solver steps (paper: 10).")
    parser.add_argument("--lamb", type=float, default=2.5,
                        help="Acceleration parameter of the growth schedule.")
    parser.add_argument("--num-channels", type=int, default=192,
                        help="Width of the UNet backbone.")
    parser.add_argument("--num-res-blocks", type=int, default=2,
                        help="Residual blocks per resolution level.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smooth", type=float, default=1.0,
                        help="Gaussian sigma applied before the final threshold "
                             "(0 disables smoothing).")
    parser.add_argument("--largest-cluster", action="store_true",
                        help="Keep only the largest connected component.")
    parser.add_argument("--no-save-gt", dest="save_gt", action="store_false",
                        help="Do not copy the ground-truth POST volume next to the prediction.")
    args = parser.parse_args()

    device = torch.device(args.device)
    model = build_model(device, args.num_channels, args.num_res_blocks)
    state_dict = _load_state_dict(args.checkpoint, device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[ARPFlow] loaded {args.checkpoint} ({n_params:.1f}M parameters) on {device}")

    # Resolve the list of cases.
    if any(os.path.isdir(os.path.join(args.input, d)) for d in os.listdir(args.input)):
        cases = sorted(d for d in os.listdir(args.input)
                       if os.path.isdir(os.path.join(args.input, d)))
        case_dirs = [os.path.join(args.input, c) for c in cases]
    else:
        cases = [os.path.basename(os.path.normpath(args.input))]
        case_dirs = [args.input]

    os.makedirs(args.output, exist_ok=True)
    scores = []

    for case, case_dir in tqdm(list(zip(cases, case_dirs)), desc="ARPFlow inference"):
        pre_path, post_path = find_pair(case_dir)
        if pre_path is None or not os.path.isfile(pre_path):
            print(f"[skip] {case}: no PRE volume found")
            continue

        pre_image = sitk.ReadImage(pre_path)
        volume = sitk.GetArrayFromImage(pre_image).astype(np.float32)
        if volume.shape != VOLUME_SHAPE:
            raise ValueError(
                f"{case}: expected a {VOLUME_SHAPE} volume, got {volume.shape}. "
                "Run the preprocessing described in README.md first.")

        pred = predict_volume(
            model, volume, device,
            steps=args.steps, lamb=args.lamb,
            largest_cluster=args.largest_cluster,
            smooth_sigma=args.smooth,
        )

        out_dir = os.path.join(args.output, case)
        os.makedirs(out_dir, exist_ok=True)

        pred_image = sitk.GetImageFromArray(pred.astype(np.float32))
        pred_image.CopyInformation(pre_image)
        sitk.WriteImage(pred_image, os.path.join(out_dir, "pred.nii.gz"))

        if args.save_gt and post_path and os.path.isfile(post_path):
            gt_image = sitk.ReadImage(post_path)
            gt = (sitk.GetArrayFromImage(gt_image) >= 0.5).astype(np.float32)
            gt_out = sitk.GetImageFromArray(gt)
            gt_out.CopyInformation(gt_image)
            sitk.WriteImage(gt_out, os.path.join(out_dir, "gt.nii.gz"))
            d = dice_score(pred, gt)
            scores.append(d)
            tqdm.write(f"[ARPFlow] {case}: Dice = {d:.4f}")

    if scores:
        print(f"[ARPFlow] mean Dice over {len(scores)} cases: {np.mean(scores):.4f}")
    print(f"[ARPFlow] predictions written to {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()
