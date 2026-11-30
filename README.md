# ARPFlow: Natural Growth-Simulated Flow Matching for Alveolar Ridge Remodeling

Official implementation of the paper: **“ARPFlow: Natural Growth-Simulated Flow Matching Supporting Precise Post-preservation Alveolar Ridge Morphology Remodeling.”**

> [!NOTE]
> This repository accompanies the manuscript under review. The released code
> reproduces the results reported in the paper; a camera-ready release with the
> finalized scripts will follow acceptance.

---

## 🌟 Overview

ARPFlow is a physiology-inspired generative framework designed to predict the 3D
healed morphology of the alveolar ridge six months after tooth extraction. By
simulating natural growth and resorption dynamics, it provides a "real-time"
clinical decision-making tool to determine whether additional bone grafting is
necessary before the actual surgery.

<p align="center">
  <img src="fig/fig2.png" width="90%" alt="Clinical workflow contrast">
  <br>
  <em>Clinical workflow: conventional assessment versus pre-operative prediction with ARPFlow.</em>
</p>

### Key Contributions

* **Natural Growth-Simulated Sampler (NGS):** a nonlinear sampler that mimics the
  physiological healing process of extraction sockets to eliminate "socket underfilling".
* **Physiology-inspired Self-correcting Solver (PSS):** an integral solver that applies
  anatomical constraints at each step to repair irregular fissures.
* **3D Geometry-aware Loss (3DGL):** a specialized loss that mitigates abnormal surface
  protrusions and provides fine-grained morphological control.

## 🦷 Performance Comparison

Qualitative comparison of ARPFlow against state-of-the-art generative models across
various clinical cases.

<p align="center">
  <img src="fig/fig5.png" width="90%" alt="Qualitative comparison">
  <br>
  <em>Predictions of ARPFlow and competing methods on representative cases.</em>
</p>

## Method

ARPFlow casts ridge remodeling as a continuous-time flow between the pre-operative
and post-operative shapes:

| Component | Role |
|---|---|
| **NGS** | Builds the training trajectory with a distance-transform-driven, accelerated-then-decelerated schedule, so intermediate states follow the physiological filling of the extraction socket instead of a straight line. |
| **PSS** | Integrates the predicted velocity field and applies anatomical constraints at every step to close fissures and suppress isolated fragments. |
| **3DGL** | Combines voxel-wise flow matching with finite-difference gradient alignment and extrema alignment. |

## Repository Structure

```
ARP/
├── ARPFlow/
│   ├── models/            # UNet / DiT velocity backbones
│   ├── sampler.py         # NGS path sampler and distance-map utilities
│   ├── solver.py          # ODE solvers, including the self-correcting solver
│   └── utils.py           # seeding, model summaries
├── Loss.py                # flow matching + geometry-aware losses
├── config.py              # run configuration
├── data_preprocess.py     # NIfTI I/O, resampling and cropping helpers
├── data_set.py            # dataset, class balancing, train/val split
├── train.py               # training entry point
├── predict.py             # inference entry point
├── evaluate.py            # Dice / ASD / HD95 / surface metrics
├── requirements.txt
└── fig/                   # figures used in the paper
```

## Installation

Python 3.8+ and a CUDA-capable GPU are recommended.

```bash
git clone https://github.com/Haitao-Lee/ARP.git
cd ARP
conda create -n arpflow python=3.8 -y
conda activate arpflow
pip install -r requirements.txt
```

`torchdiffeq`, `cc3d`, `monai` and `scikit-learn` are imported at module level by the
solver and loss code, so they are required rather than optional.

## Data Preparation

The code operates on **binary bone masks**, not on raw CBCT intensities. Every case
is a folder containing one pre-operative and one post-operative volume whose names
contain `PRE` and `POST` respectively:

```
dataset/
└── internal/
    ├── case_0001/
    │   ├── PRE_0.nii.gz
    │   └── POST_0.nii.gz
    └── case_0002/
        ├── PRE_0.nii.gz
        └── POST_0.nii.gz
```

Volumes must be resampled to **0.2 mm isotropic** and cropped or padded to
**192 × 192 × 192** (see `data_preprocess.py`). Predictions are produced on the same
grid, so any deviation is rejected by `predict.py` with an explicit error.

Two plain-text files drive the scripts, with one case directory per line:

* `internal_dir_list.txt` — the internal cohort; `data_set.py` derives the
  train / validation / test split from it.
* `external_dir_list.txt` — the held-out cohorts used for external validation.

An optional `all_dir_list.txt` can list every case for bookkeeping.

The clinical dataset cannot be released. To train on your own data, follow the same
layout and list format.

## Training

```bash
python train.py
```

The training script reads `internal_dir_list.txt` and builds three disjoint sets:

| split | cases | definition |
|---|---|---|
| test | 59 | every fifth case (indices 0, 5, 10, …), held out |
| validation | 46 | every fifth case of the remainder, used for model selection |
| training | 186 | the rest |

The cohorts listed in `external_dir_list.txt` are never read during training and are
reserved for external validation. Loading the module prints the three counts so the
split can be verified at a glance.

Training balances the three difficulty classes by duplication and fits the velocity
network with a flow-matching objective:

```
L = ||v_theta - v*||^2 + 1e-2 * ( sum_d ||Δ_d v_theta - Δ_d v*||^2 + 5e-2 * L_ext )
```

where `v*` is the target velocity produced by the NGS sampler, `Δ_d` is a first-order
finite difference along axis `d`, and `L_ext` compares the local maximum and minimum
of the prediction and the target over true 3 × 3 × 3 neighbourhoods. Checkpoints are
written to `./checkpoints` (configurable via `--save_model`), the run log to
`./ARPFlow.log`, and loss curves to `./loss/`.

Training was performed on 2 × RTX 3090 with a batch size of 1 and mixed precision
(`torch.autocast`, bfloat16).

## Inference

```bash
python predict.py \
    --input      ./dataset/internal_test \
    --checkpoint ./checkpoints/optimized_flow_sampler_loss.pth \
    --output     ./outputs/ARPFlow/internal \
    --steps 10
```

For every case the script writes `pred.nii.gz` and, when the ground-truth POST volume
is available, `gt.nii.gz`. Use `--smooth 0` to disable the final Gaussian smoothing,
or `--largest-cluster` to keep only the largest connected component.

## Evaluation

```bash
python evaluate.py --root ./outputs/ARPFlow/internal --csv results/internal.csv
```

Reported metrics: Dice, Precision, Recall, mIoU, ASD, HD95, maximum surface distance
and mean squared surface distance. Surface distances are computed on 6-connected
surface voxels in millimetres using the spacing stored in the NIfTI header.

## 📝 Citation

If you find this research or code useful, please cite our work:

```bibtex
@article{li2025arpflow,
  title   = {ARPFlow: Natural Growth-Simulated Flow Matching Supporting Precise
             Post-preservation Alveolar Ridge Morphology Remodeling},
  author  = {Li, Haitao and Yu, Xinbo and Shan, Yixin and Xu, Jiangchang and
             Tu, Puxun and Wang, Feng and Wu, Yiqun and Chen, Xiaojun},
  journal = {IEEE Transactions on Image Processing},
  year    = {2026}
}
```

## Acknowledgements

The solver and sampler modules are adapted from
[facebookresearch/flow_matching](https://github.com/facebookresearch/flow_matching).
The 3D UNet and DiT backbones follow
[openai/guided-diffusion](https://github.com/openai/guided-diffusion) and
[facebookresearch/DiT](https://github.com/facebookresearch/DiT).

## License

Released under the [MIT License](LICENSE).
