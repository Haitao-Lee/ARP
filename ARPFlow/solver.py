# adapted from https://github.com/facebookresearch/flow_matching

from abc import ABC
from collections.abc import Callable, Sequence
import os
import torch
import nibabel as nib
from torch import Tensor, nn
from torchdiffeq import odeint
from typing import Optional, Union, Sequence, Callable, Any, Tuple
import torch.nn.functional as F
import SimpleITK as sitk
import scipy.ndimage as nd
from typing import Optional, Any, Union, Sequence
import numpy as np
import cc3d
from monai.transforms import KeepLargestConnectedComponent



def gaussian_3d_kernel(sigma, device):
    """Create a 3D Gaussian kernel for smoothing."""
    size = int(2 * round(3 * sigma) + 1)
    ax = torch.arange(size, device=device) - size // 2
    xx, yy, zz = torch.meshgrid(ax, ax, ax, indexing='ij')
    kernel = torch.exp(-(xx**2 + yy**2 + zz**2) / (2 * sigma * sigma))
    kernel = kernel / kernel.sum()
    return kernel.view(1, 1, size, size, size)


def selective_gaussian_smooth(mask, planes, delta=2.0, sigma=1.5):
    """
    Smooth the 3D mask surface while keeping the cut planes sharp.

    Args:
        mask: (D,H,W) float tensor in {0,1}
        planes: list of dicts from detect_outer_cut_planes()
        delta: distance range near the cutting planes to stay sharp
        sigma: Gaussian smoothing sigma

    Returns:
        out_mask: selectively smoothed mask
    """

    device = mask.device
    coords = mask.nonzero(as_tuple=False).float()   # (N,3)

    # -------------------------
    # 1. Compute no-smooth mask (area near cut planes)
    # -------------------------
    no_smooth = torch.zeros_like(mask, dtype=torch.bool)

    for p in planes:
        n = p['normal']      # (3,)
        d = p['d']           # scalar

        # plane distance: n·x + d
        dist = coords @ n + d
        close = (dist.abs() < delta)

        if close.any():
            xyz = coords[close].long().T
            no_smooth[tuple(xyz)] = True

    # -------------------------
    # 2. Apply Gaussian 3D smoothing to the whole mask
    # -------------------------
    kernel = gaussian_3d_kernel(sigma, device)
    padded = mask.unsqueeze(0).unsqueeze(0)  # (1,1,D,H,W)

    smooth_f = F.conv3d(
        padded,
        kernel,
        padding=kernel.shape[-1] // 2
    ).squeeze()

    smooth_bin = (smooth_f > 0.5).float()

    # -------------------------
    # 3. Combine sharp region & smooth region
    # -------------------------
    out = mask.clone()
    out[~no_smooth] = smooth_bin[~no_smooth]  # apply smoothing only outside cutting plane region

    return out



def gaussian_kernel_3d(kernel_size=5, sigma=1.0, device='cuda'):
    """Create 3D Gaussian kernel for conv3d (no CPU ops)."""
    k = kernel_size // 2
    ax = torch.arange(-k, k+1, device=device).float()

    xx, yy, zz = torch.meshgrid(ax, ax, ax, indexing='ij')
    kernel = torch.exp(-(xx**2 + yy**2 + zz**2) / (2 * sigma**2))
    kernel = kernel / kernel.sum()
    return kernel


def gaussian_blur_3d(x, kernel_size=5, sigma=1.0):
    """Pure CUDA 3D Gaussian blur using conv3d."""
    device = x.device
    kernel = gaussian_kernel_3d(kernel_size, sigma, device)  # (k,k,k)
    kernel = kernel.unsqueeze(0).unsqueeze(0)  # shape (1,1,k,k,k)

    # padding = same, keep shape unchanged
    padding = kernel_size // 2
    x_blur = F.conv3d(x, kernel, padding=padding)
    return x_blur


def extract_flat_boundary(points, k=64, curvature_thresh=0.05):
    """
    Keep only flat parts of a boundary point cloud and remove curved regions.

    Inputs:
        points: (N,3) float tensor of boundary points
        k: number of KNN neighbors
        curvature_thresh: curvature threshold for flatness detection

    Outputs:
        flat_points: (M,3) flat-region points
        flat_mask: (N,) bool tensor, True = flat point
    """

    N = points.shape[0]
    device = points.device

    # --- Step 1: Compute pairwise distances and KNN ---
    # dist: (N, N)
    dist = torch.cdist(points, points)

    # KNN indices (N, k)
    knn_idx = dist.topk(k=k, largest=False).indices

    # --- Step 2: Local PCA curvature estimation ---
    curvature = torch.zeros(N, device=device)

    for i in range(N):
        # KNN neighborhood: (k, 3)
        neigh = points[knn_idx[i]]

        # Center the neighborhood
        mean = neigh.mean(dim=0, keepdim=True)
        X = neigh - mean

        # Covariance matrix (3x3)
        cov = (X.T @ X) / k

        # SVD eigenvalues (λ1 ≥ λ2 ≥ λ3)
        _, S, _ = torch.linalg.svd(cov)
        λ1, λ2, λ3 = S

        # Curvature = λ3 / (λ1 + λ2 + λ3)
        curvature[i] = λ3 / (λ1 + λ2 + λ3 + 1e-6)

    # --- Step 3: Keep points with curvature < threshold ---
    flat_mask = curvature < curvature_thresh

    flat_points = points[flat_mask]

    return flat_points, flat_mask


def compute_point_normals(points, k=32):
    """
    Compute normal vector for each point in a point cloud using local PCA.
    Inputs:
        points: (N,3) float tensor
        k: number of neighbors
    Returns:
        normals: (N,3) float tensor, each row is normal vector
    """
    N = points.shape[0]
    device = points.device
    normals = torch.zeros((N,3), device=device)

    # pairwise distance
    dist = torch.cdist(points, points)
    knn_idx = dist.topk(k=k, largest=False).indices  # (N,k)

    for i in range(N):
        neigh = points[knn_idx[i]]             # (k,3)
        mean = neigh.mean(dim=0, keepdim=True)
        X = neigh - mean
        _, S, Vh = torch.linalg.svd(X, full_matrices=False)
        normals[i] = Vh[-1]                   # smallest singular vector

    return normals



def save_boundary_as_nii(boundary_tensor, shape, filename):
    """
    Save boundary voxel coordinates as a NIfTI mask.

    Args:
        boundary_tensor (torch.Tensor): (n,3) coordinates of boundary voxels
        shape (tuple): shape of the volume (D,H,W)
        filename (str): output file path
    """
    # Create empty volume
    vol = torch.zeros(shape, dtype=torch.uint8)

    # Set boundary voxels to 1
    if boundary_tensor.numel() > 0:
        coords = boundary_tensor.long().T  # shape (3, n)
        vol[coords[0], coords[1], coords[2]] = 1

    # Convert to numpy
    vol_np = vol.cpu().numpy()

    # Create NIfTI image
    img = nib.Nifti1Image(vol_np, affine=np.eye(4))
    nib.save(img, filename)
    
    
def save_mask_as_nii(mask_tensor, filename):
    """
    Save a 3D mask tensor as NIfTI file.
    """

    while mask_tensor.dim() > 3:
        mask_tensor = mask_tensor.squeeze(0)

    vol_np = mask_tensor.cpu().numpy().astype(np.uint8)
    img = nib.Nifti1Image(vol_np, affine=np.eye(4))
    nib.save(img, filename)


def extract_boundary_voxels(mask: torch.Tensor):
    """
    Extract boundary voxels from a 3D mask using neighbor difference.
    
    Args:
        mask: (D,H,W) or (1,D,H,W) or (1,1,D,H,W) tensor, dtype=torch.bool or torch.uint8
    Returns:
        boundary_mask: same shape as input mask, True for boundary voxels
    """
    orig_shape = mask.shape
    device = mask.device

    # Ensure shape -> (N,C,D,H,W)
    if mask.dim() == 3:
        mask = mask.unsqueeze(0).unsqueeze(0)
    elif mask.dim() == 4:
        mask = mask.unsqueeze(0)
    elif mask.dim() == 5:
        pass
    else:
        raise ValueError("mask must be 3D, 4D, or 5D tensor")

    mask = mask.float()

    # Create 3D convolution kernel to count neighbors
    kernel = torch.ones((1,1,3,3,3), device=device)
    kernel[0,0,1,1,1] = 0  # exclude the center voxel
    neighbor_count = F.conv3d(mask, kernel, padding=1)

    # A voxel is on boundary if it has at least one neighbor that is zero
    boundary = (mask > 0) & (neighbor_count < 26)

    # Return in original shape
    boundary = boundary.squeeze()
    assert boundary.shape == orig_shape
    return boundary
 

def gradient(
    output: Tensor,
    x: Tensor,
    grad_outputs: Optional[Tensor] = None,
    create_graph: bool = False,
) -> Tensor:
    """
    Compute the gradient of the inner product of output and grad_outputs w.r.t :math:`x`.

    Args:
        output (Tensor): [N, D] Output of the function.
        x (Tensor): [N, d_1, d_2, ... ] input
        grad_outputs (Optional[Tensor]): [N, D] Gradient of outputs, if `None`,
            then will use a tensor of ones
        create_graph (bool): If True, graph of the derivative will be constructed, allowing
            to compute higher order derivative products. Defaults to False.
    Returns:
        Tensor: [N, d_1, d_2, ... ]. the gradient w.r.t x.
    """

    if grad_outputs is None:
        grad_outputs = torch.ones_like(output).detach()
    grad = torch.autograd.grad(output, x, grad_outputs=grad_outputs, create_graph=create_graph)[0]
    return grad


class ModelWrapper(ABC, nn.Module):
    """
    This class is used to wrap around another model, adding custom forward pass logic.
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: Tensor, t: Tensor, **extras) -> Tensor:
        r"""
        This method defines how inputs should be passed through the wrapped model.
        Here, we're assuming that the wrapped model takes both :math:`x` and :math:`t` as input,
        along with any additional keyword arguments.

        Optional things to do here:
            - check that t is in the dimensions that the model is expecting.
            - add a custom forward pass logic.
            - call the wrapped model.

        | given x, t
        | returns the model output for input x at time t, with extra information `extra`.

        Args:
            x (Tensor): input data to the model (batch_size, ...).
            t (Tensor): time (batch_size).
            **extras: additional information forwarded to the model, e.g., text condition.

        Returns:
            Tensor: model output.
        """
        return self.model(x=x, t=t, **extras)


class ODESolver:
    """A class to solve ordinary differential equations (ODEs) using a specified velocity model.

    This class utilizes a velocity field model to solve ODEs over a given time grid using numerical ode solvers.

    Args:
        velocity_model (Union[ModelWrapper, Callable]): a velocity field model receiving :math:`(x,t)` and returning :math:`u_t(x)`
    """

    def __init__(self, velocity_model: Union[ModelWrapper, Callable]):
        super().__init__()
        self.velocity_model = velocity_model

    def sample(
        self,
        x_init: Tensor,
        step_size: Optional[float] = None,
        method: str = "euler",
        atol: float = 1e-5,
        rtol: float = 1e-5,
        time_grid: Optional[Tensor] = None,
        return_intermediates: bool = False,
        enable_grad: bool = False,
        **model_extras,
    ) -> Union[Tensor, Sequence[Tensor]]:
        r"""Solve the ODE with the velocity field.

        Example:

        .. code-block:: python

            import torch
            from flow_matching.utils import ModelWrapper
            from flow_matching.solver import ODESolver

            class DummyModel(ModelWrapper):
                def __init__(self):
                    super().__init__(None)

                def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
                    return torch.ones_like(x) * 3.0 * t**2

            velocity_model = DummyModel()
            solver = ODESolver(velocity_model=velocity_model)
            x_init = torch.tensor([0.0, 0.0])
            step_size = 0.001
            time_grid = torch.tensor([0.0, 1.0])

            result = solver.sample(x_init=x_init, step_size=step_size, time_grid=time_grid)

        Args:
            x_init (Tensor): initial conditions (e.g., source samples :math:`X_0 \sim p`). Shape: [batch_size, ...].
            step_size (Optional[float]): The step size. Must be None for adaptive step solvers.
            method (str): A method supported by torchdiffeq. Defaults to "euler". Other commonly used solvers are "dopri5", "midpoint" and "heun3". For a complete list, see torchdiffeq.
            atol (float): Absolute tolerance, used for adaptive step solvers.
            rtol (float): Relative tolerance, used for adaptive step solvers.
            time_grid (Tensor): The process is solved in the interval [min(time_grid, max(time_grid)] and if step_size is None then time discretization is set by the time grid. May specify a descending time_grid to solve in the reverse direction. Defaults to torch.tensor([0.0, 1.0]).
            return_intermediates (bool, optional): If True then return intermediate time steps according to time_grid. Defaults to False.
            enable_grad (bool, optional): Whether to compute gradients during sampling. Defaults to False.
            **model_extras: Additional input for the model.

        Returns:
            Union[Tensor, Sequence[Tensor]]: The last timestep when return_intermediates=False, otherwise all values specified in time_grid.
        """

        if time_grid is None:
            time_grid = torch.tensor([0.0, 1.0], device=x_init.device)
        else:
            time_grid = time_grid.to(x_init.device)

        def ode_func(t, x):
            return self.velocity_model(x=x, t=t, **model_extras)

        ode_opts = {"step_size": step_size} if step_size is not None else {}

        with torch.set_grad_enabled(enable_grad):
            # Approximate ODE solution with numerical ODE solver
            sol = odeint(
                ode_func,
                x_init,
                time_grid,
                method=method,
                options=ode_opts,
                atol=atol,
                rtol=rtol,
            )

        if return_intermediates:
            return sol
        else:
            return sol[-1]

    def compute_likelihood(
        self,
        x_1: Tensor,
        log_p0: Callable[[Tensor], Tensor],
        step_size: Optional[float],
        method: str = "euler",
        atol: float = 1e-5,
        rtol: float = 1e-5,
        time_grid: Optional[Tensor] = None,
        return_intermediates: bool = False,
        exact_divergence: bool = False,
        enable_grad: bool = False,
        **model_extras,
    ) -> Union[Tuple[Tensor, Tensor], Tuple[Sequence[Tensor], Tensor]]:
        r"""Solve for log likelihood given a target sample at :math:`t=0`.

        Works similarly to sample, but solves the ODE in reverse to compute the log-likelihood. The velocity model must be differentiable with respect to x.
        The function assumes log_p0 is the log probability of the source distribution at :math:`t=0`.

        Args:
            x_1 (Tensor): target sample (e.g., samples :math:`X_1 \sim p_1`).
            log_p0 (Callable[[Tensor], Tensor]): Log probability function of the source distribution.
            step_size (Optional[float]): The step size. Must be None for adaptive step solvers.
            method (str): A method supported by torchdiffeq. Defaults to "euler". Other commonly used solvers are "dopri5", "midpoint" and "heun3". For a complete list, see torchdiffeq.
            atol (float): Absolute tolerance, used for adaptive step solvers.
            rtol (float): Relative tolerance, used for adaptive step solvers.
            time_grid (Tensor): If step_size is None then time discretization is set by the time grid. Must start at 1.0 and end at 0.0, otherwise the likelihood computation is not valid. Defaults to torch.tensor([1.0, 0.0]).
            return_intermediates (bool, optional): If True then return intermediate time steps according to time_grid. Otherwise only return the final sample. Defaults to False.
            exact_divergence (bool): Whether to compute the exact divergence or use the Hutchinson estimator.
            enable_grad (bool, optional): Whether to compute gradients during sampling. Defaults to False.
            **model_extras: Additional input for the model.

        Returns:
            Union[Tuple[Tensor, Tensor], Tuple[Sequence[Tensor], Tensor]]: Samples at time_grid and log likelihood values of given x_1.
        """

        if time_grid is None:
            time_grid = torch.tensor([1.0, 0.0], device=x_1.device)
        else:
            time_grid = time_grid.to(x_1.device)

        assert (
            time_grid[0] == 1.0 and time_grid[-1] == 0.0
        ), f"Time grid must start at 1.0 and end at 0.0. Got {time_grid}"

        # Fix the random projection for the Hutchinson divergence estimator
        if not exact_divergence:
            z = (torch.randn_like(x_1).to(x_1.device) < 0) * 2.0 - 1.0

        def ode_func(x, t):
            return self.velocity_model(x=x, t=t, **model_extras)

        def dynamics_func(t, states):
            xt = states[0]
            with torch.set_grad_enabled(True):
                xt.requires_grad_()
                ut = ode_func(xt, t)

                if exact_divergence:
                    # Compute exact divergence
                    div = 0
                    for i in range(ut.flatten(1).shape[1]):
                        div += gradient(ut[:, i], xt, create_graph=True)[:, i]
                else:
                    # Compute Hutchinson divergence estimator E[z^T D_x(ut) z]
                    ut_dot_z = torch.einsum("ij,ij->i", ut.flatten(start_dim=1), z.flatten(start_dim=1))
                    grad_ut_dot_z = gradient(ut_dot_z, xt)
                    div = torch.einsum(
                        "ij,ij->i",
                        grad_ut_dot_z.flatten(start_dim=1),
                        z.flatten(start_dim=1),
                    )

            return ut.detach(), div.detach()

        y_init = (x_1, torch.zeros(x_1.shape[0], device=x_1.device))
        ode_opts = {"step_size": step_size} if step_size is not None else {}

        with torch.set_grad_enabled(enable_grad):
            sol, log_det = odeint(
                dynamics_func,
                y_init,
                time_grid,
                method=method,
                options=ode_opts,
                atol=atol,
                rtol=rtol,
            )

        x_source = sol[-1]
        source_log_p = log_p0(x_source)

        if return_intermediates:
            return sol, source_log_p + log_det[-1]
        else:
            return sol[-1], source_log_p + log_det[-1]

def normalize_1(x: torch.Tensor) -> torch.Tensor:
    """
    Map positive values to [0, 1] and negative values to [-1, 0],
    while preserving zero.
    """
    pos = torch.where(x > 0, x, torch.zeros_like(x))
    neg = torch.where(x < 0, x, torch.zeros_like(x))

    pos_max = pos.max() + 1e-8
    neg_min = neg.abs().max() + 1e-8

    pos_norm = torch.where(pos_max > 0, pos / pos_max, pos)
    neg_norm = torch.where(neg_min > 0, neg / neg_min, neg)

    return pos_norm + neg_norm


class ODEGrowSolver:
    """
    Drop-in ODE solver for 3-D binary-mask flows.
    Internally uses any user-supplied velocity_model.
    """

    def __init__(self, velocity_model: Callable[..., torch.Tensor]):
        super().__init__()
        self.velocity_model = velocity_model

    def sample(
        self,
        x_init: torch.Tensor,
        step_size: Optional[float] = None,
        method: str = "euler",
        atol: float = 1e-5,
        rtol: float = 1e-5,
        time_grid: Optional[torch.Tensor] = None,
        return_intermediates: bool = False,
        enable_grad: bool = False,
        **model_extras: Any,
    ) -> Union[torch.Tensor, Sequence[torch.Tensor]]:
        """
        Integrate the velocity field over the given time grid.

        Args:
            x_init            : Initial state (B, D, H, W).
            step_size, method : Ignored here; kept for signature parity.
            time_grid         : 1-D tensor (N,) defining integration points.
            return_intermediates : If True, return list of intermediate masks.
            enable_grad       : Enable autograd during integration.
            **model_extras    : Extra keyword arguments forwarded to velocity_model.

        Returns:
            Final mask (B, D, H, W) if not return_intermediates,
            else list of masks along time_grid.
        """
        if time_grid is None:
            raise ValueError("time_grid must be provided.")
        time_grid = time_grid.to(x_init.device)

        if x_init is None:
            raise ValueError("Provide x0 via **model_extras.")

        # Integrate
        states = [x_init] if return_intermediates else None
        v_list = []
        x = x_init.clone()
        v_acc = torch.zeros_like(x_init)

        with (torch.set_grad_enabled(enable_grad)):
            for t in time_grid:
                v = self.velocity_model(x=x_init.clone(), t=t, **model_extras)
                v_neg = v.clone()
                v_neg[v_neg>=0] = 0
                v_neg = v_neg*x_init
                v_pos = v.clone()
                v_pos[v_pos<=0] = 0
                v_pos = v_pos*(1-x_init)
                v = v_neg + v_pos
                v_acc = v_acc + v
                v_acc[v_acc < 0.25] = 0
                v_list.append(v.clone())
                x = ((x_init + v_acc) >= 0.5).float() # + torch.stack(v_list).sum(dim=0)*step_size
                # x = (x >= 0.5).float()  # binarize
                if return_intermediates:
                    states.append(x.clone())
        return states if return_intermediates else x


    def compute_likelihood(
        self,
        x_1: Tensor,
        log_p0: Callable[[Tensor], Tensor],
        step_size: Optional[float],
        method: str = "euler",
        atol: float = 1e-5,
        rtol: float = 1e-5,
        time_grid: Optional[Tensor] = None,
        return_intermediates: bool = False,
        exact_divergence: bool = False,
        enable_grad: bool = False,
        **model_extras,
    ) -> Union[Tuple[Tensor, Tensor], Tuple[Sequence[Tensor], Tensor]]:
        r"""Solve for log likelihood given a target sample at :math:`t=0`.

        Works similarly to sample, but solves the ODE in reverse to compute the log-likelihood. The velocity model must be differentiable with respect to x.
        The function assumes log_p0 is the log probability of the source distribution at :math:`t=0`.

        Args:
            x_1 (Tensor): target sample (e.g., samples :math:`X_1 \sim p_1`).
            log_p0 (Callable[[Tensor], Tensor]): Log probability function of the source distribution.
            step_size (Optional[float]): The step size. Must be None for adaptive step solvers.
            method (str): A method supported by torchdiffeq. Defaults to "euler". Other commonly used solvers are "dopri5", "midpoint" and "heun3". For a complete list, see torchdiffeq.
            atol (float): Absolute tolerance, used for adaptive step solvers.
            rtol (float): Relative tolerance, used for adaptive step solvers.
            time_grid (Tensor): If step_size is None then time discretization is set by the time grid. Must start at 1.0 and end at 0.0, otherwise the likelihood computation is not valid. Defaults to torch.tensor([1.0, 0.0]).
            return_intermediates (bool, optional): If True then return intermediate time steps according to time_grid. Otherwise only return the final sample. Defaults to False.
            exact_divergence (bool): Whether to compute the exact divergence or use the Hutchinson estimator.
            enable_grad (bool, optional): Whether to compute gradients during sampling. Defaults to False.
            **model_extras: Additional input for the model.

        Returns:
            Union[Tuple[Tensor, Tensor], Tuple[Sequence[Tensor], Tensor]]: Samples at time_grid and log likelihood values of given x_1.
        """

        if time_grid is None:
            time_grid = torch.tensor([1.0, 0.0], device=x_1.device)
        else:
            time_grid = time_grid.to(x_1.device)

        assert (
            time_grid[0] == 1.0 and time_grid[-1] == 0.0
        ), f"Time grid must start at 1.0 and end at 0.0. Got {time_grid}"

        # Fix the random projection for the Hutchinson divergence estimator
        if not exact_divergence:
            z = (torch.randn_like(x_1).to(x_1.device) < 0) * 2.0 - 1.0

        def ode_func(x, t):
            return self.velocity_model(x=x, t=t, **model_extras)

        def dynamics_func(t, states):
            xt = states[0]
            with torch.set_grad_enabled(True):
                xt.requires_grad_()
                ut = ode_func(xt, t)

                if exact_divergence:
                    # Compute exact divergence
                    div = 0
                    for i in range(ut.flatten(1).shape[1]):
                        div += gradient(ut[:, i], xt, create_graph=True)[:, i]
                else:
                    # Compute Hutchinson divergence estimator E[z^T D_x(ut) z]
                    ut_dot_z = torch.einsum("ij,ij->i", ut.flatten(start_dim=1), z.flatten(start_dim=1))
                    grad_ut_dot_z = gradient(ut_dot_z, xt)
                    div = torch.einsum(
                        "ij,ij->i",
                        grad_ut_dot_z.flatten(start_dim=1),
                        z.flatten(start_dim=1),
                    )

            return ut.detach(), div.detach()

        y_init = (x_1, torch.zeros(x_1.shape[0], device=x_1.device))
        ode_opts = {"step_size": step_size} if step_size is not None else {}

        with torch.set_grad_enabled(enable_grad):
            sol, log_det = odeint(
                dynamics_func,
                y_init,
                time_grid,
                method=method,
                options=ode_opts,
                atol=atol,
                rtol=rtol,
            )

        x_source = sol[-1]
        source_log_p = log_p0(x_source)

        if return_intermediates:
            return sol, source_log_p + log_det[-1]
        else:
            return sol[-1], source_log_p + log_det[-1]
    

class ARPGrowSolver:
    """
    Drop-in ODE solver for 3-D binary-mask flows.
    Internally uses any user-supplied velocity_model.
    """

    def __init__(self, velocity_model: Callable[..., torch.Tensor]):
        super().__init__()
        self.velocity_model = velocity_model
    

    def _ensure_3d(self, mask: torch.Tensor) -> torch.Tensor:
        """
        Ensure input has shape (B, D, H, W). Accepts (D,H,W) or (B,D,H,W).
        """
        if mask.dim() == 3:
            return mask.unsqueeze(0)
        elif mask.dim() == 4:
            return mask
        else:
            raise ValueError("mask must be (D,H,W) or (B,D,H,W)")

    def _extract_boundary(self, mask: torch.Tensor, use_26_conn: bool = True) -> torch.Tensor:
        """
        Extract boundary voxels from a binary volume via erosion.
        Args:
            mask: (B, D, H, W) binary {0,1}
        Returns:
            boundary: (B, D, H, W) binary {0,1}
        """
        # add channel for conv3d: (B,1,D,H,W)
        m = mask.unsqueeze(1).float()
        if use_26_conn:
            # 3x3x3 full-ones kernel: erode removes border if all 27 neighbors are 1
            kernel = torch.ones((1,1,3,3,3), device=mask.device)
            eroded = (F.conv3d(m, kernel, padding=1) == kernel.numel()).float()
        else:
            # 6-connectivity kernel: center + 6 axis-adjacent
            k = torch.zeros((3,3,3), device=mask.device)
            k[1,1,1] = 1
            k[0,1,1] = k[2,1,1] = k[1,0,1] = k[1,2,1] = k[1,1,0] = k[1,1,2] = 1
            kernel = k.view(1,1,3,3,3)
            eroded = (F.conv3d(m, kernel, padding=1) == kernel.sum()).float()
        boundary = (m - eroded).clamp_min(0.0).squeeze(1)  # (B,D,H,W)
        return (boundary > 0)

    def _coords_from_mask(self, mask: torch.Tensor) -> torch.Tensor:
        """
        Convert binary mask (B,D,H,W) to coordinates tensor of shape (N,3) on same device.
        Order: (z,y,x) = (D,H,W).
        """
        # nonzero returns indices per voxel; keep B but we assume B==1
        idx = mask.nonzero(as_tuple=False)  # (N, 4) -> [b,z,y,x]
        if idx.numel() == 0:
            return idx.new_zeros((0,3))
        return idx[:, 1:].to(mask.dtype)  # (N,3) [z,y,x]

    def _subsample_rows(self, coords: torch.Tensor, max_points: int) -> torch.Tensor:
        """
        Randomly subsample rows to at most max_points (if needed).
        """
        n = coords.shape[0]
        if n <= max_points:
            return coords
        perm = torch.randperm(n, device=coords.device)[:max_points]
        return coords.index_select(0, perm)

    def _draw_lines_3d_like(self, 
                            p: torch.Tensor,
                            q: torch.Tensor,
                            shape_dhw: torch.Size) -> torch.Tensor:
        """
        Rasterize multiple 3D straight lines between points p and q using rounded linear samples.
        Args:
            p, q: (N,3) float coords (z,y,x)
            shape_dhw: (D,H,W)
        Returns:
            line_mask: (D,H,W) bool, True on any voxel touched by any line
        """
        device = p.device
        D, H, W = shape_dhw

        # Steps per line: max Chebyshev distance + 1
        delta = (q.float() - p.float()).abs()
        steps = delta.max(dim=1).values.to(torch.int64) + 1  # (N,)
        steps = steps.clamp(min=1, max=max(D,H,W))  # guard

        # Build param t for each line separately (ragged); do chunked loop for memory safety
        line_mask = torch.zeros((D, H, W), dtype=torch.bool, device=device)

        # Process in chunks to avoid huge temporary tensors
        chunk = 2048
        N = p.shape[0]
        for s in range(0, N, chunk):
            e = min(s + chunk, N)
            pp = p[s:e]  # (M,3)
            qq = q[s:e]
            ss = steps[s:e]  # (M,)

            # For each line i, produce Ti samples; make a max-T padded linspace then mask
            max_T = int(ss.max().item())
            # t in [0,1], shape (M, max_T)
            t = torch.linspace(0, 1, steps=max_T, device=device).unsqueeze(0).expand(pp.size(0), -1)
            # mask out samples beyond each line's step count
            valid = torch.arange(max_T, device=device).unsqueeze(0) < ss.unsqueeze(1)  # (M,max_T)

            samples = pp.unsqueeze(1) + (qq.float() - pp.float()).unsqueeze(1) * t.unsqueeze(2)  # (M,max_T,3)
            samples = samples.round().to(torch.int64)

            # clamp to volume bounds
            samples[..., 0] = samples[..., 0].clamp(0, D - 1)
            samples[..., 1] = samples[..., 1].clamp(0, H - 1)
            samples[..., 2] = samples[..., 2].clamp(0, W - 1)

            # apply valid mask
            if valid.any():
                # (K,3) coordinates
                samp = samples[valid]
                line_mask[samp[:, 0], samp[:, 1], samp[:, 2]] = True
        return line_mask

    @torch.no_grad()
    def bridge_gaps_by_nearest_paths(
        self, 
        v: torch.Tensor,
        x: torch.Tensor,
        fill_value: int = 1,
        max_points_v: int = 8000,
        max_points_x: int = 8000,
        use_boundary_only: bool = False,
        keep_original: bool = True,
    ):
        """
        Connect v's foreground to x's foreground by drawing straight paths from each
        chosen foreground point of v to its nearest foreground point in x. Only the
        paths are filled; other areas are untouched.

        Args:
            v, x: (D,H,W) or (B,D,H,W) binary {0,1} tensors on the same CUDA device.
            fill_value: integer to set on the newly created paths.
            max_points_v / max_points_x: upper bound of points used for nearest matching.
            use_boundary_only: if True, use boundary voxels; else use all foreground voxels.
            keep_original: if True, retain original foreground values.

        Returns:
            fused: tensor same shape/device as inputs, with gap-bridging paths filled.
            paths_mask: (B,D,H,W) bool mask of the voxels created as paths (for inspection).
        """
        assert v.device.type == 'cuda' and x.device.type == 'cuda', "Use CUDA tensors."
        v4 = self._ensure_3d(v)
        x4 = self._ensure_3d(x)
        assert v4.shape == x4.shape, "v and x must share the same shape"
        B, D, H, W = v4.shape
        assert B == 1, "This function is optimized for batch size 1."

        v_bin = (v4 > 0)
        x_bin = (x4 > 0)

        # Choose candidate points
        if use_boundary_only:
            v_pts_mask = self._extract_boundary(v_bin)  # (B,D,H,W)
            x_pts_mask = self._extract_boundary(x_bin)
            # fall back if no boundary found (e.g., solid block)
            if not v_pts_mask.any():
                v_pts_mask = v_bin
            if not x_pts_mask.any():
                x_pts_mask = x_bin
        else:
            v_pts_mask = v_bin
            x_pts_mask = x_bin

        # Coordinates (N,3) in float (z,y,x)
        cv = self._coords_from_mask(v_pts_mask)  # on same device
        cx = self._coords_from_mask(x_pts_mask)

        if cv.numel() == 0 or cx.numel() == 0:
            # Nothing to connect
            fused = v_bin | x_bin
            fused = fused.to(v.dtype if keep_original else torch.int64)
            return fused, torch.zeros_like(fused, dtype=torch.bool)

        # Subsample to control complexity
        cv = self._subsample_rows(cv, max_points_v)
        cx = self._subsample_rows(cx, max_points_x)

        # Nearest neighbor via cdist on GPU
        # cv, cx : (Nv,3) float
        # distances: (Nv, Nx), we only need argmin
        # To reduce memory, compute in chunks if needed
        Nv, Nx = cv.shape[0], cx.shape[0]
        idx_min = torch.empty((Nv,), dtype=torch.long, device=cv.device)
        chunk = 8192
        for s in range(0, Nv, chunk):
            e = min(s + chunk, Nv)
            dists = torch.cdist(cv[s:e].float(), cx.float(), p=2)  # (m, Nx)
            idx_min[s:e] = dists.argmin(dim=1)

        pv = cv  # (Nv,3)
        qx = cx.index_select(0, idx_min)  # (Nv,3)

        # Rasterize all lines into a mask
        lines_mask = self._draw_lines_3d_like(pv, qx, (D, H, W))  # (D,H,W) bool
        lines_mask = lines_mask.unsqueeze(0)  # (B,D,H,W)

        # Only fill where it was background in the union (optional: stricter control)
        union = (v_bin | x_bin)
        new_fill_mask = lines_mask & (~union)

        # Compose output
        if keep_original:
            fused = union.clone().to(v.dtype)
            if fill_value != 1:
                # Set only the new path voxels to fill_value, keep originals as-is
                fused = fused.to(torch.int64)
                fused[new_fill_mask] = int(fill_value)
                # Convert back to original dtype if needed
                if v.dtype.is_floating_point:
                    fused = fused.to(v.dtype)
            else:
                fused[new_fill_mask] = 1
        else:
            # Write only the paths (useful if you want the mask of bridges alone)
            fused = torch.zeros_like(union, dtype=v.dtype)
            if fill_value == 1 and fused.dtype.is_floating_point:
                fused[new_fill_mask] = 1.0
            else:
                fused = fused.to(torch.int64)
                fused[new_fill_mask] = int(fill_value)
                if v.dtype.is_floating_point:
                    fused = fused.to(v.dtype)

        return fused, new_fill_mask


    def refine_middle_growing(self, x_t: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """
        Refine a binary mask x_t by first removing (guided by negative v),
        then filling (guided by positive v).

        Args:
            x_t (torch.Tensor): Binary tensor {0,1}, shape (D,H,W) or (B,D,H,W).
            v   (torch.Tensor): Same shape, values in {-1, 0, 1} (guidance map).

        Returns:
            torch.Tensor: Refined binary mask {0,1}.
        """
        # Regions to fill (positive v) and remove (negative v)
        neg_mask = (v <= -0.5)
        neg_mask = neg_mask*x_t

        pos_mask = (v >= 0.5).float()
        pos_mask = pos_mask*(1 - x_t)
        
        # Step 1: Remove guided by negative mask
        refined_remove, _ = self.bridge_gaps_by_nearest_paths(
            neg_mask.float(), 1 - x_t, fill_value=1
        )
        x_after_remove = 1 - refined_remove  # restore binary mask
        
        pos_mask = pos_mask*refined_remove
        # Step 2: Fill guided by positive mask
        refined_fill, _ = self.bridge_gaps_by_nearest_paths(
            pos_mask.float(), x_after_remove, fill_value=1
        )

        return (refined_fill.bool()).float()
    
    def save_nii(self, tensor: torch.Tensor, filepath: str):
        """Save a 3D tensor (D,H,W) or (1,D,H,W) as .nii.gz"""
        if tensor.ndim == 4:
            tensor = tensor[0]  # remove batch dim
        arr = tensor.detach().cpu().numpy().astype("float32")
        img = sitk.GetImageFromArray(arr)
        sitk.WriteImage(img, filepath)
        
        
    
    # def refine_final_res(self, x: torch.Tensor, v_acc: torch.Tensor) -> torch.Tensor:
    #     """
    #     Refine the binary mask by cutting the difference set ``c = a - b``
    #     along the centroid-to-centroid direction.

    #     Args:
    #         x:   soft prediction (B,D,H,W) in [0,1];  ``x>=0.5`` gives set ``a``.
    #         v_acc: accumulated vote (B,D,H,W) in [-1,1];
    #             ``v_acc>= 0.5``  -> set ``b`` (positive vote),
    #             ``v_acc<=-0.5``  -> set ``e`` (negative vote).

    #     Returns:
    #         c_out: refined binary mask (B,D,H,W) in {0,1}.
    #     """
    #     B = x.shape[0]
    #     device = x.device

    #     # hard masks
    #     a = (x >= 0.5)
    #     b = (v_acc >= 0.5)
    #     e = (v_acc <= -0.5)

    #     c_out = torch.zeros_like(a, dtype=torch.bool)

    #     for bi in range(B):
    #         # ---------- 1. difference set ----------
    #         c = a[bi] & (~b[bi])          # voxels in a but not in b

    #         # ---------- 2. centroids ----------
    #         coords_c = c.nonzero(as_tuple=False).float()   # (Nc, 3)
    #         coords_b = b[bi].nonzero(as_tuple=False).float()
    #         if coords_c.numel() == 0 or coords_b.numel() == 0:
    #             continue

    #         centroid_c = coords_c.mean(0)
    #         centroid_b = coords_b.mean(0)

    #         # ---------- 3. cutting direction ----------
    #         d = F.normalize((centroid_b - centroid_c).unsqueeze(0), dim=1, eps=1e-8).squeeze(0)


    #         # ---------- 4. farthest negative-vote point ----------
    #         coords_e = e[bi].nonzero(as_tuple=False).float()
    #         if coords_e.numel() == 0:
    #             continue
    #         max_proj = (coords_e @ d).max()

    #         # ---------- 5. keep difference voxels in front of cutting plane ----------
    #         proj_c = coords_c @ d
    #         keep = proj_c <= max_proj
    #         idx = coords_c[keep].long()
    #         c_out[bi, idx[:, 0], idx[:, 1], idx[:, 2]] = True

    #     return (c_out | b).float()
        
        
    def keep_largest_component(self, mask: torch.Tensor) -> torch.Tensor:
        """
        Fully torch-based (with MONAI transform)
        mask: (B, D, H, W), torch tensor on CUDA, {0,1}
        """
        transform = KeepLargestConnectedComponent(applied_labels=[1], connectivity=1)
        # MONAI expects channel-first shape: (B, C, D, H, W)
        mask = mask.unsqueeze(1)  
        out = transform(mask)  
        return out.squeeze(1)
    
    
    def smooth_3d(self, x, sigma=1, k=9):
        """
        Smooth a 4-D tensor along D, H, W with a separable 3-D Gaussian kernel.
        Args:
            x: input tensor, shape (B, D, H, W)
            sigma: Gaussian standard deviation
            k: kernel size (odd)
        Returns:
            smoothed tensor, same shape as input
        """
        device = x.device
        grid = torch.arange(k, device=device) - k // 2
        kernel_1d = torch.exp(-0.5 * (grid / sigma) ** 2)
        kernel_1d /= kernel_1d.sum()  # normalize to 1
        kernel_3d = (
            kernel_1d.view(1, 1, k, 1, 1) *
            kernel_1d.view(1, 1, 1, k, 1) *
            kernel_1d.view(1, 1, 1, 1, k)
        )  # (1, 1, k, k, k)

        x5 = x.unsqueeze(1)  # add channel dim: (B, 1, D, H, W)
        out = F.conv3d(
            x5,
            kernel_3d.expand(1, 1, k, k, k),
            padding=k // 2,
            groups=1
        )
        return out.squeeze(1)  # remove channel dim: (B, D, H, W)

    def clip_outside_projection_range(self, x2, boundary, normals, direction):
        """
        Remove voxels in x2 whose projection onto normals (orthogonal to direction)
        lies outside the projection range of x2.
        
        Args:
            x2: (B, D, H, W) mask tensor
            boundary: (M, 3) float tensor of boundary points
            normals: (M, 3)
            direction: (3,) normalized vector
        """
        device = x2.device
        B, D, H, W = x2.shape

        # ---------------------------
        # 1. Keep only normals ⟂ direction
        # ---------------------------
        dot = (normals * direction).sum(dim=1)
        valid_idx = (dot.abs() < 1e-3)

        if valid_idx.sum() == 0:
            return x2

        valid_normals = normals[valid_idx]   # (K,3)
        
        # ---------------------------
        # 2. Collect foreground voxel coordinates
        # ---------------------------
        coords = x2.nonzero(as_tuple=False).float()     # (N, 4) => B,z,y,x
        _, zz, yy, xx = coords.T
        pts = torch.stack([zz, yy, xx], dim=1)          # (N,3)

        # ---------------------------
        # 3. Project all pts onto each valid normal
        # ---------------------------
        # proj = pts @ n^T => (N,K)
        proj = pts @ valid_normals.T

        min_proj = proj.min(dim=0).values    # (K,)
        max_proj = proj.max(dim=0).values    # (K,)

        # ---------------------------
        # 4. For all voxels, check projection range
        # ---------------------------
        # Create full grid of voxel coords
        z = torch.arange(D, device=device)
        y = torch.arange(H, device=device)
        x = torch.arange(W, device=device)
        zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")
        vox = torch.stack([zz, yy, xx], dim=-1).reshape(-1, 3)   # (DHW,3)

        # Projection of all voxels on normals: (DHW,K)
        vox_proj = vox @ valid_normals.T

        # keep = within all projection ranges
        within_min = (vox_proj >= min_proj[None, :])
        within_max = (vox_proj <= max_proj[None, :])

        keep_mask = (within_min & within_max).all(dim=1).reshape(D, H, W)

        # ---------------------------
        # 5. Apply mask
        # ---------------------------
        out = x2.clone()
        out *= keep_mask.unsqueeze(0)

        return out
    
    
    def estimate_flat_points(self, coords, curvature_thresh=0.02, k=16):
        """
        Identify flat points in a 3D point cloud using local PCA.

        Args:
            coords: (N,3) tensor, point coordinates
            curvature_thresh: maximum curvature to consider flat
            k: number of neighbors for PCA

        Returns:
            flat_mask: (N,) bool tensor, True = flat point
        """
        N = coords.shape[0]
        device = coords.device
        flat_mask = torch.zeros(N, dtype=torch.bool, device=device)

        # Compute pairwise distances
        dist = torch.cdist(coords, coords)

        # KNN indices
        knn_idx = dist.topk(k=k, largest=False).indices

        for i in range(N):
            neigh = coords[knn_idx[i]]  # (k,3)
            mean = neigh.mean(dim=0, keepdim=True)
            X = neigh - mean
            cov = X.T @ X / k
            _, S, _ = torch.linalg.svd(cov)
            λ1, λ2, λ3 = S
            curvature = λ3 / (λ1 + λ2 + λ3 + 1e-6)
            flat_mask[i] = curvature < curvature_thresh

        return flat_mask
    
    
    def detect_outer_cut_planes(self, mask, k=16, curvature_thresh=0.02, min_points=200, eps=1e-3):
        """
        Detect outer cutting planes from a 3D mask.
        Ensures that the planes lie on the outer boundary (no mask points outside).

        Args:
            mask: (B,D,H,W) float tensor in {0,1} or (D,H,W)
            k: neighbors for normal estimation
            curvature_thresh: flatness threshold
            min_points: minimum points to accept a plane
            eps: tolerance for checking outside points

        Returns:
            planes_all: list of list of planes for each batch
        """
        single_batch = False
        if mask.dim() == 3:
            mask = mask.unsqueeze(0)
            single_batch = True

        B, D, H, W = mask.shape
        planes_all = []

        for b in range(B):
            vol = mask[b]
            all_coords = (vol > 0).nonzero(as_tuple=False).float()
            if all_coords.numel() == 0:
                planes_all.append([])
                continue

            boundary = extract_boundary_voxels(vol)
            boundary_coords = boundary.nonzero(as_tuple=False).float()
            if boundary_coords.numel() == 0:
                planes_all.append([])
                continue

            normals = compute_point_normals(boundary_coords, k=k)
            flat_mask = self.estimate_flat_points(boundary_coords, curvature_thresh)
            flat_coords = boundary_coords[flat_mask]
            flat_normals = normals[flat_mask]

            if flat_coords.shape[0] < min_points:
                planes_all.append([])
                continue

            # remove near-duplicate normals
            def unique_directions(normals, cos_thresh=0.99):
                normals = normals / (normals.norm(dim=1, keepdim=True)+1e-8)
                unique_list = []
                for n in normals:
                    if len(unique_list)==0:
                        unique_list.append(n)
                        continue
                    stacked = torch.stack(unique_list)
                    dots = (stacked * n).sum(dim=1)
                    if (dots.abs() < cos_thresh).all():
                        unique_list.append(n)
                if len(unique_list)==0:
                    return torch.zeros((0,3), device=normals.device)
                return torch.stack(unique_list)
            
            normals_unique = unique_directions(flat_normals)
            planes_batch = []

            for n in normals_unique:
                n = n / (torch.norm(n)+1e-8)
                proj = all_coords @ n
                min_proj, max_proj = proj.min(), proj.max()

                # check min plane
                outside_min = (proj < min_proj - eps).sum()
                if outside_min == 0:
                    inliers_min = torch.abs(proj - min_proj) < 1.0
                    if inliers_min.sum() >= min_points:
                        planes_batch.append({'normal': n, 'd': -min_proj, 'inliers': inliers_min})

                # check max plane
                outside_max = (proj > max_proj + eps).sum()
                if outside_max == 0:
                    inliers_max = torch.abs(proj - max_proj) < 1.0
                    if inliers_max.sum() >= min_points:
                        planes_batch.append({'normal': n, 'd': -max_proj, 'inliers': inliers_max})

            # optional: remove duplicates (similar normals & d)
            final_planes = []
            used = torch.zeros(len(planes_batch), dtype=torch.bool, device=all_coords.device)
            for i, p in enumerate(planes_batch):
                if used[i]:
                    continue
                n1, d1 = p['normal'], p['d']
                for j in range(i+1, len(planes_batch)):
                    n2, d2 = planes_batch[j]['normal'], planes_batch[j]['d']
                    if torch.dot(n1, n2).abs() > 0.99 and abs(d1-d2)<1.0:
                        used[j] = True
                final_planes.append(p)

            planes_all.append(final_planes)

        if single_batch:
            return planes_all[0]
        return planes_all


    def crop_with_planes_bbox(self, target_mask, planes):
        """
        Crop a target mask using outer planes like a 3D bounding box.
        Keeps points on the same side as the mask centroid for each plane.

        Args:
            target_mask: (D,H,W) float tensor
            planes: list of dicts from detect_outer_cut_planes, each with:
                'normal': (3,) unit vector
                'd': plane offset
        Returns:
            cropped_mask: mask cropped by all planes
        """
        coords = target_mask.nonzero(as_tuple=False).float()
        if coords.numel() == 0:
            return target_mask

        keep_mask = torch.ones(coords.shape[0], dtype=torch.bool, device=coords.device)
        center = coords.mean(dim=0)  # mask centroid

        for plane in planes:
            n = plane['normal']
            d = plane['d']

            proj = coords @ n
            proj_center = center @ n

            if proj_center <= -d:
                keep_mask &= (proj <= -d)
            else:
                keep_mask &= (proj >= -d)

        cropped_coords = coords[keep_mask].long().T
        cropped = torch.zeros_like(target_mask)
        if keep_mask.any():
            cropped[tuple(cropped_coords)] = 1.0

        return cropped


    def refine_final_res(self, x1, x2):
        """
        Refine the grown mask x2 by cropping it between two parallel planes
        automatically found from the flat regions of boundary of x1.
        """

        x2_s = x2.clone() # = self.smooth_transition(x1, x2) # 
        # ensure batch dimension
        if x1.dim() == 3:
            x1 = x1.unsqueeze(0)
            x2_s = x2_s.unsqueeze(0)

        B = x1.shape[0]
        out = torch.zeros_like(x2_s)

        for b in range(B):
            # planes = self.detect_outer_cut_planes(x1[b])
            # out[b] = self.crop_with_planes_bbox(x2_s[b], planes)
            
            planes = self.detect_outer_cut_planes(x1[b])
            cropped = self.crop_with_planes_bbox(x2_s[b], planes)
            out[b] = selective_gaussian_smooth(cropped, planes, delta=2.0, sigma=1.0)
            
        # save_mask_as_nii(out, "debug_pred.nii.gz")
        return out


    
    def smooth_transition(self, x1, x2, radius=1, sigma=1.2):
        """
        Smooth only the transition region between x1 (original mask)
        and x2 (grown/predicted mask).

        Args:
            x1, x2: (B, D, H, W) float tensors {0,1}
        Return:
            out: (B, D, H, W)
        """

        device = x1.device

        # ------------------------------------------------------------
        # 1. Added region = XOR (newly grown region)
        # ------------------------------------------------------------
        added = (x2.bool() ^ x1.bool()).float()   # (B,D,H,W)

        # ------------------------------------------------------------
        # 2. Approximate distance-to-boundary via iterative dilation
        # ------------------------------------------------------------
        dil = added.clone()
        for _ in range(radius):
            dil = F.max_pool3d(
                dil.unsqueeze(1),
                kernel_size=3,
                stride=1,
                padding=1
            ).squeeze(1)

        # thickness region inside x2
        dist = (dil * radius) * x2

        # ------------------------------------------------------------
        # 3. Weight map: high weight near boundary
        # ------------------------------------------------------------
        w = torch.clamp(1 - dist / radius, 0, 1)

        # foreground of predicted
        combined = torch.clamp(x2, 0, 1)

        # ------------------------------------------------------------
        # 4. Gaussian kernel construction
        # ------------------------------------------------------------
        kernel_size = 11
        k = kernel_size // 2
        sigma = 3.0

        ax = torch.arange(-k, k + 1, device=device).float()
        xx, yy, zz = torch.meshgrid(ax, ax, ax, indexing='ij')

        kernel = torch.exp(-(xx**2 + yy**2 + zz**2) / (2 * sigma**2))
        kernel /= kernel.sum()                # normalize
        kernel = kernel[None, None]           # (1,1,K,K,K)

        # ------------------------------------------------------------
        # 5. Multi-pass Gaussian smoothing for strong effect
        # ------------------------------------------------------------
        smooth = combined
        for _ in range(3):
            smooth = F.conv3d(
                smooth.unsqueeze(1),
                kernel,
                padding=k
            ).squeeze(1)

        # Normalize to [0,1]
        if smooth.max() > 0:
            smooth = smooth / smooth.max()

        # Binarize
        smooth = (smooth > 0.5).float()

        # ------------------------------------------------------------
        # 6. Only blend in transition region
        # ------------------------------------------------------------
        out = w * combined + smooth 

        # Debug save
        # save_mask_as_nii(x2.clamp(0, 1), "debug_x2.nii.gz")
        # save_mask_as_nii(smooth, "debug_smooth.nii.gz")
        # save_mask_as_nii(w.clamp(0, 1), "debug_w.nii.gz")
        # save_mask_as_nii(out, "debug_out.nii.gz")

        return out
        

    def sample(
        self,
        x_init: torch.Tensor,
        step_size: Optional[float] = None,
        method: str = "euler",
        atol: float = 1e-5,
        rtol: float = 1e-5,
        time_grid: Optional[torch.Tensor] = None,
        return_intermediates: bool = True,
        enable_grad: bool = False,
        save_dir: Optional[str] = None, # './sampling_states',
        lamb: float = 2.5,
        **model_extras: Any,
    ):
        """
        Integrate the velocity field over the given time grid, and optionally
        save each intermediate state as a binary .nii.gz file.
        """
        if time_grid is None:
            raise ValueError("time_grid must be provided.")
        time_grid = time_grid.to(x_init.device)

        if x_init is None:
            raise ValueError("Provide x0 via **model_extras.")

        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)

        states = [x_init] if return_intermediates else []
        x = x_init.clone()
        t = time_grid[0]
        v_acc = torch.zeros_like(x).to(x.device)

        with torch.set_grad_enabled(enable_grad):
            for step_idx, _ in enumerate(time_grid):
                v = self.velocity_model(x_init, t, **model_extras)
        
                # ensure positive/negative only update correct regions
                v_neg = v.clone()
                v_neg[v_neg >= -0.25] = 0
                v_neg = v_neg * x_init
        
                v_pos = v.clone()
                v_pos[v_pos <= 0.25] = 0
                v_pos = v_pos * (1 - x_init)
        
                v = v_neg + v_pos
                v_acc = v_acc + v # self.smooth_3d(v_acc + v)

                t = t + (1 - t) / lamb
                if return_intermediates:
                    # x = ((x_init + v_acc) >= 0.5).float()
                    x = self.refine_middle_growing(x_init, v_acc).float()
                    states.append(self.keep_largest_component(x.clone()))
                    
                # --- Hard binarization + save ---
                if save_dir is not None:
                    os.makedirs(save_dir, exist_ok=True)
                    x_bin = (x >= 0.5).float()
                    filepath = os.path.join(save_dir, f"state_{step_idx:03d}.nii.gz")
                    self.save_nii(x_bin, filepath)
        
                    # Save v_acc > 0
                    v_acc_pos = v_acc.clone()
                    v_acc_pos[v_acc_pos <= 0.25] = 0
                    # v_acc_pos = (v_acc_pos>=0.5).float()
                    filepath_pos = os.path.join(save_dir, f"v_acc_pos_{step_idx:03d}.nii.gz")
                    self.save_nii(v_acc_pos, filepath_pos)
        
                    # Save v_acc < 0
                    v_acc_neg = v_acc.clone()
                    v_acc_neg[v_acc_neg >= -0.25] = 0
                    v_acc_neg = v_acc_neg * (-1)
                    
                    # v_acc_neg = (v_acc_neg <= -0.5).float()
                    filepath_neg = os.path.join(save_dir, f"v_acc_neg_{step_idx:03d}.nii.gz")
                    self.save_nii(v_acc_neg, filepath_neg)
            
            if return_intermediates:      
                states[-1] = self.refine_final_res(x_init, states[-1])

        return states if return_intermediates else self.refine_final_res(x_init, self.keep_largest_component(self.refine_middle_growing(x_init, v_acc).float()))


    def compute_likelihood(
        self,
        x_1: Tensor,
        log_p0: Callable[[Tensor], Tensor],
        step_size: Optional[float],
        method: str = "euler",
        atol: float = 1e-5,
        rtol: float = 1e-5,
        time_grid: Optional[Tensor] = None,
        return_intermediates: bool = False,
        exact_divergence: bool = False,
        enable_grad: bool = False,
        **model_extras,
    ) -> Union[Tuple[Tensor, Tensor], Tuple[Sequence[Tensor], Tensor]]:
        r"""Solve for log likelihood given a target sample at :math:`t=0`.

        Works similarly to sample, but solves the ODE in reverse to compute the log-likelihood. The velocity model must be differentiable with respect to x.
        The function assumes log_p0 is the log probability of the source distribution at :math:`t=0`.

        Args:
            x_1 (Tensor): target sample (e.g., samples :math:`X_1 \sim p_1`).
            log_p0 (Callable[[Tensor], Tensor]): Log probability function of the source distribution.
            step_size (Optional[float]): The step size. Must be None for adaptive step solvers.
            method (str): A method supported by torchdiffeq. Defaults to "euler". Other commonly used solvers are "dopri5", "midpoint" and "heun3". For a complete list, see torchdiffeq.
            atol (float): Absolute tolerance, used for adaptive step solvers.
            rtol (float): Relative tolerance, used for adaptive step solvers.
            time_grid (Tensor): If step_size is None then time discretization is set by the time grid. Must start at 1.0 and end at 0.0, otherwise the likelihood computation is not valid. Defaults to torch.tensor([1.0, 0.0]).
            return_intermediates (bool, optional): If True then return intermediate time steps according to time_grid. Otherwise only return the final sample. Defaults to False.
            exact_divergence (bool): Whether to compute the exact divergence or use the Hutchinson estimator.
            enable_grad (bool, optional): Whether to compute gradients during sampling. Defaults to False.
            **model_extras: Additional input for the model.

        Returns:
            Union[Tuple[Tensor, Tensor], Tuple[Sequence[Tensor], Tensor]]: Samples at time_grid and log likelihood values of given x_1.
        """

        if time_grid is None:
            time_grid = torch.tensor([1.0, 0.0], device=x_1.device)
        else:
            time_grid = time_grid.to(x_1.device)

        assert (
            time_grid[0] == 1.0 and time_grid[-1] == 0.0
        ), f"Time grid must start at 1.0 and end at 0.0. Got {time_grid}"

        # Fix the random projection for the Hutchinson divergence estimator
        if not exact_divergence:
            z = (torch.randn_like(x_1).to(x_1.device) < 0) * 2.0 - 1.0

        def ode_func(x, t):
            return self.velocity_model(x=x, t=t, **model_extras)

        def dynamics_func(t, states):
            xt = states[0]
            with torch.set_grad_enabled(True):
                xt.requires_grad_()
                ut = ode_func(xt, t)

                if exact_divergence:
                    # Compute exact divergence
                    div = 0
                    for i in range(ut.flatten(1).shape[1]):
                        div += gradient(ut[:, i], xt, create_graph=True)[:, i]
                else:
                    # Compute Hutchinson divergence estimator E[z^T D_x(ut) z]
                    ut_dot_z = torch.einsum("ij,ij->i", ut.flatten(start_dim=1), z.flatten(start_dim=1))
                    grad_ut_dot_z = gradient(ut_dot_z, xt)
                    div = torch.einsum(
                        "ij,ij->i",
                        grad_ut_dot_z.flatten(start_dim=1),
                        z.flatten(start_dim=1),
                    )

            return ut.detach(), div.detach()

        y_init = (x_1, torch.zeros(x_1.shape[0], device=x_1.device))
        ode_opts = {"step_size": step_size} if step_size is not None else {}

        with torch.set_grad_enabled(enable_grad):
            sol, log_det = odeint(
                dynamics_func,
                y_init,
                time_grid,
                method=method,
                options=ode_opts,
                atol=atol,
                rtol=rtol,
            )

        x_source = sol[-1]
        source_log_p = log_p0(x_source)

        if return_intermediates:
            return sol, source_log_p + log_det[-1]
        else:
            return sol[-1], source_log_p + log_det[-1]
        
