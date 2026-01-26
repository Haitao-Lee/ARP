from torch import Tensor
from .utils import expand_t_like_x
import numpy as np
import nibabel as nib
from scipy.ndimage import distance_transform_edt
import torch
import torch.nn.functional as F
from typing import Tuple
from monai.transforms import DistanceTransformEDT
import SimpleITK as sitk


def edt_approx_3d(tensor: torch.Tensor, iterations: int = 50):
    """
    Approximate 3D Euclidean distance transform using convolution.
    
    Args:
        tensor: (1, D, H, W) binary tensor {0,1}, foreground=1
        iterations: number of iterations (more -> more accurate)
    Returns:
        distance_map: (1, D, H, W) float tensor on same device
    """
    device = tensor.device
    tensor = tensor.float()
    distance_map = torch.zeros_like(tensor, device=device)
    mask = tensor.bool()
    
    kernel = torch.ones((3,3,3), device=device)
    
    for i in range(1, iterations+1):
        # dilate mask
        dilated = F.conv3d(mask.unsqueeze(0).unsqueeze(0).float(), kernel.unsqueeze(0).unsqueeze(0), padding=1)
        dilated = (dilated > 0).squeeze(0).squeeze(0)
        # new border voxels
        new_border = dilated & (~mask)
        distance_map[new_border] = i
        mask = dilated
        if mask.all():
            break
    return distance_map


def precompute_distance_maps_gpu(x_0: torch.Tensor, x_1: torch.Tensor, iterations: int = 50):
    """
    Compute normalized positive and negative distance maps in 3D (GPU, approximate).
    Args:
        x_0, x_1: (B=1, D, H, W) binary tensors {0,1}, on CUDA
    Returns:
        dist_pos, dist_neg: (B, D, H, W) normalized float tensors
    """
    B, D, H, W = x_0.shape
    assert B == 1, "Currently only batch size 1 supported"
    
    x0 = x_0[0]
    x1 = x_1[0]
    
    # Positive distance: distance from x1 foreground to nearest x0 background
    d_pos = edt_approx_3d(1 - x0, iterations) * x1
    d_neg = edt_approx_3d(1 - x1, iterations) * x0

    # Normalize
    dist_pos = d_pos / max(d_pos.max(), 1e-6)
    dist_neg = d_neg / max(d_neg.max(), 1e-6)
    
    # add batch dimension back
    dist_pos = dist_pos.unsqueeze(0)
    dist_neg = dist_neg.unsqueeze(0)
    
    return dist_pos, dist_neg


def precompute_distance_maps(x_0: torch.Tensor, x_1: torch.Tensor):
    """
    Compute normalized positive and negative distance maps in 3D (CPU).
    Returns tensors on the same device as input.
    
    Args:
        x_0, x_1: (B, D, H, W) binary masks {0,1}, torch.Tensor
    Returns:
        dist_pos, dist_neg: (B, D, H, W), float tensors on same device
    """
    device = x_0.device  # save original device

    # Convert to CPU numpy arrays
    x0_np = x_0.detach().cpu().numpy().astype(bool)
    x1_np = x_1.detach().cpu().numpy().astype(bool)

    dist_pos_list = []
    dist_neg_list = []

    for b in range(x0_np.shape[0]):
        inv_x0 = ~x0_np[b]
        inv_x1 = ~x1_np[b]

        # Compute distance transform
        d_pos = distance_transform_edt(inv_x0) * x1_np[b]
        d_neg = distance_transform_edt(inv_x1) * x0_np[b]

        # Normalize
        d_pos = d_pos / max(d_pos.max(), 1e-6)
        d_neg = d_neg / max(d_neg.max(), 1e-6)

        # Convert back to torch tensor on original device
        dist_pos_list.append(torch.from_numpy(d_pos).to(device))
        dist_neg_list.append(torch.from_numpy(d_neg).to(device))

    dist_pos = torch.stack(dist_pos_list).float()
    dist_neg = torch.stack(dist_neg_list).float()

    return dist_pos, dist_neg



class PathSampler:
    def __init__(self, sigma_min: float = 0.0):
        # Minimal Gaussian distribution std for target distribution
        self.sigma_min = sigma_min

    def sample(self, x_0: Tensor, x_1: Tensor, t: Tensor) -> Tensor:
        """Samples points x_t from the distribution p_t(x_t | x_1)

        According to eq. (20) in the paper (https://arxiv.org/abs/2210.02747), we have:

            mu_t = t * x_1, and sigma_t = 1 - (1 - sigma_min) * t

        and the conditonal flow phi_t(x_0) is given by (see eq. 22):

            phi_t(x_0) = mu_t + sigma_t * x_0

        We treat x_t as the flow of phi_t(x_0), then we have:

            x_t = t * x_1 + (1 - (1 - sigma_min) * t) * x_0

        And, the target conditional vector field u_t(x_1|x_0) equals to the derivative of x_t w.r.t t:

            u_t(x_1|x_0) = dx_t = x_1 - (1 - sigma_min) * x_0

        We can use this to construct the conditional flow matching loss:

            loss = loss_fn(vf_t(x_t), dx_t)

        This function returns the samples x_t ~ p_t(x_t | x_1) and dx_t to compute the above loss.

        Args:
            x_0: Samples from base distribution, (batch_size, ...)
            x_1: Samples from target distribution, (batch_size, ...)
            t: Time steps, (batch_size,)

        Returns:
            Tensor: Samples from the distribution p_t(x_t | x_1), (batch_size, ...)
        """

        t = expand_t_like_x(t, x_1)
        mu_t = t * x_1
        sigma_t = 1 - (1 - self.sigma_min) * t

        # Draw a sample from the probability path: x_t ~ p_t(x|x_1)
        x_t = mu_t + sigma_t * x_0

        # Compute the target conditional vector field
        dx_t = x_1 - (1 - self.sigma_min) * x_0

        return x_t, dx_t


# ---------- Fast sampler using pre-computed maps ----------
import torch

class GrowSimulatePathSampler:
    def __init__(self, scale_factor: float = 1.0):
        self.scale_factor = scale_factor
        self.lut_sigmoid = None  # For optional sigmoid LUT

    def _init_sigmoid_lut(self, device, k=20.0, size=1000):
        """Precompute sigmoid lookup table for speed."""
        x = torch.linspace(-6, 6, size, device=device)
        self.lut_sigmoid = torch.sigmoid(k * x)
        self.lut_x = x
        self.lut_size = size

    def nonlinear_transform(self, output, a=1.0, c=0.25, mid_x=0.5, k=20.0):
        """
        Apply non-linear transformation for slow-sharp-slow drop.
        Optimization: Use LUT for sigmoid if initialized.
        """
        output = torch.clamp(output, min=c, max=a)
        L = a - c
        mid_norm = (a - mid_x) / L
        x0 = mid_norm - torch.log(torch.tensor(2.0)) / k
        
        norm = (a - output) / L
        if self.lut_sigmoid is not None:
            # LUT-based sigmoid approximation
            idx = ((norm - x0 + 6) / 12 * (self.lut_size - 1)).clamp(0, self.lut_size - 1).long()
            sigmoid = self.lut_sigmoid[idx]
        else:
            sigmoid = torch.sigmoid(k * (norm - x0))
        
        transformed = a - L * sigmoid
        return transformed

    def apply_linear_transition_pos(self, dist_pos, t, t_next, t_max=1.0, start_value=1.0, end_value=0.5, final_value=0.25, base_value=0.0):
        """
        Apply linear interpolation for dist_pos, followed by non-linear transform.
        Optimization: In-place operations, merged mask computations.
        """
        dist_pos = dist_pos.float()
        output = torch.zeros_like(dist_pos)  # In-place init
        
        # Region 1: (t, t_next]
        mask1 = (dist_pos > t) & (dist_pos <= t_next)
        delta_t1 = t_next - t
        weights1 = start_value - (start_value - end_value) * (dist_pos - t) / delta_t1
        output[mask1] = weights1[mask1]
        
        # Region 2: (t_next, t_max] 
        mask2 = (dist_pos > t_next) & (dist_pos <= t_max)
        delta_t2 = t_max - t_next
        weights2 = end_value - (end_value - final_value) * (dist_pos - t_next) / delta_t2
        output[mask2] = weights2[mask2]
        
        return output

    def apply_linear_transition_neg(self, dist_neg, t, t_next, t_max=1.0, start_value=1.0, end_value=0.5, final_value=0.25, base_value=0.0):
        """
        Apply linear interpolation for dist_neg (fixed to match pos).
        Optimization: Symmetric logic, in-place operations.
        """
        dist_neg = dist_neg.float().clamp(min=0)  # Ensure non-negative
        output = torch.zeros_like(dist_neg)
        
        # Region 1: (t, t_next]
        mask1 = (dist_neg <= t_max-t) & (dist_neg >= t_max - t_next)
        delta_t1 = t_next - t
        weights1 = start_value + (start_value - end_value) * (dist_neg - t_max + t) / delta_t1
        output[mask1] = weights1[mask1]
        
        # Region 2: (t_next, t_max]
        mask2 = (dist_neg > 0) & (dist_neg <= t_max - t_next)
        delta_t2 = t_max - t_next
        weights2 = end_value + (end_value - final_value) * (dist_neg - t_max + t_next) / delta_t2
        output[mask2] = weights2[mask2]
        
        return output

    @torch.no_grad()
    def sample(self, x0, x1, dist_pos, dist_neg, t, t_next=None):
        """
        Sample intermediate mask and displacement field.
        Optimization: Merged mask computations, vectorized operations.
        Args:
            x0, x1: Binary masks (B, D, H, W) in {0, 1}.
            dist_pos, dist_neg: Normalized 3-D EDT maps (B, D, H, W).
            t: Time scalars (B,) in [0, 1].
        Returns:
            x_t: Intermediate mask (B, D, H, W).
            dx_t: Displacement field (B, D, H, W).
        """
        # t = 0 # t.view(-1, 1, 1, 1)
        t_max = 1
        if t_next is None:
            t_next = t + (t_max - t) / 2
        
        # Current step: vectorized mask computation
        fill_now = (dist_pos > 0) & (dist_pos <= t)
        remove_now = (dist_neg > 0) & (dist_neg > (t_max - t))  # Fixed to match pos
        active_now = fill_now | remove_now
        x_t = x0 + (x1 - x0) * active_now

        # Next step: merged transition calls
        fill_next = self.apply_linear_transition_pos(dist_pos, t, t_next, t_max = t_max)
        remove_next = self.apply_linear_transition_neg(dist_neg, t, t_next, t_max = t_max)
        dx_t = x1*fill_next - x0* remove_next
        return x_t, dx_t


def normalize_keep_grad(x: torch.Tensor) -> torch.Tensor:
    """
    Positive values → [0, 1]
    Negative values → [-1, 0]
    Zero stays zero.
    Gradient preserved.
    """
    # statistics for normalization factors (no grad)
    pos_max = x.detach().clamp(min=0).max()
    neg_min = x.detach().clamp(max=0).min()

    # avoid division by zero
    pos_norm = torch.where(pos_max > 0, x / pos_max.clamp_min(1e-8), torch.zeros_like(x))
    neg_norm = torch.where(neg_min < 0, x / neg_min.abs().clamp_min(1e-8), torch.zeros_like(x))

    # combine
    return pos_norm + neg_norm
