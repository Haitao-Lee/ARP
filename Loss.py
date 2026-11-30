# coding = utf-8
import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from scipy.ndimage import label
import SimpleITK as sitk
from sklearn.cluster import DBSCAN
from skimage import measure
from scipy.spatial import Delaunay
import kornia
from monai.transforms import DistanceTransformEDT


def compute_surface_curvature(data):
    """
    Calculate the surface curvature for the given NIfTI data.

    Parameters:
    data: array - NIfTI file array of shape [216, 96, 96]

    Returns:
    curvatures: np.ndarray - Curvature at each point on the surface
    """
    # Convert the PyTorch tensor to a NumPy array if it's not already
    if isinstance(data, torch.Tensor):
        data = data.cpu().numpy()

    # Extract surface
    verts, faces, _, _ = measure.marching_cubes(data, level=0.5)  # Extract surface using marching cubes

    # Compute normals
    tri = Delaunay(verts)  # Create Delaunay triangulation
    normals = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], 
                       verts[faces[:, 2]] - verts[faces[:, 0]])  # Calculate normals
    normals /= np.linalg.norm(normals, axis=1)[:, np.newaxis]  # Normalize normals

    # Compute curvature (mean curvature)
    curvatures = np.zeros(verts.shape[0])  # Initialize curvature array

    for i in range(len(verts)):
        # Find adjacent triangles for the current vertex
        adjacent_faces = np.where(tri.simplices == i)[0]
        if len(adjacent_faces) < 3:
            continue  # Skip if less than 3 adjacent triangles

        # Calculate curvature
        angles = []
        for face in adjacent_faces:
            # Get the indices of the triangle vertices
            triangle_indices = tri.simplices[face]

            # Ensure indices are valid
            if any(idx >= len(normals) for idx in triangle_indices):
                print(f"Warning: Index out of bounds in triangle indices: {triangle_indices}")  # Debug info
                continue  # Skip if any index is out of bounds
            
            # Get the corresponding normals
            face_normals = normals[face]  # This is a (3, 3) array

            # Calculate angle between the normal of the triangle and the normals of the vertex
            for fn in face_normals:
                angle = np.arccos(np.clip(np.dot(normals[i], fn), -1.0, 1.0))
                angles.append(angle)

        if angles:  # Check if angles were calculated
            curvatures[i] = np.mean(angles)  # Store the mean angle as curvature
        else:
            curvatures[i] = 0  # If no angles, set curvature to 0

    return curvatures  # Return the curvature values



def compute_surface_to_volume_ratio(data):
    """
    Calculate the Surface-to-Volume Ratio for the given NIfTI file.

    Parameters:
    nii_file: str - Path to the NIfTI file

    Returns:
    surface_to_volume_ratio: float - Surface-to-Volume Ratio
    volume: int - Volume
    surface_area: float - Surface Area
    """
    # Convert the PyTorch tensor to a NumPy array if it's not already
    if isinstance(data, torch.Tensor):
        data = data.cpu().numpy()
    else:
        data = data
    # Calculate volume
    volume = np.sum(data)  # Count the number of voxels with value 1
    # Extract surface
    verts, faces, _, _ = measure.marching_cubes(data, level=0.5)  # Extract surface using marching cubes
    # Calculate surface area
    # Triangle area calculation: 0.5 * |AB x AC|
    def triangle_area(v0, v1, v2):
        return np.linalg.norm(np.cross(v1 - v0, v2 - v0)) / 2.0  # Calculate area of a triangle
    surface_area = sum(triangle_area(verts[faces[i, 0]], verts[faces[i, 1]], verts[faces[i, 2]]) for i in range(faces.shape[0]))  # Sum areas of all triangles
    # Calculate surface-to-volume ratio
    surface_to_volume_ratio = surface_area / volume if volume > 0 else 0  # Calculate surface-to-volume ratio
    return surface_to_volume_ratio, volume, surface_area  # Return the results



def keep_largest_cluster(tensor, eps=1.5):
    # Convert the PyTorch tensor to a NumPy array if it's not already
    if isinstance(tensor, torch.Tensor):
        tensor_np = tensor.cpu().numpy()
    else:
        tensor_np = tensor
    
    # Get the coordinates of all points with a value of 1
    coords = np.argwhere(tensor_np == 1)
    if coords.shape[0] == 0:
         return tensor
    # Apply DBSCAN clustering
    clustering = DBSCAN(eps=eps).fit_predict(coords)
    clus_uniq = np.unique(np.array(clustering))
    if len(clus_uniq) == 0:
         return tensor
    largest_cluster = None
    largest_shape = 0
    # print(clus_uniq)
    for clus in clus_uniq:
        indices = np.argwhere(clustering == clus).flatten()
        ps = np.array(coords[indices])
        if ps.shape[0] > largest_shape:
            largest_shape = ps.shape[0]
            largest_cluster = ps
    
    # Create a new array of the same shape, filled with zeros
    largest_cluster_tensor = np.zeros_like(tensor_np)
    
    # Set the coordinates in the largest cluster to 1
    largest_cluster_tensor[tuple(largest_cluster.T)] = 1
    
    return torch.tensor(largest_cluster_tensor, dtype=tensor.dtype, device=tensor.device)


def remove_small_components(image):
    # Convert the image to binary (assuming background is 0, foreground is 1)
    binary_image = sitk.BinaryThreshold(image, lowerThreshold=0.5, upperThreshold=1.0, insideValue=1, outsideValue=0)

    # Connected component analysis
    cc = sitk.ConnectedComponent(binary_image)
    
    # Calculate the size of each connected component and retain the largest one
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(cc)
    largest_label = max(stats.GetLabels(), key=lambda l: stats.GetPhysicalSize(l))
    
    # Generate a binary image containing only the largest connected component
    largest_component = sitk.BinaryThreshold(cc, lowerThreshold=largest_label, upperThreshold=largest_label, insideValue=1, outsideValue=0)

    # Save the result
    return largest_component



def keep_largest_connected_component(tensor):
    # Convert to NumPy array
    array = tensor.squeeze().cpu().numpy()  # Remove batch dimension and move to CPU
    
    # Perform connected component labeling
    labeled_array, num_features = label(array)
    
    if num_features == 0:
        return tensor  # Return original tensor if there are no connected components
    
    # Find the size of each connected component
    sizes = np.bincount(labeled_array.ravel())
    sizes[0] = 0  # Ignore background
    
    # Get the label of the largest connected component
    largest_component_label = sizes.argmax()
    
    # Create a new array to keep the largest connected component
    largest_component = np.zeros_like(array)
    largest_component[labeled_array == largest_component_label] = 1
    
    # Convert back to PyTorch tensor and return
    return torch.tensor(largest_component).unsqueeze(0).to(tensor.device)


def morphological_operations(pred, kernel_size=3, operation="dilation"):
    """
    Apply 3D morphological operations (dilation or erosion) to smooth binary predictions.

    Args:
        pred (torch.Tensor): Binary input tensor with shape (B, D, H, W) and values 0 and 1.
        kernel_size (int): Size of the 3D structuring element (should be odd).
        operation (str): Either 'dilation' or 'erosion'.
        
    Returns:
        torch.Tensor: Smoothed binary tensor with shape (B, D, H, W).
    """
    # Ensure the input is a float tensor
    pred = pred.float()  # Convert binary input to float

    # Create a 3D structuring element (kernel) for morphological operations
    kernel = torch.ones((1, 1, kernel_size, kernel_size, kernel_size), device=pred.device)

    if operation == "dilation":
        # Perform dilation to expand regions of 1s
        dilated = F.conv3d(pred, kernel, padding=kernel_size//2)
        # Threshold to get binary output
        return (dilated > 0).float()  # Keep as float for consistency
    elif operation == "erosion":
        # Perform erosion to shrink regions of 1s
        eroded = F.conv3d(pred, kernel, padding=kernel_size//2)
        # Threshold to get binary output
        return (eroded == kernel.numel()).float()  # Only return regions that are fully 1s
    else:
        raise ValueError("Invalid operation type. Use 'dilation' or 'erosion'.")


def smooth_predictions(pred, kernel_size=7):
    """
    Smooth binary predictions using morphological operations.
    
    Args:
        pred (torch.Tensor): Binary input tensor with shape (B, D, H, W) and values 0 and 1.
        kernel_size (int): Size of the kernel for morphological operations.
        
    Returns:
        torch.Tensor: Smoothed binary tensor with shape (B, D, H, W).
    """
    # Apply dilation followed by erosion
    dilated_pred = morphological_operations(pred, kernel_size, operation="dilation")
    # Then apply erosion
    smoothed_pred = morphological_operations(dilated_pred, kernel_size, operation="erosion")
    return smoothed_pred



class CombinedLoss(nn.Module):
    def __init__(self, mse_weight=1, smooth_weight=1, bmse_weight=1, hmse_weight=0.1, smooth=1e-6):
        super(CombinedLoss, self).__init__()
        self.mse_loss = nn.MSELoss()
        # self.dice_loss = DiceLoss(smooth=smooth)  
        self.mse_weight = mse_weight
        self.bmse_weight = bmse_weight
        self.hmse_weight = hmse_weight
        self.smooth_weight = smooth_weight

    def forward(self, y_pred, y_true, x):
        mse = self.mse_loss(y_pred, y_true)
        y1 = (y_true >= 0.5).float()
        x1 = (x >= 0.5).float()
        hole_weight_mtx = y1-x1
        hole_weight_mtx = morphological_operations((hole_weight_mtx >= 0.5).float(), 15, 'dilation')
        hole_weight_mtx = (hole_weight_mtx >= 0.5).float()
        bone_weight_mtx = ((x1 + y1) >= 0.5).float()
        hole_mse= self.mse_loss(hole_weight_mtx*y_pred, hole_weight_mtx*y_true)
        bone_mse= self.mse_loss(bone_weight_mtx*y_pred, bone_weight_mtx*y_true)
        # smooth_punish = compute_surface_curvature((y_pred >= 0).float()[0, :, :, :])
        #dice = self.dice_loss(y_pred, y_true)
        return self.mse_weight * mse + self.bmse_weight * bone_mse + self.hmse_weight * hole_mse #+ self.smooth_weight*smooth_punish



class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, preds, targets):
        """
        :param preds: Model predictions, shape (N, ...)
        :param targets: Ground truth labels, shape (N, ...)
        :return: dice loss
        """
        # Apply sigmoid to ensure predictions are in the range [0, 1]
        preds = torch.sigmoid(preds)

        # Flatten the tensors
        preds = preds.view(-1)
        targets = targets.contiguous().view(-1)

        # Compute intersection
        intersection = (preds * targets).sum()

        # Calculate dice coefficient
        dice = (2. * intersection + self.smooth) / (preds.sum() + targets.sum() + self.smooth)

        # Return 1 - dice as the loss
        return 1 - dice


class mixMseLoss(nn.Module):
	def __init__(self):
		super(mixMseLoss, self).__init__()


	def forward(self, input, targets):
		input_np = input.cpu().detach().numpy() #(None, 1, 512)
		target_np = targets.cpu().detach().numpy()
		loss = 0
		for i in range(input_np.shape[0]):
			k_ignore = []
			for j in range(256):
				SE = 257**2
				k_tmp = 0
				for k in range(256):
					if k not in k_ignore:
						se_tmp = (target_np[i, 0, 2*j] - input_np[i, 0, 2*k])**2 + (target_np[i, 0, 2*j+1] - input_np[i, 0, 2*k+1])**2
						if se_tmp < SE:
							SE = se_tmp
							k_tmp = k
				# input_np[i, 0, 2*k_tmp] = input_np[i, 0, 2*k_tmp+1] = 512
				k_ignore.append(k_tmp)
				loss = loss + SE
		loss = np.array(loss/input_np.shape[0]/512)
		loss = torch.Tensor(loss)
		loss.requires_grad_(True)
		return torch.Tensor(loss)
    


class SmoothLoss3D:
    def __init__(self, tv_weight=1.0, cc_weight=5.0, normal_weight=1.0):
        self.tv_w   = tv_weight
        self.cc_w   = cc_weight
        self.norm_w = normal_weight

    # ---------- 1. 3D Total-Variation ----------
    def tv_loss_3d(self, x):
        """x: (N,C,H,W) in [0,1]"""
        dx = torch.abs(x[:,  1:, :, :] - x[:,  :-1, :, :])
        dy = torch.abs(x[:,  :, 1:, :] - x[:,  :, :-1, :])
        dz = torch.abs(x[:,  :, :, 1:] - x[:,  :, :, :-1])
        return (dx.mean() + dy.mean() + dz.mean()) / 3.

    # ---------- 2. Largest-CC Loss ----------
    def cc_loss(self, pred_bin):
        """pred_bin: (N,1,D,H,W) binary mask"""
        bs = pred_bin.shape[0]
        loss = 0.
        for i in range(bs):
            mask = pred_bin[i, 0].cpu().numpy().astype(np.uint8)
            labeled, n = label(mask)
            if n <= 1:
                continue
            sizes = np.bincount(labeled.ravel())
            sizes[0] = 0
            largest = sizes.argmax()
            small_cc = (labeled != largest) & (labeled != 0)
            loss += small_cc.sum()
        return torch.tensor(loss / bs, device=pred_bin.device, dtype=torch.float32)

    # ---------- 3. Surface Normal Loss ----------
    def normal_loss(self, pred):
        """pred: (N,1,D,H,W) prob mask"""
        # Sobel-like 3D gradient kernels
        kernel_x = torch.tensor([[[-1,0,1],[-2,0,2],[-1,0,1]],
                                 [[-2,0,2],[-4,0,4],[-2,0,2]],
                                 [[-1,0,1],[-2,0,2],[-1,0,1]]], dtype=torch.float32).unsqueeze(0).unsqueeze(0) / 32.0
        kernel_y = kernel_x.transpose(2,3)
        kernel_z = kernel_x.transpose(2,4)

        kernel_x = kernel_x.to(pred.device)
        kernel_y = kernel_y.to(pred.device)
        kernel_z = kernel_z.to(pred.device)

        gx = F.conv3d(pred, kernel_x, padding=1)
        gy = F.conv3d(pred, kernel_y, padding=1)
        gz = F.conv3d(pred, kernel_z, padding=1)

        # penalize large gradient magnitude -> smoother surface
        gmag = torch.sqrt(gx**2 + gy**2 + gz**2 + 1e-8)
        return gmag.mean()

    # ---------- 4. Composite ----------
    def __call__(self, pred, target):
        """
        pred  : (N,1,D,H,W) logits or prob
        target: (N,1,D,H,W) ground-truth mask
        """
        pred = torch.sigmoid(pred) if pred.max() > 1.0 else pred   # ensure [0,1]

        # Binary mask for CC loss
        pred_bin = (pred > 0.5).float()

        tv   = self.tv_loss_3d(pred)
        cc   = self.cc_loss(pred_bin)
        norm = self.normal_loss(pred)

        loss = self.tv_w * tv + self.cc_w * cc + self.norm_w * norm
        return loss
    
    
def sdf_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Signed-distance-field loss using straight-through estimator.

    Args:
        pred   : raw logits or probabilities (B, D, H, W)
        target : ground-truth binary mask (B, D, H, W)

    Returns:
        scalar MSE between SDFs
    """
    from monai.transforms import DistanceTransformEDT as EDT

    edt = EDT()

    # Forward pass: hard threshold (non-differentiable)
    pred_hard = (pred >= 0.5).float().detach()

    # Backward pass: straight-through gradient
    pred_hard = pred_hard + pred - pred.detach()

    # Compute SDFs
    sdf_pred = edt(pred_hard.unsqueeze(1)).squeeze(1)
    sdf_targ = edt(target.unsqueeze(1).float()).squeeze(1)

    return F.mse_loss(sdf_pred, sdf_targ)


class JointMSESDFLoss(nn.Module):
    """
    Combines standard MSE with signed-distance-field loss.
    All weights are user-defined.
    """

    def __init__(
        self,
        mse_weight: float = 1.0,
        sdf_weight: float = 1.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.mse_weight = mse_weight
        self.sdf_weight = sdf_weight
        self.eps = eps
        self.edt = DistanceTransformEDT()

    def _sdf(self, x: torch.Tensor) -> torch.Tensor:
        """Compute 3-D SDF; x assumed (B, D, H, W)."""
        # Straight-through estimator
        x_hard = (x >= 0.5).float().detach()
        x_straight = x_hard + x - x.detach()
        sdf = self.edt(x_straight.unsqueeze(1)).squeeze(1)
        return sdf
    
    def remove_loss(self, pref: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(pref * mask, target * mask)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            pred   : (B, D, H, W) raw logits or probabilities
            target : (B, D, H, W) ground-truth 0/1 mask
        Returns:
            scalar loss
        """
        # MSE
        loss_mse = F.mse_loss(pred, target)

        # SDF
        sdf_pred = self._sdf(pred)
        sdf_targ = self.edt(target.unsqueeze(1).float()).squeeze(1)
        loss_sdf = F.mse_loss(sdf_pred, sdf_targ)

        return self.mse_weight * loss_mse + self.sdf_weight * loss_sdf
    
    


class DiceLoss(nn.Module):
    """
    Differentiable Dice loss for 3-D binary masks.
    Accepts raw logits or probabilities and ground-truth 0/1 masks.
    """

    def __init__(self, eps: float = 1e-7, reduction: str = "mean"):
        super().__init__()
        self.eps = eps
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred   : logits or probabilities (B, D, H, W)
            target : ground-truth 0/1 masks (B, D, H, W)
        Returns:
            scalar dice loss (1 - dice)
        """
        # Ensure probabilities
        if pred.max() > 1.0:
            pred = torch.sigmoid(pred)

        flat_pred = pred.flatten(start_dim=1)         # (B, -1)
        flat_targ = target.flatten(start_dim=1).float()

        inter = (flat_pred * flat_targ).sum(dim=1)
        union = flat_pred.sum(dim=1) + flat_targ.sum(dim=1)

        dice = (2.0 * inter + self.eps) / (union + self.eps)
        loss = 1.0 - dice

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss
     
        
def weighted_mse(pred, target, fg_weight=50.0):
    weight = torch.where(target != 0, fg_weight, 1.0)
    return ((pred - target)**2 * weight).mean()


def distance_map_mse_loss_cpu(prob: torch.Tensor, tgt: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """
    Compute MSE between distance maps on CPU to save GPU memory.

    Args:
        prob : (B,D,H,W) predicted continuous values
        tgt  : (B,D,H,W) binary target mask {0,1}
        threshold : binarization threshold
    Returns:
        scalar loss
    """
    # ----- Hard binarization with STE -----
    prob_clamped = torch.clamp(prob, 0.0, 1.0)
    prob_bin = (prob_clamped >= threshold).float() - prob_clamped.detach() + prob_clamped

    # Move to CPU for distance transform
    prob_bin_cpu = prob_bin.detach().cpu()
    tgt_cpu = tgt.detach().cpu()

    # Distance transform
    dt_pred = kornia.contrib.distance_transform(prob_bin_cpu)
    dt_tgt  = kornia.contrib.distance_transform(tgt_cpu.float())

    # Normalize
    dt_pred = dt_pred / (dt_pred.max(dim=(1,2,3), keepdim=True)[0] + 1e-6)
    dt_tgt  = dt_tgt  / (dt_tgt.max(dim=(1,2,3), keepdim=True)[0] + 1e-6)

    # Move back to GPU
    dt_pred = dt_pred.to(prob.device)
    dt_tgt  = dt_tgt.to(prob.device)

    # MSE
    return F.mse_loss(dt_pred, dt_tgt)


def distance_map_mse_loss_gpu_patchwise(prob: torch.Tensor, tgt: torch.Tensor, threshold: float = 0.5, patch_size: int = 64) -> torch.Tensor:
    """
    Compute MSE between distance maps in GPU with patch-wise processing to save memory.
    """
    B, D, H, W = prob.shape
    prob_clamped = torch.clamp(prob, 0.0, 1.0)
    prob_bin = (prob_clamped >= threshold).float() - prob_clamped.detach() + prob_clamped
    tgt = tgt.float()

    dt_pred = torch.zeros_like(prob, device=prob.device)
    dt_tgt  = torch.zeros_like(tgt, device=tgt.device)

    # Process each batch separately
    for b in range(B):
        for d_start in range(0, D, patch_size):
            d_end = min(d_start + patch_size, D)
            for h_start in range(0, H, patch_size):
                h_end = min(h_start + patch_size, H)
                for w_start in range(0, W, patch_size):
                    w_end = min(w_start + patch_size, W)

                    # Extract patch
                    patch_pred = prob_bin[b, d_start:d_end, h_start:h_end, w_start:w_end].unsqueeze(0).unsqueeze(0)
                    patch_tgt  = tgt[b, d_start:d_end, h_start:h_end, w_start:w_end].unsqueeze(0).unsqueeze(0)

                    # Distance transform
                    dt_patch_pred = kornia.contrib.distance_transform(patch_pred).squeeze()
                    dt_patch_tgt  = kornia.contrib.distance_transform(patch_tgt).squeeze()

                    # Normalize
                    dt_patch_pred = dt_patch_pred / (dt_patch_pred.max() + 1e-6)
                    dt_patch_tgt  = dt_patch_tgt  / (dt_patch_tgt.max() + 1e-6)

                    # Write back
                    dt_pred[b, d_start:d_end, h_start:h_end, w_start:w_end] = dt_patch_pred
                    dt_tgt[b, d_start:d_end, h_start:h_end, w_start:w_end] = dt_patch_tgt

    return F.mse_loss(dt_pred, dt_tgt)


def edt_gpu_blockwise(mask: torch.Tensor, block_size: int = 65536):
    """
    GPU-based approximate EDT with block-wise computation and STE.
    Args:
        mask: (1,D,H,W) foreground=1, background=0
        block_size: number of voxels per block to control memory
    Returns:
        edt_tensor: (1,D,H,W) GPU tensor with STE preserved
    """
    B, D, H, W = mask.shape
    device = mask.device
    assert B == 1, "Only batch=1 supported for memory efficiency"

    mask_float = mask.float()
    coords = torch.stack(torch.meshgrid(
        torch.arange(D, device=device),
        torch.arange(H, device=device),
        torch.arange(W, device=device),
        indexing='ij'
    ), dim=-1).float()  # (D,H,W,3)
    coords_flat = coords.view(-1,3)

    mask_flat = mask_float.view(-1)
    fg_coords = coords_flat[mask_flat > 0]
    bg_coords = coords_flat[mask_flat == 0]

    n_voxels = mask_flat.shape[0]
    edt_flat = torch.zeros_like(mask_flat)

    for start in range(0, n_voxels, block_size):
        end = min(start + block_size, n_voxels)
        block = coords_flat[start:end]

        if fg_coords.shape[0] == 0 or bg_coords.shape[0] == 0:
            edt_flat[start:end] = 0
            continue

        # Distance to nearest foreground / background
        dist_to_fg = torch.cdist(block, fg_coords).min(dim=1)[0]
        dist_to_bg = torch.cdist(block, bg_coords).min(dim=1)[0]

        mask_block = mask_flat[start:end]
        edt_flat[start:end] = torch.where(mask_block > 0, dist_to_bg, -dist_to_fg)

    edt_tensor = edt_flat.view(D,H,W)
    # STE: preserve gradient
    edt_tensor = edt_tensor + (mask_float - mask_float.detach())
    return edt_tensor.unsqueeze(0)  # keep batch dimension

def distance_map_mse_loss_gpu(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5, block_size: int = 65536):
    """
    Distance-map MSE using GPU EDT with STE.
    """
    B, D, H, W = pred.shape
    # Binarize
    pred_bin = ((torch.clamp(pred,0,1) >= threshold).float() - pred.detach() + pred)
    tgt_bin  = (target > 0).float()

    # Compute EDT
    dt_pred = edt_gpu_blockwise(pred_bin, block_size=block_size)
    dt_tgt  = edt_gpu_blockwise(tgt_bin, block_size=block_size)

    # Normalize per sample
    dt_pred = dt_pred / (dt_pred.view(B,-1).max(dim=1, keepdim=True)[0].view(B,1,1,1)+1e-6)
    dt_tgt  = dt_tgt / (dt_tgt.view(B,-1).max(dim=1, keepdim=True)[0].view(B,1,1,1)+1e-6)

    return F.mse_loss(dt_pred, dt_tgt)

def chamfer_loss(pred, target):
    coords_pred = torch.nonzero(pred>0).float()
    coords_tgt = torch.nonzero(target>0).float()
    # pred->target
    d1 = torch.cdist(coords_pred, coords_tgt).min(dim=1)[0].mean()
    # target->pred
    d2 = torch.cdist(coords_tgt, coords_pred).min(dim=1)[0].mean()
    return d1 + d2

def distance_map_mse_loss(
        pred: torch.Tensor,
        target: torch.Tensor,
        threshold: float = 0.5,
        n_iter: int = 10
) -> torch.Tensor:
    """
    Approximate 3D distance-map MSE on GPU using iterative max-pooling (dilation).

    Args:
        pred   : (B,D,H,W) predicted values (any range)
        target : (B,D,H,W) binary mask {0,1}
        threshold : hard binarization threshold for pred
        n_iter : number of dilation steps to approximate distance

    Returns:
        scalar loss
    """
    B, D, H, W = pred.shape
    # ----- Step 1: Hard binarization with STE -----
    prob = torch.clamp(pred, 0.0, 1.0)
    prob_bin = (prob >= threshold).float() - prob.detach() + prob

    # Target binarization
    tgt_bin = (target > 0).float()

    # ----- Step 2: Approximate distance transform -----
    # Invert foreground: distance to nearest foreground
    # We'll do iterative max pooling (dilation) on the inverse mask
    def approx_distance_map(mask: torch.Tensor):
        inv_mask = 1.0 - mask  # background = 1, foreground = 0
        dist = inv_mask.clone()
        kernel = torch.ones(3,3,3, device=mask.device).float()
        kernel = kernel.unsqueeze(0).unsqueeze(0)  # shape 1x1x3x3x3
        for _ in range(n_iter):
            dist = F.conv3d(dist.unsqueeze(1), kernel, padding=1)
            dist = torch.clamp(dist, 0, 1)
            dist = torch.min(dist, inv_mask)  # foreground stays zero
            dist = dist.squeeze(1)
        return dist

    dt_pred = approx_distance_map(prob_bin)
    dt_tgt  = approx_distance_map(tgt_bin)

    # Normalize
    dt_pred = dt_pred / (dt_pred.view(dt_pred.size(0), -1).max(dim=1, keepdim=True)[0].view(-1,1,1,1) + 1e-6)
    dt_tgt  = dt_tgt  / (dt_tgt.view(dt_tgt.size(0), -1).max(dim=1, keepdim=True)[0].view(-1,1,1,1) + 1e-6)

    # ----- Step 3: MSE -----
    loss = F.mse_loss(dt_pred, dt_tgt)
    return loss


import torch
import torch.nn.functional as F

def surface_normal_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Surface normal loss with input normalization.
    Args:
        pred, target: (B,D,H,W) or (B,1,D,H,W) float tensors
    Returns:
        scalar loss
    """
    if pred.ndim == 4:
        pred = pred.unsqueeze(1)
    if target.ndim == 4:
        target = target.unsqueeze(1)

    # Normalize to [0,1] per tensor
    pred = (pred - pred.min()) / (pred.max() - pred.min() + 1e-6)
    target = (target - target.min()) / (target.max() - target.min() + 1e-6)

    # Spatial gradients
    pred_dx = pred[:, :, 1:, :, :] - pred[:, :, :-1, :, :]
    pred_dy = pred[:, :, :, 1:, :] - pred[:, :, :, :-1, :]
    pred_dz = pred[:, :, :, :, 1:] - pred[:, :, :, :, :-1]

    tgt_dx = target[:, :, 1:, :, :] - target[:, :, :-1, :, :]
    tgt_dy = target[:, :, :, 1:, :] - target[:, :, :, :-1, :]
    tgt_dz = target[:, :, :, :, 1:] - target[:, :, :, :, :-1]

    # Pad gradients to same shape
    pred_dx = F.pad(pred_dx, (0,0,0,0,0,1))
    pred_dy = F.pad(pred_dy, (0,0,0,1,0,0))
    pred_dz = F.pad(pred_dz, (0,1,0,0,0,0))

    tgt_dx = F.pad(tgt_dx, (0,0,0,0,0,1))
    tgt_dy = F.pad(tgt_dy, (0,0,0,1,0,0))
    tgt_dz = F.pad(tgt_dz, (0,1,0,0,0,0))

    # Stack and normalize vectors
    pred_norm = F.normalize(torch.stack([pred_dx, pred_dy, pred_dz], dim=-1), dim=-1, eps=1e-6)
    tgt_norm  = F.normalize(torch.stack([tgt_dx, tgt_dy, tgt_dz], dim=-1), dim=-1, eps=1e-6)

    return ((pred_norm - tgt_norm) ** 2).mean()


def frequency_loss(pred: torch.Tensor, target: torch.Tensor,
                   reduction: str = 'mean', use_magnitude_only: bool = True) -> torch.Tensor:
    """
    Stable frequency-domain loss (3D FFT-based) with log + unified RMS normalization.
    
    Args:
        pred  : (B,D,H,W) or (B,1,D,H,W) float tensor in [0,1]
        target: same shape as pred
        use_magnitude_only: if True, compare magnitude spectra only
        reduction: 'mean'|'sum'|'none'
        
    Returns:
        scalar loss
    """
    # Ensure channel dim
    if pred.ndim == 4:
        pred = pred.unsqueeze(1)
    if target.ndim == 4:
        target = target.unsqueeze(1)

    # Normalize inputs to [0,1]
    pred = (pred - pred.min()) / (pred.max() - pred.min() + 1e-6)
    target = (target - target.min()) / (target.max() - target.min() + 1e-6)

    # Cast to float32 for FFT
    pred = pred.to(torch.float32)
    target = target.to(torch.float32)

    # 3D FFT along spatial dims
    pred_fft = torch.fft.fftn(pred, dim=(-3,-2,-1))
    target_fft = torch.fft.fftn(target, dim=(-3,-2,-1))

    if use_magnitude_only:
        # Magnitude + log1p
        pred_mag = torch.log1p(torch.abs(pred_fft))
        target_mag = torch.log1p(torch.abs(target_fft))

        # Unified RMS across pred and target per sample
        rms = torch.sqrt(((pred_mag ** 2 + target_mag ** 2).mean(dim=(-3,-2,-1), keepdim=True)) + 1e-6)
        pred_norm = pred_mag / rms
        target_norm = target_mag / rms

        diff = pred_norm - target_norm
    else:
        # Full complex FFT + unified RMS
        rms = torch.sqrt(((pred_fft.abs() ** 2 + target_fft.abs() ** 2).mean(dim=(-3,-2,-1), keepdim=True)) + 1e-6)
        pred_norm = pred_fft / rms
        target_norm = target_fft / rms
        diff = pred_norm - target_norm

    loss = diff.abs() ** 2

    if reduction == 'mean':
        return loss.mean()
    elif reduction == 'sum':
        return loss.sum()
    else:
        return loss


def ste_binarize(x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """
    Hard binarization with Straight-Through Estimator (STE).
    Forward: 0/1 binary
    Backward: gradient from soft x
    """
    x_soft = torch.clamp(x, 0.0, 1.0)            # soft clamp to [0,1]
    x_hard = (x_soft >= threshold).float()       # hard 0/1
    return x_hard - x_soft.detach() + x_soft     # STE trick


def weighted_mse_loss(v_pred, v_target, weight=2.0):
    """
    Weighted MSE: emphasize voxels where target == -1.

    Args:
        v_pred    : (B,D,H,W)
        v_target  : (B,D,H,W) with {-1,0,1}
        neg_weight: weight factor for -1 region

    Returns:
        scalar tensor
    """
    # base squared error
    mse = (v_pred - v_target.float())**2
    
    # build weight mask
    weight_mtx = torch.ones_like(v_target, dtype=torch.float32)
    weight_mtx[v_target != 0] = weight
    
    # apply weighting
    return (mse * weight_mtx).mean()


# ---------- Fast 3D SDF (signed distance field) ----------
@torch.jit.script
def sdf_cumsum_3d(mask: torch.Tensor):
    """
    Compute the approximate SDF of a binary 3-D mask by repeated cumsum.
    Negative inside, positive outside. Keeps gradients w.r.t. the soft mask.
    """
    b, _, d, h, w = mask.shape
    inside = mask.to(torch.bool)          # foreground voxels
    sdf = torch.full_like(mask, 1e4)      # initialise with large value

    # scan along D, H, W in both forward and backward directions
    for dim in (2, 3, 4):
        # forward scan
        fwd = torch.cumsum(~inside, dim=dim).float()

        # backward scan (reverse=True emulation for PT<1.9)
        rev_inside = torch.flip(~inside, dims=[dim])
        bwd = torch.flip(torch.cumsum(rev_inside, dim=dim), dims=[dim]).float()

        # keep closest distance
        sdf = torch.minimum(sdf, torch.minimum(fwd, bwd))

    # negate inside, positive outside
    sdf = sdf * inside - sdf * (~inside)
    return sdf


# ---------- Overall shape loss ----------
class ShapeLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred: torch.Tensor, label: torch.Tensor):
        """
        pred/label: 0~1 float tensor (B,1,D,H,W)  GPU
        """
        p_in = (pred > 0.5).float()
        g_in = (label > 0.5).float()

        sdf_p = sdf_cumsum_3d(p_in)
        sdf_g = sdf_cumsum_3d(g_in)

        # penalize only where pred ≠ label
        diff = (sdf_p - sdf_g).abs()
        mask = (p_in != g_in).float()
        loss = (mask * diff).mean()
        return loss


class HardSTE(torch.autograd.Function):
    """
    Straight-Through Estimator for hard thresholding.
    Forward : hard mask   (pred > 0.5)
    Backward: soft sigmoid slope to deliver gradients.
    """

    @staticmethod
    def forward(ctx, pred: torch.Tensor, tau: float = 5.0):
        ctx.save_for_backward(pred)
        ctx.tau = tau
        return (pred > 0.5).float()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        pred, = ctx.saved_tensors
        tau = ctx.tau
        prob = torch.sigmoid(tau * (pred - 0.5))
        grad = grad_output * prob * (1.0 - prob) * tau
        return grad, None


@torch.jit.script
def soft_sdf_3d(phi: torch.Tensor, eps: float = 1e-3):
    """
    Differentiable signed distance field (SDF) via 3×3×3 average pooling.
    Negative inside, positive outside, keeps gradients continuous.
    """
    pad = 1
    outside = F.avg_pool3d(1.0 - phi, 3, 1, pad)
    inside  = F.avg_pool3d(phi, 3, 1, pad)
    sdf = outside - inside
    return sdf / (sdf.abs() + eps) * sdf.abs()


def shape_loss(pred: torch.Tensor, label: torch.Tensor,
               ste_tau: float = 5.0, diff_thr: float = 0.05) -> torch.Tensor:
    """
    Shape loss with continuous gradients.
    Penalises SDF mismatch only where prediction differs from label.

    pred/label : soft occupancy 0~1, shape (B,1,D,H,W) on GPU
    return     : scalar loss
    """
    # hard mask forward, soft gradient backward
    p_in = HardSTE.apply(pred, ste_tau)
    g_in = HardSTE.apply(label, ste_tau)

    sdf_p = soft_sdf_3d(p_in)
    sdf_g = soft_sdf_3d(g_in)

    # focus on mismatch regions
    mask = ((pred - label).abs() > diff_thr).float()
    return (mask * (sdf_p - sdf_g).abs()).mean()


def ste_binarize(prob: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    # hard decision in forward
    hard = (prob >= threshold).float()
    # keep gradient from prob in backward
    return hard - prob.detach() + prob

def mse_with_threshold(v_pred: torch.Tensor, v_target: torch.Tensor, threshold: float = 0.5):
    """
    Args:
        v_pred   : (B, ...) predictions (0~1)
        v_target : (B, ...) labels {0,1}
    """
    prob = ste_binarize(v_pred, threshold=threshold)
    return ((prob - v_target.float()) ** 2).mean()


def custom_loss(pred, label, mask, alpha=1.0, beta=0.3, gamma=0.1):
    """
    pred: float tensor [B, 1, H, W]  (prediction, continuous values)
    label: int tensor [B, 1, H, W]  with values in {-1, 0, 1}
    mask: int tensor [B, 1, H, W]  with values in {0, 1}
    """

    # strict supervision where label == ±1
    strict_region = (label != 0).float()

    # mask-internal false positive (pred->1 inside mask)
    false_pos_mask_in = ((label == 0) & (mask == 1)).float()

    # mask-external false negative (pred->-1 outside mask)
    false_neg_mask_out = ((label == 0) & (mask == 0)).float()

    # background
    background = (label == 0).float()

    # weights
    weights = (
        alpha * strict_region +
        beta * (false_pos_mask_in + false_neg_mask_out) +
        gamma * (background - false_pos_mask_in - false_neg_mask_out)
    )

    # MSE with weights
    loss = ((pred - label.float()) ** 2) * weights
    return loss.mean()


def gradient_extreme_loss_3d(pred, label, k = 3):
    """
    3D tensor (B, D, H, W) → joint loss for
        1. voxel-wise gradient distribution alignment (MSE on 6-neighbour gradients)
        2. local extreme-value alignment (L1 on 3×3×3 patch max/min)

    Parameters
    ----------
    pred : torch.Tensor
        Predicted 3D map, shape (B, D, H, W).
    label : torch.Tensor
        Ground-truth 3D map, same shape.
    weight : float
        Regularisation strength for the joint term.

    Returns
    -------
    torch.Tensor
        Scalar joint loss (no grad required).
    """
    # ---- 1. gradient distribution: MSE on 6-neighbour gradients ----
    # 6-neighbour differences (D, H, W directions)
    grad_p = [pred - pred.roll(shifts=1, dims=d) for d in (1, 2, 3)]
    grad_l = [label - label.roll(shifts=1, dims=d) for d in (1, 2, 3)]
    # MSE on flattened gradients (voxel-wise distribution)
    grad_mse = sum(F.mse_loss(gp.view(gp.size(0), -1), gl.view(gl.size(0), -1))
                   for gp, gl in zip(grad_p, grad_l))

    # ---- 2. local extreme alignment: L1 on 3×3×3 patch max/min ----
    pad = k // 2
    # unfold → (B, k³, N_voxels)
    pred_patches = F.unfold(pred, kernel_size=k, padding=pad).transpose(1, 2)
    label_patches = F.unfold(label, kernel_size=k, padding=pad).transpose(1, 2)
    # L1 on patch max & min
    extreme_l1 = (
            torch.abs(pred_patches.max(dim=1)[0] - label_patches.max(dim=1)[0]) +
            torch.abs(pred_patches.min(dim=1)[0] - label_patches.min(dim=1)[0])
    ).mean()

    # ---- 3. joint loss ----
    return grad_mse + 0.05*extreme_l1


def flow_combined_loss(
    v_pred: torch.Tensor,
    v_target: torch.Tensor,
    x_t: torch.Tensor,
    threshold: float = 0.5
) -> torch.Tensor:
    """
    Combined loss: voxel-wise MSE + frequency loss + surface-normal loss.

    Args:
        v_pred   : (B,D,H,W) predicted logits
        v_target : (B,D,H,W) binary mask {0,1}
        x_t      : (B,D,H,W) binary context mask {0,1}
        threshold: binarization threshold for STE

    Returns:
        scalar tensor loss
    """
    # prob = torch.clamp(x_t + v_pred, 0.0, 1.0) # ste_binarize(x_t + v_pred, threshold=threshold)  # binarized prediction (STE)
    # tgt  = torch.clamp(x_t + v_target, 0.0, 1.0)
    
    # ----- Part 1: voxel-wise MSE -----

    mse_loss = F.mse_loss(v_pred, v_target.float()) # weighted_mse_loss(v_pred, v_target.float()) # 
    
    # # # ----- Part 2: distribution loss -----
    distribution_loss = gradient_extreme_loss_3d(v_pred, v_target.float())

    # # ----- Final combined loss -----
    total_loss = mse_loss  + 0.01*distribution_loss
    return total_loss


