import numpy as np
from scipy.ndimage import distance_transform_edt, binary_erosion, generate_binary_structure
from skimage.morphology import skeletonize
from skimage.measure import label, euler_number
import warnings

def compute_hd95(ref: np.ndarray, pred: np.ndarray, spacing: tuple) -> float:
    """
    Computes Hausdorff Distance 95th percentile.
    """
    # [FIX] Squeeze extra dimensions if present (e.g. channel dim 1)
    if ref.ndim > 3: ref = np.squeeze(ref)
    if pred.ndim > 3: pred = np.squeeze(pred)
    
    # [FIX] Handle spacing dimension mismatch
    # If spacing has 4 dims but image has 3, take last 3
    if len(spacing) != ref.ndim:
        # e.g. spacing=(999, 1.0, 1.0, 1.0) but image is (128, 128, 128)
        # nnU-Net sometimes prepends a large dummy spacing for 2D slices in 3D volume logic
        if len(spacing) > ref.ndim:
            spacing = spacing[-ref.ndim:]
    
    # Handle empty cases
    ref_sum = np.sum(ref)
    pred_sum = np.sum(pred)
    if ref_sum == 0 and pred_sum == 0:
        return 0.0
    if ref_sum == 0 or pred_sum == 0:
        # Return diagonal length as penalty instead of inf
        # Determine image physical diagonal
        if len(spacing) != ref.ndim:
             # Fallback if spacing is mismatch (should be handled above but good to be safe)
             effective_spacing = np.ones(ref.ndim)
        else:
             effective_spacing = np.array(spacing)
             
        spatial_shape = np.array(ref.shape)
        diagonal = np.sqrt(np.sum((spatial_shape * effective_spacing)**2))
        return float(diagonal)

    # Extract surfaces to reduce computation (optional, but EDT is on volume anyway)
    # Using EDT on inverted volume gives distance to nearest foreground pixel
    # dist_map_ref = distance_transform_edt(~ref, sampling=spacing) # Distance from pred to ref
    # dist_map_pred = distance_transform_edt(~pred, sampling=spacing) # Distance from ref to pred
    
    # Actually, we need distance FROM surface TO surface?
    # Standard definition: d(a, B) = min_{b in B} d(a, b).
    # If we use EDT(~pred), for a point 'a' in 'ref', it gives min dist to 'pred'.
    # But usually HD is defined on boundaries.
    
    # 1. Extract boundaries
    # Using 1-connectivity for erosion (cross shape)
    conn = generate_binary_structure(ref.ndim, 1)
    
    ref_border = ref ^ binary_erosion(ref, structure=conn)
    pred_border = pred ^ binary_erosion(pred, structure=conn)
    
    if np.sum(ref_border) == 0: ref_border = ref # Fallback if single pixel
    if np.sum(pred_border) == 0: pred_border = pred

    # 2. Compute Distance Transforms
    # sampling=spacing handles anisotropy
    dt_ref = distance_transform_edt(~ref_border, sampling=spacing)
    dt_pred = distance_transform_edt(~pred_border, sampling=spacing)

    # 3. Get distances at border points
    # d(pred_border_points -> ref_border)
    d1 = dt_ref[pred_border]
    # d(ref_border_points -> pred_border)
    d2 = dt_pred[ref_border]
    
    hd95 = 0.0
    if len(d1) > 0 and len(d2) > 0:
        hd95 = max(np.percentile(d1, 95), np.percentile(d2, 95))
    elif len(d1) > 0:
        hd95 = np.percentile(d1, 95)
    elif len(d2) > 0:
        hd95 = np.percentile(d2, 95)
        
    return float(hd95)


def compute_nsd(ref: np.ndarray, pred: np.ndarray, spacing: tuple, tolerance_mm: float = 1.0) -> float:
    """
    Computes NSD (Normalized Surface Dice) at a given tolerance (in mm).

    NSD = (|S_ref within tol of pred| + |S_pred within tol of ref|) / (|S_ref| + |S_pred|)
    where S_ref and S_pred are surface voxels.
    """
    # [FIX] Squeeze extra dimensions if present (e.g. channel dim 1)
    if ref.ndim > 3:
        ref = np.squeeze(ref)
    if pred.ndim > 3:
        pred = np.squeeze(pred)

    # [FIX] Handle spacing dimension mismatch
    if len(spacing) != ref.ndim and len(spacing) > ref.ndim:
        spacing = spacing[-ref.ndim:]

    ref_bool = ref.astype(bool)
    pred_bool = pred.astype(bool)

    # Handle empty cases
    ref_sum = np.sum(ref_bool)
    pred_sum = np.sum(pred_bool)
    if ref_sum == 0 and pred_sum == 0:
        return 1.0
    if ref_sum == 0 or pred_sum == 0:
        return 0.0

    conn = generate_binary_structure(ref_bool.ndim, 1)
    ref_border = ref_bool ^ binary_erosion(ref_bool, structure=conn)
    pred_border = pred_bool ^ binary_erosion(pred_bool, structure=conn)

    # fallback for tiny objects
    if np.sum(ref_border) == 0:
        ref_border = ref_bool
    if np.sum(pred_border) == 0:
        pred_border = pred_bool

    dt_ref = distance_transform_edt(~ref_border, sampling=spacing)
    dt_pred = distance_transform_edt(~pred_border, sampling=spacing)

    # Distances from one surface to the other surface
    d_pred_to_ref = dt_ref[pred_border]
    d_ref_to_pred = dt_pred[ref_border]

    if d_pred_to_ref.size == 0 or d_ref_to_pred.size == 0:
        return 0.0

    pred_close = np.sum(d_pred_to_ref <= tolerance_mm)
    ref_close = np.sum(d_ref_to_pred <= tolerance_mm)

    denom = d_pred_to_ref.size + d_ref_to_pred.size
    if denom == 0:
        return 0.0

    nsd = (pred_close + ref_close) / denom
    return float(nsd)

def compute_cldice(ref: np.ndarray, pred: np.ndarray) -> float:
    """
    Computes clDice (Centerline Dice).
    Ensure input is 3D binary. If 4D (C, D, H, W) or 5D, squeeze it.
    """
    # [FIX] Squeeze extra dimensions if present (e.g. channel dim 1)
    if ref.ndim > 3: ref = np.squeeze(ref)
    if pred.ndim > 3: pred = np.squeeze(pred)
    
    if np.sum(ref) == 0 and np.sum(pred) == 0:
        return 1.0
    if np.sum(ref) == 0 or np.sum(pred) == 0:
        return 0.0

    # Skeletonize
    # Ensure binary
    ref_bool = ref.astype(bool)
    pred_bool = pred.astype(bool)
    
    # skeletonize_3d is for 3D, skeletonize for 2D. 
    # skeletonize function in newer skimage handles 3D if method='lee' (available in >0.19?)
    # skeletonize_3d in old versions is in skimage.morphology
    
    try:
        ref_skel = skeletonize(ref_bool)
        pred_skel = skeletonize(pred_bool)
    except:
        # Fallback for old skimage or 3D specific
        # Try importing specific function if needed, or assume skeletonize works
        # If it fails, return NaN
        return np.nan

    # Tprec: Fraction of Pred Skeleton in Ref Mask
    t_prec = np.sum(pred_skel & ref_bool) / (np.sum(pred_skel) + 1e-6)
    
    # Tsens: Fraction of Ref Skeleton in Pred Mask
    t_sens = np.sum(ref_skel & pred_bool) / (np.sum(ref_skel) + 1e-6)
    
    if t_prec + t_sens == 0:
        return 0.0
        
    cldice = 2.0 * t_prec * t_sens / (t_prec + t_sens)
    return cldice

def compute_betti_estimation(ref: np.ndarray, pred: np.ndarray) -> dict:
    """
    Computes Betti number errors using Euler Characteristic approximation.
    chi = b0 - b1 + b2.
    Assuming b2 (voids) is negligible or cancelling out 
    gives b1 approx = b0 - chi.
    """
    results = {}
    
    # [FIX] Squeeze extra dimensions (Betti requires 2D or 3D input, not (1, D, H, W))
    if ref.ndim > 3: ref = np.squeeze(ref)
    if pred.ndim > 3: pred = np.squeeze(pred)

    ref_bool = ref.astype(bool)
    pred_bool = pred.astype(bool)
    
    # Betti 0 (Connected Components)
    # connectivity=None (default) typically includes diagonals? 
    # For 3D, connectivity 2 (26-neighbor)? Or 1 (6-neighbor)?
    # Standard: 26-neighbor (3^ndim - 1) for foreground usually.
    # skimage label default is 1 (cross).
    # Let's use 26-connectivity for 3D (connectivity=3 in skimage convention? no, connectivity ranges from 1 to ndim)
    # In skimage: connectivity 1 is nearest neighbors (6 in 3D). connectivity 3 is 26 in 3D.
    labels_ref, num_ref = label(ref_bool, return_num=True, connectivity=ref.ndim)
    labels_pred, num_pred = label(pred_bool, return_num=True, connectivity=pred.ndim)
    
    results['B0_Ref'] = num_ref
    results['B0_Pred'] = num_pred
    results['B0_Error'] = abs(num_ref - num_pred)
    
    # Euler Characteristic
    # connectivity should match.
    chi_ref = euler_number(ref_bool, connectivity=ref.ndim)
    chi_pred = euler_number(pred_bool, connectivity=pred.ndim)
    
    # Betti 1 Approximation (Loops)
    # B1 = B0 - chi (assuming B2=0)
    b1_ref = max(0, num_ref - chi_ref)
    b1_pred = max(0, num_pred - chi_pred)
    
    results['B1_Ref'] = b1_ref
    results['B1_Pred'] = b1_pred
    results['B1_Error'] = abs(b1_ref - b1_pred)
    
    return results
