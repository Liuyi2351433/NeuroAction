# NeuroAction-specific evaluation utilities for 263-D FBM motion sequences.
# Compute spectral, contact and embedding-based metrics for the main model and baselines.

"""
Advanced Motion Quality Metrics for EEG-to-Motion Evaluation

This module provides specialized metrics for evaluating motion generation quality,
particularly useful for detecting mode collapse, diversity issues, and physical plausibility.

Input format: pred, gt are torch.Tensor [B, T, 263]
    - B: batch size
    - T: temporal length (frames)
    - 263: motion feature dimensions (see dimension mapping below)

Dimension Mapping (263-D Motion Features):
    - ROOT (0:4): root position XZ, Y height, Y velocity
    - RIC (4:67): root-relative joint positions (21 joints × 3)
    - ROT6D (67:193): 6D rotation representation (21 joints × 6)
    - VEL (193:259): local velocities (22 joints × 3)
    - FC (259:263): foot contact (4 binary indicators)
"""

from typing import Dict, List, Optional, Union

import numpy as np
import torch
from scipy.signal import welch


# ============================================================================
# Dimension Index Constants (Based on 263-D Motion Feature Table)
# ============================================================================

ROOT = slice(0, 4)          # Root: XZ position, Y height, Y velocity
RIC = slice(4, 67)          # Root-relative positions: 21 joints × 3
ROT6D = slice(67, 193)      # 6D rotation: 21 joints × 6
VEL = slice(193, 259)       # Local velocities: 22 joints × 3
FC = slice(259, 263)        # Foot contact: 4 binary indicators

# Root velocity components (within ROOT block)
ROOT_VX = 1  # Root linear velocity X
ROOT_VZ = 2  # Root linear velocity Z

# Foot velocity sub-slices (within VEL block, each 3D)
# Based on joint order: LHeel(7), RHeel(8), LFoot(10), RFoot(11)
VEL_LHEEL = slice(214, 217)  # VEL[7*3:8*3] = [21:24] in VEL = [214:217] in 263
VEL_RHEEL = slice(217, 220)  # VEL[8*3:9*3]
VEL_LFOOT = slice(223, 226)  # VEL[10*3:11*3]
VEL_RFOOT = slice(226, 229)  # VEL[11*3:12*3]

# Hand velocity sub-slices (within VEL block, each 3D)
# Based on joint order: LHand(20), RHand(21)
VEL_LHAND = slice(253, 256)  # VEL[20*3:21*3] = [60:63] in VEL = [253:256] in 263
VEL_RHAND = slice(256, 259)  # VEL[21*3:22*3] = [63:66] in VEL = [256:259] in 263


# ============================================================================
# 1. Velocity & Acceleration RMSE
# ============================================================================

def rmse(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Compute Root Mean Square Error between two tensors."""
    return torch.sqrt(torch.mean((x - y) ** 2) + eps)


def vel_acc_rmse(pred: torch.Tensor, gt: torch.Tensor) -> Dict[str, float]:
    """
    Compute velocity and acceleration RMSE using pre-computed local velocities.
    
    Args:
        pred: [B, T, 263] predicted motion
        gt: [B, T, 263] ground truth motion
    
    Returns:
        dict with:
            - vel_rmse: RMSE on local velocities
            - acc_rmse: RMSE on accelerations (time derivative of velocities)
    """
    pred_v = pred[..., VEL]  # [B, T, 66]
    gt_v = gt[..., VEL]
    
    # Velocity RMSE
    vel_rmse_val = rmse(pred_v, gt_v)
    
    # Acceleration: time derivative of velocity
    pred_a = pred_v[:, 1:, :] - pred_v[:, :-1, :]  # [B, T-1, 66]
    gt_a = gt_v[:, 1:, :] - gt_v[:, :-1, :]
    acc_rmse_val = rmse(pred_a, gt_a)
    
    return {
        "vel_rmse": float(vel_rmse_val),
        "acc_rmse": float(acc_rmse_val)
    }


# ============================================================================
# 2. Power Spectral Density (PSD) Distance
# ============================================================================

def _psd_welch_1d(x: np.ndarray, fs: float, nperseg: int = 256) -> tuple:
    """Compute Power Spectral Density using Welch's method for 1D signal."""
    f, Pxx = welch(x, fs=fs, nperseg=min(nperseg, len(x)))
    return f, Pxx


def psd_distance(pred: torch.Tensor, 
                gt: torch.Tensor, 
                fs: float = 20.0,
                dims: Optional[List[int]] = None,
                nperseg: int = 256,
                dist: str = "l2") -> Dict[str, Union[float, List[float]]]:
    """
    Compute Power Spectral Density distance on key motion dimensions.
    
    This metric captures rhythmic/phase differences that are invariant to 
    mean offsets and translations, making it sensitive to mode collapse
    that produces constant or low-frequency motion.
    
    Args:
        pred: [B, T, 263] predicted motion
        gt: [B, T, 263] ground truth motion
        fs: sampling frequency (Hz), default 20.0
        dims: list of dimension indices to evaluate (default: root + foot velocities)
        nperseg: FFT window size for Welch's method
        dist: distance metric, "l2" or "kl"
    
    Returns:
        dict with:
            - psd_dist_mean: mean distance across all samples and dimensions
            - psd_dist_all: list of individual distances
    """
    if dims is None:
        # Default: foot + hand velocities (sensitive to movement rhythm)
        # Exclude root translation and include the distal hand joints.
        dims = []
        # Foot velocities
        dims += list(range(VEL_LHEEL.start, VEL_LHEEL.stop))
        dims += list(range(VEL_RHEEL.start, VEL_RHEEL.stop))
        dims += list(range(VEL_LFOOT.start, VEL_LFOOT.stop))
        dims += list(range(VEL_RFOOT.start, VEL_RFOOT.stop))
        # Hand velocities
        dims += list(range(VEL_LHAND.start, VEL_LHAND.stop))
        dims += list(range(VEL_RHAND.start, VEL_RHAND.stop))
    
    pred_np = pred.detach().cpu().numpy()
    gt_np = gt.detach().cpu().numpy()
    
    dists = []
    for b in range(pred_np.shape[0]):
        for d in dims:
            f1, P1 = _psd_welch_1d(pred_np[b, :, d], fs=fs, nperseg=nperseg)
            f2, P2 = _psd_welch_1d(gt_np[b, :, d], fs=fs, nperseg=nperseg)
            
            # Ensure same length
            m = min(len(P1), len(P2))
            P1 = P1[:m]
            P2 = P2[:m]
            
            # Normalize to probability distributions
            p1 = P1 / (P1.sum() + 1e-12)
            p2 = P2 / (P2.sum() + 1e-12)
            
            # Compute distance
            if dist == "l2":
                dval = np.sqrt(np.mean((p1 - p2) ** 2))
            elif dist == "kl":
                dval = np.sum(p2 * (np.log(p2 + 1e-12) - np.log(p1 + 1e-12)))
            else:
                raise ValueError(f"dist must be 'l2' or 'kl', got {dist}")
            
            dists.append(dval)
    
    return {
        "psd_dist_mean": float(np.mean(dists)),
        "psd_dist_all": dists
    }


# ============================================================================
# 3. Foot Skating & Contact Consistency
# ============================================================================

def foot_skating(pred: torch.Tensor, eps: float = 1e-8) -> Dict[str, float]:
    """
    Compute foot skating metric: horizontal speed during ground contact.
    
    Foot skating occurs when feet slide on the ground during contact phase.
    Lower values indicate better physical plausibility.
    
    Args:
        pred: [B, T, 263] predicted motion (uses predicted contact + velocity)
    
    Returns:
        dict with:
            - foot_skate_L: left foot skating
            - foot_skate_R: right foot skating
            - foot_skate_mean: average skating
    """
    fc = pred[..., FC]  # [B, T, 4]: LHeel, LFoot, RHeel, RFoot
    
    def horiz_speed(vxyz: torch.Tensor) -> torch.Tensor:
        """Compute horizontal speed from 3D velocity (ignoring Y)."""
        vx = vxyz[..., 0]
        vz = vxyz[..., 2]
        return torch.sqrt(vx * vx + vz * vz + eps)
    
    # Extract foot velocities
    v_lheel = pred[..., VEL_LHEEL]  # [B, T, 3]
    v_lfoot = pred[..., VEL_LFOOT]
    v_rheel = pred[..., VEL_RHEEL]
    v_rfoot = pred[..., VEL_RFOOT]
    
    # Compute horizontal speeds
    sp_l = 0.5 * (horiz_speed(v_lheel) + horiz_speed(v_lfoot))  # [B, T]
    sp_r = 0.5 * (horiz_speed(v_rheel) + horiz_speed(v_rfoot))
    
    # Contact masks: left = (LHeel OR LFoot), right = (RHeel OR RFoot)
    c_l = torch.clamp(fc[..., 0] + fc[..., 1], 0, 1)  # [B, T]
    c_r = torch.clamp(fc[..., 2] + fc[..., 3], 0, 1)
    
    # Mean speed during contact (avoid division by zero)
    skate_l = (sp_l * c_l).sum() / (c_l.sum() + eps)
    skate_r = (sp_r * c_r).sum() / (c_r.sum() + eps)
    
    return {
        "foot_skate_L": float(skate_l),
        "foot_skate_R": float(skate_r),
        "foot_skate_mean": float(0.5 * (skate_l + skate_r))
    }


def contact_f1_iou(pred: torch.Tensor, 
                  gt: torch.Tensor, 
                  thresh: float = 0.5, 
                  eps: float = 1e-8) -> Dict[str, float]:
    """
    Compute F1 score and IoU for foot contact consistency.
    
    Measures whether the predicted contact events align with ground truth.
    Low values indicate incorrect contact timing (common in mean pose collapse).
    
    Args:
        pred: [B, T, 263] predicted motion
        gt: [B, T, 263] ground truth motion
        thresh: threshold for binarizing contact (default 0.5)
    
    Returns:
        dict with:
            - contact_f1: F1 score (micro-average over all 4 contacts)
            - contact_iou: Intersection over Union
            - contact_precision: Precision
            - contact_recall: Recall
    """
    p = (pred[..., FC] > thresh).float()  # [B, T, 4]
    g = (gt[..., FC] > thresh).float()
    
    # Micro-average over all four foot contacts
    tp = (p * g).sum()
    fp = (p * (1 - g)).sum()
    fn = ((1 - p) * g).sum()
    
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    
    # IoU
    inter = (p * g).sum()
    union = torch.clamp(p + g, 0, 1).sum()
    iou = inter / (union + eps)
    
    return {
        "contact_f1": float(f1),
        "contact_iou": float(iou),
        "contact_precision": float(precision),
        "contact_recall": float(recall)
    }


# ============================================================================
# 4. Effective Rank & PCA Energy (Detect Mode Collapse)
# ============================================================================

def effective_rank_metrics(x: torch.Tensor, 
                          use_dims: Optional[slice] = None, 
                          eps: float = 1e-12) -> Dict[str, float]:
    """
    Compute Effective Rank and Top-1 Energy via SVD to detect mode collapse.
    
    Effective Rank measures the intrinsic dimensionality of motion variations.
    Low effective rank indicates mode collapse (e.g., constant motion or
    motion along a single principal direction).
    
    Args:
        x: [B, T, 263] motion sequences
        use_dims: dimensions to use for rank computation
                  Recommended: RIC+ROT6D (slice(4,193)) to focus on pose, not translation
    
    Returns:
        dict with:
            - top1_energy: fraction of variance explained by first principal component
            - effective_rank: exp(-sum(p*log(p))) where p are normalized singular values
    """
    if use_dims is None:
        use_dims = slice(4, 193)  # RIC + ROT6D (focus on pose, not root translation)
    
    B, T, _ = x.shape
    vals_top1 = []
    vals_reff = []
    
    for b in range(B):
        X = x[b, :, use_dims]                # [T, D]
        X = X - X.mean(dim=0, keepdim=True)  # Center over time
        
        # SVD: X = U @ diag(S) @ Vh
        U, S, Vh = torch.linalg.svd(X, full_matrices=False)  # S: [min(T,D)]
        
        # Energy (squared singular values)
        e = S ** 2
        top1 = e[0] / (e.sum() + eps)
        
        # Effective rank via entropy
        p = S / (S.sum() + eps)
        H = -(p * torch.log(p + eps)).sum()
        reff = torch.exp(H)
        
        vals_top1.append(top1)
        vals_reff.append(reff)
    
    return {
        "top1_energy": float(torch.stack(vals_top1).mean()),
        "effective_rank": float(torch.stack(vals_reff).mean())
    }


# ============================================================================
# 5. Diversity (Average Pairwise Distance)
# ============================================================================

def average_pairwise_distance(features: torch.Tensor, 
                             max_pairs: int = 20000) -> torch.Tensor:
    """
    Compute Average Pairwise Distance (APD) for diversity measurement.
    
    Low APD indicates mode collapse (all outputs are similar).
    Should be computed on evaluator embeddings for scale consistency.
    
    Args:
        features: [N, D] feature embeddings (from motion encoder)
        max_pairs: maximum number of pairs to sample for efficiency
    
    Returns:
        APD: scalar tensor
    """
    N = features.shape[0]
    if N < 2:
        return torch.tensor(0.0, device=features.device)
    
    # If small enough, compute full distance matrix
    if N * (N - 1) // 2 <= max_pairs:
        d = torch.cdist(features, features)  # [N, N]
        # Extract upper triangle (without diagonal)
        apd = d.triu(diagonal=1).sum() * 2.0 / (N * (N - 1))
        return apd
    
    # Otherwise, sample pairs
    idx_i = torch.randint(0, N, (max_pairs,), device=features.device)
    idx_j = torch.randint(0, N, (max_pairs,), device=features.device)
    mask = idx_i != idx_j
    idx_i, idx_j = idx_i[mask], idx_j[mask]
    dist = torch.norm(features[idx_i] - features[idx_j], dim=-1)
    return dist.mean()


# ============================================================================
# 6. Precision & Recall (Coverage)
# ============================================================================

def pr_coverage_knn(real_feat: torch.Tensor, 
                   gen_feat: torch.Tensor, 
                   k: int = 5) -> Dict[str, float]:
    """
    Compute Precision and Recall (Coverage) using k-NN based manifold estimation.
    
    - Precision: fraction of generated samples covered by real manifold
    - Recall: fraction of real samples covered by generated manifold
    
    Low precision = generating out-of-distribution samples
    Low recall = mode collapse (missing modes from real distribution)
    
    Args:
        real_feat: [N, D] real motion embeddings
        gen_feat: [M, D] generated motion embeddings
        k: number of nearest neighbors for radius estimation
    
    Returns:
        dict with:
            - precision: fraction of generated samples within real manifold
            - recall: fraction of real samples covered by generated samples
    """
    N = real_feat.shape[0]
    M = gen_feat.shape[0]
    
    # Pairwise distances
    d_rr = torch.cdist(real_feat, real_feat)  # [N, N]
    d_rg = torch.cdist(real_feat, gen_feat)   # [N, M]
    
    # eps_i: distance to k-th nearest neighbor in real (excluding self)
    d_sorted, _ = torch.sort(d_rr, dim=1)
    kk = min(k + 1, d_sorted.shape[1] - 1)  # +1 to skip self
    eps = d_sorted[:, kk]  # [N]
    
    # Recall/Coverage: for each real i, exists gen j s.t. d(r_i, g_j) <= eps_i
    covered_real = (d_rg <= eps[:, None]).any(dim=1).float()
    recall = covered_real.mean()
    
    # Precision: for each gen j, exists real i s.t. d(r_i, g_j) <= eps_i
    covered_gen = (d_rg <= eps[:, None]).any(dim=0).float()
    precision = covered_gen.mean()
    
    return {
        "precision": float(precision),
        "recall": float(recall)
    }


# ============================================================================
# 7. Action Classification Accuracy & Confidence
# ============================================================================

# ============================================================================
# Unified Interface
# ============================================================================

def compute_all_motion_metrics(pred: torch.Tensor,
                               gt: torch.Tensor,
                               eval_wrapper=None,
                               m_length_pred: Optional[torch.Tensor] = None,
                               m_length_gt: Optional[torch.Tensor] = None,
                               fs: float = 20.0,
                               compute_diversity: bool = True,
                               compute_pr: bool = True) -> Dict[str, float]:
    """
    Compute essential motion quality metrics.
    
    Args:
        pred: [B, T, 263] predicted motion sequences
        gt: [B, T, 263] ground truth motion sequences
        eval_wrapper: motion evaluator for computing embeddings (for diversity, PR)
        m_length_pred: [B] actual sequence lengths for pred (optional)
        m_length_gt: [B] actual sequence lengths for gt (optional)
        fs: sampling frequency (Hz)
        compute_diversity: whether to compute diversity (requires eval_wrapper)
        compute_pr: whether to compute precision/recall (requires eval_wrapper)
    
    Returns:
        dict with selected metrics:
            - contact_f1: foot contact F1 score
            - psd: PSD distance (rhythmic difference)
            - diversity: generation diversity (if eval_wrapper provided)
            - precision: generation precision (if eval_wrapper provided)
            - recall: generation recall (if eval_wrapper provided)
    """
    metrics = {}
    
    # 1. PSD Distance (rhythmic/frequency difference)
    psd_result = psd_distance(pred, gt, fs=fs)
    metrics["psd"] = psd_result["psd_dist_mean"]
    
    # 2. Foot Contact F1
    contact_metrics = contact_f1_iou(pred, gt)
    metrics["contact_f1"] = contact_metrics["contact_f1"]
    
    # 3. Diversity, Precision/Recall (require embeddings)
    if eval_wrapper is not None:
        # Get motion embeddings
        with torch.no_grad():
            if m_length_pred is None:
                m_length_pred = torch.full((pred.shape[0],), pred.shape[1], 
                                          dtype=torch.long, device=pred.device)
            if m_length_gt is None:
                m_length_gt = torch.full((gt.shape[0],), gt.shape[1], 
                                        dtype=torch.long, device=gt.device)
            
            em_pred = eval_wrapper.get_motion_embeddings(pred, m_length_pred)
            em_gt = eval_wrapper.get_motion_embeddings(gt, m_length_gt)
        
        # Diversity (on generated samples)
        if compute_diversity:
            apd = average_pairwise_distance(em_pred)
            metrics["diversity"] = float(apd)
        
        # Precision & Recall
        if compute_pr:
            pr_metrics = pr_coverage_knn(em_gt, em_pred, k=5)
            metrics["precision"] = float(pr_metrics["precision"])
            metrics["recall"] = float(pr_metrics["recall"])
    
    return metrics


# ============================================================================
# Helper: Quick Evaluation
# ============================================================================

def quick_eval_motion_quality(pred: torch.Tensor, 
                              gt: torch.Tensor, 
                              fs: float = 20.0) -> Dict[str, float]:
    """
    Quick evaluation with core metrics (no embeddings required).
    
    Args:
        pred: [B, T, 263] predicted motion
        gt: [B, T, 263] ground truth motion
        fs: sampling frequency (Hz)
    
    Returns:
        dict with core metrics
    """
    metrics = {}
    
    # Core motion metrics
    metrics.update(vel_acc_rmse(pred, gt))
    metrics.update(foot_skating(pred))
    metrics.update(contact_f1_iou(pred, gt))
    metrics.update(effective_rank_metrics(pred))
    
    # PSD distance (only mean)
    psd_result = psd_distance(pred, gt, fs=fs)
    metrics["psd_dist_mean"] = psd_result["psd_dist_mean"]
    
    return metrics

