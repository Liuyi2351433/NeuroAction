# FBM training and evaluation for NeuroAction.

"""Train and evaluate EEG-to-motion baselines on FBM.

For a single node with four GPUs, run from the repository root.

    torchrun --standalone --nproc_per_node 4 NeuroDyGait/train_baseline.py

For two nodes with four GPUs each, set MASTER_ADDR to the address of
the first node and use the same rendezvous port on both nodes.

    # First node
    torchrun --nproc_per_node 4 --nnodes 2 --node_rank 0 \\
             --master_addr "$MASTER_ADDR" --master_port 1234 NeuroDyGait/train_baseline.py

    # Second node
    torchrun --nproc_per_node 4 --nnodes 2 --node_rank 1 \\
             --master_addr "$MASTER_ADDR" --master_port 1234 NeuroDyGait/train_baseline.py

Clusters without InfiniBand may require NCCL_IB_DISABLE=1.
"""

import argparse
import inspect
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from scipy import linalg
from sklearn.metrics import mean_squared_error
from torch.distributed import destroy_process_group, init_process_group
from torch.nn.parallel import DistributedDataParallel as DDP

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from NeuroDyGait.models.contraDCN import EEGMotorContrastiveModel_multihead_intra
from NeuroDyGait.models.contrawr import ContraWR
from NeuroDyGait.models.EEGConformer import Conformer as EEGConformerBackbone
from NeuroDyGait.models.st_transformer import STTransformer
from NeuroDyGait.utils.utils import cosine_scheduler, get_metrics, prepare_FBM_dataset
from T2M.models.evaluator_wrapper import EvaluatorModelWrapper
from T2M.options.get_eval_option import get_opt

try:
    from MTRT.model import MTRT
    HAS_MTRT = True
except ImportError as e:
    print(f"[WARNING] Cannot import MTRT: {e}")
    HAS_MTRT = False

# Load the optional DeepConvNet baseline.
try:
    from NeuroDyGait.models.deepConvNet import deepConvNet
    HAS_EEG2GAIT = True
except ImportError as e:
    print(f"[WARNING] Cannot import EEG2Gait models: {e}")
    HAS_EEG2GAIT = False

# These models expect EEG with a singleton axis, [B, 1, C, T].
_UNSQUEEZE_MODELS = ['EEGMotorContrastive', 'deepConvNet']


# ================================================================
# Restore the time and feature axes of flat predictions.
# ================================================================
class FlatSeqWrapper(torch.nn.Module):
    """Adapt flat STTransformer predictions to the sequence interface.

    The backbone computes its own loss against a flat target [B, T * D].
    Flatten batch['Y'] before the forward pass. Training returns (loss, log),
    and evaluation restores the predictions to [B, T, D] alongside the loss.
    """

    def __init__(self, base: torch.nn.Module, T: int, D: int):
        super().__init__()
        self.base = base
        self.T = T
        self.D = D

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        return self.base.configure_optimizers(weight_decay, learning_rate, betas, device_type)

    def forward(self, batch, metrics=None):
        # Flatten Y from [B, T, D] to [B, T*D] to match the loss input.
        patched = dict(batch)
        Y_orig = batch['Y']                                   # [B, T, D]
        patched['Y'] = Y_orig.reshape(Y_orig.shape[0], -1)   # [B, T*D]

        result = self.base(patched, metrics)

        if not self.training:
            # During evaluation, the base model returns (loss_float, pred[B, T*D]).
            loss_val, pred_flat = result
            pred = pred_flat.reshape(-1, self.T, self.D)
            return loss_val, pred

        # During training, the base model returns (loss_tensor, log_dict).
        return result


# ================================================================
# EEGConformer with a regression head
# ================================================================
class EEGConformerRegressor(torch.nn.Module):
    """Regress [B, T_kin, motor_dim] motion sequences from EEGConformer features.

    The backbone produces [B, N_patches, emb_size]. Average over patches,
    map the pooled embedding to T_kin * motor_dim outputs with a two-layer MLP,
    and restore the time and feature axes.
    """

    def __init__(
        self,
        n_chans: int,
        motor_time_steps: int,
        motor_dim: int,
        emb_size: int = 128,
        depth: int = 4,
        time_patches: int = 10,
        num_heads: int = 8,
        attn_drop: float = 0.1,
        ff_drop: float = 0.1,
        patch_drop: float = 0.3,
        temporal_kernel: int = 10,
        loss_name: str = 'mse',
    ):
        super().__init__()
        self.T = motor_time_steps
        self.D = motor_dim

        self.backbone = EEGConformerBackbone(
            emb_size=emb_size,
            depth=depth,
            time_patches=time_patches,
            n_chans=n_chans,
            num_heads=num_heads,
            attn_drop=attn_drop,
            ff_drop=ff_drop,
            patch_drop=patch_drop,
            temporal_kernel=temporal_kernel,
        )
        # Use two linear layers to map the pooled embedding to 10,520 FBM outputs.
        _head_hidden = max(2048, emb_size * 4)
        self.head = torch.nn.Sequential(
            torch.nn.Linear(emb_size, _head_hidden),
            torch.nn.GELU(),
            torch.nn.Dropout(ff_drop),
            torch.nn.Linear(_head_hidden, motor_time_steps * motor_dim),
        )
        self.loss_fn = torch.nn.MSELoss() if loss_name == 'mse' else torch.nn.SmoothL1Loss()

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        param_dict = {pn: p for pn, p in self.named_parameters() if p.requires_grad}
        decay_params   = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params,   'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0},
        ]
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == 'cuda'
        optimizer = torch.optim.AdamW(
            optim_groups, lr=learning_rate, betas=betas,
            **(dict(fused=True) if use_fused else {})
        )
        return optimizer

    def forward(self, batch, metrics=None):
        x = batch['EEG']   # [B, C, T_eeg]
        Y = batch['Y']     # [B, T_kin, D]

        feat = self.backbone(x)       # [B, N_patches, emb_size]
        feat = feat.mean(dim=1)       # [B, emb_size]
        out  = self.head(feat)        # [B, T*D]
        out  = out.view(-1, self.T, self.D)   # [B, T, D]

        loss = self.loss_fn(out, Y)

        if not self.training:
            return loss.item(), out.to(torch.float32)

        results = {}
        if metrics is not None:
            with torch.amp.autocast('cuda', enabled=False):
                if 'r2' in metrics:
                    x_np = out.float().detach().cpu().numpy().reshape(-1, self.D)
                    Y_np = Y.cpu().numpy().reshape(-1, self.D)
                    results = get_metrics(x_np, Y_np, metrics, is_binary=False)

        log = {'train/total_loss': loss.item()}
        log.update({f'train/{k}': v for k, v in results.items()})
        return loss, log


# Import advanced motion metrics
try:
    from T2M.utils.metrics_motion import compute_all_motion_metrics
    HAS_MOTION_METRICS = True
except ImportError:
    HAS_MOTION_METRICS = False
    compute_all_motion_metrics = None
    print("[WARNING] Cannot import metrics_motion, advanced motion metrics will be skipped")

# Visualization imports
try:
    from T2M.utils.motion_process import recover_from_ric
    HAS_RECOVER = True
except ImportError:
    HAS_RECOVER = False
    print("[WARNING] Cannot import recover_from_ric, visualization will be skipped")

try:
    from T2M.visualization.visualize_npy_joints import visualize_npy_joints
    HAS_VISUALIZE = True
except ImportError:
    HAS_VISUALIZE = False
    print("[WARNING] Cannot import visualize_npy_joints, visualization will be skipped")

# ------------------------------------------------------------------
# Global state, initialized in init()
# ------------------------------------------------------------------
master_process = None
device = None
dtype = None
ctx = None
ddp = None
ddp_rank = None
ddp_world_size = None
ddp_local_rank = None
device_type = None


def init(args):
    """Initialize device, distributed environment, seed, and autocast context."""
    global ctx, master_process, ddp, ddp_world_size, ddp_rank
    global device, dtype, device_type, ddp_local_rank

    backend = "nccl"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Choose base training dtype; autocast dtype is configured separately
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        dtype = "bfloat16"
    elif torch.cuda.is_available():
        dtype = "float16"
    else:
        dtype = "float32"

    # ------------------------------------------------------------------
    # DDP initialization
    # ------------------------------------------------------------------
    ddp = int(os.environ.get("RANK", -1)) != -1
    if ddp:
        init_process_group(backend=backend)
        ddp_rank = int(os.environ["RANK"])
        ddp_local_rank = int(os.environ["LOCAL_RANK"])
        ddp_world_size = int(os.environ["WORLD_SIZE"])

        device = f"cuda:{ddp_local_rank}"
        torch.cuda.set_device(device)
        master_process = ddp_rank == 0
        seed_offset = ddp_rank
    else:
        ddp_rank = 0
        ddp_world_size = 1
        ddp_local_rank = 0
        master_process = True
        seed_offset = 0

    # Seed
    torch.manual_seed(args.seed + seed_offset)

    # Allow TF32 on supported hardware
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device_type = "cuda" if "cuda" in device else "cpu"

    # Autocast dtype
    if dtype == "bfloat16":
        ptdtype = torch.bfloat16
    elif dtype == "float16":
        ptdtype = torch.float16
    else:
        ptdtype = torch.float32

    ctx = nullcontext() if device_type == "cpu" else torch.amp.autocast(device_type=device_type, dtype=ptdtype)


def evaluate(model, dataloader, metrics, save_predntrue=False, out_dir=None, epoch=None):
    """
    Evaluate the model on a given dataloader and compute metrics.

    Args:
        model: PyTorch model, possibly wrapped in DDP.
        dataloader: validation or test DataLoader.
        metrics: list of metric names for get_metrics.
        save_predntrue: if True, rank 0 saves a pred+true .npy file.
        out_dir: output directory for saving visualizations (optional).
        epoch: current epoch number for naming visualization files (optional).

    Returns:
        log: dict with keys "test/metric_name" and "test/total_loss".
    """
    global ctx, model_name, ddp_rank

    model.eval()
    preds = []
    gts = []
    total_loss = []
    
    # For FID calculation
    motion_pred_list = []
    motion_annotation_list = []
    eval_wrapper = None
    calculate_fid = "fid" in metrics if metrics else False
    
    # For visualization
    vis_gt_data = None
    vis_pred_data = None
    vis_name = None
    draw_visualization = HAS_VISUALIZE and HAS_RECOVER and ddp_rank == 0

    with torch.no_grad():
        for batch in dataloader:
            eeg_data = batch["EEG_X"].float().to(device, non_blocking=True) if "EEG_X" in batch else None
            # Match the EEG shape to the selected model.
            # - Models in _UNSQUEEZE_MODELS expect [B, 1, C, T].
            # - ContraWR, STTransformer, MTRT, and EEGConformer expect [B, C, T].
            if args.model_type in _UNSQUEEZE_MODELS and eeg_data is not None:
                eeg_data = eeg_data.unsqueeze(1)  # [B, C, T] -> [B, 1, C, T]
            data = {
                "EEG": eeg_data,
                "domain": batch["domain"].to(device, non_blocking=True) if "domain" in batch else None,
                "Y": batch["Y"].to(device, non_blocking=True) if "Y" in batch else None,
            }

            with ctx:
                # Call each model with the arguments its forward method accepts.
                if args.model_type == 'EEGMotorContrastive':
                    loss, motor_pred = model(data)  # Returns (0, motor_pred) during evaluation.
                elif args.model_type == 'MTRT':
                    loss, motor_pred = model(data)  # MTRT returns (0, motor_pred) during evaluation.
                elif args.model_type in ['deepConvNet']:
                    loss, motor_pred = model(data, metrics=metrics)  # Pass the metric list to deepConvNet.
                else:
                    # ContraWR / STTransformer / EEGConformer
                    # Evaluation returns a scalar loss and predictions of shape [B, T, D].
                    loss, motor_pred = model(data)

            preds.append(motor_pred.detach().cpu().float())  # Convert to float32 for numpy compatibility
            gts.append(data["Y"].detach().cpu().float())  # Convert to float32 for numpy compatibility
            if isinstance(loss, torch.Tensor):
                total_loss.append(loss.item())
            else:
                total_loss.append(float(loss))  # The model already returned a scalar.
            
            # For visualization: collect first sample
            if draw_visualization and vis_gt_data is None:
                # motor_pred and Y are [B, timesteps, motor_dim]
                # We need [timesteps, motor_dim] format for visualization
                pred_motion_vis = motor_pred.detach().cpu().float()[0]  # [timesteps, motor_dim]
                gt_motion_vis = data["Y"].detach().cpu().float()[0]  # [timesteps, motor_dim]
                
                # Joint visualization requires 263-dimensional HumanML3D motion features.
                if pred_motion_vis.shape[-1] != 263:
                    draw_visualization = False
                    continue
                num_joints = 22
                
                if draw_visualization:
                    pred_motion_vis_np = pred_motion_vis.detach().cpu().numpy()
                    gt_motion_vis_np = gt_motion_vis.detach().cpu().numpy()
                    pred_denorm = dataloader.dataset.inv_transform(pred_motion_vis_np) # [timesteps, motor_dim]
                    gt_denorm = dataloader.dataset.inv_transform(gt_motion_vis_np)  # [timesteps, motor_dim]
                    
                    # Convert to [timesteps, num_joints, 3] format using recover_from_ric
                    try:
                        pred_xyz = recover_from_ric(torch.from_numpy(pred_denorm).float().to(device), num_joints)
                        gt_xyz   = recover_from_ric(torch.from_numpy(gt_denorm).float().to(device), num_joints)

                        vis_gt_data   = gt_xyz.detach().cpu().numpy()
                        vis_pred_data = pred_xyz.detach().cpu().numpy()
                        vis_name = f"sample_0"
                    except Exception as e:
                        print(f"Warning: Failed to recover from RIC: {e}, skipping visualization")
                        draw_visualization = False
            
            # For FID calculation: collect motion data
            if calculate_fid and ddp_rank == 0:
                # Initialize eval_wrapper if not done yet
                if eval_wrapper is None:
                    try:
                        # FBM uses t2m format (263 dim)
                        dataset_opt_path = './checkpoints/t2m/Comp_v6_KLD01/opt.txt'
                        if os.path.exists(dataset_opt_path):
                            wrapper_opt = get_opt(dataset_opt_path, device)
                            eval_wrapper = EvaluatorModelWrapper(wrapper_opt)
                        else:
                            print(f"Warning: FID evaluator opt file not found at {dataset_opt_path}, skipping FID calculation")
                            calculate_fid = False
                    except Exception as e:
                        print(f"Warning: Failed to initialize FID evaluator: {e}, skipping FID calculation")
                        calculate_fid = False
                
                if eval_wrapper is not None:
                    # motor_pred and Y are [B, timesteps, motor_dim]
                    # For FID, we need to convert to [B, timesteps, 263] format
                    # If motor_dim != 263, raise error
                    pred_motion = motor_pred.detach().cpu().float()  # [B, timesteps, motor_dim]
                    gt_motion = data["Y"].detach().cpu().float()  # [B, timesteps, motor_dim]
                    
                    # If motor_dim != 263, raise error
                    if pred_motion.shape[-1] != 263:
                        raise ValueError(f"Motor dimension mismatch: expected 263, got {pred_motion.shape[-1]}")
                    if gt_motion.shape[-1] != 263:
                        raise ValueError(f"Motor dimension mismatch: expected 263, got {gt_motion.shape[-1]}")
                    
                    # Move to device for eval_wrapper
                    pred_motion = pred_motion.to(device)
                    gt_motion = gt_motion.to(device)
                    
                    # Get motion lengths (assuming all timesteps are valid)
                    m_length_pred = torch.full((pred_motion.shape[0],), pred_motion.shape[1], dtype=torch.long, device=device)
                    m_length_gt = torch.full((gt_motion.shape[0],), gt_motion.shape[1], dtype=torch.long, device=device)
                    
                    # Get motion embeddings
                    em_pred = eval_wrapper.get_motion_embeddings(pred_motion, m_length_pred)
                    em_gt = eval_wrapper.get_motion_embeddings(gt_motion, m_length_gt)
                    
                    motion_pred_list.append(em_pred)
                    motion_annotation_list.append(em_gt)

    preds = torch.cat(preds, dim=0)  # [N, timesteps, motor_dim]
    gts = torch.cat(gts, dim=0)  # [N, timesteps, motor_dim]
    avg_loss = float(np.mean(total_loss))

    # Optionally save predictions and labels on rank 0
    if ddp_rank == 0 and save_predntrue:
        tmp = torch.stack([preds, gts], dim=1)
        np.save(f"predntrue_{tmp.shape[0]}.npy", tmp.numpy())
        print(f"Rank 0 saved predntrue_{tmp.shape[0]}.npy")

    # Metric computation - handle 3D tensors [N, timesteps, motor_dim]
    # Evaluate R2, PCC, RMSE, MSE, and MAE on the ten selected joints.
    results_intra = {}
    preds_2d_end = None  # Reuse these position slices for MSE and MAE.
    gts_2d_end = None
    if metrics:
        # Reshape 3D to 2D for get_metrics: [N, timesteps, motor_dim] -> [N * timesteps, motor_dim]
        preds_2d = preds.numpy().reshape(-1, preds.shape[-1])  # [N * timesteps, motor_dim]
        gts_2d = gts.numpy().reshape(-1, gts.shape[-1])  # [N * timesteps, motor_dim]

        # Extract the same position coordinates for all five metrics.
        if preds.shape[-1] == 263:
            # Position indices in the root-relative coordinate (RIC) features.
            # Lower limbs include LKnee, RKnee, LHeel, RHeel, LFoot, and RFoot.
            # Upper limbs include LElbow, RElbow, LWrist, and RWrist.
            end_effector_pos_dims = [
                # LKnee, RKnee, LHeel, RHeel, LFoot, RFoot
                13, 14, 15,  # LKnee xyz
                16, 17, 18,  # RKnee xyz
                22, 23, 24,  # LHeel xyz
                25, 26, 27,  # RHeel xyz
                31, 32, 33,  # LFoot xyz
                34, 35, 36,  # RFoot xyz
                # LElbow, RElbow, LWrist, RWrist
                55, 56, 57,  # LElbow xyz
                58, 59, 60,  # RElbow xyz
                61, 62, 63,  # LWrist xyz
                64, 65, 66   # RWrist xyz
            ]  # Ten joints with three coordinates each.

            # Select only the end-effector positions.
            preds_2d_end = preds_2d[:, end_effector_pos_dims]  # [N*timesteps, 30]
            gts_2d_end = gts_2d[:, end_effector_pos_dims]  # [N*timesteps, 30]

            if "r2" in metrics:
                results_intra = get_metrics(preds_2d_end, gts_2d_end, metrics, is_binary=False)
        elif "r2" in metrics:
            results_intra = get_metrics(preds_2d, gts_2d, metrics, is_binary=False)
        elif "f1_weighted" not in metrics:
            results_intra = get_metrics(torch.sigmoid(torch.from_numpy(preds_2d)).numpy(), gts_2d, metrics, is_binary=True)
        else:
            results_intra = get_metrics(preds_2d, gts_2d, metrics, is_binary=False)

    # Compute position MSE and MAE on the same joints as section 3 of eval_trans.py.
    mse_pos, mae_pos = 0.0, 0.0
    if preds_2d_end is not None and gts_2d_end is not None:
        try:
            # Use the same coordinates for mean squared error and PCC.
            mse_per_dim = mean_squared_error(gts_2d_end, preds_2d_end, multioutput='raw_values')
            mse_pos = float(np.mean(mse_per_dim))
        except Exception as e:
            print(f"Warning: Failed to calculate MSE: {e}")

        try:
            # Use the same coordinates for mean absolute error and PCC.
            mae_per_dim = np.mean(np.abs(preds_2d_end - gts_2d_end), axis=0)  # [30]
            mae_pos = float(np.mean(mae_per_dim))
        except Exception as e:
            print(f"Warning: Failed to calculate MAE(pos): {e}")
    
    # 4. ADE, FDE, and rotation MAE for the ten selected joints
    ade_val, fde_val, mae_val = 0.0, 0.0, 0.0
    if preds.shape[-1] == 263:  # Only compute for 263-dim motion data
        # preds and gts are [N, timesteps, 263]
        gt_motions_full = gts  # [N, timesteps, 263]
        pred_motions_full = preds  # [N, timesteps, 263]
        
        # Use the position indices of these ten joints for ADE and FDE.
        end_effector_pos_dims = [
            # LKnee, RKnee, LHeel, RHeel, LFoot, RFoot
            13, 14, 15,  # LKnee xyz
            16, 17, 18,  # RKnee xyz
            22, 23, 24,  # LHeel xyz
            25, 26, 27,  # RHeel xyz
            31, 32, 33,  # LFoot xyz
            34, 35, 36,  # RFoot xyz
            # LElbow, RElbow, LWrist, RWrist
            55, 56, 57,  # LElbow xyz
            58, 59, 60,  # RElbow xyz
            61, 62, 63,  # LWrist xyz
            64, 65, 66   # RWrist xyz
        ]  # Ten joints with three coordinates each.
        
        # Use positions of shape [N, timesteps, 30] for ADE.
        gt_ric = gt_motions_full[:, :, end_effector_pos_dims]  # [N, timesteps, 30]
        pred_ric = pred_motions_full[:, :, end_effector_pos_dims]  # [N, timesteps, 30]
        
        # Average the per-frame Euclidean distance over time.
        diff_ric = pred_ric - gt_ric  # [N, timesteps, 30]
        dist_per_frame = torch.linalg.norm(diff_ric, dim=-1)  # [N, timesteps]
        ade_val = float(dist_per_frame.mean())
        
        # FDE uses only the final frame.
        fde_val = float(dist_per_frame[:, -1].mean())
        
        # Select the rotation features for the same ten joints.
        end_effector_rot_dims = [
            # LKnee, RKnee, LHeel, RHeel, LFoot, RFoot
            85, 86, 87, 88, 89, 90,  # LKnee 6d
            91, 92, 93, 94, 95, 96,  # RKnee 6d
            103, 104, 105, 106, 107, 108,  # LHeel 6d
            109, 110, 111, 112, 113, 114,  # RHeel 6d
            121, 122, 123, 124, 125, 126,  # LFoot 6d
            127, 128, 129, 130, 131, 132,  # RFoot 6d
            # LElbow, RElbow, LWrist, RWrist
            169, 170, 171, 172, 173, 174,  # LElbow 6d
            175, 176, 177, 178, 179, 180,  # RElbow 6d
            181, 182, 183, 184, 185, 186,  # LWrist 6d
            187, 188, 189, 190, 191, 192   # RWrist 6d
        ]  # Ten joints with six rotation features each.
        
        # Use rotations of shape [N, timesteps, 60] for MAE.
        gt_rot = gt_motions_full[:, :, end_effector_rot_dims]  # [N, timesteps, 60]
        pred_rot = pred_motions_full[:, :, end_effector_rot_dims]  # [N, timesteps, 60]
        
        # Compute Euclidean distances between the 6D rotation vectors.
        diff_rot = pred_rot - gt_rot  # [N, timesteps, 60]
        # Reshape to [N, timesteps, 10, 6] to measure each joint separately.
        diff_rot_reshaped = diff_rot.reshape(-1, diff_rot.shape[1], 10, 6)  # [N, timesteps, 10, 6]
        dist_rot_per_joint = torch.linalg.norm(diff_rot_reshaped, dim=-1)  # [N, timesteps, 10]
        mae_val = float(dist_rot_per_joint.mean())
    
    # Calculate FID if requested
    fid = None
    if calculate_fid and eval_wrapper is not None and len(motion_pred_list) > 0 and ddp_rank == 0:
        try:
            # Concatenate all motion embeddings
            motion_annotation_np = torch.cat(motion_annotation_list, dim=0).cpu().float().numpy()  # [N, dim_coemb_hidden]
            motion_pred_np = torch.cat(motion_pred_list, dim=0).cpu().float().numpy()  # [N, dim_coemb_hidden]
            
            # Calculate activation statistics
            def calculate_activation_statistics(activations):
                mu = np.mean(activations, axis=0)
                cov = np.cov(activations, rowvar=False)
                return mu, cov
            
            gt_mu, gt_cov = calculate_activation_statistics(motion_annotation_np)
            mu, cov = calculate_activation_statistics(motion_pred_np)
            
            # Calculate FID
            def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
                mu1 = np.atleast_1d(mu1)
                mu2 = np.atleast_1d(mu2)
                sigma1 = np.atleast_2d(sigma1)
                sigma2 = np.atleast_2d(sigma2)
                
                assert mu1.shape == mu2.shape, 'Training and test mean vectors have different lengths'
                assert sigma1.shape == sigma2.shape, 'Training and test covariances have different dimensions'
                
                diff = mu1 - mu2
                
                # Product might be almost singular
                covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
                if not np.isfinite(covmean).all():
                    msg = ('fid calculation produces singular product; adding %s to diagonal of cov estimates') % eps
                    print(msg)
                    offset = np.eye(sigma1.shape[0]) * eps
                    covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
                
                # Numerical error might give slight imaginary component
                if np.iscomplexobj(covmean):
                    if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
                        m = np.max(np.abs(covmean.imag))
                        raise ValueError('Imaginary component {}'.format(m))
                    covmean = covmean.real
                
                tr_covmean = np.trace(covmean)
                
                return (diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean)
            
            fid = calculate_frechet_distance(gt_mu, gt_cov, mu, cov)
            print(f"FID: {fid:.5f}")
        except Exception as e:
            print(f"Warning: Failed to calculate FID: {e}")
            fid = None

    log = {"test/total_loss": avg_loss}
     
    for k, v in results_intra.items():
        log[f"test/{k}"] = v
    
    if fid is not None:
        log["test/fid"] = fid
    
    # Add MSE(pos), MAE(pos), ADE, FDE, MAE(rot) to log
    log["test/mse_pos"] = mse_pos
    log["test/mae_pos"] = mae_pos
    log["test/ade"] = ade_val
    log["test/fde"] = fde_val
    log["test/mae_rot"] = mae_val
    
    # 5. Motion quality metrics
    # Include diversity, precision, and recall in the motion evaluation.
    if HAS_MOTION_METRICS and preds.shape[-1] == 263 and ddp_rank == 0:
        try:
            # Initialize the embedding model for diversity, precision, and recall.
            if eval_wrapper is None:
                try:
                    dataset_opt_path = './checkpoints/t2m/Comp_v6_KLD01/opt.txt'
                    if os.path.exists(dataset_opt_path):
                        wrapper_opt = get_opt(dataset_opt_path, device)
                        eval_wrapper = EvaluatorModelWrapper(wrapper_opt)
                        print(f"[INFO] Initialized eval_wrapper for advanced metrics calculation")
                    else:
                        print(f"Warning: FID evaluator opt file not found at {dataset_opt_path}, skipping advanced metrics")
                except Exception as e:
                    print(f"Warning: Failed to initialize eval_wrapper: {e}, skipping advanced metrics")
            
            # All motion sequences have the same length.
            m_length_full = torch.full((pred_motions_full.shape[0],), pred_motions_full.shape[1], 
                                      dtype=torch.long, device=pred_motions_full.device)
            
            # Compute the motion quality metrics.
            motion_quality_metrics = compute_all_motion_metrics(
                pred=pred_motions_full, 
                gt=gt_motions_full,
                eval_wrapper=eval_wrapper,  # Pass the evaluator as in the main model.
                m_length_pred=m_length_full,
                m_length_gt=m_length_full,
                fs=args.motion_fps,
                compute_diversity=True,
                compute_pr=True
            )
            
            # Use the same metric names across all runs.
            for k, v in motion_quality_metrics.items():
                log[f"test/{k}"] = v  # Match the main model by omitting the motion_ prefix.
            
            # Print a consistent summary across models.
            if master_process:
                print(f"--> Motion Quality Metrics: "
                      f"ContactF1={motion_quality_metrics.get('contact_f1', 0):.4f}, "
                      f"PSD={motion_quality_metrics.get('psd', 0):.4f}, "
                      f"Diversity={motion_quality_metrics.get('diversity', 0):.4f}, "
                      f"Precision={motion_quality_metrics.get('precision', 0):.4f}, "
                      f"Recall={motion_quality_metrics.get('recall', 0):.4f}")
                    
        except Exception as e:
            if master_process:
                print(f"Warning: Failed to compute motion quality metrics: {e}")
                import traceback
                print(traceback.format_exc())
    
    # Visualization - only every 10 epochs
    if draw_visualization and vis_gt_data is not None and vis_pred_data is not None:
        # Only visualize every 10 epochs (epoch 0, 10, 20, 30, ...)
        should_visualize = (epoch is None) or (epoch % 100 == 0)
        
        if should_visualize:
            try:
                if out_dir is None:
                    # Use default output directory
                    out_dir = os.path.join(os.path.dirname(__file__), 'visualizations')
                vis_dir = os.path.join(out_dir, 'visualizations')
                os.makedirs(vis_dir, exist_ok=True)
                
                # Create filename with epoch if provided
                if epoch is not None:
                    name_suffix = f"epoch_{epoch}_{vis_name}"
                else:
                    name_suffix = vis_name
                
                # Save GT npy file
                gt_npy_path = os.path.join(vis_dir, f'{name_suffix}_gt.npy')
                np.save(gt_npy_path, vis_gt_data)
                
                # Save prediction npy file
                pred_npy_path = os.path.join(vis_dir, f'{name_suffix}_pred.npy')
                np.save(pred_npy_path, vis_pred_data)
                
                # Render the reference motion at the configured frame rate.
                try:
                    visualize_npy_joints(gt_npy_path, output_dir=vis_dir, fps=args.motion_fps)
                    print(f"Visualized GT: {gt_npy_path}")
                except Exception as e:
                    print(f"Warning: Failed to visualize GT {vis_name}: {e}")
                
                # Visualize prediction
                try:
                    visualize_npy_joints(pred_npy_path, output_dir=vis_dir, fps=args.motion_fps)
                    print(f"Visualized Pred: {pred_npy_path}")
                except Exception as e:
                    print(f"Warning: Failed to visualize Pred {vis_name}: {e}")
            except Exception as e:
                print(f"Warning: Failed to save/visualize: {e}")
        else:
            if ddp_rank == 0:
                print(f"Skipping visualization for epoch {epoch} (only visualizing every 10 epochs)")

    model.train()
    return log


def main(args):
    global master_process, ddp, ddp_world_size, ddp_rank, device, dtype, device_type, ddp_local_rank

    init(args)

    checkpoint_out_dir = os.path.join(args.out_dir, args.dataset, model_name)
    if master_process:
        os.makedirs(checkpoint_out_dir, exist_ok=True)
        print("Preparing dataloader...")
    
    # Infer the default EEG channel count from the dataset name.
    if args.eeg_channels is None:
        if 'FBM' in args.dataset.upper():
            args.eeg_channels = 59
            if master_process:
                print(f"[INFO] 检测到FBM数据集，自动设置EEG通道数为59")
        elif 'MOVE4AS' in args.dataset.upper() or 'MOVE' in args.dataset.upper():
            args.eeg_channels = 15
            if master_process:
                print(f"[INFO] 检测到Move4AS数据集，自动设置EEG通道数为15")
        else:
            args.eeg_channels = 59  # Default channel count
            if master_process:
                print(f"[WARNING] 未能检测数据集类型，默认使用59通道")
    
    if master_process:
        print(f"[CONFIG] EEG通道数: {args.eeg_channels}")
        print(f"[CONFIG] EEG时间步: {args.eeg_time_steps}")
        print(f"[CONFIG] 运动输出长度: {args.motor_time_steps}")
        print(f"[CONFIG] 运动维度: {args.motor_dim}")


    # Use the subject IDs supplied on the command line.
    train_subjects = args.train_subjects
    test_subjects = args.test_subjects
        
    # Apply the requested training and test sessions.
    dataset_train, dataset_test = prepare_FBM_dataset(
            args.dataset_dir, 
            train_subjects=train_subjects,
            test_subjects=test_subjects,
            train_sessions=args.train_sessions,
            test_sessions=args.test_sessions
    )
    if master_process:
            print("args.dataset_dir:", args.dataset_dir)
            print(f"Train subjects: {train_subjects}, sessions: {args.train_sessions}")
            print(f"Test subjects: {test_subjects}, sessions: {args.test_sessions}")
            print(f"len(train): {len(dataset_train)}")
            print(f"len(test):  {len(dataset_test)}")

    metrics = ["r2", "rmse", "pearsonr", "fid"]
    monitor = "rmse"
    if master_process:
        print("Finished dataset preparation.")

    # ------------------------------------------------------------------
    # DataLoaders and samplers
    # ------------------------------------------------------------------
    if ddp:
        sampler_train = torch.utils.data.DistributedSampler(
            dataset_train, num_replicas=ddp_world_size, rank=ddp_rank, shuffle=True
        )
        data_loader_train = torch.utils.data.DataLoader(
            dataset_train,
            sampler=sampler_train,
            batch_size=args.batch_size,
            num_workers=10,
            pin_memory=True,
            drop_last=True,
        )

        sampler_test = torch.utils.data.SequentialSampler(dataset_test)
        data_loader_test = torch.utils.data.DataLoader(
            dataset_test,
            sampler=sampler_test,
            batch_size=int(1.5 * args.batch_size),
            num_workers=10,
            pin_memory=True,
            drop_last=False,
        )
    else:
        data_loader_train = torch.utils.data.DataLoader(
            dataset_train,
            batch_size=args.batch_size,
            num_workers=0,
            pin_memory=False,
            drop_last=True,
            shuffle=True,
        )
        data_loader_test = torch.utils.data.DataLoader(
            dataset_test,
            batch_size=int(1.5 * args.batch_size),
            num_workers=0,
            pin_memory=False,
            drop_last=False,
            shuffle=False,
        )

    # ------------------------------------------------------------------
    # Model construction
    # ------------------------------------------------------------------
    save_filename = f"ckpt_{args.model_type}_baseline"
    
    # Initialize the selected baseline.
    if args.model_type == 'ContraWR':
        # Explicitly set fft and steps to ensure hop_length > 0
        # fft=eeg_time_steps, steps=20 -> hop_length = eeg_time_steps // 20
        model = ContraWR(
            in_channels=args.eeg_channels,
            fft=args.eeg_time_steps,
            steps=20,  # Must be <= fft to ensure hop_length > 0
            loss_name='mse',
            timesteps=args.motor_time_steps,
            motor_dim=args.motor_dim,
            dropout=args.dropout,
        ).float().to(device)
    elif args.model_type == 'EEGMotorContrastive':
        model = EEGMotorContrastiveModel_multihead_intra(
            num_eeg_channels=args.eeg_channels,
            eeg_time_steps=args.eeg_time_steps,
            motor_time_steps=args.motor_time_steps,
            embed_dim=args.embed_dim,
            motor_input_dim=args.motor_dim,
            kernel_width=5,
            pool_width=2,
            nFiltLaterLayer=[20, 40, 80, 160,320],
            dropout_p=args.dropout,
            max_norm=2,
            contrastive_margin=1.0,
            n_domains=args.n_domains,
        ).float().to(device)
    elif args.model_type == 'MTRT':
        if not HAS_MTRT:
            raise ImportError("MTRT model not available. Please check the MTRT directory.")
        model = MTRT(
            eeg_channels=args.eeg_channels,
            eeg_time_steps=args.eeg_time_steps,
            motor_time_steps=args.motor_time_steps,
            motor_dim=args.motor_dim,
            model_dim=args.mtrt_model_dim,
            n_heads=args.mtrt_n_heads,
            num_encoder_layers=args.mtrt_num_encoder_layers,
            num_decoder_layers=args.mtrt_num_decoder_layers,
        ).float().to(device)
    elif args.model_type == 'deepConvNet':
        if not HAS_EEG2GAIT:
            raise ImportError("deepConvNet model not available.")
        # Configure deepConvNet from the input dimensions.
        nChan = args.eeg_channels
        nTime = args.eeg_time_steps
        pool_width = 2  # Limit how quickly pooling reduces the time axis.
        poolSize = {
            "LocalLayers": [(1, pool_width), (1, pool_width), (1, pool_width)],
            "GlobalLayers": (1, pool_width),
        }
        # Keep the convolution kernel within the pooled sequence length.
        # Four pooling layers reduce the time axis by pool_width ** 4.
        # For example, 200 // (2 ** 4) leaves 12 time steps.
        final_time_dim = nTime // (pool_width ** 4)
        kernel_width = min(max(nTime // 20, 3), final_time_dim)  # Cap the width at the remaining time steps.
        localKernalSize = {
            "LocalLayers": [(1, kernel_width), (1, kernel_width), (1, kernel_width)],
            "GlobalLayers": (1, kernel_width),
        }
        model = deepConvNet(
            nChan=nChan,
            nTime=nTime,
            poolSize=poolSize,
            localKernalSize=localKernalSize,
            motor_time_steps=args.motor_time_steps,
            motor_dim=args.motor_dim,
            dropout=args.dropout  # Use the requested dropout rate.
        ).float().to(device)

    elif args.model_type == 'STTransformer':
        # FlatSeqWrapper flattens Y and restores [B, T_kin, motor_dim] for evaluation.
        _n_out = args.motor_time_steps * args.motor_dim
        _base = STTransformer(
            emb_size=args.st_emb_size,
            depth=args.st_depth,
            n_classes=_n_out,
            channel_legnth=args.eeg_time_steps,
            n_channels=args.eeg_channels,
            loss_name='mse',
        )
        # FBM requires 10,520 outputs from the pooled embedding.
        # Expand the prediction head without changing the convolution or Transformer layers.
        _st_head_hidden = max(2048, args.st_emb_size * 4)
        _base.classification = torch.nn.Sequential(
            torch.nn.ELU(),
            torch.nn.Linear(args.st_emb_size, _st_head_hidden),
            torch.nn.GELU(),
            torch.nn.Dropout(0.3),
            torch.nn.Linear(_st_head_hidden, _n_out),
        )
        if master_process:
            print(f"[STTransformer] classification head: {args.st_emb_size} → {_st_head_hidden} → {_n_out}")
        model = FlatSeqWrapper(_base, args.motor_time_steps, args.motor_dim).float().to(device)

    elif args.model_type == 'EEGConformer':
        model = EEGConformerRegressor(
            n_chans=args.eeg_channels,
            motor_time_steps=args.motor_time_steps,
            motor_dim=args.motor_dim,
            emb_size=args.conf_emb_size,
            depth=args.conf_depth,
            time_patches=args.conf_time_patches,
            num_heads=args.conf_num_heads,
            attn_drop=args.conf_attn_drop,
            ff_drop=args.conf_ff_drop,
            patch_drop=args.conf_patch_drop,
            temporal_kernel=args.conf_temporal_kernel,
            loss_name='mse',
        ).float().to(device)

    else:
        raise ValueError(f"Unknown model type: {args.model_type}")


    # ------------------------------------------------------------------
    # Resume or start from scratch
    # ------------------------------------------------------------------
    if args.resume and os.path.exists(os.path.join(checkpoint_out_dir, save_filename + ".pt")):
        init_from = "resume"
    else:
        init_from = "scratch"

    with open(log_txt, "a") as f:
        f.write("init_from: " + init_from + "\n")

    iter_num = 0
    save_filename_test = f"ckpt_{args.model_type}_baseline_best"
    save_filename_val  = f"ckpt_{args.model_type}_baseline_best"

    best_test_monitor_metric = float("inf")

    checkpoint = None
    if init_from == "resume":
        ckpt_path = os.path.join(checkpoint_out_dir, save_filename + ".pt")
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        iter_num = checkpoint.get("iter_num", 0)
        start_epoch = checkpoint["epoch"] + 1
        # Older checkpoints may store FID in the same field.
        if checkpoint.get("monitor") == monitor:
            best_test_monitor_metric = checkpoint.get("best_test_monitor_metric", best_test_monitor_metric)

        with open(log_txt, "a") as f:
            f.write(f"resume from {ckpt_path}\n")
            f.write(f"start_epoch: {start_epoch}\n")
    else:
        start_epoch = 0

    model.to(device)

    # GradScaler is only useful when training with float16
    scaler = torch.cuda.amp.GradScaler(enabled=(dtype == "float16"))

    # Optimizer
    optimizer = model.configure_optimizers(
        args.weight_decay, args.learning_rate, (args.beta1, args.beta2), device_type
    )
    if init_from == "resume" and checkpoint is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
    checkpoint = None  # free memory

    # Optional torch.compile
    if args.compile:
        if master_process:
            print("Compiling the model... (this may take a while)")
            with open(log_txt, "a") as f:
                f.write("Compiling the model...\n")
        model = torch.compile(model)

    # Wrap with DDP if needed
    if ddp:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DDP(model, device_ids=[ddp_local_rank], find_unused_parameters=True)


    # LR schedule for Stage I
    num_training_steps_per_epoch = max(1, len(dataset_train) // (args.batch_size * ddp_world_size))
    lr_schedule_values = cosine_scheduler(
        args.learning_rate,
        args.min_lr,
        args.epochs,
        num_training_steps_per_epoch,
        warmup_epochs=args.warmup_epochs,
    )
    
    # LR schedule for Stage II (if Stage II epochs exist)
    stage2_epochs = max(0, args.epochs - args.frozen_epoch)
    if stage2_epochs > 0:
        # Calculate remaining steps for Stage II
        stage2_steps = stage2_epochs * num_training_steps_per_epoch
        lr_schedule_values_stage2 = cosine_scheduler(
            args.p2_learning_rate,
            args.p2_min_lr,
            stage2_epochs,
            num_training_steps_per_epoch,
            warmup_epochs=0,  # No warmup for Stage II
        )
    else:
        lr_schedule_values_stage2 = None

    raw_model = model.module if ddp else model

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    for epoch in range(start_epoch, args.epochs):
        # Dynamic ratio calculation (following train_contra_FBM.py pattern)
        if epoch < 2:
            ratio = 5
        else:
            ratio = min(epoch * 2, args.batch_size)
        
        if ddp:
            # Ensure different shuffling across epochs
            data_loader_train.sampler.set_epoch(epoch)

        for step, batch in enumerate(data_loader_train):
            eeg_data = batch["EEG_X"].float().to(device, non_blocking=True) if "EEG_X" in batch else None
            # Match the EEG shape to the selected model.
            # - Models in _UNSQUEEZE_MODELS expect [B, 1, C, T].
            # - ContraWR, STTransformer, MTRT, and EEGConformer expect [B, C, T].
            if args.model_type in _UNSQUEEZE_MODELS and eeg_data is not None:
                eeg_data = eeg_data.unsqueeze(1)  # [B, C, T] -> [B, 1, C, T]
            data = {
                "EEG": eeg_data,
                "domain": batch["domain"].to(device, non_blocking=True) if "domain" in batch else None,
                "Y": batch["Y"].to(device, non_blocking=True) if "Y" in batch else None,
            }

            # Learning rate for this iteration
            if epoch < args.frozen_epoch:
                # Stage I: use Stage I learning rate schedule
                if args.decay_lr:
                    lr = lr_schedule_values[iter_num]
                else:
                    lr = args.learning_rate
            else:
                # Stage II: use Stage II learning rate schedule
                if args.decay_lr and lr_schedule_values_stage2 is not None:
                    # Calculate Stage II iteration number (starting from 0)
                    stage2_iter = iter_num - (args.frozen_epoch * num_training_steps_per_epoch)
                    if stage2_iter >= 0 and stage2_iter < len(lr_schedule_values_stage2):
                        lr = lr_schedule_values_stage2[stage2_iter]
                    else:
                        lr = args.p2_min_lr  # Use min LR if out of range
                else:
                    lr = args.p2_learning_rate

            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

            # In DDP, sync gradients only at the last accumulation step
            if ddp:
                model.require_backward_grad_sync = (step + 1) % args.gradient_accumulation_steps == 0

            # Configure loss weights for warmup vs full training
            with ctx:
                # Call each model with the arguments its forward method accepts.
                if args.model_type == 'EEGMotorContrastive':
                    # Loss weights and sampling ratio for EEGMotorContrastiveModel_multihead_intra.
                    loss, log = model(
                        data,
                        ratio=ratio,
                        contrastive_weight=args.contrastive_weight,
                        reconstruction_weight=args.reconstruction_weight,
                        prediction_weight=args.prediction_weight,
                        alignment_weight=args.alignment_weight,
                        loss_cross_weight=args.loss_cross_weight,
                    )
                elif args.model_type == 'MTRT':
                    # MTRT reports only mse_loss during training. R2 and RMSE are evaluated separately.
                    loss, log = model(data)
                elif args.model_type in ['deepConvNet']:
                    # Pass the metric list to deepConvNet.
                    loss, log = model(data, metrics=metrics)
                else:
                    # ContraWR / STTransformer / EEGConformer
                    loss, log = model(data, metrics=metrics)
                loss = loss / args.gradient_accumulation_steps

            # Backward with gradient scaling (if enabled)
            scaler.scale(loss).backward()
            if (step + 1) % args.gradient_accumulation_steps == 0:
                if args.grad_clip != 0.0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            # Logging
            if (iter_num + 1) % args.log_interval == 0 and master_process:
                msg = f"Epoch {epoch} step [{step + 1}/{num_training_steps_per_epoch}]: "
                for k, v in log.items():
                    msg += f"{k.split('/')[-1]} {v:.4f}, "
                print(msg[:-2])
                with open(log_txt, "a") as f:
                    f.write(msg[:-2] + "\n")

            iter_num += 1

        # ------------------------------------------------------------------
        # End-of-epoch evaluation (only test set)
        # ------------------------------------------------------------------
        log_test = evaluate(model, data_loader_test, metrics, out_dir=checkpoint_out_dir, epoch=epoch)

        if master_process:
            print("=" * 10)
            with open(log_txt, "a") as f:
                f.write("=" * 10 + "\n")

            msg = "Test Evaluation: "
            for k, v in log_test.items():
                msg += f"{k.split('/')[-1]} {v:.4f}, "
            print(msg[:-2])
            print("=" * 10)
            with open(log_txt, "a") as f:
                f.write(msg[:-2] + "\n")
                tmp_time = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
                f.write(f"end time: {tmp_time}\n")

        test_rmse = log_test.get(f"test/{monitor}", float("inf"))
        test_is_better = test_rmse < best_test_monitor_metric
        if test_is_better:
            best_test_monitor_metric = test_rmse

        # ------------------------------------------------------------------
        # Checkpoint saving
        # ------------------------------------------------------------------
        if master_process:
            checkpoint = {
                "model": raw_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "iter_num": iter_num,
                "epoch": epoch,
                "args": vars(args),
                "monitor": monitor,
                "best_test_monitor_metric": best_test_monitor_metric,
            }

            # Save the best snapshot only when test RMSE decreases.
            if test_is_better:
                checkpoint_test = {**checkpoint, **log_test}
                torch.save(checkpoint_test, os.path.join(checkpoint_out_dir, save_filename_test + ".pt"))

            # Periodic epoch-tagged checkpoints
            if (epoch + 1) % args.save_ckpt_freq == 0:
                print(f"saving checkpoint {epoch} to {checkpoint_out_dir}")
                with open(log_txt, "a") as f:
                    f.write(f"saving checkpoint {epoch} to {checkpoint_out_dir}\n")

                torch.save(checkpoint, os.path.join(checkpoint_out_dir, save_filename + f"_{epoch}.pt"))
    if ddp:
        destroy_process_group()


def get_args():
    """Define CLI arguments, only keeping those used by this script."""
    parser = argparse.ArgumentParser("ContraDCN training script (MoBI/FBM)", add_help=False)

    # Paths and logging
    parser.add_argument("--out_dir", default="/content/results/", help="Output directory for logs and checkpoints.")
    parser.add_argument("--dataset_dir", default="/content/FBM/", help="Dataset root path.")
    parser.add_argument("--log_interval", default=10, type=int, help="Steps between logging to stdout/file.")
    parser.add_argument("--dataset", default="FBM", help="Dataset name: 'MoBI' or 'Move4AS'.")

    # Training hyperparameters
    parser.add_argument("--gradient_accumulation_steps", default=1, type=int)
    parser.add_argument("--batch_size", default=256, type=int)
    parser.add_argument("--epochs", default=50, type=int)
    parser.add_argument("--warmup_epochs", default=5, type=int)
    parser.add_argument("--save_ckpt_freq", default=10, type=int)

    # FBM Stage I learning rates: Max LR = 1e-4, Min LR = 1e-5
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Stage I max learning rate (FBM: 1e-4).")
    parser.add_argument("--min_lr", type=float, default=1e-6, help="Stage I min learning rate (FBM: 1e-5).")
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--grad_clip", type=float, default=2.0, help="Gradient clipping threshold (0.0 disables).")

    parser.add_argument("--decay_lr", action="store_true", default=False)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--frozen_epoch", default=50, type=int, help="Epoch at which to switch to Stage II.")

    # Compilation / model settings
    parser.add_argument("--compile", action="store_true", help="Use torch.compile.")
    parser.add_argument("--start_name", default="1", help="Subject index start (for logging only).")
    parser.add_argument("--model_name", default="ContraWR", help="Model name.")
    parser.add_argument("--model_type", default="ContraWR",
                       choices=[
                           "ContraWR", "EEGMotorContrastive", "MTRT",
                           "deepConvNet",
                           "STTransformer", "EEGConformer",
                       ],
                       help="Model type to train.")
    
    # EEGMotorContrastive model parameters
    parser.add_argument("--embed_dim", default=256, type=int, help="Embedding dimension for EEGMotorContrastive")
    parser.add_argument("--dropout", default=0.1, type=float, help="Dropout rate for EEGMotorContrastive, deepConvNet and the FBM ContraWR readout")
    parser.add_argument("--n_domains", default=20, type=int, help="Number of domains for EEGMotorContrastive")
    # Note: contra_ratio is now computed dynamically in the training loop: ratio = 5 (epoch<2) else min(epoch*2, batch_size)
    parser.add_argument("--contrastive_weight", default=1.0, type=float, help="Contrastive loss weight")
    parser.add_argument("--reconstruction_weight", default=1.0, type=float, help="Reconstruction loss weight")
    parser.add_argument("--prediction_weight", default=0.1, type=float, help="Prediction loss weight")
    parser.add_argument("--alignment_weight", default=0.0, type=float, help="Alignment loss weight")
    parser.add_argument("--loss_cross_weight", default=0.0, type=float, help="Cross-domain loss weight")
    
    # MTRT model parameters
    parser.add_argument("--mtrt_model_dim", default=256, type=int, help="Model dimension for MTRT (default: 256)")
    parser.add_argument("--mtrt_n_heads", default=8, type=int, help="Number of attention heads for MTRT (default: 8)")
    parser.add_argument("--mtrt_num_encoder_layers", default=6, type=int, help="Number of encoder layers for MTRT (default: 6)")
    parser.add_argument("--mtrt_num_decoder_layers", default=6, type=int, help="Number of decoder layers for MTRT (default: 6)")

    # ── STTransformer ──────────────────────────────────────────────
    parser.add_argument('--st_emb_size', default=256, type=int,
                        help='STTransformer token embedding dim')
    parser.add_argument('--st_depth',   default=3,   type=int,
                        help='STTransformer Transformer 层数')

    # ── EEGConformer ───────────────────────────────────────────────
    parser.add_argument('--conf_emb_size',       default=256, type=int,
                        help='EEGConformer token embedding dim')
    parser.add_argument('--conf_depth',          default=4,   type=int,
                        help='EEGConformer Transformer 层数')
    parser.add_argument('--conf_time_patches',   default=10,  type=int,
                        help='EEGConformer 时间 patch 数（token 数）')
    parser.add_argument('--conf_num_heads',      default=8,   type=int,
                        help='EEGConformer 注意力头数')
    parser.add_argument('--conf_attn_drop',      default=0.1, type=float)
    parser.add_argument('--conf_ff_drop',        default=0.1, type=float)
    parser.add_argument('--conf_patch_drop',     default=0.1, type=float)
    parser.add_argument('--conf_temporal_kernel',default=10,  type=int,
                        help='EEGConformer PatchEmbedding 时间卷积核大小')

    # Data dimensions
    parser.add_argument("--eeg_channels", default=None, type=int, help="Number of EEG channels (default: auto-detect from dataset, FBM=59, Move4AS=15)")
    parser.add_argument("--eeg_time_steps", default=200, type=int, help="EEG time steps (default: 200)")
    parser.add_argument("--motor_time_steps", default=40, type=int, help="Motor output sequence length (default: 40)")
    parser.add_argument("--motor_dim", default=263, type=int, help="Motor output dimension (default: 263)")
    
    # Training and test subjects and sessions
    parser.add_argument("--train_subjects", type=str, nargs='+', default=['10'], help="List of subject IDs for training (e.g., 02 03 04)")
    parser.add_argument("--test_subjects", type=str, nargs='+', default=['10'], help="List of subject IDs for testing (e.g., 10)")
    parser.add_argument("--train_sessions", type=str, nargs='+', default=['01', '02', '03', '04', '05', '06', '07', '08', '09'], help="List of session IDs for training")
    parser.add_argument("--test_sessions", type=str, nargs='+', default=['11'], help="List of session IDs for testing")
    
    # Motion metrics
    parser.add_argument("--motion_fps", type=float, default=20.0, help="Motion sampling rate in Hz (FBM=20.0, Move4AS may differ)")

    # FBM Stage II learning rates: Max LR = 5e-5, Min LR = 5e-6
    parser.add_argument("--p2_learning_rate", default=5e-5, type=float, help="Stage II max learning rate (FBM: 5e-5).")
    parser.add_argument("--p2_min_lr", default=5e-6, type=float, help="Stage II min learning rate (FBM: 5e-6).")
    parser.add_argument("--resume", action="store_true", help="Resume training from checkpoint.")

    return parser.parse_args()


if __name__ == "__main__":
    args = get_args()
    model_name = args.model_name

    start_time = time.strftime("%m-%d-%H-%M-%S", time.localtime())
    log_txt = f"/content/{model_name}_{args.dataset}_{start_time}.txt"

    main(args)
