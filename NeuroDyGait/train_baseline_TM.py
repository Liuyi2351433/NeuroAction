# TM and FR training and evaluation for NeuroAction.

"""Train EEG baselines on low-dimensional kinematic sequences.

PickleLoader_TM pairs EEG [B, C, T_eeg] with targets [B, T_kin, D].
Set motor_dim to 6 for TM, 3 for FR, or 8 for FBM8. This entry point
uses per-channel PCC, RMSE, and R2, then averages across channels.
Checkpoint selection minimizes RMSE. FID and visualization are disabled.

The training loop follows train_baseline.py for model construction,
optimization, learning rate scheduling, DDP, and checkpointing.
Available models include ContraWR, EEGMotorContrastive, MTRT,
deepConvNet, STTransformer, and EEGConformer.

MTRT returns zero loss during evaluation and logs only mse_loss during
training. The evaluation routine computes metrics from the predictions.
ContraWR handles the residual in its own ResBlock implementation.

Run from the repository root for a single TM subject.

    python -m NeuroDyGait.train_baseline_TM \\
        --dataset_dir /content/TM/ \\
        --meta_dir    /content/TM_meta/ \\
        --train_subjects 01 \\
        --test_subjects  01 \\
        --train_sessions 01 02 \\
        --test_sessions  03 \\
        --motor_dim 6 \\
        --motor_time_steps 40 \\
        --model_type STTransformer \\
        --epochs 50
"""

import argparse
import inspect
import os
import sys
import time
import warnings
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr
from sklearn.metrics import r2_score
from torch.distributed import destroy_process_group, init_process_group
from torch.nn.parallel import DistributedDataParallel as DDP

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from NeuroDyGait.models.contraDCN import EEGMotorContrastiveModel_multihead_intra
from NeuroDyGait.models.contrawr import ContraWR
from NeuroDyGait.models.EEGConformer import Conformer as EEGConformerBackbone
from NeuroDyGait.models.st_transformer import STTransformer
from NeuroDyGait.pkl_dataset import PickleLoader_TM
from NeuroDyGait.utils.utils import cosine_scheduler, get_metrics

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

warnings.filterwarnings('ignore')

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
    map the pooled embedding to T_kin * motor_dim outputs with a linear layer,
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
        self.head = torch.nn.Linear(emb_size, motor_time_steps * motor_dim)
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

# ---------------------------------------------------------------
# Global state for training and distributed execution
# ---------------------------------------------------------------
master_process   = True
ddp              = False
ddp_world_size   = 1
ddp_rank         = 0
ddp_local_rank   = 0
device           = 'cuda' if torch.cuda.is_available() else 'cpu'
dtype            = 'float32'
device_type      = 'cuda' if 'cuda' in device else 'cpu'
ctx              = nullcontext()
model_name       = 'lowdim_baseline'
args             = None   # set in main()


def init(cfg):
    """Initialize distributed training and autocast as in train_baseline.py."""
    global master_process, ddp, ddp_world_size, ddp_rank, ddp_local_rank
    global device, dtype, device_type, ctx, args

    args = cfg
    ddp  = int(os.environ.get('RANK', -1)) != -1

    if ddp:
        init_process_group(backend='nccl')
        ddp_rank       = int(os.environ['RANK'])
        ddp_local_rank = int(os.environ['LOCAL_RANK'])
        ddp_world_size = int(os.environ['WORLD_SIZE'])
        device         = f'cuda:{ddp_local_rank}'
        torch.cuda.set_device(device)
        master_process = (ddp_rank == 0)
    else:
        master_process = True
        ddp_world_size = 1

    device_type = 'cuda' if 'cuda' in device else 'cpu'
    ptdtype     = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
    ctx         = (
        nullcontext()
        if device_type == 'cpu'
        else torch.amp.autocast(device_type=device_type, dtype=ptdtype)
    )

    torch.manual_seed(cfg.seed + ddp_rank)
    np.random.seed(cfg.seed + ddp_rank)


# ---------------------------------------------------------------
# Prepare the training and test datasets.
# ---------------------------------------------------------------
def prepare_lowdim_dataset(
    data_dir: str,
    meta_dir: str,
    train_subjects,
    test_subjects,
    train_sessions=None,
    test_sessions=None,
):
    """Build training and test datasets with low-dimensional targets."""
    dataset_train = PickleLoader_TM(
        data_dir=data_dir,
        meta_dir=meta_dir,
        subjects=train_subjects,
        sessions=train_sessions,
        sort=False,
    )
    dataset_test = PickleLoader_TM(
        data_dir=data_dir,
        meta_dir=meta_dir,
        subjects=test_subjects,
        sessions=test_sessions,
        sort=True,
    )
    return dataset_train, dataset_test


# ---------------------------------------------------------------
# Evaluate PCC, RMSE, and R2 without FID or joint visualization.
# ---------------------------------------------------------------
def evaluate(model, dataloader, metrics=None, out_dir=None, epoch=None):
    """Evaluate low-dimensional predictions on the test set.

    Returns a dictionary keyed by "test/{metric_name}".
    """
    global ctx, args
    print(f'start of evaluate pass')
    model.eval()
    preds_list: list = []
    gts_list:   list = []
    loss_list:  list = []

    kin_dim = args.motor_dim

    with torch.no_grad():
        for batch in dataloader:
            eeg_data = batch['EEG_X'].float().to(device, non_blocking=True)

            # Match the EEG shape to the selected model.
            if args.model_type in _UNSQUEEZE_MODELS:
                eeg_data = eeg_data.unsqueeze(1)   # [B, C, T] → [B, 1, C, T]

            data = {
                'EEG':    eeg_data,
                'domain': batch['domain'].to(device, non_blocking=True),
                'Y':      batch['Y'].to(device, non_blocking=True),
            }

            with ctx:
                if args.model_type == 'EEGMotorContrastive':
                    loss, motor_pred = model(data)
                elif args.model_type == 'MTRT':
                    loss, motor_pred = model(data)
                elif args.model_type in ['deepConvNet']:
                    loss, motor_pred = model(data, metrics=['r2', 'rmse', 'pearsonr'])
                else:
                    # ContraWR / STTransformer / EEGConformer
                    # Evaluation returns a scalar loss and predictions of shape [B, T, D].
                    loss, motor_pred = model(data)

            preds_list.append(motor_pred.detach().cpu().float())
            gts_list.append(data['Y'].detach().cpu().float())
            loss_val = loss.item() if isinstance(loss, torch.Tensor) else float(loss)
            loss_list.append(loss_val)

    preds = torch.cat(preds_list, dim=0).numpy()   # [N, T_kin, kin_dim]
    gts   = torch.cat(gts_list,   dim=0).numpy()

    # Undo normalization to compute metrics in the original units.
    preds_denorm = dataloader.dataset.inv_transform(preds)   # [N, T_kin, kin_dim]
    gts_denorm   = dataloader.dataset.inv_transform(gts)

    pred_flat = preds_denorm.reshape(-1, kin_dim)   # [N*T, kin_dim]
    gt_flat   = gts_denorm.reshape(-1, kin_dim)

    # Average the scores across output channels.
    pcc_ch  = [float(pearsonr(pred_flat[:, c], gt_flat[:, c])[0]) for c in range(kin_dim)]
    rmse_ch = [float(np.sqrt(np.mean((pred_flat[:, c] - gt_flat[:, c]) ** 2))) for c in range(kin_dim)]
    r2_ch   = [float(r2_score(gt_flat[:, c], pred_flat[:, c])) for c in range(kin_dim)]

    avg_pcc  = float(np.mean(pcc_ch))
    avg_rmse = float(np.mean(rmse_ch))
    avg_r2   = float(np.mean(r2_ch))

    if master_process:
        dataset_y_names = getattr(dataloader.dataset, 'y_names', None)
        if dataset_y_names is not None and len(dataset_y_names) >= kin_dim:
            ch_labels = [str(x) for x in dataset_y_names[:kin_dim]]
        else:
            _known = ['GHR', 'GKR', 'GAR', 'GHL', 'GKL', 'GAL']
            ch_labels = [_known[c] if c < len(_known) else f'ch{c}' for c in range(kin_dim)]
        pcc_str  = '  '.join(f'{ch}={v:.4f}' for ch, v in zip(ch_labels, pcc_ch))
        rmse_str = '  '.join(f'{ch}={v:.4f}' for ch, v in zip(ch_labels, rmse_ch))
        print(f"--> PCC/ch  : {pcc_str}")
        print(f"--> RMSE/ch : {rmse_str}")

    log = {
        'test/total_loss': float(np.mean(loss_list)),
        'test/pearsonr':   avg_pcc,
        'test/rmse':       avg_rmse,
        'test/r2':         avg_r2,
    }

    model.train()
    return log


# ---------------------------------------------------------------
# main
# ---------------------------------------------------------------
def main(cfg):
    global master_process, ddp, ddp_world_size, ddp_rank, device, dtype, device_type
    global ctx, model_name, args

    init(cfg)

    dataset_name = str(cfg.dataset)
    checkpoint_out_dir = os.path.join(cfg.out_dir, dataset_name, model_name)
    if master_process:
        os.makedirs(checkpoint_out_dir, exist_ok=True)
        print(f"Preparing {dataset_name} low-dimensional dataloader...")

    # ------------------------------------------------------------------
    # Dataset configuration
    # ------------------------------------------------------------------
    if master_process:
        print(f"[CONFIG] EEG channels   : {cfg.eeg_channels} (None = auto-detect)")
        print(f"[CONFIG] EEG time steps : {cfg.eeg_time_steps}")
        print(f"[CONFIG] Motor T        : {cfg.motor_time_steps}")
        print(f"[CONFIG] Motor dim      : {cfg.motor_dim}")

    dataset_train, dataset_test = prepare_lowdim_dataset(
        data_dir=cfg.dataset_dir,
        meta_dir=cfg.meta_dir,
        train_subjects=cfg.train_subjects,
        test_subjects=cfg.test_subjects,
        train_sessions=cfg.train_sessions,
        test_sessions=cfg.test_sessions,
    )

    # Infer the EEG channel count from the data.
    if cfg.eeg_channels is None:
        cfg.eeg_channels = dataset_train[0]['EEG_X'].shape[0]
        if master_process:
            print(f"[AUTO-DETECT] EEG channels = {cfg.eeg_channels}")

    if master_process:
        print(f"Train samples : {len(dataset_train)}")
        print(f"Test  samples : {len(dataset_test)}")

    metrics  = ['r2', 'rmse', 'pearsonr']
    monitor  = 'rmse'   # Lower is better.

    # ------------------------------------------------------------------
    # DataLoaders
    # ------------------------------------------------------------------
    if ddp:
        sampler_train = torch.utils.data.DistributedSampler(
            dataset_train, num_replicas=ddp_world_size, rank=ddp_rank, shuffle=True
        )
        data_loader_train = torch.utils.data.DataLoader(
            dataset_train, sampler=sampler_train,
            batch_size=cfg.batch_size, num_workers=10,
            pin_memory=True, drop_last=True,
        )
        sampler_test = torch.utils.data.SequentialSampler(dataset_test)
        data_loader_test = torch.utils.data.DataLoader(
            dataset_test, sampler=sampler_test,
            batch_size=int(1.5 * cfg.batch_size), num_workers=10,
            pin_memory=True, drop_last=False,
        )
    else:
        data_loader_train = torch.utils.data.DataLoader(
            dataset_train, batch_size=cfg.batch_size, num_workers=0,
            pin_memory=False, drop_last=True, shuffle=True,
        )
        data_loader_test = torch.utils.data.DataLoader(
            dataset_test, batch_size=int(1.5 * cfg.batch_size), num_workers=0,
            pin_memory=False, drop_last=False, shuffle=False,
        )

    # ------------------------------------------------------------------
    # Construct the selected baseline for low-dimensional targets.
    # ------------------------------------------------------------------
    save_filename      = f"ckpt_{cfg.model_type}_{dataset_name}_baseline"
    save_filename_test = f"ckpt_{cfg.model_type}_{dataset_name}_baseline_best"

    if cfg.model_type == 'ContraWR':
        model = ContraWR(
            in_channels=cfg.eeg_channels,
            fft=cfg.eeg_time_steps,
            steps=20,
            loss_name='mse',
            timesteps=cfg.motor_time_steps,
            motor_dim=cfg.motor_dim,
        ).float().to(device)

    elif cfg.model_type == 'EEGMotorContrastive':
        model = EEGMotorContrastiveModel_multihead_intra(
            num_eeg_channels=cfg.eeg_channels,
            eeg_time_steps=cfg.eeg_time_steps,
            motor_time_steps=cfg.motor_time_steps,
            embed_dim=cfg.embed_dim,
            motor_input_dim=cfg.motor_dim,
            kernel_width=5,
            pool_width=2,
            nFiltLaterLayer=[20, 40, 80, 160, 320],
            dropout_p=cfg.dropout,
            max_norm=2,
            contrastive_margin=1.0,
            n_domains=cfg.n_domains,
        ).float().to(device)

    elif cfg.model_type == 'MTRT':
        if not HAS_MTRT:
            raise ImportError("MTRT model not available.")
        model = MTRT(
            eeg_channels=cfg.eeg_channels,
            eeg_time_steps=cfg.eeg_time_steps,
            motor_time_steps=cfg.motor_time_steps,
            motor_dim=cfg.motor_dim,
            model_dim=cfg.mtrt_model_dim,
            n_heads=cfg.mtrt_n_heads,
            num_encoder_layers=cfg.mtrt_num_encoder_layers,
            num_decoder_layers=cfg.mtrt_num_decoder_layers,
        ).float().to(device)

    elif cfg.model_type == 'deepConvNet':
        if not HAS_EEG2GAIT:
            raise ImportError("deepConvNet model not available.")
        pool_width = 2
        poolSize   = {'LocalLayers': [(1, pool_width)] * 3, 'GlobalLayers': (1, pool_width)}
        final_t    = cfg.eeg_time_steps // (pool_width ** 4)
        kw         = min(max(cfg.eeg_time_steps // 20, 3), final_t)
        localKS    = {'LocalLayers': [(1, kw)] * 3, 'GlobalLayers': (1, kw)}
        model = deepConvNet(
            nChan=cfg.eeg_channels, nTime=cfg.eeg_time_steps,
            poolSize=poolSize, localKernalSize=localKS,
            motor_time_steps=cfg.motor_time_steps, motor_dim=cfg.motor_dim,
            dropout=cfg.dropout,
        ).float().to(device)

    elif cfg.model_type == 'STTransformer':
        # FlatSeqWrapper flattens Y and restores [B, T_kin, motor_dim] for evaluation.
        _n_out = cfg.motor_time_steps * cfg.motor_dim
        _base = STTransformer(
            emb_size=cfg.st_emb_size,
            depth=cfg.st_depth,
            n_classes=_n_out,
            channel_legnth=cfg.eeg_time_steps,
            n_channels=cfg.eeg_channels,
            loss_name='mse',
        )
        model = FlatSeqWrapper(_base, cfg.motor_time_steps, cfg.motor_dim).float().to(device)

    elif cfg.model_type == 'EEGConformer':
        model = EEGConformerRegressor(
            n_chans=cfg.eeg_channels,
            motor_time_steps=cfg.motor_time_steps,
            motor_dim=cfg.motor_dim,
            emb_size=cfg.conf_emb_size,
            depth=cfg.conf_depth,
            time_patches=cfg.conf_time_patches,
            num_heads=cfg.conf_num_heads,
            attn_drop=cfg.conf_attn_drop,
            ff_drop=cfg.conf_ff_drop,
            patch_drop=cfg.conf_patch_drop,
            temporal_kernel=cfg.conf_temporal_kernel,
            loss_name='mse',
        ).float().to(device)

    else:
        raise ValueError(f"Unknown model_type: {cfg.model_type}")

    if master_process:
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Model: {cfg.model_type} | Trainable params: {n_params:,}")

    # ------------------------------------------------------------------
    # Resume / scratch
    # ------------------------------------------------------------------
    start_epoch             = 0
    best_test_monitor_value = float('inf')   # Lower RMSE is better.

    ckpt_path = os.path.join(checkpoint_out_dir, save_filename + '.pt')
    if cfg.resume and os.path.exists(ckpt_path):
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model'])
        start_epoch             = checkpoint.get('epoch', 0) + 1
        best_test_monitor_value = checkpoint.get('best_test_monitor_metric', best_test_monitor_value)
        if master_process:
            print(f"Resumed from epoch {start_epoch - 1}")

    scaler = torch.cuda.amp.GradScaler(enabled=(dtype == 'float16'))

    optimizer = model.configure_optimizers(
        cfg.weight_decay, cfg.learning_rate, (cfg.beta1, cfg.beta2), device_type
    )

    if cfg.compile:
        if master_process:
            print("Compiling the model...")
        model = torch.compile(model)

    if ddp:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DDP(model, device_ids=[ddp_local_rank], find_unused_parameters=True)

    # LR schedule Stage I
    num_steps_per_epoch = max(1, len(dataset_train) // (cfg.batch_size * ddp_world_size))
    lr_schedule = cosine_scheduler(
        cfg.learning_rate, cfg.min_lr, cfg.epochs,
        num_steps_per_epoch, warmup_epochs=cfg.warmup_epochs,
    )

    # LR schedule Stage II
    stage2_epochs = max(0, cfg.epochs - cfg.frozen_epoch)
    lr_schedule_s2 = (
        cosine_scheduler(
            cfg.p2_learning_rate, cfg.p2_min_lr,
            stage2_epochs, num_steps_per_epoch, warmup_epochs=0,
        )
        if stage2_epochs > 0 else None
    )

    raw_model = model.module if ddp else model
    iter_num  = 0

    # ------------------------------------------------------------------
    # Use the FBM training loop with the low-dimensional loader and evaluation routine.
    # ------------------------------------------------------------------
    log_txt = os.path.join(checkpoint_out_dir, f"log_{model_name}.txt")

    for epoch in range(start_epoch, cfg.epochs):
        ratio = 5 if epoch < 2 else min(epoch * 2, cfg.batch_size)

        if ddp:
            data_loader_train.sampler.set_epoch(epoch)

        for step, batch in enumerate(data_loader_train):
            eeg_data = batch['EEG_X'].float().to(device, non_blocking=True)
            if cfg.model_type in _UNSQUEEZE_MODELS:
                eeg_data = eeg_data.unsqueeze(1)   # [B, C, T] → [B, 1, C, T]
            data = {
                'EEG':    eeg_data,
                'domain': batch['domain'].to(device, non_blocking=True),
                'Y':      batch['Y'].to(device, non_blocking=True),
            }

            # Update the learning rate.
            if epoch < cfg.frozen_epoch:
                lr = lr_schedule[iter_num] if cfg.decay_lr else cfg.learning_rate
            else:
                if cfg.decay_lr and lr_schedule_s2 is not None:
                    s2_iter = iter_num - cfg.frozen_epoch * num_steps_per_epoch
                    lr = lr_schedule_s2[s2_iter] if 0 <= s2_iter < len(lr_schedule_s2) else cfg.p2_min_lr
                else:
                    lr = cfg.p2_learning_rate
            for pg in optimizer.param_groups:
                pg['lr'] = lr

            if ddp:
                model.require_backward_grad_sync = (step + 1) % cfg.gradient_accumulation_steps == 0

            with ctx:
                if cfg.model_type == 'EEGMotorContrastive':
                    loss, log = model(
                        data, ratio=ratio,
                        contrastive_weight=cfg.contrastive_weight,
                        reconstruction_weight=cfg.reconstruction_weight,
                        prediction_weight=cfg.prediction_weight,
                        alignment_weight=cfg.alignment_weight,
                        loss_cross_weight=cfg.loss_cross_weight,
                    )
                elif cfg.model_type == 'MTRT':
                    # MTRT reports only mse_loss during training. R2 and RMSE are evaluated separately.
                    loss, log = model(data)
                elif cfg.model_type in ['deepConvNet']:
                    loss, log = model(data, metrics=metrics)
                else:
                    # ContraWR / STTransformer / EEGConformer
                    loss, log = model(data, metrics=metrics)
                loss = loss / cfg.gradient_accumulation_steps

            scaler.scale(loss).backward()
            if (step + 1) % cfg.gradient_accumulation_steps == 0:
                if cfg.grad_clip != 0.0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            if (iter_num + 1) % cfg.log_interval == 0 and master_process:
                msg = f"Epoch {epoch} step [{step+1}/{num_steps_per_epoch}] lr={lr:.2e}: "
                msg += '  '.join(f"{k.split('/')[-1]}={v:.4f}" for k, v in log.items())
                print(msg)
                with open(log_txt, 'a') as fh:
                    fh.write(msg + '\n')

            iter_num += 1

        # ------------------------------------------------------------------
        # Evaluate on the test set.
        # ------------------------------------------------------------------
        log_test = evaluate(model, data_loader_test, metrics,
                            out_dir=checkpoint_out_dir, epoch=epoch)

        if master_process:
            print('=' * 50)
            test_msg = (
                f"[Epoch {epoch}] Test | "
                f"RMSE={log_test['test/rmse']:.5f} | "
                f"PCC={log_test['test/pearsonr']:.4f} | "
                f"R2={log_test['test/r2']:.4f}"
            )
            print(test_msg)
            print('=' * 50)
            with open(log_txt, 'a') as fh:
                fh.write(test_msg + '\n')

        monitor_val = log_test[f'test/{monitor}']
        test_is_better = monitor_val < best_test_monitor_value

        if test_is_better:
            best_test_monitor_value = monitor_val

        # ------------------------------------------------------------------
        # Save checkpoints.
        # ------------------------------------------------------------------
        if master_process:
            ckpt = {
                'model':     raw_model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'iter_num':  iter_num,
                'epoch':     epoch,
                'args':      vars(cfg),
                'best_test_monitor_metric': best_test_monitor_value,
            }
            torch.save(ckpt, ckpt_path)

            if test_is_better:
                torch.save(
                    {**ckpt, **log_test},
                    os.path.join(checkpoint_out_dir, save_filename_test + '.pt'),
                )
                print(f"  => Best model saved (epoch={epoch}, {monitor}={best_test_monitor_value:.5f})")

            if (epoch + 1) % cfg.save_ckpt_freq == 0:
                torch.save(ckpt, os.path.join(checkpoint_out_dir,
                                               save_filename + f'_{epoch}.pt'))

    if ddp:
        destroy_process_group()


# ---------------------------------------------------------------
# CLI
# ---------------------------------------------------------------
def get_args():
    parser = argparse.ArgumentParser("low-dimensional EEG-to-Y baseline training", add_help=False)

    # Paths
    parser.add_argument('--out_dir',      default='/content/results/', help='输出目录')
    parser.add_argument('--dataset_dir',  default='/content/TM/',      help='低维 Y 数据根目录，如 /content/TM/ 或 /content/FBM_8angle/')
    parser.add_argument('--meta_dir',     default='/content/TM_meta/', help='meta 目录（mean/std）')
    parser.add_argument('--log_interval', default=10,  type=int)
    parser.add_argument('--dataset',      default='TM', help='数据集名称（仅用于日志）')

    # Training
    parser.add_argument('--gradient_accumulation_steps', default=1,   type=int)
    parser.add_argument('--batch_size',    default=256,   type=int)
    parser.add_argument('--epochs',        default=50,    type=int)
    parser.add_argument('--warmup_epochs', default=5,     type=int)
    parser.add_argument('--save_ckpt_freq',default=100,    type=int)

    parser.add_argument('--learning_rate', default=1e-4,  type=float)
    parser.add_argument('--min_lr',        default=1e-6,  type=float)
    parser.add_argument('--weight_decay',  default=0.01,  type=float)
    parser.add_argument('--beta1',         default=0.9,   type=float)
    parser.add_argument('--beta2',         default=0.999, type=float)
    parser.add_argument('--grad_clip',     default=2.0,   type=float)
    parser.add_argument('--decay_lr',      action='store_true', default=False)
    parser.add_argument('--seed',          default=42,    type=int)
    parser.add_argument('--frozen_epoch',  default=200,    type=int)

    # Stage II
    parser.add_argument('--p2_learning_rate', default=5e-5, type=float)
    parser.add_argument('--p2_min_lr',        default=5e-6, type=float)

    # Model
    parser.add_argument('--compile',    action='store_true')
    parser.add_argument('--model_name', default='lowdim_baseline')
    parser.add_argument('--model_type', default='ContraWR',
                        choices=[
                            'ContraWR', 'EEGMotorContrastive', 'MTRT',
                            'deepConvNet',
                            'STTransformer', 'EEGConformer',
                        ])

    # EEGMotorContrastive
    parser.add_argument('--embed_dim',            default=128,  type=int)
    parser.add_argument('--dropout',              default=0.1,  type=float)
    parser.add_argument('--n_domains',            default=30,   type=int)
    parser.add_argument('--contrastive_weight',   default=1.0,  type=float)
    parser.add_argument('--reconstruction_weight',default=1.0,  type=float)
    parser.add_argument('--prediction_weight',    default=0.1,  type=float)
    parser.add_argument('--alignment_weight',     default=0.0,  type=float)
    parser.add_argument('--loss_cross_weight',    default=0.0,  type=float)

    # MTRT
    parser.add_argument('--mtrt_model_dim',          default=256, type=int)
    parser.add_argument('--mtrt_n_heads',            default=8,   type=int)
    parser.add_argument('--mtrt_num_encoder_layers', default=6,   type=int)
    parser.add_argument('--mtrt_num_decoder_layers', default=6,   type=int)

    # ── STTransformer ──────────────────────────────────────────────
    parser.add_argument('--st_emb_size', default=256, type=int,
                        help='STTransformer token embedding dim')
    parser.add_argument('--st_depth',   default=3,   type=int,
                        help='STTransformer Transformer 层数')

    # ── EEGConformer ───────────────────────────────────────────────
    parser.add_argument('--conf_emb_size',       default=128, type=int,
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

    # Default dimensions for TM. Set --motor_dim 3 for FR or --motor_dim 8 for FBM8.
    parser.add_argument('--eeg_channels',    default=None, type=int,
                        help='EEG 通道数；None = 从数据自动检测')
    parser.add_argument('--eeg_time_steps',  default=200,  type=int,
                        help='EEG 时间步（T_eeg = 100Hz × 2s = 200）')
    parser.add_argument('--motor_time_steps',default=40,   type=int,
                        help='运动序列帧数（T_kin = 20Hz × 2s = 40）')
    parser.add_argument('--motor_dim',       default=6,    type=int,
                        help='运动输出维度（TM 默认 6；其他数据集可按需调整）')

    # Dataset split
    parser.add_argument('--train_subjects', nargs='+', default=['01', '02'],
                        help='训练被试（如 01 02 03）')
    parser.add_argument('--test_subjects',  nargs='+', default=['03'],
                        help='测试被试')
    parser.add_argument('--train_sessions', nargs='+', default=None,
                        help='训练 session（None = 全部）')
    parser.add_argument('--test_sessions',  nargs='+', default=None,
                        help='测试 session（None = 全部）')

    parser.add_argument('--resume', action='store_true')

    return parser.parse_args()


if __name__ == '__main__':
    cfg = get_args()
    model_name = cfg.model_name

    start_time = time.strftime("%m-%d-%H-%M-%S", time.localtime())
    print(f"[{start_time}] Starting low-dimensional baseline training: {model_name}")

    main(cfg)
