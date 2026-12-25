# Parts of the VQ training loop are adapted from T2M-GPT for TM and FR.
# https://github.com/Mael-zys/T2M-GPT/blob/b1446f1239f0fce579f922b5b10dd1b1103669cc/train_vq.py
# See the repository root LICENSE for Apache-2.0 terms.

"""
train_threadmill_vq.py
======================
Train a VQ-VAE for TM or FR.

Differences from train_vq_fbm.py
  - Set args.kin_dim to the motion dimension (default 6 for TM joint angles).
  - Use VQVAE_NEW to support different motion dimensions.
  - Apply MSE, Smooth L1 or L1 directly. ReConsLoss expects 263 features.
  - Compute velocity loss on first differences using the same criterion.
  - Evaluate reconstruction error, quantization metrics and per-channel PCC
    without FID.
  - Save the best model according to the lowest val_recons.
  - Select multistep, cosine or none with --lr-scheduler-type.

Shared modules
  option_vq.get_args_parser handles --kin-dim, --lr-scheduler-type and --min-lr.
  models.vqvae.VQVAE_NEW builds the network for the selected kin_dim.
  utils.utils_model.get_logger sets up logging.
  dataset.TMFR_datasets.datast_thread_mill_vq supplies training and validation data.
"""

import json
import os
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.stats import pearsonr
from torch.utils.tensorboard import SummaryWriter

if not __package__:
    import _bootstrap_na_path  # noqa: F401

from NA.dataset.TMFR_datasets import datast_thread_mill_vq as dataset_vq
from NA.models import vqvae
from NA.options import option_vq
from NA.utils import utils_model

warnings.filterwarnings('ignore')

# Match TM_preprocess_contra_rawY_walkonly.py. Override the paths with environment variables.
TM_DATA_DIR = os.environ.get('TM_DATA_DIR', '/content/TM/')
TM_META_DIR = os.environ.get('TM_META_DIR', '/content/TM_meta/')


# ---------------------------------------------------------------
# Helper functions.
# ---------------------------------------------------------------
def update_lr_warm_up(optimizer, nb_iter, warm_up_iter, lr):
    current_lr = lr * (nb_iter + 1) / (warm_up_iter + 1)
    for param_group in optimizer.param_groups:
        param_group['lr'] = current_lr
    return optimizer, current_lr


def build_scheduler(args, optimizer):
    """
    Build a learning-rate scheduler from --lr-scheduler-type.
    multistep uses MultiStepLR with --lr-scheduler milestones and --gamma decay.
    cosine uses CosineAnnealingLR with --total-iter and --min-lr.
    none returns None to disable scheduling.
    """
    t = args.lr_scheduler_type.lower()
    if t == 'multistep':
        return torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=args.lr_scheduler, gamma=args.gamma
        )
    if t == 'cosine':
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.total_iter, eta_min=args.min_lr
        )
    if t == 'none':
        return None
    raise ValueError(f"Unknown lr_scheduler_type: {args.lr_scheduler_type}")


def compute_vel_loss(pred, gt, criterion):
    """Compute velocity loss on first differences ([B, T, D] → [B, T-1, D])."""
    return criterion(pred[:, 1:, :] - pred[:, :-1, :],
                     gt[:, 1:, :]   - gt[:, :-1, :])


@torch.no_grad()
def evaluation_vqvae_tm(out_dir, val_loader, net, logger, writer,
                         nb_iter, best_loss, best_iter, criterion, kin_dim):
    """
    Evaluate the TM/FR VQ-VAE without FID.

    Report reconstruction, velocity and commitment losses and perplexity
    (val_recons, val_vel, val_commit and val_ppl). Compute Pearson correlation
    separately for each motion channel and report the mean PCC.

    Save net_best.pth whenever val_recons reaches a new minimum.
    """
    net.eval()
    total_recons = total_vel = total_commit = total_ppl = 0.0
    n_batches = 0

    all_pred_list: list = []
    all_gt_list:   list = []

    for batch in val_loader:
        gt_motion   = batch.cuda().float()               # [B, T_kin, kin_dim]
        pred_motion, loss_commit, perplexity = net(gt_motion)

        loss_recons = criterion(pred_motion, gt_motion)
        loss_vel    = compute_vel_loss(pred_motion, gt_motion, criterion)

        total_recons += loss_recons.item()
        total_vel    += loss_vel.item()
        total_commit += loss_commit.item()
        total_ppl    += perplexity.item()
        n_batches    += 1

        # Collect predictions and targets on the CPU to compute PCC without holding them in GPU memory.
        all_pred_list.append(pred_motion.cpu().numpy())  # [B, T, kin_dim]
        all_gt_list.append(gt_motion.cpu().numpy())

    if n_batches == 0:
        logger.info("Warning: val_loader is empty, skipping evaluation.")
        net.train()
        return best_loss, best_iter, writer, logger

    avg_recons = total_recons / n_batches
    avg_vel    = total_vel    / n_batches
    avg_commit = total_commit / n_batches
    avg_ppl    = total_ppl    / n_batches

    # ---------- Per-channel PCC ----------
    all_pred = np.concatenate(all_pred_list, axis=0)  # [N, T, kin_dim]
    all_gt   = np.concatenate(all_gt_list,   axis=0)

    pred_flat = all_pred.reshape(-1, kin_dim)   # [N*T, kin_dim]
    gt_flat   = all_gt.reshape(-1, kin_dim)

    pcc_per_ch = []
    for c in range(kin_dim):
        r, _ = pearsonr(pred_flat[:, c], gt_flat[:, c])
        pcc_per_ch.append(float(r))
    avg_pcc = float(np.mean(pcc_per_ch))

    # ---------- Tensorboard ----------
    writer.add_scalar('./Val/Recons',  avg_recons, nb_iter)
    writer.add_scalar('./Val/Vel',     avg_vel,    nb_iter)
    writer.add_scalar('./Val/Commit',  avg_commit, nb_iter)
    writer.add_scalar('./Val/PPL',     avg_ppl,    nb_iter)
    writer.add_scalar('./Val/PCC',     avg_pcc,    nb_iter)

    pcc_str = '  '.join(f'ch{c}={v:.4f}' for c, v in enumerate(pcc_per_ch))
    logger.info(
        f"Val. Iter {nb_iter} : "
        f"Recons {avg_recons:.5f} | Vel {avg_vel:.5f} | "
        f"Commit {avg_commit:.5f} | PPL {avg_ppl:.2f} | PCC {avg_pcc:.4f}"
    )
    logger.info(f"  PCC per channel : {pcc_str}")

    if avg_recons < best_loss:
        best_loss = avg_recons
        best_iter = nb_iter
        torch.save({'net': net.state_dict()},
                   os.path.join(out_dir, 'net_best.pth'))
        logger.info(
            f"  => Best model updated (iter={best_iter}, val_recons={best_loss:.5f})"
        )

    net.train()
    return best_loss, best_iter, writer, logger


# ---------------------------------------------------------------
# Set up the experiment directory and logging.
# ---------------------------------------------------------------
args = option_vq.get_args_parser()
torch.manual_seed(args.seed)

args.out_dir = os.path.join(args.out_dir, args.exp_name)
os.makedirs(args.out_dir, exist_ok=True)

logger = utils_model.get_logger(args.out_dir)
writer = SummaryWriter(args.out_dir)
logger.info(json.dumps(vars(args), indent=4, sort_keys=True))
# For FR, pass --data-dir and --meta-dir explicitly.
data_dir = args.data_dir if args.data_dir else TM_DATA_DIR
meta_dir = args.meta_dir if args.meta_dir else TM_META_DIR

logger.info(
    f'Training TM VQ-VAE | kin_dim={args.kin_dim} | '
    f'window_size={args.window_size} | nb_code={args.nb_code} | '
    f'lr_scheduler={args.lr_scheduler_type}'
)
logger.info(f'Data dir : {data_dir}')
logger.info(f'Meta dir : {meta_dir}')

# ---------------------------------------------------------------
# Dataloader
# ---------------------------------------------------------------
train_loader = dataset_vq.DATALoader(
    args.dataname,
    batch_size=args.batch_size,
    num_workers=8,
    window_size=args.window_size,
    unit_length=2 ** args.down_t,
    data_dir=data_dir,
    meta_dir=meta_dir,
    subjects=None,    # Train on all subjects.
    sessions=['01', '02'],
)
train_loader_iter = dataset_vq.cycle(train_loader)
logger.info(f"Train samples: {len(train_loader.dataset)}")

logger.info(
    f"Val subjects : {args.eval_subjects if args.eval_subjects else 'All'} | "
    f"sessions: {args.eval_sessions  if args.eval_sessions  else 'All'}"
)
val_loader = dataset_vq.DATALoader(
    args.dataname,
    batch_size=32,
    num_workers=4,
    window_size=args.window_size,
    unit_length=2 ** args.down_t,
    data_dir=data_dir,
    meta_dir=meta_dir,
    subjects=args.eval_subjects,
    sessions=args.eval_sessions,
)
logger.info(f"Val   samples: {len(val_loader.dataset)}")

# ---------------------------------------------------------------
# Set the motion dimension of VQVAE_NEW with args.kin_dim.
# ---------------------------------------------------------------
net = vqvae.VQVAE_NEW(
    args,
    kin_dim=args.kin_dim,
    nb_code=args.nb_code,
    code_dim=args.code_dim,
    output_emb_width=args.output_emb_width,
    down_t=args.down_t,
    stride_t=args.stride_t,
    width=args.width,
    depth=args.depth,
    dilation_growth_rate=args.dilation_growth_rate,
    activation=args.vq_act,
    norm=args.vq_norm,
)

if args.resume_pth:
    logger.info(f'Loading checkpoint from {args.resume_pth}')
    ckpt = torch.load(args.resume_pth, map_location='cpu')
    net.load_state_dict(ckpt['net'], strict=True)

net.train()
net.cuda()

n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
logger.info(f'Network params: {n_params:,}')

# ---------------------------------------------------------------
# Optimizer & Scheduler
# ---------------------------------------------------------------
optimizer = optim.AdamW(
    net.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=args.weight_decay
)
scheduler = build_scheduler(args, optimizer)
logger.info(
    f'Scheduler: {args.lr_scheduler_type}'
    + (f' (milestones={args.lr_scheduler}, gamma={args.gamma})'
       if args.lr_scheduler_type == 'multistep' else '')
    + (f' (T_max={args.total_iter}, min_lr={args.min_lr})'
       if args.lr_scheduler_type == 'cosine' else '')
)

# Use a general reconstruction loss because ReConsLoss expects exactly 263 features.
_loss_map = {'l1': nn.L1Loss(), 'l1_smooth': nn.SmoothL1Loss(), 'l2': nn.MSELoss()}
criterion = _loss_map.get(args.recons_loss, nn.MSELoss())
logger.info(f'Recons loss: {args.recons_loss} ({criterion.__class__.__name__})')

# ---------------------------------------------------------------
# Warm-up
# ---------------------------------------------------------------
avg_recons, avg_ppl, avg_commit = 0., 0., 0.

for nb_iter in range(1, args.warm_up_iter):

    optimizer, current_lr = update_lr_warm_up(optimizer, nb_iter, args.warm_up_iter, args.lr)

    gt_motion = next(train_loader_iter).cuda().float()   # [B, T_kin, kin_dim]
    pred_motion, loss_commit, perplexity = net(gt_motion)
    loss_recons = criterion(pred_motion, gt_motion)
    loss_vel    = compute_vel_loss(pred_motion, gt_motion, criterion)
    loss        = loss_recons + args.commit * loss_commit + args.loss_vel * loss_vel

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    avg_recons += loss_recons.item()
    avg_ppl    += perplexity.item()
    avg_commit += loss_commit.item()

    if nb_iter % args.print_iter == 0:
        avg_recons /= args.print_iter
        avg_ppl    /= args.print_iter
        avg_commit /= args.print_iter
        logger.info(
            f"Warmup Iter {nb_iter} : lr {current_lr:.5f} | "
            f"Commit {avg_commit:.5f} | PPL {avg_ppl:.2f} | Recons {avg_recons:.5f}"
        )
        avg_recons, avg_ppl, avg_commit = 0., 0., 0.

# ---------------------------------------------------------------
# Training
# ---------------------------------------------------------------
avg_recons, avg_ppl, avg_commit = 0., 0., 0.
best_loss = float('inf')
best_iter = 0

# Evaluate after warm-up and before the main training loop.
best_loss, best_iter, writer, logger = evaluation_vqvae_tm(
    args.out_dir, val_loader, net, logger, writer,
    0, best_loss, best_iter, criterion, args.kin_dim
)

for nb_iter in range(1, args.total_iter + 1):

    gt_motion = next(train_loader_iter).cuda().float()   # [B, T_kin, kin_dim]
    pred_motion, loss_commit, perplexity = net(gt_motion)
    loss_recons = criterion(pred_motion, gt_motion)
    loss_vel    = compute_vel_loss(pred_motion, gt_motion, criterion)
    loss        = loss_recons + args.commit * loss_commit + args.loss_vel * loss_vel

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if scheduler is not None:
        scheduler.step()

    avg_recons += loss_recons.item()
    avg_ppl    += perplexity.item()
    avg_commit += loss_commit.item()

    if nb_iter % args.print_iter == 0:
        avg_recons /= args.print_iter
        avg_ppl    /= args.print_iter
        avg_commit /= args.print_iter

        writer.add_scalar('./Train/Recons', avg_recons, nb_iter)
        writer.add_scalar('./Train/PPL',    avg_ppl,    nb_iter)
        writer.add_scalar('./Train/Commit', avg_commit, nb_iter)

        logger.info(
            f"Train Iter {nb_iter} : "
            f"Commit {avg_commit:.5f} | PPL {avg_ppl:.2f} | Recons {avg_recons:.5f}"
        )
        avg_recons, avg_ppl, avg_commit = 0., 0., 0.

    if nb_iter % args.eval_iter == 0:
        torch.save({'net': net.state_dict()},
                   os.path.join(args.out_dir, 'net_last.pth'))

        best_loss, best_iter, writer, logger = evaluation_vqvae_tm(
            args.out_dir, val_loader, net, logger, writer,
            nb_iter, best_loss, best_iter, criterion, args.kin_dim
        )
        logger.info(f"  Best val_recons={best_loss:.5f} at iter {best_iter}")
