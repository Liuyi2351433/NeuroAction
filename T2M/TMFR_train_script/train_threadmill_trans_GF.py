# Parts of the Transformer initialization and logging are adapted from T2M-GPT for TM and FR.
# https://github.com/Mael-zys/T2M-GPT/blob/b1446f1239f0fce579f922b5b10dd1b1103669cc/train_t2m_trans.py
# See the repository root LICENSE for Apache-2.0 terms.

"""
train_threadmill_trans_GF.py
============================
Fine-tune the TM/FR EEG-to-motion Transformer with a geometry loss.

The EEG training sequence has two steps after VQ-VAE training.
  1. train_threadmill_trans.py trains the Transformer and EEG encoder with
     token cross-entropy.
  2. This script fine-tunes those models using decoded motion.

Changes during fine-tuning
  1. Load full motion sequences from dataset_threadmill_train and quantize
     them online, without a token cache.
  2. Apply Gumbel-Softmax(hard=True, τ) to Transformer logits, multiply the
     one-hot selections by the codebook and decode the selected embeddings.
     A straight-through estimator (STE) propagates approximate gradients
     to the Transformer while the forward pass uses discrete tokens.
  3. Compare decoded_kin and gt_kin with Smooth L1 or MSE. Gradients pass
     through the decoder even when its weights are frozen.
  4. Anneal τ exponentially from --gf-tau-start to --gf-tau-end to control
     the smoothness of the STE gradient.
  5. Retain token cross-entropy when --gf-ce-loss-weight is positive.

Checkpoints for fine-tuning
  --resume-pth          VQ-VAE with a frozen encoder and quantizer
  --resume-trans        Transformer from train_threadmill_trans.py
  --resume-eeg-encoder  Matching EEG encoder from train_threadmill_trans.py

Fine-tuning options in options/option_transformer.py
  --gf-geom-loss-weight  Geometry loss weight (default 1.0)
  --gf-ce-loss-weight    Token loss weight (default 1.0, set to 0 to disable)
  --gf-tau-start         Initial Gumbel temperature (default 1.0)
  --gf-tau-end           Final Gumbel temperature (default 0.1)
  --gf-geom-loss-type    'smoothl1' or 'mse' (default 'mse')
  --gf-unfreeze-decoder  Also train net.decoder using the geometry loss
  --gf-decoder-lr        Decoder learning rate (defaults to --lr)

All VQ-VAE parameters have requires_grad=False by default. Unfreezing the
decoder allows direct updates from the geometry loss while the STE still
propagates gradients to the Transformer. The encoder and quantizer stay
frozen. net.postprocess only permutes axes and has no parameters.
The decoder weights are not saved separately.

Use one EEG channel count per batch. Setting --train-subjects to a single
subject is the simplest way to ensure this. As in train_threadmill_trans.py,
evaluation reports PCC, RMSE, R2 and token accuracy.
"""

import json
import math
import os
import re
import warnings
from os.path import join as pjoin

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr
from sklearn.metrics import r2_score
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

matplotlib.use('Agg')
import matplotlib.pyplot as plt

if __package__:
    from ._bootstrap_t2m_path import resolve_tmfr_data_dirs
else:
    from _bootstrap_t2m_path import resolve_tmfr_data_dirs

from T2M.dataset.TMFR_datasets import dataset_threadmill_eval
from T2M.dataset.TMFR_datasets.dataset_threadmill_train import TMMotionDataset
from T2M.models import t2m_trans as trans, vqvae
from T2M.models.eeg_encoder import Conformer
from T2M.options import option_transformer as option_trans
from T2M.utils import utils_model

warnings.filterwarnings('ignore')

# ---------------------------------------------------------------
# Use the TM paths from train_threadmill_trans.py.
# ---------------------------------------------------------------
TM_DATA_DIR = os.environ.get('TM_DATA_DIR', '/content/TM/')
TM_META_DIR = os.environ.get('TM_META_DIR', '/content/TM_meta/')


# ---------------------------------------------------------------
# Helper functions.
# ---------------------------------------------------------------
def extract_subject_id(subject_str):
    """Extract the numeric subject ID without leading zeros."""
    digits = re.findall(r'\d+', str(subject_str))
    return int(digits[0]) if digits else 0


def compute_supcon_loss(embeddings, labels, temperature=0.07):
    """Compute supervised contrastive loss over tokens within a batch."""
    B, token_num, emb_size = embeddings.shape
    device = embeddings.device
    features = embeddings.reshape(-1, emb_size)
    labels_flat = labels.reshape(-1)
    N = features.shape[0]
    sim = torch.matmul(features, features.t()) / temperature
    pos_mask = (labels_flat.unsqueeze(1) == labels_flat.unsqueeze(0)).float()
    eye = torch.eye(N, device=device)
    pos_mask = pos_mask - eye
    logits_max, _ = torch.max(sim, dim=1, keepdim=True)
    logits = sim - logits_max.detach()
    exp_logits = torch.exp(logits)
    all_mask = torch.ones_like(pos_mask) - eye
    log_prob = logits - torch.log((exp_logits * all_mask).sum(1, keepdim=True) + 1e-8)
    num_pos = pos_mask.sum(1)
    valid = (num_pos > 0).float()
    mean_log_pos = (pos_mask * log_prob).sum(1) / (num_pos + 1e-8)
    return -(mean_log_pos * valid).sum() / (valid.sum() + 1e-8)


def _save_curve_plot(gt_np, pred_np, joint_names, out_png, title=''):
    """
    Plot one row per channel, overlaying a solid blue target curve and
    a dashed orange prediction curve on each axis.

    gt_np and pred_np are [T, kin_dim] NumPy arrays in the original units
    after inv_transform.
    """
    T, K   = gt_np.shape
    frames = np.arange(T)

    fig, axes = plt.subplots(K, 1, figsize=(10, 2.2 * K), sharex=True)
    if K == 1:
        axes = [axes]

    for k, ax in enumerate(axes):
        jname = joint_names[k] if k < len(joint_names) else f'Joint {k}'
        ax.plot(frames, gt_np[:, k],   color='#3A86FF', lw=1.5,  label='GT')
        ax.plot(frames, pred_np[:, k], color='#FF6B35', lw=1.5,
                linestyle='--', label='Pred')
        ax.set_ylabel(jname, fontsize=9)
        ax.grid(True, alpha=0.3, linestyle='--')
        if k == 0:
            ax.legend(loc='upper right', fontsize=8)
            if title:
                ax.set_title(title, fontsize=10, fontweight='bold')

    axes[-1].set_xlabel('Frame', fontsize=9)
    plt.tight_layout()
    plt.savefig(str(out_png), dpi=120, bbox_inches='tight')
    plt.close(fig)


def build_scheduler(args, optimizer):
    """
    Build a learning-rate scheduler according to --lr-scheduler-type.
    multistep uses MultiStepLR.
    cosine uses CosineAnnealingLR.
    none disables scheduling.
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


def get_tau(nb_iter, total_iter, tau_start, tau_end):
    """
    Anneal the temperature exponentially as τ(t) = tau_start · (tau_end/tau_start)^(t/T).
    The temperature is tau_start at t=0 and tau_end at t=T.
    """
    ratio = nb_iter / max(total_iter, 1)
    return tau_start * math.pow(tau_end / tau_start, ratio)


def gumbel_ste_decode_kin(net, cls_pred, tau):
    """
    Decode Transformer logits to motion with a Gumbel-Softmax STE.

    With hard=True, F.gumbel_softmax adds Gumbel noise and takes an argmax.
    The one-hot result selects one codebook vector per token. The decoder
    maps those vectors to motion for the geometry loss. On the backward
    pass, the STE approximates the discrete gradient with the gradient of
    softmax(·/τ). Annealing τ controls its smoothness.

    CLUTCH includes a similar unused decode_from_gumbel_softmax_logits
    function with soft weights. This implementation chooses hard samples.

    Tensor shapes through the decoder
        Transformer logits                        [B, T_tokens, nb_code]
        Gumbel-Softmax(hard=True, τ)              [B, T_tokens, nb_code]
        Multiply by codebook [nb_code, code_dim]  [B, T_tokens, code_dim]
        Permute for the 1D decoder                [B, code_dim, T_tokens]
        Decode with the VQ-VAE                    [B, kin_dim, T_kin]
        Restore the time-major layout             [B, T_kin, kin_dim]

    Args:
        net: VQVAE_NEW. Gradients flow to the input even with frozen weights.
        cls_pred: Unnormalized Transformer logits of shape [B, T_tokens, nb_code].
        tau: Positive temperature annealed exponentially from tau_start to tau_end.
            Higher values smooth the gradient. Lower values favor the argmax.

    Returns:
        Motion of shape [B, T_kin, kin_dim] on the same normalized scale as gt_kin.
    """
    # Add Gumbel noise and take the argmax to select a single token in the forward pass.
    # The STE backpropagates through softmax(·/τ) and cls_pred to the Transformer.
    gumbel_weights = F.gumbel_softmax(cls_pred, tau=tau, hard=True)   # [B, T_tokens, nb_code]

    # Multiplying one-hot weights by the codebook preserves the STE gradient.
    codebook = net.quantizer.codebook                                  # Frozen codebook [nb_code, code_dim].
    soft_emb = gumbel_weights @ codebook                               # [B, T_tokens, code_dim]

    # The 1D convolutional decoder expects [B, code_dim, T].
    soft_emb_t = soft_emb.permute(0, 2, 1).contiguous()               # [B, code_dim, T_tokens]

    # Upsample to the motion frame rate. Gradients flow through the decoder even when it is frozen.
    decoded = net.decoder(soft_emb_t)                                  # [B, kin_dim, T_kin]
    return net.postprocess(decoded)                                    # [B, T_kin, kin_dim]


# ---------------------------------------------------------------
# Stack EEG tensors from the same subject when their channel counts match.
# ---------------------------------------------------------------
def tm_collate_fn(batch):
    """
    Collate samples from TMMotionDataset.
    EEG may be missing. Stack EEG tensors with the same channel count
    and keep a list when channel counts differ between subjects.
    """
    eeg_list, y_list, sess_list, subj_list = zip(*batch)
    y = torch.stack(y_list, dim=0)                        # [B, T_kin, kin_dim]

    if eeg_list[0] is None:
        eeg = None
    else:
        try:
            eeg = torch.stack(eeg_list, dim=0)            # [B, C, T_eeg]
        except RuntimeError:
            # Use a list for subjects with different channel counts so each sample can be processed separately.
            eeg = list(eeg_list)

    return eeg, y, list(sess_list), list(subj_list)


# ---------------------------------------------------------------
# Use the evaluation procedure from train_threadmill_trans.py.
# ---------------------------------------------------------------
@torch.no_grad()
def evaluation_transformer_tm(out_dir, val_loader, net, trans_encoder, logger, writer,
                               nb_iter, best_rmse, best_iter,
                               eeg_encoder, eeg_projection, eeg_norm,
                               if_maxtest, use_parallel_decode, eeg_feature_mode,
                               nb_code, kin_dim, token_count):
    net.eval()
    trans_encoder.eval()
    eeg_encoder.eval()
    eeg_projection.eval()
    eeg_norm.eval()

    all_pred:        list = []
    all_gt:          list = []
    all_pred_tokens: list = []
    all_gt_tokens:   list = []

    # Store the first trial for plotting in the loop below.
    vis_gt_raw   = None
    vis_pred_raw = None
    vis_name     = None

    for batch in val_loader:
        eeg, y, session, subject = batch
        gt_y = y.cuda().float()          # [B, T_kin, kin_dim]
        bs   = gt_y.shape[0]

        eeg_batch    = eeg.cuda().float()
        feat_eeg_raw = eeg_encoder(eeg_batch)

        if eeg_feature_mode in ('align_only', 'raw'):
            feat_eeg_for_trans = feat_eeg_raw
        elif eeg_feature_mode == 'trans_only':
            feat_eeg_for_trans = eeg_norm(eeg_projection(feat_eeg_raw))
        else:
            raise ValueError(f"Unknown eeg_feature_mode: {eeg_feature_mode}")

        subject_ids = torch.tensor(
            [extract_subject_id(s) for s in subject],
            dtype=torch.long, device=gt_y.device
        )

        if use_parallel_decode:
            cls_pred    = trans_encoder.parallel_decode(
                feat_eeg_for_trans, target_num=token_count, subject_ids=subject_ids
            )
            pred_tokens = torch.argmax(cls_pred, dim=-1)
        else:
            gen = torch.zeros((bs, 1), dtype=torch.long, device=gt_y.device)
            for _ in range(token_count):
                logits      = trans_encoder(gen, feat_eeg_for_trans)
                next_logits = logits[:, -1, :]
                if if_maxtest:
                    next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
                else:
                    next_token = torch.multinomial(
                        torch.softmax(next_logits, dim=-1), 1
                    )
                gen = torch.cat([gen, next_token], dim=1)
            pred_tokens = gen[:, 1:]

        gt_tokens = net.encode(gt_y)

        all_pred_tokens.extend(pred_tokens.cpu().unbind(0))
        all_gt_tokens.extend(gt_tokens.cpu().unbind(0))

        pred_y_list = []
        for i in range(bs):
            pred_y_i = net.forward_decoder(pred_tokens[i])
            pred_y_list.append(pred_y_i)
        pred_y = torch.cat(pred_y_list, dim=0)

        inv     = val_loader.dataset.inv_transform
        pred_np = inv(pred_y.cpu())
        gt_np   = inv(gt_y.cpu())
        if isinstance(pred_np, torch.Tensor):
            pred_np = pred_np.numpy()
        if isinstance(gt_np, torch.Tensor):
            gt_np = gt_np.numpy()

        # Collect the first trial to plot later.
        if vis_gt_raw is None:
            vis_gt_raw   = gt_np[0]       # [T, kin_dim]
            vis_pred_raw = pred_np[0]
            vis_name     = f"{subject[0]}_{session[0]}"

        all_pred.append(pred_np)
        all_gt.append(gt_np)

    all_pred  = np.concatenate(all_pred, axis=0)
    all_gt    = np.concatenate(all_gt,   axis=0)
    pred_flat = all_pred.reshape(-1, kin_dim)
    gt_flat   = all_gt.reshape(-1,   kin_dim)

    pcc_ch  = [float(pearsonr(pred_flat[:, c], gt_flat[:, c])[0]) for c in range(kin_dim)]
    rmse_ch = [float(np.sqrt(np.mean((pred_flat[:, c] - gt_flat[:, c])**2))) for c in range(kin_dim)]
    r2_ch   = [float(r2_score(gt_flat[:, c], pred_flat[:, c])) for c in range(kin_dim)]
    avg_pcc  = float(np.mean(pcc_ch))
    avg_rmse = float(np.mean(rmse_ch))
    avg_r2   = float(np.mean(r2_ch))

    correct_count, total_count = 0, 0
    for pred_tok, gt_tok in zip(all_pred_tokens, all_gt_tokens):
        min_len = min(len(pred_tok), len(gt_tok))
        if min_len > 0:
            correct_count += (pred_tok[:min_len] == gt_tok[:min_len]).sum().item()
            total_count   += min_len
    token_acc = correct_count * 100.0 / total_count if total_count > 0 else 0.0

    writer.add_scalar('./Val/RMSE',     avg_rmse,  nb_iter)
    writer.add_scalar('./Val/PCC',      avg_pcc,   nb_iter)
    writer.add_scalar('./Val/R2',       avg_r2,    nb_iter)
    writer.add_scalar('./Val/TokenACC', token_acc, nb_iter)

    logger.info(
        f"Val. Iter {nb_iter} : RMSE {avg_rmse:.5f} | PCC {avg_pcc:.4f} | "
        f"R2 {avg_r2:.4f} | TokenACC {token_acc:.4f}"
    )
    logger.info(
        "  RMSE/ch : " + "  ".join(f"ch{c}={v:.4f}" for c, v in enumerate(rmse_ch))
    )
    logger.info(
        "  PCC/ch  : " + "  ".join(f"ch{c}={v:.4f}" for c, v in enumerate(pcc_ch))
    )

    # ---- Plot the reference and predicted signals for the first trial ----
    if vis_gt_raw is not None:
        vis_dir = os.path.join(out_dir, 'visualizations')
        os.makedirs(vis_dir, exist_ok=True)

        # Choose channel labels according to kin_dim.
        _jnames = {
            6: ['GHR', 'GKR', 'GAR', 'GHL', 'GKL', 'GAL'],
            3: ['J0',  'J1',  'J2'],
        }.get(kin_dim, [f'J{k}' for k in range(kin_dim)])

        stem = f"iter{nb_iter:06d}_{vis_name}"

        np.save(os.path.join(vis_dir, f'{stem}_gt.npy'),   vis_gt_raw)
        np.save(os.path.join(vis_dir, f'{stem}_pred.npy'), vis_pred_raw)

        try:
            _save_curve_plot(
                vis_gt_raw, vis_pred_raw, _jnames,
                out_png=os.path.join(vis_dir, f'{stem}_curve.png'),
                title=f'Iter {nb_iter} | {vis_name} | RMSE={avg_rmse:.4f}',
            )
            logger.info(f"  Visualization saved: {vis_dir}/{stem}_curve.png")
        except Exception as _ve:
            logger.warning(f"  Visualization failed: {_ve}")

    # ---- Save the best model when RMSE improves ----
    if avg_rmse < best_rmse:
        msg = f"  --> --> \t RMSE Improved from {best_rmse:.5f} to {avg_rmse:.5f} !!!"
        logger.info(msg)
        best_rmse = avg_rmse
        best_iter = nb_iter
        torch.save(
            {'trans': trans_encoder.state_dict()},
            pjoin(out_dir, 'trans_best_rmse.pth')
        )
        eeg_ckpt = {
            'eeg_encoder':    eeg_encoder.state_dict(),
            'eeg_projection': eeg_projection.state_dict(),
            'eeg_norm':       eeg_norm.state_dict(),
        }
        torch.save(eeg_ckpt, pjoin(out_dir, 'eeg_encoder_best_rmse.pth'))
        logger.info(f"  => Best model saved (iter={best_iter}, RMSE={best_rmse:.5f})")

    # ---- Save the latest checkpoints after every evaluation ----
    torch.save(
        {'trans': trans_encoder.state_dict()},
        pjoin(out_dir, 'trans_last.pth')
    )
    eeg_ckpt_last = {
        'eeg_encoder':    eeg_encoder.state_dict(),
        'eeg_projection': eeg_projection.state_dict(),
        'eeg_norm':       eeg_norm.state_dict(),
    }
    torch.save(eeg_ckpt_last, pjoin(out_dir, 'eeg_encoder_last.pth'))

    # Resume training for trainable modules. The VQ-VAE encoder and quantizer stay in evaluation mode.
    trans_encoder.train()
    if not args.freeze_eeg_encoder:
        eeg_encoder.train()
        eeg_projection.train()
        eeg_norm.train()
    # The training loop restores the decoder's training mode at the start of each iteration.

    return best_rmse, best_iter, writer, logger


# ===============================================================
# ---- Exp dirs ----
# ===============================================================
args = option_trans.get_args_parser()
torch.manual_seed(args.seed)

data_dir, meta_dir = resolve_tmfr_data_dirs(args, TM_DATA_DIR, TM_META_DIR)

args.out_dir = os.path.join(args.out_dir, f'{args.exp_name}')
os.makedirs(args.out_dir, exist_ok=True)

# ---- Logger ----
logger = utils_model.get_logger(args.out_dir)
writer = SummaryWriter(args.out_dir)
logger.info(json.dumps(vars(args), indent=4, sort_keys=True))
logger.info("=" * 60)
logger.info("Geometry Fine-tuning Stage (GF)")
logger.info(f"  geom_loss_weight  : {args.gf_geom_loss_weight}")
logger.info(f"  ce_loss_weight    : {args.gf_ce_loss_weight}")
logger.info(f"  tau_start -> end  : {args.gf_tau_start} -> {args.gf_tau_end}")
logger.info(f"  geom_loss_type    : {args.gf_geom_loss_type}")
logger.info(f"  unfreeze_decoder  : {args.gf_unfreeze_decoder}"
            + (f"  (decoder_lr={args.gf_decoder_lr})" if args.gf_unfreeze_decoder else ""))
logger.info("=" * 60)
logger.info(f"TM data_dir={data_dir}  meta_dir={meta_dir}")

# ---- Dataloader ----
logger.info("Loading TM datasets (with raw kin, no pre-tokenization)...")

_win = args.seq_len

# Infer the EEG channel count from the first sample.
if args.eeg_channels is None:
    _probe_dataset = TMMotionDataset(
        args.dataname,
        window_size=_win,
        unit_length=2 ** args.down_t,
        data_dir=data_dir,
        meta_dir=meta_dir,
        subjects=args.train_subjects,
        sessions=args.train_sessions,
    )
    _eeg_sample, _, _, _ = _probe_dataset[0]
    args.eeg_channels = int(_eeg_sample.shape[0]) if _eeg_sample is not None else 60
    logger.info(f"[AUTO-DETECT] TM EEG channels = {args.eeg_channels}")
    del _probe_dataset
else:
    logger.info(f"[USER-SPECIFIED] EEG channels = {args.eeg_channels}")

train_dataset = TMMotionDataset(
    args.dataname,
    window_size=_win,
    unit_length=2 ** args.down_t,
    data_dir=data_dir,
    meta_dir=meta_dir,
    subjects=args.train_subjects,
    sessions=args.train_sessions,
)
train_loader = DataLoader(
    train_dataset,
    batch_size=args.batch_size,
    shuffle=True,
    num_workers=4,
    drop_last=True,
    collate_fn=tm_collate_fn,
)

val_loader = dataset_threadmill_eval.DATALoader(
    args.dataname,
    batch_size=args.batch_size,
    num_workers=4,
    window_size=_win,
    unit_length=2 ** args.down_t,
    data_dir=data_dir,
    meta_dir=meta_dir,
    subjects=args.eval_subjects,
    sessions=args.eval_sessions,
)

logger.info(f"Training samples  : {len(train_dataset)}")
logger.info(f"Evaluation samples: {len(val_loader.dataset)}")

# ---- Network ----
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
    activation='relu',
    norm=None,
)

trans_encoder = trans.EEG2Motion_Transformer(
    num_vq=args.nb_code,
    embed_dim=args.embed_dim_gpt,
    clip_dim=args.clip_dim,
    block_size=args.block_size,
    num_layers=args.num_layers,
    n_head=args.n_head_gpt,
    drop_out_rate=args.drop_out_rate,
    fc_rate=args.ff_rate,
    eeg_token_num=args.eeg_token_num,
    max_subjects=args.max_subjects if hasattr(args, 'max_subjects') else 30,
)

logger.info(f"Initializing Conformer EEG encoder with {args.eeg_channels} channels")
eeg_encoder = Conformer(
    emb_size=args.clip_dim,
    depth=args.eeg_depth,
    time_patches=args.eeg_token_num,
    n_chans=args.eeg_channels,
    num_heads=args.eeg_num_heads,
    attn_drop=args.eeg_attn_drop,
    ff_expansion=args.eeg_ff_expansion,
    ff_drop=args.eeg_ff_drop,
    patch_drop=args.eeg_patch_drop,
    temporal_kernel=args.eeg_temporal_kernel,
)
eeg_projection = nn.Linear(args.clip_dim, args.clip_dim)
eeg_norm       = nn.LayerNorm(args.clip_dim)

# ---- Load the VQ-VAE checkpoint ----
logger.info(f"Loading VQ-VAE from {args.resume_pth}")
ckpt_vq = torch.load(args.resume_pth, map_location='cpu')
net.load_state_dict(ckpt_vq['net'], strict=True)
net.eval()
net.cuda()

# Keep the encoder and quantizer frozen throughout training.
for p in net.parameters():
    p.requires_grad = False

if args.gf_unfreeze_decoder:
    # Unfreeze only the net.decoder module.
    # net.postprocess only permutes axes and has no parameters.
    for p in net.decoder.parameters():
        p.requires_grad = True
    net.decoder.train()
    _dec_n = sum(p.numel() for p in net.decoder.parameters())
    logger.info(
        f"VQ-VAE: encoder+quantizer frozen; decoder TRAINABLE "
        f"({_dec_n:,} params, lr={args.gf_decoder_lr or args.lr})"
    )
else:
    logger.info("VQ-VAE fully frozen (STE gradient still flows through codebook to Transformer).")

# Determine the number of tokens per sequence.
with torch.no_grad():
    _dummy       = torch.zeros(1, _win, args.kin_dim).cuda()
    _token_count = net.encode(_dummy).shape[1]
logger.info(f"Tokens per sequence: {_token_count}")

# ---- Load the pretrained EEG encoder ----
if args.resume_eeg_encoder is not None:
    logger.info(f"Loading EEG encoder from {args.resume_eeg_encoder}")
    ckpt_eeg = torch.load(args.resume_eeg_encoder, map_location='cpu', weights_only=False)
    if 'model' in ckpt_eeg:
        fsd = ckpt_eeg['model']
        eeg_encoder.load_state_dict(
            {k.replace('eeg_encoder.', ''): v for k, v in fsd.items()
             if k.startswith('eeg_encoder.')}, strict=True
        )
        if 'eeg_projection.weight' in fsd:
            eeg_projection.weight.data = fsd['eeg_projection.weight']
            eeg_projection.bias.data   = fsd['eeg_projection.bias']
        if 'eeg_norm.weight' in fsd:
            eeg_norm.weight.data = fsd['eeg_norm.weight']
            eeg_norm.bias.data   = fsd['eeg_norm.bias']
    elif 'eeg_encoder' in ckpt_eeg:
        eeg_encoder.load_state_dict(ckpt_eeg['eeg_encoder'], strict=True)
        if 'eeg_projection' in ckpt_eeg:
            eeg_projection.load_state_dict(ckpt_eeg['eeg_projection'], strict=True)
        if 'eeg_norm' in ckpt_eeg:
            eeg_norm.load_state_dict(ckpt_eeg['eeg_norm'], strict=True)
    else:
        raise KeyError(f"Unsupported EEG ckpt keys: {list(ckpt_eeg.keys())}")
    logger.info("EEG encoder loaded from Stage 1.")
else:
    logger.warning("--resume-eeg-encoder not set; EEG encoder will be randomly initialized.")

if args.freeze_eeg_encoder:
    for m in (eeg_encoder, eeg_projection, eeg_norm):
        for p in m.parameters():
            p.requires_grad = False
        m.eval()
    logger.info("EEG encoder frozen (--freeze-eeg-encoder).")
else:
    for m in (eeg_encoder, eeg_projection, eeg_norm):
        m.train()
    logger.info("EEG encoder trainable.")

eeg_encoder.cuda()
eeg_projection.cuda()
eeg_norm.cuda()

# ---- Load the pretrained Transformer ----
if args.resume_trans is not None:
    logger.info(f"Loading Transformer from {args.resume_trans}")
    ckpt_trans = torch.load(args.resume_trans, map_location='cpu')
    trans_encoder.load_state_dict(ckpt_trans['trans'], strict=True)
    logger.info("Transformer loaded from Stage 1.")
else:
    logger.warning("--resume-trans not set; Transformer will be randomly initialized.")
trans_encoder.train()
trans_encoder.cuda()

# ---- Optimizer & Scheduler ----
# Include decoder parameters only when --gf-unfreeze-decoder is set.
_dec_lr     = args.gf_decoder_lr if args.gf_decoder_lr is not None else args.lr
_dec_params = [p for p in net.decoder.parameters() if p.requires_grad]  # Empty unless the decoder is trainable.

if args.freeze_eeg_encoder:
    param_groups = [{'params': [p for p in trans_encoder.parameters() if p.requires_grad],
                     'lr': args.lr}]
    if _dec_params:
        param_groups.append({'params': _dec_params, 'lr': _dec_lr})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    trans_n = sum(p.numel() for p in trans_encoder.parameters() if p.requires_grad)
    dec_n   = sum(p.numel() for p in _dec_params)
    _msg = f"Optimizer: Transformer LR={args.lr} ({trans_n:,} params)"
    if dec_n:
        _msg += f" | Decoder LR={_dec_lr} ({dec_n:,} params)"
    logger.info(_msg)
else:
    eeg_lr       = args.eeg_encoder_lr if args.eeg_encoder_lr is not None else args.lr
    eeg_params   = [p for m in (eeg_encoder, eeg_projection, eeg_norm)
                    for p in m.parameters() if p.requires_grad]
    trans_params = [p for p in trans_encoder.parameters() if p.requires_grad]
    param_groups = [
        {'params': eeg_params,   'lr': eeg_lr},
        {'params': trans_params, 'lr': args.lr},
    ]
    if _dec_params:
        param_groups.append({'params': _dec_params, 'lr': _dec_lr})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    eeg_n   = sum(p.numel() for p in eeg_params)
    trans_n = sum(p.numel() for p in trans_params)
    dec_n   = sum(p.numel() for p in _dec_params)
    _msg = (f"Optimizer: EEG LR={eeg_lr} ({eeg_n:,}) | Trans LR={args.lr} ({trans_n:,})")
    if dec_n:
        _msg += f" | Decoder LR={_dec_lr} ({dec_n:,})"
    _msg += f" | Total: {eeg_n + trans_n + dec_n:,}"
    logger.info(_msg)

scheduler = build_scheduler(args, optimizer)
logger.info(
    f"LR scheduler: {args.lr_scheduler_type}"
    + (f" (milestones={args.lr_scheduler}, gamma={args.gamma})"
       if args.lr_scheduler_type == 'multistep' else '')
    + (f" (T_max={args.total_iter}, min_lr={args.min_lr})"
       if args.lr_scheduler_type == 'cosine' else '')
)

loss_ce_fn = torch.nn.CrossEntropyLoss()


# ---- Cycle through the data loader indefinitely ----
def cycle_loader(loader):
    while True:
        for batch in loader:
            yield batch

train_loader_iter = cycle_loader(train_loader)

# ===============================================================
# ---- Training ----
# ===============================================================
nb_iter              = 0
avg_loss_total       = 0.
avg_loss_ce          = 0.
avg_loss_geom        = 0.
avg_loss_eeg_align   = 0.
avg_eeg_acc          = 0.
right_num            = 0
nb_sample_train      = 0

logger.info("Starting Geometry Fine-tuning training loop...")

# Evaluate before fine-tuning.
best_rmse, best_iter, writer, logger = evaluation_transformer_tm(
    args.out_dir, val_loader, net, trans_encoder, logger, writer, nb_iter,
    best_rmse=float('inf'), best_iter=0,
    eeg_encoder=eeg_encoder, eeg_projection=eeg_projection, eeg_norm=eeg_norm,
    if_maxtest=args.if_maxtest, use_parallel_decode=args.use_parallel_decode,
    eeg_feature_mode=args.eeg_feature_mode,
    nb_code=args.nb_code, kin_dim=args.kin_dim, token_count=_token_count,
)

while nb_iter <= args.total_iter:
    # Keep the EEG encoder in evaluation mode when frozen.
    if args.freeze_eeg_encoder:
        for m in (eeg_encoder, eeg_projection, eeg_norm):
            if m.training:
                m.eval()
    # Restore training mode for the unfrozen decoder after evaluation.
    if args.gf_unfreeze_decoder and not net.decoder.training:
        net.decoder.train()

    batch = next(train_loader_iter)
    eeg, y, session, subject = batch

    gt_y_cuda = y.cuda().float()      # Normalized motion [B, T_kin, kin_dim].
    bs = gt_y_cuda.shape[0]

    # ---- Encode EEG ----
    if isinstance(eeg, list):
        eeg_batch = torch.stack([e.float().cuda() for e in eeg], dim=0)
    else:
        eeg_batch = eeg.cuda().float()   # [B, C, T_eeg]

    feat_eeg_raw = eeg_encoder(eeg_batch)   # [B, eeg_token_num, clip_dim]

    if args.eeg_feature_mode == 'align_only':
        feat_eeg_for_align = eeg_norm(eeg_projection(feat_eeg_raw))
        feat_eeg_for_trans = feat_eeg_raw
    elif args.eeg_feature_mode == 'trans_only':
        feat_eeg_for_align = feat_eeg_raw
        feat_eeg_for_trans = eeg_norm(eeg_projection(feat_eeg_raw))
    elif args.eeg_feature_mode == 'raw':
        feat_eeg_for_align = feat_eeg_raw
        feat_eeg_for_trans = feat_eeg_raw
    else:
        raise ValueError(f"Unknown eeg_feature_mode: {args.eeg_feature_mode}")

    # ---- Quantize the targets on the fly without caching tokens ----
    with torch.no_grad():
        gt_tokens = net.encode(gt_y_cuda)    # [B, T_tokens]

    subject_ids = torch.tensor(
        [extract_subject_id(s) for s in subject],
        dtype=torch.long, device=gt_y_cuda.device,
    )

    # ---- Transformer forward pass ----
    if args.use_parallel_decode:
        cls_pred = trans_encoder.parallel_decode(
            feat_eeg_for_trans, target_num=gt_tokens.shape[1], subject_ids=subject_ids
        )
    else:
        input_index = gt_tokens[:, :-1]
        if args.pkeep == -1:
            proba = np.random.rand(1)[0]
            mask  = torch.bernoulli(proba * torch.ones(input_index.shape,
                                                        device=input_index.device))
        else:
            mask = torch.bernoulli(args.pkeep * torch.ones(input_index.shape,
                                                             device=input_index.device))
        mask      = mask.round().to(dtype=torch.int64)
        r_indices = torch.randint_like(input_index, args.nb_code)
        a_indices = mask * input_index + (1 - mask) * r_indices
        cls_pred  = trans_encoder(a_indices, feat_eeg_for_trans)

    cls_pred = cls_pred.contiguous()    # [B, T_tokens, nb_code]

    # ---- Token cross-entropy loss ----
    loss_cls = torch.tensor(0.0, device=gt_y_cuda.device)
    if args.gf_ce_loss_weight > 0:
        token_len = min(cls_pred.shape[1], gt_tokens.shape[1])
        for i in range(bs):
            if token_len > 0:
                loss_cls += loss_ce_fn(
                    cls_pred[i][:token_len], gt_tokens[i][:token_len]
                ) / bs

        # Estimate token accuracy during training.
        with torch.no_grad():
            _, idx_pred = torch.max(cls_pred[:, :token_len], dim=-1)
            right_num       += (idx_pred == gt_tokens[:, :token_len]).sum().item()
            nb_sample_train += bs * token_len

    # ---- Geometry loss with straight-through decoding ----
    loss_geom = torch.tensor(0.0, device=gt_y_cuda.device)
    if args.gf_geom_loss_weight > 0:
        tau = get_tau(nb_iter, args.total_iter, args.gf_tau_start, args.gf_tau_end)

        # STE decoding follows cls_pred → Gumbel-Softmax(hard=True) @ codebook → decoder → decoded_kin.
        decoded_kin = gumbel_ste_decode_kin(net, cls_pred, tau)   # [B, T_kin, kin_dim]

        # Compare decoded_kin and the target directly in normalized space.
        if args.gf_geom_loss_type == 'smoothl1':
            loss_geom = F.smooth_l1_loss(decoded_kin, gt_y_cuda)
        else:
            loss_geom = F.mse_loss(decoded_kin, gt_y_cuda)
    else:
        tau = args.gf_tau_end   # Skip annealing and use the final temperature for logging only.

    # ---- Optional EEG alignment loss as in Transformer pretraining ----
    eeg_align_loss        = torch.tensor(0.0, device=gt_y_cuda.device)
    eeg_align_accuracy    = 0.0

    has_align = not args.freeze_eeg_encoder and (
        args.eeg_align_loss_weight > 0 or args.eeg_cosine_loss_weight > 0
        or args.eeg_l2_loss_weight > 0 or args.eeg_supcon_loss_weight > 0
    )
    if has_align:
        if feat_eeg_raw.shape[1] == gt_tokens.shape[1]:
            feat_proc = feat_eeg_for_align
            with torch.no_grad():
                codebook = net.quantizer.codebook    # [nb_code, code_dim]
            feat_norm = F.normalize(feat_proc, p=2, dim=-1)
            cb_norm   = F.normalize(codebook,  p=2, dim=-1)
            similarity   = torch.matmul(feat_norm, cb_norm.t())
            logits_align = similarity / args.eeg_align_temperature

            eeg_align_ce_loss     = torch.tensor(0.0, device=gt_y_cuda.device)
            eeg_align_cosine_loss = torch.tensor(0.0, device=gt_y_cuda.device)
            eeg_align_l2_loss     = torch.tensor(0.0, device=gt_y_cuda.device)
            eeg_align_supcon_loss = torch.tensor(0.0, device=gt_y_cuda.device)

            if args.eeg_align_loss_weight > 0:
                eeg_align_ce_loss = F.cross_entropy(
                    logits_align.view(-1, logits_align.shape[-1]),
                    gt_tokens.view(-1),
                )
            if args.eeg_cosine_loss_weight > 0:
                gt_emb = F.embedding(gt_tokens, codebook)
                eeg_align_cosine_loss = (
                    1 - (feat_norm * F.normalize(gt_emb, p=2, dim=-1)).sum(-1)
                ).mean()
            if args.eeg_l2_loss_weight > 0:
                gt_emb = F.embedding(gt_tokens, codebook)
                eeg_align_l2_loss = F.mse_loss(feat_proc, gt_emb)
            if args.eeg_supcon_loss_weight > 0:
                eeg_align_supcon_loss = compute_supcon_loss(
                    feat_norm, gt_tokens, temperature=args.eeg_supcon_temperature
                )

            pred_tok = torch.argmax(logits_align, dim=-1)
            eeg_align_accuracy = (pred_tok == gt_tokens).float().mean().item()

            eeg_align_loss = (
                args.eeg_align_loss_weight   * eeg_align_ce_loss
                + args.eeg_cosine_loss_weight * eeg_align_cosine_loss
                + args.eeg_l2_loss_weight     * eeg_align_l2_loss
                + args.eeg_supcon_loss_weight * eeg_align_supcon_loss
            )

    # ---- Combine losses and backpropagate ----
    total_loss = (args.gf_ce_loss_weight   * loss_cls
                + args.gf_geom_loss_weight * loss_geom
                + eeg_align_loss)

    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()
    if scheduler is not None:
        scheduler.step()

    avg_loss_total     += total_loss.item()
    avg_loss_ce        += loss_cls.item()
    avg_loss_geom      += loss_geom.item()
    avg_loss_eeg_align += eeg_align_loss.item()
    avg_eeg_acc        += eeg_align_accuracy
    nb_iter            += 1

    # ---- Log training metrics ----
    if nb_iter % args.print_iter == 0:
        avg_total_p = avg_loss_total     / args.print_iter
        avg_ce_p    = avg_loss_ce        / args.print_iter
        avg_geom_p  = avg_loss_geom      / args.print_iter
        avg_align_p = avg_loss_eeg_align / args.print_iter
        avg_eeg_p   = avg_eeg_acc        / args.print_iter * 100
        token_acc_train = right_num * 100.0 / max(nb_sample_train, 1)
        cur_tau   = get_tau(nb_iter, args.total_iter, args.gf_tau_start, args.gf_tau_end)

        writer.add_scalar('./Loss/total',     avg_total_p, nb_iter)
        writer.add_scalar('./Loss/ce',        avg_ce_p,    nb_iter)
        writer.add_scalar('./Loss/geom',      avg_geom_p,  nb_iter)
        writer.add_scalar('./Loss/eeg_align', avg_align_p, nb_iter)
        writer.add_scalar('./Tau',            cur_tau,     nb_iter)
        writer.add_scalar('./ACC/train_token', token_acc_train, nb_iter)

        msg = (
            f"[GF] Iter {nb_iter} : "
            f"Total {avg_total_p:.5f} | CE {avg_ce_p:.5f} | "
            f"Geom {avg_geom_p:.5f} | τ {cur_tau:.4f} | "
            f"TokenACC {token_acc_train:.2f}%"
        )
        if has_align:
            msg += f" | EEG_Align {avg_align_p:.5f} | EEG_ACC {avg_eeg_p:.2f}%"
        logger.info(msg)

        avg_loss_total = avg_loss_ce = avg_loss_geom = avg_loss_eeg_align = 0.
        avg_eeg_acc = right_num = nb_sample_train = 0

    # ---- Evaluate ----
    if nb_iter % args.eval_iter == 0:
        best_rmse, best_iter, writer, logger = evaluation_transformer_tm(
            args.out_dir, val_loader, net, trans_encoder, logger, writer, nb_iter,
            best_rmse=best_rmse, best_iter=best_iter,
            eeg_encoder=eeg_encoder, eeg_projection=eeg_projection, eeg_norm=eeg_norm,
            if_maxtest=args.if_maxtest, use_parallel_decode=args.use_parallel_decode,
            eeg_feature_mode=args.eeg_feature_mode,
            nb_code=args.nb_code, kin_dim=args.kin_dim, token_count=_token_count,
        )

    if nb_iter == args.total_iter:
        msg_final = f"[GF] Training done. Best iter {best_iter} : RMSE {best_rmse:.5f}"
        logger.info(msg_final)
        break
