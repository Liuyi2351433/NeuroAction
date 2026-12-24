# Parts of the Transformer training loop are adapted from T2M-GPT for TM and FR.
# https://github.com/Mael-zys/T2M-GPT/blob/b1446f1239f0fce579f922b5b10dd1b1103669cc/train_t2m_trans.py
# See the repository root LICENSE for Apache-2.0 terms.

"""
train_threadmill_trans.py
=========================
Train the EEG encoder and motion Transformer jointly for TM or FR.

Differences from train_t2m_trans.py
  - Use dataset_threadmill_train, dataset_threadmill_eval and
    dataset_threadmill_train_idx. Raw batches contain (eeg, y, session, subject)
    without the global_data field.
  - Build VQVAE_NEW(kin_dim=args.kin_dim) and access its codebook through
    net.quantizer.codebook.
  - The local evaluation_transformer_tm computes PCC, RMSE, R2 and token
    accuracy without FID or EvaluatorModelWrapper.
  - Keep the same losses, Transformer, EEG encoder and checkpoint and log formats.

Set --kin-dim to the number of motion channels (6 for TM or 3 for FR).

Shared modules
  option_transformer.get_args_parser
  models.vqvae.VQVAE_NEW
  models.t2m_trans.EEG2Motion_Transformer
  models.eeg_encoder.Conformer
  utils.utils_model.get_logger and initial_optim
  dataset.TMFR_datasets.dataset_threadmill_train, eval and train_idx
"""

import gc
import json
import os
import re
import warnings
from os.path import join as pjoin

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr
from sklearn.metrics import r2_score
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

if __package__:
    from ._bootstrap_t2m_path import resolve_tmfr_data_dirs
else:
    from _bootstrap_t2m_path import resolve_tmfr_data_dirs

from T2M.dataset.TMFR_datasets import (
    dataset_threadmill_eval,
    dataset_threadmill_train,
    dataset_threadmill_train_idx,
)
from T2M.models import t2m_trans as trans, vqvae
from T2M.models.eeg_encoder import Conformer
from T2M.options import option_transformer as option_trans
from T2M.utils import utils_model

warnings.filterwarnings('ignore')

# ---------------------------------------------------------------
# Match TM_preprocess_contra_rawY_walkonly.py. Override with environment variables or --tm-data-dir.
TM_DATA_DIR  = os.environ.get('TM_DATA_DIR', '/content/TM/')
TM_META_DIR  = os.environ.get('TM_META_DIR', '/content/TM_meta/')
TM_TOKEN_DIR = os.environ.get('TM_TOKEN_DIR', '/content/TM_tokens/')


# ---------------------------------------------------------------
# Helpers matching the implementations in train_t2m_trans.py.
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


def build_scheduler(args, optimizer):
    """
    Build a learning-rate scheduler from --lr-scheduler-type as in train_rvq.py.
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


def ensure_frozen_models_eval():
    """Keep frozen models in evaluation mode."""
    if net.training:
        net.eval()
    if args.freeze_eeg_encoder:
        for m in (eeg_encoder, eeg_projection, eeg_norm):
            if m.training:
                m.eval()


# ---------------------------------------------------------------
# TM/FR evaluation in place of eval_trans.evaluation_transformer.
# Report PCC, RMSE and R2 without FID.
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

    all_pred: list = []
    all_gt:   list = []
    all_pred_tokens: list = []   # Used for token accuracy.
    all_gt_tokens:   list = []

    for batch in val_loader:
        eeg, y, session, subject = batch
        gt_y = y.cuda().float()         # [B, T_kin, kin_dim]
        bs   = gt_y.shape[0]

        eeg_batch    = eeg.cuda().float()               # [B, C, T_eeg]
        feat_eeg_raw = eeg_encoder(eeg_batch)           # [B, eeg_token_num, clip_dim]

        # Process features as in training.
        if eeg_feature_mode == 'align_only' or eeg_feature_mode == 'raw':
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
            pred_tokens = torch.argmax(cls_pred, dim=-1)    # [B, token_count]
        else:
            # Generate tokens autoregressively.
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
            pred_tokens = gen[:, 1:]                        # [B, token_count]

        # Re-encode ground-truth y as in eval_trans.py to get the target tokens.
        gt_tokens = net.encode(gt_y)                        # [B, token_count]

        # Accumulate tokens for the accuracy calculation.
        all_pred_tokens.extend(pred_tokens.cpu().unbind(0))
        all_gt_tokens.extend(gt_tokens.cpu().unbind(0))

        # Decode each sample separately because forward_decoder calls view(1, ...).
        pred_y_list = []
        for i in range(bs):
            pred_y_i = net.forward_decoder(pred_tokens[i])  # [1, T_kin, kin_dim]
            pred_y_list.append(pred_y_i)
        pred_y = torch.cat(pred_y_list, dim=0)              # [B, T_kin, kin_dim]

        # Restore values to their original scale.
        inv = val_loader.dataset.inv_transform
        pred_np = inv(pred_y.cpu()).numpy() if not isinstance(inv(pred_y.cpu()), np.ndarray) \
                  else inv(pred_y.cpu())
        gt_np   = inv(gt_y.cpu()).numpy()   if not isinstance(inv(gt_y.cpu()),   np.ndarray) \
                  else inv(gt_y.cpu())

        all_pred.append(pred_np)
        all_gt.append(gt_np)

    all_pred = np.concatenate(all_pred, axis=0)   # [N, T_kin, kin_dim]
    all_gt   = np.concatenate(all_gt,   axis=0)
    pred_flat = all_pred.reshape(-1, kin_dim)      # [N*T, kin_dim]
    gt_flat   = all_gt.reshape(-1,   kin_dim)

    # Average PCC, RMSE and R2 over channels.
    pcc_ch  = [float(pearsonr(pred_flat[:, c], gt_flat[:, c])[0]) for c in range(kin_dim)]
    rmse_ch = [float(np.sqrt(np.mean((pred_flat[:, c] - gt_flat[:, c])**2))) for c in range(kin_dim)]
    r2_ch   = [float(r2_score(gt_flat[:, c], pred_flat[:, c])) for c in range(kin_dim)]
    avg_pcc  = float(np.mean(pcc_ch))
    avg_rmse = float(np.mean(rmse_ch))
    avg_r2   = float(np.mean(r2_ch))

    # Compute token accuracy as in eval_trans._calculate_token_accuracy.
    correct_count, total_count = 0, 0
    for pred_tok, gt_tok in zip(all_pred_tokens, all_gt_tokens):
        min_len = min(len(pred_tok), len(gt_tok))
        if min_len > 0:
            correct_count += (pred_tok[:min_len] == gt_tok[:min_len]).sum().item()
            total_count   += min_len
    token_acc = correct_count * 100.0 / total_count if total_count > 0 else 0.0

    writer.add_scalar('./Val/RMSE',      avg_rmse,  nb_iter)
    writer.add_scalar('./Val/PCC',       avg_pcc,   nb_iter)
    writer.add_scalar('./Val/R2',        avg_r2,    nb_iter)
    writer.add_scalar('./Val/TokenACC',  token_acc, nb_iter)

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

    # ---- Save the best model when RMSE improves ----
    if avg_rmse < best_rmse:
        msg = f"  --> --> \t RMSE Improved from {best_rmse:.5f} to {avg_rmse:.5f} !!!"
        logger.info(msg)
        best_rmse = avg_rmse
        best_iter = nb_iter
        # Save the Transformer separately using the eval_trans.evaluation_transformer format.
        torch.save(
            {'trans': trans_encoder.state_dict()},
            pjoin(out_dir, 'trans_best_rmse.pth')
        )
        # Save the EEG encoder separately.
        eeg_ckpt = {'eeg_encoder': eeg_encoder.state_dict(),
                    'eeg_projection': eeg_projection.state_dict(),
                    'eeg_norm': eeg_norm.state_dict()}
        torch.save(eeg_ckpt, pjoin(out_dir, 'eeg_encoder_best_rmse.pth'))
        logger.info(
            f"  => Best model saved (iter={best_iter}, RMSE={best_rmse:.5f})"
        )

    # ---- Save the latest checkpoints after each evaluation as in eval_trans.evaluation_transformer ----
    torch.save(
        {'trans': trans_encoder.state_dict()},
        pjoin(out_dir, 'trans_last.pth')
    )
    eeg_ckpt_last = {'eeg_encoder': eeg_encoder.state_dict(),
                     'eeg_projection': eeg_projection.state_dict(),
                     'eeg_norm': eeg_norm.state_dict()}
    torch.save(eeg_ckpt_last, pjoin(out_dir, 'eeg_encoder_last.pth'))

    # Return trainable modules to training mode.
    net.train()
    trans_encoder.train()
    if not args.freeze_eeg_encoder:
        eeg_encoder.train()
        eeg_projection.train()
        eeg_norm.train()

    return best_rmse, best_iter, writer, logger


# ===============================================================
# ---- Exp dirs ----
# ===============================================================
args = option_trans.get_args_parser()
torch.manual_seed(args.seed)

# The shared parser defaults to /content/FR/. Use the TM path for TM unless overridden on the command line.
data_dir, meta_dir = resolve_tmfr_data_dirs(args, TM_DATA_DIR, TM_META_DIR)
token_root = TM_TOKEN_DIR

args.out_dir = os.path.join(args.out_dir, f'{args.exp_name}')
args.vq_dir  = os.path.join(token_root, f'{args.vq_name}')
os.makedirs(args.out_dir, exist_ok=True)
os.makedirs(args.vq_dir,  exist_ok=True)

# ---- Logger ----
logger = utils_model.get_logger(args.out_dir)
writer = SummaryWriter(args.out_dir)
logger.info(json.dumps(vars(args), indent=4, sort_keys=True))
logger.info(f'Data dir : {data_dir}')
logger.info(f'Meta dir : {meta_dir}')
logger.info(f'Token dir: {args.vq_dir}')

# ---- Dataloader ----
logger.info("=" * 60)
logger.info("Loading TM datasets...")
logger.info(f"Train subjects : {args.train_subjects if args.train_subjects else 'All'}")
logger.info(f"Train sessions : {args.train_sessions if args.train_sessions else 'All'}")
logger.info(f"Eval  subjects : {args.eval_subjects  if args.eval_subjects  else 'All'}")
logger.info(f"Eval  sessions : {args.eval_sessions  if args.eval_sessions  else 'All'}")
logger.info("=" * 60)

_win = args.seq_len   # The TM window spans 40 frames (20 Hz × 2 s). Set it with --seq-len.

# Tokenization processes one sample at a time and requires batch_size=1.
train_loader_raw = dataset_threadmill_train.DATALoader(
    args.dataname,
    batch_size=1,
    num_workers=0,
    window_size=_win,
    unit_length=2 ** args.down_t,
    data_dir=data_dir,
    meta_dir=meta_dir,
    subjects=args.train_subjects,
    sessions=args.train_sessions,
)

# Infer the channel count from the first example and rebuild the loader to include it.
if args.eeg_channels is None:
    _first = next(iter(train_loader_raw))
    _eeg_s = _first[0]   # [1, C, T_eeg]
    args.eeg_channels = int(_eeg_s.shape[1]) if _eeg_s is not None else 60
    logger.info(f"[AUTO-DETECT] TM EEG channels = {args.eeg_channels}")
    del _first
    train_loader_raw = dataset_threadmill_train.DATALoader(
        args.dataname, batch_size=1, num_workers=0,
        window_size=_win, unit_length=2 ** args.down_t,
        data_dir=data_dir, meta_dir=meta_dir,
        subjects=args.train_subjects, sessions=args.train_sessions,
    )
else:
    logger.info(f"[USER-SPECIFIED] EEG channels = {args.eeg_channels}")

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

logger.info(f"Training samples  : {len(train_loader_raw.dataset)}")
logger.info(f"Evaluation samples: {len(val_loader.dataset)}")

# ---- Network ----
# Set the VQ-VAE motion dimension with --kin-dim.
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

# ---- EEG Encoder ----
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

# Load the EEG encoder checkpoint as in train_t2m_trans.py.
if args.resume_eeg_encoder is not None:
    logger.info(f'Loading EEG encoder from {args.resume_eeg_encoder}')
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
    logger.info("EEG encoder loaded.")

if args.freeze_eeg_encoder:
    for m in (eeg_encoder, eeg_projection, eeg_norm):
        for p in m.parameters():
            p.requires_grad = False
        m.eval()
    logger.info("EEG encoder frozen.")
else:
    for m in (eeg_encoder, eeg_projection, eeg_norm):
        m.train()
    logger.info("EEG encoder trainable.")

eeg_encoder.cuda()
eeg_projection.cuda()
eeg_norm.cuda()

# Load the VQ-VAE checkpoint.
logger.info(f'Loading VQ-VAE from {args.resume_pth}')
ckpt_vq = torch.load(args.resume_pth, map_location='cpu')
net.load_state_dict(ckpt_vq['net'], strict=True)
net.eval()
net.cuda()
for p in net.parameters():
    p.requires_grad = False
logger.info("VQ-VAE frozen.")

# Infer the number of tokens per sequence from the network.
with torch.no_grad():
    _dummy      = torch.zeros(1, _win, args.kin_dim).cuda()
    _token_count = net.encode(_dummy).shape[1]
logger.info(f"Tokens per sequence: {_token_count}")

# Load the Transformer checkpoint.
if args.resume_trans is not None:
    logger.info(f'Loading Transformer from {args.resume_trans}')
    ckpt_trans = torch.load(args.resume_trans, map_location='cpu')
    trans_encoder.load_state_dict(ckpt_trans['trans'], strict=True)
trans_encoder.train()
trans_encoder.cuda()

# ---- Configure the optimizer and scheduler as in train_t2m_trans.py ----
if args.freeze_eeg_encoder:
    optimizer = utils_model.initial_optim(
        args.decay_option, args.lr, args.weight_decay, trans_encoder, args.optimizer
    )
else:
    eeg_lr  = args.eeg_encoder_lr if args.eeg_encoder_lr is not None else args.lr
    eeg_params   = [p for m in (eeg_encoder, eeg_projection, eeg_norm)
                    for p in m.parameters() if p.requires_grad]
    trans_params = [p for p in trans_encoder.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{'params': eeg_params, 'lr': eeg_lr},
         {'params': trans_params, 'lr': args.lr}],
        weight_decay=args.weight_decay,
    )
    eeg_n   = sum(p.numel() for p in eeg_params)
    trans_n = sum(p.numel() for p in trans_params)
    logger.info(f"EEG encoder params: {eeg_n:,} | Transformer params: {trans_n:,} | "
                f"Total trainable: {eeg_n + trans_n:,}")

logger.info(f"EEG feature mode: {args.eeg_feature_mode}")
scheduler = build_scheduler(args, optimizer)
logger.info(
    f"LR scheduler: {args.lr_scheduler_type}"
    + (f" (milestones={args.lr_scheduler}, gamma={args.gamma})"
       if args.lr_scheduler_type == 'multistep' else '')
    + (f" (T_max={args.total_iter}, min_lr={args.min_lr})"
       if args.lr_scheduler_type == 'cosine' else '')
)

loss_ce = torch.nn.CrossEntropyLoss()

# ===============================================================
# ---- Tokenize training data ----
# ===============================================================
logger.info(f"Encoding motion to tokens → {args.vq_dir}")
sample_idx = 0
for batch in tqdm(train_loader_raw, desc="Encoding motion tokens"):
    # TM batches contain (eeg, y, session, subject) without global_data.
    eeg, y, session, subject = batch

    y_cuda = y.cuda().float()   # [1, T_kin, kin_dim]
    with torch.no_grad():
        target = net.encode(y_cuda)     # [1, token_count]
    target_np = target.cpu().numpy()[0]  # [token_count]

    save_data: dict = {
        'target':  target_np,
        'session': session[0],
        'subject': subject[0],
    }
    if eeg[0] is not None:
        save_data['eeg'] = eeg[0].cpu().numpy()   # [C, T_eeg]

    save_path = pjoin(args.vq_dir, f'{subject[0]}_{session[0]}_{sample_idx}.npz')
    np.savez(save_path, **save_data)
    sample_idx += 1

logger.info(f"Tokenized {sample_idx} samples → {args.vq_dir}")

del train_loader_raw
gc.collect()
torch.cuda.empty_cache()
logger.info("Released raw dataset memory.")

# Load the token cache with dataset_threadmill_train_idx.
train_loader = dataset_threadmill_train_idx.DATALoader(
    args.vq_dir,
    batch_size=args.batch_size,
    codebook_size=args.nb_code,
    max_motion_length=_token_count + 1,
    unit_length=2 ** args.down_t,
)
train_loader_iter = dataset_threadmill_train_idx.cycle(train_loader)

# ===============================================================
# ---- Training ----
# ===============================================================
nb_iter          = 0
avg_loss_cls     = 0.
avg_loss_eeg_align = 0.
avg_loss_eeg_ce    = 0.
avg_loss_eeg_cosine = 0.
avg_loss_eeg_l2    = 0.
avg_loss_eeg_supcon = 0.
avg_eeg_acc      = 0.
right_num        = 0
nb_sample_train  = 0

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
    ensure_frozen_models_eval()

    batch = next(train_loader_iter)
    # Tokenized TM batches contain (eeg, m_tokens, m_tokens_len, subject) without global_data.
    eeg, m_tokens, m_tokens_len, subject = batch
    m_tokens, m_tokens_len = m_tokens.cuda(), m_tokens_len.cuda()
    bs     = m_tokens.shape[0]
    target = m_tokens.cuda()

    # ---- Process EEG ----
    eeg_batch = torch.stack(
        [eeg[j].float().cuda() for j in range(bs)], dim=0
    )  # [B, C, T_eeg]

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

    # ---- Compute the EEG alignment objective as in train_t2m_trans.py ----
    eeg_align_ce_loss     = torch.tensor(0.0).cuda()
    eeg_align_cosine_loss = torch.tensor(0.0).cuda()
    eeg_align_l2_loss     = torch.tensor(0.0).cuda()
    eeg_align_supcon_loss = torch.tensor(0.0).cuda()
    eeg_align_loss        = torch.tensor(0.0).cuda()
    eeg_align_accuracy    = 0.0

    has_align = not args.freeze_eeg_encoder and (
        args.eeg_align_loss_weight > 0 or args.eeg_cosine_loss_weight > 0
        or args.eeg_l2_loss_weight > 0 or args.eeg_supcon_loss_weight > 0
    )
    if has_align:
        with torch.no_grad():
            # VQVAE_NEW exposes net.quantizer.codebook directly.
            codebook      = net.quantizer.codebook      # [nb_code, code_dim]
            gt_tokens_align = m_tokens                  # [B, token_count]

        if feat_eeg_raw.shape[1] == gt_tokens_align.shape[1]:
            feat_proc  = feat_eeg_for_align
            feat_norm  = F.normalize(feat_proc, p=2, dim=-1)
            cb_norm    = F.normalize(codebook,  p=2, dim=-1)
            similarity = torch.matmul(feat_norm, cb_norm.t())
            logits_align = similarity / args.eeg_align_temperature

            if args.eeg_align_loss_weight > 0:
                eeg_align_ce_loss = F.cross_entropy(
                    logits_align.view(-1, logits_align.shape[-1]),
                    gt_tokens_align.view(-1),
                )
            if args.eeg_cosine_loss_weight > 0:
                gt_emb = F.embedding(gt_tokens_align, codebook)
                eeg_align_cosine_loss = (
                    1 - (feat_norm * F.normalize(gt_emb, p=2, dim=-1)).sum(-1)
                ).mean()
            if args.eeg_l2_loss_weight > 0:
                gt_emb = F.embedding(gt_tokens_align, codebook)
                eeg_align_l2_loss = F.mse_loss(feat_proc, gt_emb)
            if args.eeg_supcon_loss_weight > 0:
                eeg_align_supcon_loss = compute_supcon_loss(
                    feat_norm, gt_tokens_align, temperature=args.eeg_supcon_temperature
                )

            pred_tok = torch.argmax(logits_align, dim=-1)
            eeg_align_accuracy = (pred_tok == gt_tokens_align).float().mean().item()

            eeg_align_loss = (
                args.eeg_align_loss_weight  * eeg_align_ce_loss
                + args.eeg_cosine_loss_weight * eeg_align_cosine_loss
                + args.eeg_l2_loss_weight     * eeg_align_l2_loss
                + args.eeg_supcon_loss_weight  * eeg_align_supcon_loss
            )

    # ---- Run the Transformer forward pass as in train_t2m_trans.py ----
    subject_ids = torch.tensor(
        [extract_subject_id(s) for s in subject],
        dtype=torch.long, device=feat_eeg_for_trans.device,
    )

    if args.use_parallel_decode:
        cls_pred = trans_encoder.parallel_decode(
            feat_eeg_for_trans, target_num=target.shape[1], subject_ids=subject_ids
        )
    else:
        input_index = target[:, :-1]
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

    cls_pred = cls_pred.contiguous()   # [B, T, nb_code]

    loss_cls = 0.0
    for i in range(bs):
        valid_len = min(m_tokens_len[i].item(), cls_pred.shape[1], target.shape[1])
        if valid_len > 0:
            loss_cls += loss_ce(cls_pred[i][:valid_len], target[i][:valid_len]) / bs
        if valid_len > 0:
            probs = torch.softmax(cls_pred[i][:valid_len], dim=-1)
            _, idx_pred = torch.max(probs, dim=-1)
            right_num += (idx_pred.flatten() == target[i][:valid_len].flatten()).sum().item()

    total_loss = loss_cls + eeg_align_loss

    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()
    if scheduler is not None:
        scheduler.step()

    avg_loss_cls        += loss_cls.item()
    avg_loss_eeg_align  += eeg_align_loss.item()
    avg_loss_eeg_ce     += eeg_align_ce_loss.item()
    avg_loss_eeg_cosine += eeg_align_cosine_loss.item()
    avg_loss_eeg_l2     += eeg_align_l2_loss.item()
    avg_loss_eeg_supcon += eeg_align_supcon_loss.item()
    avg_eeg_acc         += eeg_align_accuracy
    nb_sample_train     += (m_tokens_len + 1).sum().item()
    nb_iter             += 1

    # ---- Log progress ----
    if nb_iter % args.print_iter == 0:
        avg_loss_cls        /= args.print_iter
        avg_eeg_acc_print    = avg_eeg_acc * 100 / args.print_iter
        avg_acc              = right_num * 100 / max(nb_sample_train, 1)

        writer.add_scalar('./Loss/train', avg_loss_cls, nb_iter)
        writer.add_scalar('./ACC/train',  avg_acc,      nb_iter)

        msg = f"Train. Iter {nb_iter} : Loss. {avg_loss_cls:.5f}, ACC. {avg_acc:.4f}"

        if args.eeg_align_loss_weight > 0 or args.eeg_cosine_loss_weight > 0 or args.eeg_l2_loss_weight > 0 or args.eeg_supcon_loss_weight > 0:
            avg_align_print   = avg_loss_eeg_align  / args.print_iter
            avg_ce_print      = avg_loss_eeg_ce     / args.print_iter
            avg_cos_print     = avg_loss_eeg_cosine / args.print_iter
            avg_l2_print      = avg_loss_eeg_l2     / args.print_iter
            avg_sc_print      = avg_loss_eeg_supcon / args.print_iter
            writer.add_scalar('./Loss/eeg_align_total', avg_align_print,   nb_iter)
            writer.add_scalar('./ACC/eeg_align',         avg_eeg_acc_print, nb_iter)
            msg += f", EEG_ACC. {avg_eeg_acc_print:.4f}"
            if args.eeg_align_loss_weight > 0:
                writer.add_scalar('./Loss/eeg_align_ce', avg_ce_print, nb_iter)
                msg += f", EEG_CE. {avg_ce_print:.5f}"
            if args.eeg_cosine_loss_weight > 0:
                writer.add_scalar('./Loss/eeg_align_cosine', avg_cos_print, nb_iter)
                msg += f", EEG_Cos. {avg_cos_print:.5f}"
            if args.eeg_l2_loss_weight > 0:
                writer.add_scalar('./Loss/eeg_align_l2', avg_l2_print, nb_iter)
                msg += f", EEG_L2. {avg_l2_print:.5f}"
            if args.eeg_supcon_loss_weight > 0:
                writer.add_scalar('./Loss/eeg_align_supcon', avg_sc_print, nb_iter)
                msg += f", EEG_SupCon. {avg_sc_print:.5f}"

        logger.info(msg)
        avg_loss_cls = avg_loss_eeg_align = avg_loss_eeg_ce = avg_loss_eeg_cosine = 0.
        avg_loss_eeg_l2 = avg_loss_eeg_supcon = avg_eeg_acc = 0.
        right_num = nb_sample_train = 0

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
        ensure_frozen_models_eval()

    if nb_iter == args.total_iter:
        msg_final = f"Train. Iter {best_iter} : RMSE. {best_rmse:.5f}"
        logger.info(msg_final)
        break
