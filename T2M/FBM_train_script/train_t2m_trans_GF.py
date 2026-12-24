# Parts of the Transformer initialization and logging are adapted from T2M-GPT for FBM.
# https://github.com/Mael-zys/T2M-GPT/blob/b1446f1239f0fce579f922b5b10dd1b1103669cc/train_t2m_trans.py
# See the repository root LICENSE for Apache-2.0 terms.

"""
train_t2m_trans_GF.py
=====================
Fine-tune the FBM EEG-to-motion Transformer with a geometry loss.

The EEG training sequence has two steps after VQ-VAE training.
  1. train_t2m_trans.py trains the Transformer and EEG encoder on token
     cross-entropy.
  2. This script fine-tunes those models using decoded motion.

Changes during fine-tuning
  1. Read full motion vectors and EEG from dataset_TM_train and quantize
     each target online, without a token cache.
  2. Decode Transformer logits with Gumbel-Softmax(hard=True, τ), multiply
     the one-hot selections by the codebook, and decode the embeddings.
     The forward pass uses discrete tokens. The straight-through estimator
     (STE) propagates approximate gradients back to the Transformer.
  3. Apply Smooth L1 or MSE to decoded_motion[..., EE_dims] and gt_vec[..., EE_dims].
     These 30 end-effector coordinates match PCC, RMSE and R2 in eval_trans.py.
     The other 233 coordinates do not contribute to the geometry loss.
  4. Anneal τ exponentially from --gf-tau-start to --gf-tau-end to control
     the smoothness of the STE gradient.
  5. Retain token cross-entropy when --gf-ce-loss-weight is positive.

HumanVQVAE components
  net.vqvae.quantizer.codebook holds the motion embeddings.
  net.vqvae.decoder is the decoder module and can be unfrozen.
  net.vqvae.postprocess() only permutes axes and has no parameters.

Checkpoints for fine-tuning
  --resume-pth          VQ-VAE with a frozen encoder and quantizer
  --resume-trans        Transformer from train_t2m_trans.py
  --resume-eeg-encoder  Matching EEG encoder from train_t2m_trans.py

Fine-tuning options in options/option_transformer.py
  --gf-geom-loss-weight  Geometry loss weight (default 1.0)
  --gf-ce-loss-weight    Token loss weight (default 1.0, set to 0 to disable)
  --gf-tau-start         Initial Gumbel temperature (default 1.0)
  --gf-tau-end           Final Gumbel temperature (default 0.1)
  --gf-geom-loss-type    'smoothl1' or 'mse' (default 'mse')
  --gf-unfreeze-decoder  Also train net.vqvae.decoder using the geometry loss
  --gf-decoder-lr        Decoder learning rate (defaults to --lr)

All VQ-VAE parameters have requires_grad=False by default. Gradients still
flow through the decoder and codebook lookup to the Transformer via the STE.
Unfreezing the decoder lets the geometry loss update it directly. The encoder
and quantizer stay frozen. The decoder weights are not saved separately.

As in train_t2m_trans.py, eval_trans.evaluation_transformer reports RMSE, PCC,
R2 and token accuracy and uses the FID evaluator. It saves checkpoints such
as trans_best_rmse.pth and eeg_encoder_best_rmse.pth.
"""

import json
import math
import os
import re
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

if not __package__:
    import _bootstrap_t2m_path  # noqa: F401

from T2M.dataset.FBM_datasets import dataset_TM_eval, dataset_TM_train
from T2M.models import t2m_trans as trans, vqvae
from T2M.models.eeg_encoder import Conformer
from T2M.models.evaluator_wrapper import EvaluatorModelWrapper
from T2M.options import option_transformer as option_trans
from T2M.options.get_eval_option import get_opt
from T2M.utils import eval_trans, utils_model

warnings.filterwarnings('ignore')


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


def build_scheduler(args, optimizer):
    """
    Build a learning-rate scheduler according to --lr-scheduler-type.
    multistep uses MultiStepLR.
    cosine uses CosineAnnealingLR.
    none disables scheduling.
    """
    t = getattr(args, 'lr_scheduler_type', 'multistep').lower()
    if t == 'multistep':
        return torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=args.lr_scheduler, gamma=args.gamma
        )
    if t == 'cosine':
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.total_iter, eta_min=getattr(args, 'min_lr', 1e-6)
        )
    if t == 'none':
        return None
    raise ValueError(f"Unknown lr_scheduler_type: {t}")


def get_tau(nb_iter, total_iter, tau_start, tau_end):
    """
    Anneal the temperature exponentially as τ(t) = tau_start · (tau_end/tau_start)^(t/T).
    The temperature is tau_start at t=0 and tau_end at t=T.
    """
    ratio = nb_iter / max(total_iter, 1)
    return tau_start * math.pow(tau_end / tau_start, ratio)


# ---------------------------------------------------------------
# Match the end-effector indices in eval_trans.py.
# Compute PCC, RMSE, R2 and the geometry loss on these 30 coordinates only.
# ---------------------------------------------------------------
_END_EFFECTOR_DIMS = [
    13, 14, 15,   # LKnee  xyz
    16, 17, 18,   # RKnee  xyz
    22, 23, 24,   # LHeel  xyz
    25, 26, 27,   # RHeel  xyz
    31, 32, 33,   # LFoot  xyz
    34, 35, 36,   # RFoot  xyz
    55, 56, 57,   # LElbow xyz
    58, 59, 60,   # RElbow xyz
    61, 62, 63,   # LWrist xyz
    64, 65, 66,   # RWrist xyz
]  # 30 coordinates for 10 end effectors in 3D.


def gumbel_ste_decode_motion(net, cls_pred, tau):
    """
    Decode logits to motion with a straight-through Gumbel-Softmax estimator.

    This is the HumanVQVAE counterpart of the decoder in train_threadmill_trans_GF.py.
    It uses net.vqvae.quantizer.codebook, net.vqvae.decoder and the axis
    permutation in net.vqvae.postprocess().

    Tensor shapes through the decoder
        Transformer logits                        [B, T_tokens, nb_code]
        Gumbel-Softmax(hard=True, τ)              [B, T_tokens, nb_code]
        Multiply by codebook [nb_code, code_dim]  [B, T_tokens, code_dim]
        Permute for the 1D decoder                [B, code_dim, T_tokens]
        Decode with the VQ-VAE                    [B, motion_dim, T_motion]
        Restore the time-major layout             [B, T_motion, motion_dim]

    Args:
        net: HumanVQVAE with a frozen encoder and quantizer. Gradients flow
            through the decoder to its input even when its weights are frozen.
        cls_pred: Unnormalized Transformer logits of shape [B, T_tokens, nb_code].
        tau: Positive temperature annealed exponentially from tau_start to tau_end.

    Returns:
        Motion of shape [B, T_motion, motion_dim] on the same normalized scale as gt_vec.
    """
    gumbel_weights = F.gumbel_softmax(cls_pred, tau=tau, hard=True)    # [B, T_tokens, nb_code]

    codebook = net.vqvae.quantizer.codebook                             # [nb_code, code_dim]
    soft_emb = gumbel_weights @ codebook                                # [B, T_tokens, code_dim]

    soft_emb_t = soft_emb.permute(0, 2, 1).contiguous()                # [B, code_dim, T_tokens]

    decoded = net.vqvae.decoder(soft_emb_t)                            # [B, motion_dim, T_motion]
    return net.vqvae.postprocess(decoded)                               # [B, T_motion, motion_dim]


# ---------------------------------------------------------------
# Collate windows with optional EEG and global joint positions.
# ---------------------------------------------------------------
def t2m_collate_fn(batch):
    """
    Collate samples from dataset_TM_train.VQMotionDataset.
    EEG and global_data may be missing. Stack EEG tensors with matching
    channel counts and keep a list when subjects have different channel counts.
    """
    eeg_list, vec_list, global_list, sess_list, subj_list = zip(*batch)
    vec = torch.stack(vec_list, dim=0)     # [B, T, motion_dim]

    if eeg_list[0] is None:
        eeg = None
    else:
        try:
            eeg = torch.stack(eeg_list, dim=0)   # [B, C, T_eeg]
        except RuntimeError:
            eeg = list(eeg_list)                  # Fall back to a list when channel counts differ.

    if global_list[0] is None:
        global_data = None
    else:
        try:
            global_data = torch.stack(global_list, dim=0)
        except RuntimeError:
            global_data = list(global_list)

    return eeg, vec, global_data, list(sess_list), list(subj_list)


# ===============================================================
# ---- Exp dirs ----
# ===============================================================
args = option_trans.get_args_parser()
torch.manual_seed(args.seed)

args.out_dir = os.path.join(args.out_dir, f'{args.exp_name}')
args.vq_dir  = os.path.join("/content/HumanML3D", f'{args.vq_name}')
os.makedirs(args.out_dir, exist_ok=True)

# ---- Logger ----
logger = utils_model.get_logger(args.out_dir)
writer = SummaryWriter(args.out_dir)
logger.info(json.dumps(vars(args), indent=4, sort_keys=True))
logger.info("=" * 60)
logger.info("Geometry Fine-tuning Stage (GF) — FBM / t2m")
logger.info(f"  geom_loss_weight  : {args.gf_geom_loss_weight}")
logger.info(f"  ce_loss_weight    : {args.gf_ce_loss_weight}")
logger.info(f"  tau_start -> end  : {args.gf_tau_start} -> {args.gf_tau_end}")
logger.info(f"  geom_loss_type    : {args.gf_geom_loss_type}")
logger.info(f"  geom_loss_dims    : 30 end-effector dims only (LKnee/RKnee/LHeel/RHeel/LFoot/RFoot/LElbow/RElbow/LWrist/RWrist)")
logger.info(f"  unfreeze_decoder  : {args.gf_unfreeze_decoder}"
            + (f"  (decoder_lr={args.gf_decoder_lr})" if args.gf_unfreeze_decoder else ""))
logger.info("=" * 60)

# ---- Infer EEG channels as in train_t2m_trans.py ----
if args.eeg_channels is None:
    dn = args.dataname.upper()
    if "FBM" in dn or "T2M" in dn:
        args.eeg_channels = 59
        logger.info(f"[AUTO-DETECT] Dataset '{args.dataname}' → FBM-like, EEG channels = 59")
    elif "MOVE4AS" in dn or "MOVE" in dn:
        args.eeg_channels = 15
        logger.info(f"[AUTO-DETECT] Dataset '{args.dataname}' → Move4AS-like, EEG channels = 15")
    else:
        args.eeg_channels = 59
        logger.warning(f"[AUTO-DETECT] Unknown dataset '{args.dataname}', defaulting to 59 channels")
else:
    logger.info(f"[USER-SPECIFIED] EEG channels = {args.eeg_channels}")

# ---- Dataloader ----
logger.info("Loading datasets (with raw motion/EEG, no pre-tokenization)...")

_win = 40   # Match the window length used for Transformer pretraining.

train_dataset = dataset_TM_train.VQMotionDataset(
    args.dataname,
    window_size=_win,
    unit_length=2 ** args.down_t,
    subjects=args.train_subjects,
    sessions=args.train_sessions,
)
train_loader = DataLoader(
    train_dataset,
    batch_size=args.batch_size,
    shuffle=True,
    num_workers=4,
    drop_last=True,
    collate_fn=t2m_collate_fn,
)

val_loader = dataset_TM_eval.DATALoader(
    args.dataname,
    batch_size=args.batch_size,
    num_workers=4,
    window_size=_win,
    unit_length=2 ** args.down_t,
    subjects=args.eval_subjects,
    sessions=args.eval_sessions,
)

logger.info(f"Training samples  : {len(train_dataset)}")
logger.info(f"Evaluation samples: {len(val_loader.dataset)}")

# ---- Use the same FID evaluator as in Transformer pretraining ----
dataset_opt_path = './checkpoints/t2m/Comp_v6_KLD01/opt.txt'
wrapper_opt  = get_opt(dataset_opt_path, torch.device('cuda'))
eval_wrapper = EvaluatorModelWrapper(wrapper_opt)

# ---- Network ----
net = vqvae.HumanVQVAE(
    args,
    args.nb_code,
    args.code_dim,
    args.output_emb_width,
    args.down_t,
    args.stride_t,
    args.width,
    args.depth,
    args.dilation_growth_rate,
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
    # Unfreeze only the net.vqvae.decoder module.
    # net.vqvae.postprocess only permutes axes and has no parameters.
    for p in net.vqvae.decoder.parameters():
        p.requires_grad = True
    net.vqvae.decoder.train()
    _dec_n = sum(p.numel() for p in net.vqvae.decoder.parameters())
    logger.info(
        f"VQ-VAE: encoder+quantizer frozen; vqvae.decoder TRAINABLE "
        f"({_dec_n:,} params, lr={args.gf_decoder_lr or args.lr})"
    )
else:
    logger.info("VQ-VAE fully frozen (STE gradient still flows through codebook to Transformer).")

# Determine the number of tokens per sequence.
with torch.no_grad():
    _dummy       = torch.zeros(1, _win, 263).cuda()   # HumanML3D uses 263 features per frame.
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
_dec_lr     = args.gf_decoder_lr if args.gf_decoder_lr is not None else args.lr
_dec_params = [p for p in net.vqvae.decoder.parameters() if p.requires_grad]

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
    f"LR scheduler: {getattr(args, 'lr_scheduler_type', 'multistep')}"
    + (f" (milestones={args.lr_scheduler}, gamma={args.gamma})"
       if getattr(args, 'lr_scheduler_type', 'multistep') == 'multistep' else '')
    + (f" (T_max={args.total_iter}, min_lr={getattr(args, 'min_lr', 1e-6)})"
       if getattr(args, 'lr_scheduler_type', 'multistep') == 'cosine' else '')
)

logger.info("=" * 60)
logger.info(f"EEG Feature Processing Mode: {args.eeg_feature_mode}")
logger.info("=" * 60)

loss_ce_fn = torch.nn.CrossEntropyLoss()
motion_fps = args.fps[0] if isinstance(args.fps, list) else args.fps

# ---- Cycle through the data loader indefinitely ----
def cycle_loader(loader):
    while True:
        for batch in loader:
            yield batch

train_loader_iter = cycle_loader(train_loader)

# ===============================================================
# ---- Training ----
# ===============================================================
nb_iter            = 0
avg_loss_total     = 0.
avg_loss_ce        = 0.
avg_loss_geom      = 0.
avg_loss_eeg_align = 0.
avg_eeg_acc        = 0.
right_num          = 0
nb_sample_train    = 0

logger.info("Starting Geometry Fine-tuning training loop (FBM / t2m)...")

# Evaluate before fine-tuning.
best_rmse, best_iter, writer, logger = eval_trans.evaluation_transformer(
    args.out_dir, val_loader, net, trans_encoder, logger, writer, nb_iter,
    best_rmse=float('inf'), best_iter=0,
    eeg_encoder=eeg_encoder,
    eval_wrapper=eval_wrapper,
    if_maxtest=args.if_maxtest,
    use_parallel_decode=args.use_parallel_decode,
    eeg_projection=eeg_projection,
    eeg_norm=eeg_norm,
    motion_fps=motion_fps,
    eeg_feature_mode=args.eeg_feature_mode,
    savegif=False,
)

while nb_iter <= args.total_iter:
    # Keep the EEG encoder in evaluation mode when frozen.
    if args.freeze_eeg_encoder:
        for m in (eeg_encoder, eeg_projection, eeg_norm):
            if m.training:
                m.eval()
    # Keep the trainable decoder in training mode.
    if args.gf_unfreeze_decoder and not net.vqvae.decoder.training:
        net.vqvae.decoder.train()

    batch = next(train_loader_iter)
    eeg, vec, global_data, session, subject = batch

    gt_vec_cuda = vec.cuda().float()    # Normalized motion [B, T_motion, motion_dim=263].
    bs = gt_vec_cuda.shape[0]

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
        gt_tokens = net.encode(gt_vec_cuda)    # [B, T_tokens]

    subject_ids = torch.tensor(
        [extract_subject_id(s) for s in subject],
        dtype=torch.long, device=gt_vec_cuda.device,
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
    loss_cls = torch.tensor(0.0, device=gt_vec_cuda.device)
    if args.gf_ce_loss_weight > 0:
        token_len = min(cls_pred.shape[1], gt_tokens.shape[1])
        for i in range(bs):
            if token_len > 0:
                loss_cls += loss_ce_fn(
                    cls_pred[i][:token_len], gt_tokens[i][:token_len]
                ) / bs

        with torch.no_grad():
            _, idx_pred = torch.max(cls_pred[:, :token_len], dim=-1)
            right_num       += (idx_pred == gt_tokens[:, :token_len]).sum().item()
            nb_sample_train += bs * token_len

    # ---- Geometry loss on the 30 end-effector coordinates after STE decoding ----
    # Match the coordinates scored by eval_trans.evaluation_transformer.
    # It computes PCC, RMSE and R2 on the 30 entries in _END_EFFECTOR_DIMS.
    # Exclude the other 233 features from the geometry objective.
    loss_geom = torch.tensor(0.0, device=gt_vec_cuda.device)
    if args.gf_geom_loss_weight > 0:
        tau = get_tau(nb_iter, args.total_iter, args.gf_tau_start, args.gf_tau_end)

        # STE decoding follows cls_pred → Gumbel-Softmax(hard=True) @ codebook → vqvae.decoder → motion.
        decoded_motion = gumbel_ste_decode_motion(net, cls_pred, tau)  # [B, T_motion, 263]

        # Trim both sequences to the shorter length if the decoder adds frames.
        t_min = min(decoded_motion.shape[1], gt_vec_cuda.shape[1])

        # Select only the 30 end-effector coordinates.
        ee_dims = torch.tensor(_END_EFFECTOR_DIMS, device=gt_vec_cuda.device)
        dec_ee = decoded_motion[:, :t_min, :][:, :, ee_dims]   # [B, t_min, 30]
        gt_ee  = gt_vec_cuda[:, :t_min, :][:, :, ee_dims]      # [B, t_min, 30]

        if args.gf_geom_loss_type == 'smoothl1':
            loss_geom = F.smooth_l1_loss(dec_ee, gt_ee)
        else:
            loss_geom = F.mse_loss(dec_ee, gt_ee)
    else:
        tau = args.gf_tau_end   # Skip annealing and use the final temperature for logging only.

    # ---- Optional EEG alignment loss as in Transformer pretraining ----
    eeg_align_loss     = torch.tensor(0.0, device=gt_vec_cuda.device)
    eeg_align_accuracy = 0.0

    has_align = not args.freeze_eeg_encoder and (
        args.eeg_align_loss_weight > 0 or args.eeg_cosine_loss_weight > 0
        or args.eeg_l2_loss_weight > 0 or args.eeg_supcon_loss_weight > 0
    )
    if has_align:
        if feat_eeg_raw.shape[1] == gt_tokens.shape[1]:
            feat_proc = feat_eeg_for_align
            with torch.no_grad():
                codebook = net.vqvae.quantizer.codebook    # [nb_code, code_dim]
            feat_norm = F.normalize(feat_proc, p=2, dim=-1)
            cb_norm   = F.normalize(codebook,  p=2, dim=-1)
            similarity   = torch.matmul(feat_norm, cb_norm.t())
            logits_align = similarity / args.eeg_align_temperature

            eeg_align_ce_loss     = torch.tensor(0.0, device=gt_vec_cuda.device)
            eeg_align_cosine_loss = torch.tensor(0.0, device=gt_vec_cuda.device)
            eeg_align_l2_loss     = torch.tensor(0.0, device=gt_vec_cuda.device)
            eeg_align_supcon_loss = torch.tensor(0.0, device=gt_vec_cuda.device)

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
            f"[GF-t2m] Iter {nb_iter} : "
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
        best_rmse, best_iter, writer, logger = eval_trans.evaluation_transformer(
            args.out_dir, val_loader, net, trans_encoder, logger, writer, nb_iter,
            best_rmse=best_rmse, best_iter=best_iter,
            eeg_encoder=eeg_encoder,
            eval_wrapper=eval_wrapper,
            if_maxtest=args.if_maxtest,
            use_parallel_decode=args.use_parallel_decode,
            eeg_projection=eeg_projection,
            eeg_norm=eeg_norm,
            motion_fps=motion_fps,
            eeg_feature_mode=args.eeg_feature_mode,
            savegif=False,
        )

    if nb_iter == args.total_iter:
        msg_final = f"[GF-t2m] Training done. Best iter {best_iter} : RMSE {best_rmse:.5f}"
        logger.info(msg_final)
        break
