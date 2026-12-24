# Train the FBM EEG encoder and Transformer to predict discrete motion tokens.
# Parts of the Transformer training loop are adapted from T2M-GPT for FBM.
# https://github.com/Mael-zys/T2M-GPT/blob/b1446f1239f0fce579f922b5b10dd1b1103669cc/train_t2m_trans.py
# See the repository root LICENSE for Apache-2.0 terms.

import gc
import json
import os
import warnings
from os.path import join as pjoin

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

if not __package__:
    import _bootstrap_t2m_path  # noqa: F401

from T2M.dataset.FBM_datasets import dataset_TM_eval, dataset_TM_train, dataset_TM_train_idx
from T2M.models import t2m_trans as trans, vqvae
from T2M.models.eeg_encoder import Conformer  # EEG encoder: Conformer
from T2M.models.evaluator_wrapper import EvaluatorModelWrapper
from T2M.options import option_transformer as option_trans
from T2M.options.get_eval_option import get_opt
from T2M.utils import eval_trans, utils_model

warnings.filterwarnings('ignore')

##### ---- Exp dirs ---- #####
args = option_trans.get_args_parser()
torch.manual_seed(args.seed)

args.out_dir = os.path.join(args.out_dir, f'{args.exp_name}')
args.vq_dir= os.path.join("/content/HumanML3D", f'{args.vq_name}')
os.makedirs(args.out_dir, exist_ok = True)
os.makedirs(args.vq_dir, exist_ok = True)

##### ---- Logger ---- #####
logger = utils_model.get_logger(args.out_dir)
writer = SummaryWriter(args.out_dir)
logger.info(json.dumps(vars(args), indent=4, sort_keys=True))

##### ---- Dataloader ---- #####
logger.info("=" * 60)
logger.info("Loading datasets...")
logger.info(f"Training subjects: {args.train_subjects if args.train_subjects else 'All'}")
logger.info(f"Training sessions: {args.train_sessions if args.train_sessions else 'All'}")
logger.info(f"Evaluation subjects: {args.eval_subjects if args.eval_subjects else 'All'}")
logger.info(f"Evaluation sessions: {args.eval_sessions if args.eval_sessions else 'All'}")
logger.info("=" * 60)

# Load raw windows with dataset_TM_train.
train_loader_raw = dataset_TM_train.DATALoader(args.dataname, batch_size=1, 
                                               num_workers=0, 
                                               window_size=40, 
                                               unit_length=2**args.down_t,
                                               subjects=args.train_subjects,
                                               sessions=args.train_sessions)

# Build the validation loader with dataset_TM_eval.
val_loader = dataset_TM_eval.DATALoader(args.dataname,
                                       batch_size=args.batch_size,
                                       num_workers=4,
                                       window_size=40,
                                       unit_length=2**args.down_t,
                                       subjects=args.eval_subjects,
                                       sessions=args.eval_sessions)

logger.info(f"Training samples: {len(train_loader_raw.dataset)}")
logger.info(f"Evaluation samples: {len(val_loader.dataset)}")

dataset_opt_path = './checkpoints/t2m/Comp_v6_KLD01/opt.txt'  # FBM uses the 263-dimensional T2M representation.

wrapper_opt = get_opt(dataset_opt_path, torch.device('cuda'))
eval_wrapper = EvaluatorModelWrapper(wrapper_opt)

##### ---- Network ---- #####

net = vqvae.HumanVQVAE(args, ## use args to define different parameters in different quantizers
                       args.nb_code,
                       args.code_dim,
                       args.output_emb_width,
                       args.down_t,
                       args.stride_t,
                       args.width,
                       args.depth,
                       args.dilation_growth_rate)

trans_encoder = trans.EEG2Motion_Transformer(num_vq=args.nb_code, 
                                embed_dim=args.embed_dim_gpt, 
                                clip_dim=args.clip_dim, 
                                block_size=args.block_size, 
                                num_layers=args.num_layers, 
                                n_head=args.n_head_gpt, 
                                drop_out_rate=args.drop_out_rate, 
                                fc_rate=args.ff_rate,
                                eeg_token_num=args.eeg_token_num,
                                max_subjects=args.max_subjects if hasattr(args, 'max_subjects') else 30)

##### ---- EEG Encoder ---- #####
# Infer the EEG channel count unless the user supplied one.
if args.eeg_channels is None:
    if "FBM" in args.dataname.upper() or "T2M" in args.dataname.upper():
        args.eeg_channels = 59
        logger.info(f"[AUTO-DETECT] Dataset '{args.dataname}' detected as FBM-like, setting EEG channels to 59")
    elif "MOVE4AS" in args.dataname.upper() or "MOVE" in args.dataname.upper():
        args.eeg_channels = 15
        logger.info(f"[AUTO-DETECT] Dataset '{args.dataname}' detected as Move4AS-like, setting EEG channels to 15")
    else:
        # Default to the 59 FBM channels.
        args.eeg_channels = 59
        logger.warning(f"[AUTO-DETECT] Unknown dataset name '{args.dataname}', defaulting to 59 EEG channels (FBM)")
else:
    logger.info(f"[USER-SPECIFIED] Using {args.eeg_channels} EEG channels")

# Initialize the EEG Conformer to produce multiple EEG tokens.
logger.info(f"Initializing Conformer EEG encoder (multi-token output) with {args.eeg_channels} channels")
eeg_encoder = Conformer(
    emb_size=args.clip_dim,  # Match clip_dim, typically 512.
    depth=args.eeg_depth,
    time_patches=args.eeg_token_num,  # Number of output tokens.
    n_chans=args.eeg_channels,  # Detected or user-specified EEG channel count.
    num_heads=args.eeg_num_heads,
    attn_drop=args.eeg_attn_drop,
    ff_expansion=args.eeg_ff_expansion,
    ff_drop=args.eeg_ff_drop,
    patch_drop=args.eeg_patch_drop,
    temporal_kernel=args.eeg_temporal_kernel,
)

# Restore the projection and normalization layers from EEGKinDecoder.
# These layers align EEG embeddings with the VQ-VAE codebook during training.
# Omitting either layer can distort EEG token accuracy.
eeg_projection = nn.Linear(args.clip_dim, args.clip_dim)
eeg_norm = nn.LayerNorm(args.clip_dim)

# Restore the EEG encoder checkpoint when provided.
if args.resume_eeg_encoder is not None:
    print(f'Loading EEG encoder checkpoint from {args.resume_eeg_encoder}')
    ckpt = torch.load(args.resume_eeg_encoder, map_location='cpu', weights_only=False)
    
    # train_contra_FBM_Xintra.py saved the full EEGKinDecoder, including eeg_encoder, eeg_projection, eeg_norm and vqvae.
    # Extract the relevant parameters from the 'model' entry.
    if 'model' in ckpt:
        full_state_dict = ckpt['model']
        # Select encoder keys with the 'eeg_encoder.' prefix.
        eeg_encoder_state_dict = {k.replace('eeg_encoder.', ''): v 
                                  for k, v in full_state_dict.items() 
                                  if k.startswith('eeg_encoder.')}
        eeg_encoder.load_state_dict(eeg_encoder_state_dict, strict=True)
        
        # Extract the projection and normalization parameters.
        if 'eeg_projection.weight' in full_state_dict and 'eeg_projection.bias' in full_state_dict:
            eeg_projection.weight.data = full_state_dict['eeg_projection.weight']
            eeg_projection.bias.data = full_state_dict['eeg_projection.bias']
            logger.info("Loaded eeg_projection weights")
        else:
            logger.warning("eeg_projection weights not found in checkpoint, using random initialization")
        
        if 'eeg_norm.weight' in full_state_dict and 'eeg_norm.bias' in full_state_dict:
            eeg_norm.weight.data = full_state_dict['eeg_norm.weight']
            eeg_norm.bias.data = full_state_dict['eeg_norm.bias']
            logger.info("Loaded eeg_norm weights")
        else:
            logger.warning("eeg_norm weights not found in checkpoint, using random initialization")
    elif 'eeg_encoder' in ckpt:
        # Accept both checkpoint formats saved by eval_trans.py.
        # Legacy format {'eeg_encoder': eeg_encoder.state_dict()}
        # Current format {'eeg_encoder': ..., 'eeg_projection': ..., 'eeg_norm': ...}
        
        # The eeg_encoder entry is required.
        eeg_encoder.load_state_dict(ckpt['eeg_encoder'], strict=True)
        logger.info("✅ Loaded eeg_encoder from checkpoint")
        
        # Load eeg_projection if present.
        if 'eeg_projection' in ckpt:
            eeg_projection.load_state_dict(ckpt['eeg_projection'], strict=True)
            logger.info("✅ Loaded eeg_projection from checkpoint")
        else:
            logger.warning("⚠️  eeg_projection not found in checkpoint, using random initialization")
        
        # Load eeg_norm if present.
        if 'eeg_norm' in ckpt:
            eeg_norm.load_state_dict(ckpt['eeg_norm'], strict=True)
            logger.info("✅ Loaded eeg_norm from checkpoint")
        else:
            logger.warning("⚠️  eeg_norm not found in checkpoint, using random initialization")
    else:
        raise KeyError(f"Checkpoint does not contain 'model' or 'eeg_encoder' key. Available keys: {list(ckpt.keys())}")
    
    logger.info("EEG encoder checkpoint loaded successfully")

# Optionally freeze the EEG encoder.
if args.freeze_eeg_encoder:
    for param in eeg_encoder.parameters():
        param.requires_grad = False
    for param in eeg_projection.parameters():
        param.requires_grad = False
    for param in eeg_norm.parameters():
        param.requires_grad = False
    eeg_encoder.eval()
    eeg_projection.eval()
    eeg_norm.eval()
    logger.info("EEG encoder (Conformer + Projection + Norm) frozen (gradients disabled)")
else:
    eeg_encoder.train()
    eeg_projection.train()
    eeg_norm.train()
    logger.info("EEG encoder (Conformer + Projection + Norm) trainable (gradients enabled)")

eeg_encoder.cuda()
eeg_projection.cuda()
eeg_norm.cuda()

print ('loading checkpoint from {}'.format(args.resume_pth))
ckpt = torch.load(args.resume_pth, map_location='cpu')
net.load_state_dict(ckpt['net'], strict=True)
net.eval()
net.cuda()

# Freeze the VQ-VAE to prevent unintended updates.
for param in net.parameters():
    param.requires_grad = False
logger.info("VQ-VAE frozen (all parameters set to requires_grad=False)")

if args.resume_trans is not None:
    print ('loading transformer checkpoint from {}'.format(args.resume_trans))
    ckpt = torch.load(args.resume_trans, map_location='cpu')
    trans_encoder.load_state_dict(ckpt['trans'], strict=True)
trans_encoder.train()
trans_encoder.cuda()

##### ---- Optimizer & Scheduler ---- #####
# Include trainable EEG encoder parameters in the optimizer.
if args.freeze_eeg_encoder:
    # With the EEG encoder frozen, optimize only the Transformer.
    optimizer = utils_model.initial_optim(args.decay_option, args.lr, args.weight_decay, trans_encoder, args.optimizer)
else:
    # Optimize both the EEG encoder and the Transformer.
    # Use a separate EEG learning rate if specified.
    eeg_lr = args.eeg_encoder_lr if args.eeg_encoder_lr is not None else args.lr
    trans_lr = args.lr
    
    # Group the EEG encoder, projection and normalization parameters together.
    eeg_params = list(eeg_encoder.parameters()) + \
                 list(eeg_projection.parameters()) + \
                 list(eeg_norm.parameters())
    eeg_params = [p for p in eeg_params if p.requires_grad]
    trans_params = [p for p in trans_encoder.parameters() if p.requires_grad]
    
    optimizer = torch.optim.AdamW([
        {'params': eeg_params, 'lr': eeg_lr},
        {'params': trans_params, 'lr': trans_lr}
    ], weight_decay=args.weight_decay)
    
    # Count individual parameters across tensors.
    eeg_encoder_params = sum(p.numel() for p in eeg_encoder.parameters() if p.requires_grad)
    eeg_projection_params = sum(p.numel() for p in eeg_projection.parameters() if p.requires_grad)
    eeg_norm_params = sum(p.numel() for p in eeg_norm.parameters() if p.requires_grad)
    trans_params_count = sum(p.numel() for p in trans_params)
    total_params = eeg_encoder_params + eeg_projection_params + eeg_norm_params + trans_params_count
    
    logger.info(f"Optimizer: EEG encoder (Conformer + Projection + Norm) LR={eeg_lr}, Transformer LR={trans_lr}")
    logger.info(f"  - EEG encoder params: {eeg_encoder_params:,}")
    logger.info(f"  - EEG projection params: {eeg_projection_params:,}")
    logger.info(f"  - EEG norm params: {eeg_norm_params:,}")
    logger.info(f"  - Transformer params: {trans_params_count:,}")
    logger.info(f"  - Total trainable params: {total_params:,}")

##### ---- EEG Feature Processing Mode ---- #####
logger.info("=" * 60)
logger.info(f"EEG Feature Processing Mode: {args.eeg_feature_mode}")
if args.eeg_feature_mode == 'align_only':
    logger.info("  📌 Alignment Loss: projection + norm")
    logger.info("  📌 Transformer Input: raw EEG features")
    logger.info("  💡 Rationale: 防止左右脑互搏 (separate spaces for alignment & generation)")
elif args.eeg_feature_mode == 'trans_only':
    logger.info("  📌 Alignment Loss: raw EEG features")
    logger.info("  📌 Transformer Input: projection + norm")
    logger.info("  💡 Rationale: transformer uses processed features")
elif args.eeg_feature_mode == 'raw':
    logger.info("  📌 Alignment Loss: raw EEG features")
    logger.info("  📌 Transformer Input: raw EEG features")
    logger.info("  💡 Rationale: projection & norm layers not used (可能会随机初始化)")
logger.info("=" * 60)

def build_scheduler(args, optimizer):
    """
    Build a learning-rate scheduler from --lr-scheduler-type.
    multistep uses MultiStepLR with --lr-scheduler milestones and --gamma decay.
    cosine uses CosineAnnealingLR with --total-iter and --min-lr.
    none returns None to disable scheduling.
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

scheduler = build_scheduler(args, optimizer)
logger.info(f"LR scheduler: {getattr(args, 'lr_scheduler_type', 'multistep')}")

##### ---- Optimization goals ---- #####
loss_ce = torch.nn.CrossEntropyLoss()

# Extract a numeric subject ID without leading zeros.
def extract_subject_id(subject_str):
    """
    Extract the numeric subject ID and strip leading zeros.
    For example, '02' becomes 2, '10' becomes 10 and 'sub03' becomes 3.
    """
    import re
    # Find all digit sequences.
    digits = re.findall(r'\d+', str(subject_str))
    if digits:
        return int(digits[0])  # Convert the first match to an integer to drop leading zeros.
    else:
        logger.warning(f"Failed to extract subject ID from '{subject_str}', using default ID 0")
        return 0  # Return 0 when the string contains no digits.

nb_iter, avg_loss_cls, avg_loss_eeg_align, avg_loss_eeg_ce, avg_loss_eeg_cosine, avg_loss_eeg_l2, avg_loss_eeg_supcon, avg_acc, avg_eeg_acc = 0, 0., 0., 0., 0., 0., 0., 0., 0.
right_num = 0
nb_sample_train = 0

##### ---- get code and prepare tokenized data ---- #####
# Create the directory for the tokenized windows.
os.makedirs(args.vq_dir, exist_ok=True)
logger.info(f"Processing data and saving tokenized indices to {args.vq_dir}")

sample_idx = 0
for batch in tqdm(train_loader_raw, desc="Encoding motion to tokens"):
    eeg, vec, global_data, session, subject = batch
    
    # vec: [1, window_size, 263]
    vec = vec.cuda().float()
    
    # Encode the motion with the VQ-VAE to obtain token indices.
    with torch.no_grad():
        target = net.encode(vec)  # [1, token_length]
    
    target = target.cpu().numpy()[0]  # [token_length]
    
    # Collect the fields for this window.
    save_data = {
        'target': target,
    }
    
    # Include EEG when available.
    if eeg[0] is not None:
        save_data['eeg'] = eeg[0].cpu().numpy()  # [C_eeg, T_eeg] (C_eeg: 59 for FBM, 15 for Move4AS)
    
    # Include global joint positions when available.
    if global_data[0] is not None:
        save_data['global'] = global_data[0].cpu().numpy()  # [T, 22, 3]
    
    # Record the session and subject.
    save_data['session'] = session[0]
    save_data['subject'] = subject[0]
    
    # Save one NPZ file per window.
    save_name = f"{subject[0]}_{session[0]}_{sample_idx}"
    save_path = pjoin(args.vq_dir, f'{save_name}.npz')
    np.savez(save_path, **save_data)
    
    sample_idx += 1

logger.info(f"Processed {sample_idx} samples, saved to {args.vq_dir}")

# Release the raw dataset from memory.
del train_loader_raw
gc.collect()
torch.cuda.empty_cache()
logger.info("Released memory from original dataset")

# Load all cached tokens into memory with dataset_TM_train_idx.
train_loader = dataset_TM_train_idx.DATALoader(args.vq_dir, 
                                                batch_size=args.batch_size, 
                                                codebook_size=args.nb_code,
                                                max_motion_length=26 if 2**args.down_t == 8 else 51,
                                                unit_length=2**args.down_t)
train_loader_iter = dataset_TM_train_idx.cycle(train_loader)

        
##### ---- Training ---- #####
# Supervised contrastive loss.
def compute_supcon_loss(embeddings, labels, temperature=0.07):
    """
    Compute token-level supervised contrastive loss within the current batch.
    The implementation follows eeg_detector_v2.py.

    Args:
        embeddings: Normalized EEG embeddings of shape [B, token_num, emb_size].
        labels: Code indices of shape [B, token_num].
        temperature: Temperature used to scale similarities.

    Returns:
        The scalar supervised contrastive loss.
    """
    B, token_num, emb_size = embeddings.shape
    device = embeddings.device
    
    # Flatten: [B, token_num, emb_size] -> [N, emb_size], N = B * token_num
    features = embeddings.reshape(-1, emb_size)  # [N, emb_size]
    labels_flat = labels.reshape(-1)  # [N]
    
    N = features.shape[0]
    
    # Compute pairwise similarities.
    similarity_matrix = torch.matmul(features, features.t()) / temperature  # [N, N]
    
    # Mark token pairs that share the same code index.
    labels_flat_expanded = labels_flat.unsqueeze(1)  # [N, 1]
    positive_mask = (labels_flat_expanded == labels_flat_expanded.t()).float()  # [N, N]
    
    # Exclude self-pairs on the diagonal.
    eye_mask = torch.eye(N, device=device)
    positive_mask = positive_mask - eye_mask  # [N, N]
    
    # Compute the supervised contrastive objective.
    # Subtract the row maximum for numerical stability.
    logits_max, _ = torch.max(similarity_matrix, dim=1, keepdim=True)
    logits = similarity_matrix - logits_max.detach()  # [N, N]
    
    # exp(logits)
    exp_logits = torch.exp(logits)  # [N, N]
    
    # Sum the denominator over all other tokens.
    all_mask = torch.ones_like(positive_mask) - eye_mask  # [N, N]
    log_prob = logits - torch.log((exp_logits * all_mask).sum(dim=1, keepdim=True) + 1e-8)
    
    # Count positive pairs for each anchor.
    num_positives = positive_mask.sum(dim=1)  # [N]
    valid_mask = (num_positives > 0).float()  # [N]
    
    # mean log prob over positives for each anchor
    mean_log_prob_pos = (positive_mask * log_prob).sum(dim=1) / (num_positives + 1e-8)  # [N]
    
    # Negate the mean over anchors with at least one positive.
    loss = -(mean_log_prob_pos * valid_mask).sum() / (valid_mask.sum() + 1e-8)
    
    return loss

# Keep frozen modules in evaluation mode.
def ensure_frozen_models_eval():
    """
    Keep frozen modules in evaluation mode after a call to .train().

    The pretrained VQ-VAE always stays frozen. When freeze_eeg_encoder is
    true, the EEG encoder and its auxiliary layers also stay in evaluation
    mode. This preserves the inference behavior of dropout and batch
    normalization.
    """
    # Always evaluate the frozen VQ-VAE.
    if net.training:
        net.eval()
    
    # Keep the frozen EEG encoder and its auxiliary layers in evaluation mode.
    if args.freeze_eeg_encoder:
        if eeg_encoder.training:
            eeg_encoder.eval()
        if eeg_projection.training:
            eeg_projection.eval()
        if eeg_norm.training:
            eeg_norm.eval()

# Use the EEG encoder in place of clip_model.
# Use the first entry of args.fps as the motion sampling rate when it is a list.
motion_fps = args.fps[0] if isinstance(args.fps, list) else args.fps
best_rmse, best_iter, writer, logger = eval_trans.evaluation_transformer(
    args.out_dir, val_loader, net, trans_encoder, logger, writer, nb_iter, 
    best_rmse=float('inf'), best_iter=0, eeg_encoder=eeg_encoder, eval_wrapper=eval_wrapper,
    if_maxtest=args.if_maxtest,
    use_parallel_decode=args.use_parallel_decode,
    eeg_projection=eeg_projection,
    eeg_norm=eeg_norm,
    motion_fps=motion_fps,
    eeg_feature_mode=args.eeg_feature_mode
)
while nb_iter <= args.total_iter:
    # Check the mode of frozen modules at the start of each iteration.
    ensure_frozen_models_eval()
    
    batch = next(train_loader_iter)
    eeg, m_tokens, m_tokens_len, global_data, subject = batch
    m_tokens, m_tokens_len = m_tokens.cuda(), m_tokens_len.cuda()
    bs = m_tokens.shape[0]
    target = m_tokens    # (bs, max_motion_length)
    target = target.cuda()
    
    # ============================================================
    # Encode each EEG window as multiple Conformer tokens.
    # ============================================================
    # Stack equal-length windows into a [B, C_eeg, T] batch.
    eeg_batch = torch.stack([eeg[j].float().cuda() for j in range(bs)], dim=0)  # [B, C_eeg, T] (C_eeg: 59 for FBM, 15 for Move4AS)
    
    # Run the Conformer to get multiple tokens per window.
    feat_eeg_raw = eeg_encoder(eeg_batch)  # Raw EEG features [bs, eeg_token_num, clip_dim].
    
    # ============================================================
    # Select how to route features according to eeg_feature_mode.
    # ============================================================
    # 1. align_only (default) projects and normalizes alignment features while the Transformer receives raw features.
    # 2. trans_only projects and normalizes Transformer inputs while alignment uses raw features.
    # 3. raw bypasses projection and normalization for both paths.
    
    if args.eeg_feature_mode == 'align_only':
        # Use processed features for alignment and raw features for the Transformer.
        feat_eeg_for_align = eeg_norm(eeg_projection(feat_eeg_raw))
        feat_eeg_for_trans = feat_eeg_raw
    elif args.eeg_feature_mode == 'trans_only':
        # Use processed features for the Transformer and raw features for alignment.
        feat_eeg_for_align = feat_eeg_raw
        feat_eeg_for_trans = eeg_norm(eeg_projection(feat_eeg_raw))
    elif args.eeg_feature_mode == 'raw':
        # Use raw features for both paths.
        feat_eeg_for_align = feat_eeg_raw
        feat_eeg_for_trans = feat_eeg_raw
    else:
        raise ValueError(f"Unknown eeg_feature_mode: {args.eeg_feature_mode}")

    # ============================================================
    # Compute EEG alignment loss only for a trainable encoder and a positive weight.
    # Follow the alignment objective in eeg_detector_v2.py.
    # ============================================================
    eeg_align_ce_loss = torch.tensor(0.0).cuda()
    eeg_align_cosine_loss = torch.tensor(0.0).cuda()
    eeg_align_l2_loss = torch.tensor(0.0).cuda()
    eeg_align_supcon_loss = torch.tensor(0.0).cuda()
    eeg_align_loss = torch.tensor(0.0).cuda()
    eeg_align_accuracy = 0.0
    
    if not args.freeze_eeg_encoder and (args.eeg_align_loss_weight > 0 or args.eeg_cosine_loss_weight > 0 or args.eeg_l2_loss_weight > 0 or args.eeg_supcon_loss_weight > 0):
        # Get the VQ-VAE codebook and ground-truth token indices.
        with torch.no_grad():
            codebook = net.vqvae.quantizer.codebook  # [nb_code, code_dim]
            # Reuse the cached VQ-VAE encoding as the target.
            # m_tokens already contains the code indices.
            gt_tokens_align = m_tokens  # [bs, token_length]
        
        # Check that the EEG and motion token counts match.
        if feat_eeg_raw.shape[1] == gt_tokens_align.shape[1]:
            # Use the features selected for alignment.
            feat_eeg_processed = feat_eeg_for_align  # [bs, eeg_token_num, clip_dim]
            
            # Normalize embeddings.
            feat_eeg_norm = F.normalize(feat_eeg_processed, p=2, dim=-1)  # [bs, eeg_token_num, clip_dim]
            codebook_norm = F.normalize(codebook, p=2, dim=-1)  # [nb_code, clip_dim]
            
            # Compute pairwise similarities.
            similarity = torch.matmul(feat_eeg_norm, codebook_norm.t())  # [bs, eeg_token_num, nb_code]
            
            # Scale logits by temperature.
            logits_align = similarity / args.eeg_align_temperature  # [bs, eeg_token_num, nb_code]
            
            # ============================================================
            # CE Loss
            # ============================================================
            if args.eeg_align_loss_weight > 0:
                eeg_align_ce_loss = F.cross_entropy(
                    logits_align.view(-1, logits_align.shape[-1]),  # [bs*eeg_token_num, nb_code]
                    gt_tokens_align.view(-1),  # [bs*token_length]
                )
            
            # ============================================================
            # Cosine loss from eeg_detector_v2.py.
            # ============================================================
            if args.eeg_cosine_loss_weight > 0:
                # Look up codebook embeddings for gt_tokens_align.
                gt_codebook_emb = F.embedding(gt_tokens_align, codebook)  # [bs, token_length, code_dim]
                gt_codebook_emb_norm = F.normalize(gt_codebook_emb, p=2, dim=-1)  # [bs, token_length, code_dim]
                
                # Convert cosine similarity to loss as 1 - cosine similarity.
                cosine_sim = (feat_eeg_norm * gt_codebook_emb_norm).sum(dim=-1)  # [bs, token_length]
                eeg_align_cosine_loss = (1 - cosine_sim).mean()  # Average the cosine loss.
            
            # ============================================================
            # L2 loss (MSE).
            # ============================================================
            if args.eeg_l2_loss_weight > 0:
                # Compare each EEG embedding to its corresponding codebook embedding.
                gt_codebook_emb = F.embedding(gt_tokens_align, codebook)  # [bs, token_length, code_dim]
                eeg_align_l2_loss = F.mse_loss(feat_eeg_processed, gt_codebook_emb)  # MSE = L2^2 / n
            
            # ============================================================
            # Supervised contrastive loss.
            # ============================================================
            if args.eeg_supcon_loss_weight > 0:
                eeg_align_supcon_loss = compute_supcon_loss(
                    feat_eeg_norm, gt_tokens_align, temperature=args.eeg_supcon_temperature
                )
            
            # ============================================================
            # Measure the EEG encoder's token prediction accuracy.
            # ============================================================
            # Predicted token indices.
            predicted_tokens = torch.argmax(logits_align, dim=-1)  # [bs, token_length]
            # Compute the fraction of correct predictions.
            correct = (predicted_tokens == gt_tokens_align).float().sum().item()
            total = gt_tokens_align.numel()
            eeg_align_accuracy = correct / total if total > 0 else 0.0
            
            # Combine the alignment loss terms.
            eeg_align_loss = args.eeg_align_loss_weight * eeg_align_ce_loss + \
                             args.eeg_cosine_loss_weight * eeg_align_cosine_loss + \
                             args.eeg_l2_loss_weight * eeg_align_l2_loss + \
                             args.eeg_supcon_loss_weight * eeg_align_supcon_loss

    # ============================================================
    # Choose the training mode with use_parallel_decode.
    # ============================================================
    # Extract subject IDs for the whole batch.
    subject_ids = torch.tensor([extract_subject_id(s) for s in subject], 
                               dtype=torch.long, device=feat_eeg_for_trans.device)  # [bs]
    
    if args.use_parallel_decode:
        # Predict all tokens in parallel with subject-specific positional encodings.
        cls_pred = trans_encoder.parallel_decode(feat_eeg_for_trans, target_num=target.shape[1], subject_ids=subject_ids)
        # cls_pred: [bs, target.shape[1], nb_code]
    else:
        # Train the autoregressive decoder with teacher forcing.
        input_index = target[:,:-1]  # (bs, T - 1)

        # Corruption (Teacher Forcing with Masking)
        if args.pkeep == -1:
            proba = np.random.rand(1)[0]
            mask = torch.bernoulli(proba * torch.ones(input_index.shape,
                                                             device=input_index.device))
        else:
            mask = torch.bernoulli(args.pkeep * torch.ones(input_index.shape,
                                                             device=input_index.device))
        mask = mask.round().to(dtype=torch.int64)
        r_indices = torch.randint_like(input_index, args.nb_code)
        a_indices = mask*input_index+(1-mask)*r_indices

        cls_pred = trans_encoder(a_indices, feat_eeg_for_trans)
    
    cls_pred = cls_pred.contiguous()  # (bs, T, nb_code)
    # cls_pred[i][0] predicts the first motion token, target[i][0].
    # In general, cls_pred[i][j] predicts target[i][j].

    loss_cls = 0.0
    for i in range(bs):
        # For sample i, score up to m_tokens_len[i] tokens from both sequences.
        # Pair cls_pred[i][j] with target[i][j] for 0 <= j < m_tokens_len[i].
        # Limit the valid length to min(m_tokens_len[i], cls_pred.shape[1], target.shape[1]).
        valid_len = min(m_tokens_len[i].item(), cls_pred.shape[1], target.shape[1])
        if valid_len > 0:
            loss_cls += loss_ce(cls_pred[i][:valid_len], target[i][:valid_len]) / bs

        # Use greedy predictions for training accuracy without affecting gradients.
        if valid_len > 0:
            probs = torch.softmax(cls_pred[i][:valid_len], dim=-1)
            _, cls_pred_index = torch.max(probs, dim=-1)  # Select the most probable token.
            right_num += (cls_pred_index.flatten(0) == target[i][:valid_len].flatten(0)).sum().item()

    ## global loss
    total_loss = loss_cls + eeg_align_loss  # eeg_align_loss already includes its weight.
    
    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()
    if scheduler is not None:
        scheduler.step()

    avg_loss_cls = avg_loss_cls + loss_cls.item()
    avg_loss_eeg_align = avg_loss_eeg_align + eeg_align_loss.item()
    avg_loss_eeg_ce = avg_loss_eeg_ce + eeg_align_ce_loss.item()
    avg_loss_eeg_cosine = avg_loss_eeg_cosine + eeg_align_cosine_loss.item()
    avg_loss_eeg_l2 = avg_loss_eeg_l2 + eeg_align_l2_loss.item()
    avg_loss_eeg_supcon = avg_loss_eeg_supcon + eeg_align_supcon_loss.item()
    avg_eeg_acc = avg_eeg_acc + eeg_align_accuracy
    nb_sample_train = nb_sample_train + (m_tokens_len + 1).sum().item()

    nb_iter += 1
    if nb_iter % args.print_iter ==  0 :
        avg_loss_cls = avg_loss_cls / args.print_iter
        avg_loss_eeg_align_print = avg_loss_eeg_align / args.print_iter
        avg_loss_eeg_ce_print = avg_loss_eeg_ce / args.print_iter
        avg_loss_eeg_cosine_print = avg_loss_eeg_cosine / args.print_iter
        avg_loss_eeg_l2_print = avg_loss_eeg_l2 / args.print_iter
        avg_loss_eeg_supcon_print = avg_loss_eeg_supcon / args.print_iter
        avg_eeg_acc_print = avg_eeg_acc * 100 / args.print_iter  # Convert accuracy to a percentage.
        avg_acc = right_num * 100 / nb_sample_train
        writer.add_scalar('./Loss/train', avg_loss_cls, nb_iter)
        writer.add_scalar('./ACC/train', avg_acc, nb_iter)
        
        # Assemble the log message.
        msg = f"Train. Iter {nb_iter} : Loss. {avg_loss_cls:.5f}, ACC. {avg_acc:.4f}"
        
        # Include alignment metrics when EEG alignment is enabled.
        if args.eeg_align_loss_weight > 0 or args.eeg_cosine_loss_weight > 0 or args.eeg_l2_loss_weight > 0 or args.eeg_supcon_loss_weight > 0:
            writer.add_scalar('./Loss/eeg_align_total', avg_loss_eeg_align_print, nb_iter)
            writer.add_scalar('./ACC/eeg_align', avg_eeg_acc_print, nb_iter)
            
            msg += f", EEG_ACC. {avg_eeg_acc_print:.4f}"
            
            if args.eeg_align_loss_weight > 0:
                writer.add_scalar('./Loss/eeg_align_ce', avg_loss_eeg_ce_print, nb_iter)
                msg += f", EEG_CE. {avg_loss_eeg_ce_print:.5f}"
            
            if args.eeg_cosine_loss_weight > 0:
                writer.add_scalar('./Loss/eeg_align_cosine', avg_loss_eeg_cosine_print, nb_iter)
                msg += f", EEG_Cos. {avg_loss_eeg_cosine_print:.5f}"
            
            if args.eeg_l2_loss_weight > 0:
                writer.add_scalar('./Loss/eeg_align_l2', avg_loss_eeg_l2_print, nb_iter)
                msg += f", EEG_L2. {avg_loss_eeg_l2_print:.5f}"
            
            if args.eeg_supcon_loss_weight > 0:
                writer.add_scalar('./Loss/eeg_align_supcon', avg_loss_eeg_supcon_print, nb_iter)
                msg += f", EEG_SupCon. {avg_loss_eeg_supcon_print:.5f}"
        
        logger.info(msg)
        avg_loss_cls = 0.
        avg_loss_eeg_align = 0.
        avg_loss_eeg_ce = 0.
        avg_loss_eeg_cosine = 0.
        avg_loss_eeg_l2 = 0.
        avg_loss_eeg_supcon = 0.
        avg_eeg_acc = 0.
        right_num = 0
        nb_sample_train = 0

    if nb_iter % args.eval_iter ==  0:
       best_rmse, best_iter, writer, logger = eval_trans.evaluation_transformer(
            args.out_dir, val_loader, net, trans_encoder, logger, writer, nb_iter, 
            best_rmse=best_rmse, best_iter=best_iter, eeg_encoder=eeg_encoder, eval_wrapper=eval_wrapper,
            if_maxtest=args.if_maxtest,
            use_parallel_decode=args.use_parallel_decode,
            eeg_projection=eeg_projection,
            eeg_norm=eeg_norm,
            motion_fps=motion_fps,
            eeg_feature_mode=args.eeg_feature_mode
            )
       # Restore evaluation mode for frozen modules after validation.
       ensure_frozen_models_eval()

    if nb_iter == args.total_iter: 
        msg_final = f"Train. Iter {best_iter} : RMSE. {best_rmse:.5f}"
        logger.info(msg_final)
        break            