# Evaluate FBM motion reconstructions and EEG predictions and render selected examples.
# Adapted for NeuroAction from T2M-GPT by Jianrong Zhang et al. (CVPR 2023).
# https://github.com/Mael-zys/T2M-GPT/blob/b1446f1239f0fce579f922b5b10dd1b1103669cc/utils/eval_trans.py
# T2M-GPT is licensed under Apache-2.0. See the repository root LICENSE.
# NeuroAction adapts evaluation_vqvae and evaluation_transformer for FBM,
# adding EEG alignment, motion token accuracy and subject-specific decoding.

import os
import re

import numpy as np
import torch
from scipy import linalg
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error, r2_score

from T2M.utils.metrics_motion import compute_all_motion_metrics
from T2M.utils.motion_process import recover_from_ric

# Try to import root_mean_squared_error (available in sklearn >= 1.4)
try:
    from sklearn.metrics import root_mean_squared_error
    HAS_ROOT_MSE = True
except ImportError:
    HAS_ROOT_MSE = False

# Extract the numeric subject ID without leading zeros.
def extract_subject_id(subject_str):
    """Extract the first number from a subject label, or return 0 if absent.

    Examples include '02' -> 2, '10' -> 10 and 'sub03' -> 3.
    """
    # Find all digit sequences.
    digits = re.findall(r'\d+', str(subject_str))
    if digits:
        return int(digits[0])  # Convert the first match to an integer, dropping leading zeros.
    else:
        return 0  # Fall back to 0 when the label contains no digits.

# Import the optional motion visualizer.
try:
    from T2M.visualization.visualize_npy_joints import visualize_npy_joints
    HAS_VISUALIZE = True
except ImportError:
    HAS_VISUALIZE = False
    print("[WARNING] Cannot import visualize_npy_joints, visualization will be skipped")

@torch.no_grad()        
def evaluation_vqvae(out_dir, val_loader, net, logger, writer, nb_iter, best_fid, best_iter, eval_wrapper,
                     best_pcc=0.0, best_rmse=float('inf'), best_r2=-float('inf'),
                     draw=True, save=True, savegif=True, savenpy=False):
    net.eval()
    nb_sample = 0
    
    # Reserve samples for visualization.
    vis_gt_data = []
    vis_pred_data = []
    vis_names = []

    motion_annotation_list = []
    motion_pred_list = []
    all_gt_motions = []    # Collect normalized motion features for PCC, RMSE and R2.
    all_pred_motions = []

    # Track mean loss and perplexity.
    total_loss_commit = 0.0
    total_perplexity = 0.0
    total_batches = 0

    for batch in val_loader:
        # Each batch contains eeg, vec, global_data, session and subject.
        eeg, vec, global_data, session, subject = batch
        motion = vec.cuda()  # [B, window_size, 263]
        m_length = torch.full((motion.shape[0],), motion.shape[1], dtype=torch.long, device=motion.device)
        name = [f"{s}_{ss}" for s, ss in zip(subject, session)]

        # Process all samples in the batch together.
        pred_pose, loss_commit, perplexity = net(motion)  # [B, window_size, 263]
        
        # Accumulate loss and perplexity.
        total_loss_commit += loss_commit.item()
        total_perplexity += perplexity.item()
        total_batches += 1

        # Retain predictions and references in normalized feature space for PCC, RMSE and R2.
        all_gt_motions.append(motion.detach().cpu())
        all_pred_motions.append(pred_pose.detach().cpu())

        # Compute motion embeddings.
        em = eval_wrapper.get_motion_embeddings(motion, m_length)
        em_pred = eval_wrapper.get_motion_embeddings(pred_pose, m_length)

        motion_pred_list.append(em_pred)
        motion_annotation_list.append(em)

        # Recover reference and predicted joint coordinates for rendering and export.
        bs, seq = motion.shape[0], motion.shape[1]
        num_joints = 21 if motion.shape[-1] == 251 else 22
        
        # Invert normalization on the reference motion.
        motion_cpu = motion.detach().cpu().numpy()
        pose_gt = val_loader.dataset.inv_transform(motion_cpu)
        pose_gt_xyz = recover_from_ric(torch.from_numpy(pose_gt).float().cuda(), num_joints)
        
        # Invert normalization on the predicted motion.
        pred_pose_cpu = pred_pose.detach().cpu().numpy()
        pred_denorm = val_loader.dataset.inv_transform(pred_pose_cpu)
        pred_xyz = recover_from_ric(torch.from_numpy(pred_denorm).float().cuda(), num_joints)
        
        # Optionally save joint sequences as NPY files.
        if savenpy:
            for i in range(bs):
                np.save(os.path.join(out_dir, f"{name[i]}_gt.npy"), pose_gt_xyz[i].cpu().numpy())
                np.save(os.path.join(out_dir, f"{name[i]}_pred.npy"), pred_xyz[i].cpu().numpy())
        
        # Keep the first sample for visualization.
        if draw and len(vis_gt_data) < 1:
            for i in range(min(1 - len(vis_gt_data), bs)):
                vis_gt_data.append(pose_gt_xyz[i].cpu().numpy())
                vis_pred_data.append(pred_xyz[i].cpu().numpy())
                vis_names.append(name[i])

        nb_sample += bs

    # ===== Compute FID =====
    motion_annotation_np = torch.cat(motion_annotation_list, dim=0).cpu().numpy()
    motion_pred_np = torch.cat(motion_pred_list, dim=0).cpu().numpy()
    gt_mu, gt_cov  = calculate_activation_statistics(motion_annotation_np)
    mu, cov= calculate_activation_statistics(motion_pred_np)
    fid = calculate_frechet_distance(gt_mu, gt_cov, mu, cov)
    
    # ===== Compute PCC, RMSE and R2 on the same ten end effectors as evaluation_transformer =====
    # Position offsets in the ric_data section of the 263-dimensional feature vector.
    end_effector_pos_dims = [
        13, 14, 15,   # LKnee xyz
        16, 17, 18,   # RKnee xyz
        22, 23, 24,   # LHeel xyz
        25, 26, 27,   # RHeel xyz
        31, 32, 33,   # LFoot xyz
        34, 35, 36,   # RFoot xyz
        55, 56, 57,   # LElbow xyz
        58, 59, 60,   # RElbow xyz
        61, 62, 63,   # LWrist xyz
        64, 65, 66,   # RWrist xyz
    ]  # 30 dimensions (10 joints x 3 coordinates).

    pcc, rmse, r2 = 0.0, 0.0, 0.0
    if len(all_gt_motions) > 0:
        gt_2d   = torch.cat(all_gt_motions,   dim=0).numpy().reshape(-1, all_gt_motions[0].shape[-1])
        pred_2d = torch.cat(all_pred_motions, dim=0).numpy().reshape(-1, all_pred_motions[0].shape[-1])

        # Restrict reconstruction metrics to end-effector coordinates.
        gt_ee   = gt_2d[:,   end_effector_pos_dims]   # [N*T, 30]
        pred_ee = pred_2d[:, end_effector_pos_dims]

        try:
            r2 = float(np.mean(r2_score(gt_ee, pred_ee, multioutput='raw_values')))
        except Exception as e:
            logger.warning(f"Failed to calculate R2: {e}")

        try:
            pcc_vals = [pearsonr(gt_ee[:, i], pred_ee[:, i])[0] for i in range(gt_ee.shape[1])]
            pcc = float(np.mean([p for p in pcc_vals if not np.isnan(p)]))
        except Exception as e:
            logger.warning(f"Failed to calculate PCC: {e}")

        try:
            if HAS_ROOT_MSE:
                rmse = float(np.mean(root_mean_squared_error(gt_ee, pred_ee, multioutput='raw_values')))
            else:
                rmse = float(np.mean(np.sqrt(mean_squared_error(gt_ee, pred_ee, multioutput='raw_values'))))
        except Exception as e:
            logger.warning(f"Failed to calculate RMSE: {e}")

    # ===== Average loss and perplexity =====
    avg_loss_commit = total_loss_commit / total_batches if total_batches > 0 else 0.0
    avg_perplexity  = total_perplexity  / total_batches if total_batches > 0 else 0.0

    msg = (f"--> \t Eva. Iter {nb_iter} :"
           f"  FID. {fid:.4f}"
           f"  PCC. {pcc:.4f}"
           f"  RMSE. {rmse:.4f}"
           f"  R2. {r2:.4f}"
           f"  Commit. {avg_loss_commit:.5f}"
           f"  PPL. {avg_perplexity:.2f}")
    logger.info(msg)
    
    if draw:
        writer.add_scalar('./Test/FID',    fid,    nb_iter)
        writer.add_scalar('./Test/PCC',    pcc,    nb_iter)
        writer.add_scalar('./Test/RMSE',   rmse,   nb_iter)
        writer.add_scalar('./Test/R2',     r2,     nb_iter)
        writer.add_scalar('./Test/Commit', avg_loss_commit, nb_iter)
        writer.add_scalar('./Test/PPL',    avg_perplexity,  nb_iter)
        
        # Render with visualize_npy_joints.
        if HAS_VISUALIZE and (savegif or nb_iter % 5000 == 0):
            vis_dir = os.path.join(out_dir, 'visualizations')
            os.makedirs(vis_dir, exist_ok=True)
            
            for idx, (gt_data, pred_data, vis_name) in enumerate(zip(vis_gt_data, vis_pred_data, vis_names)):
                gt_npy_path   = os.path.join(vis_dir, f'iter_{nb_iter}_{vis_name}_gt.npy')
                pred_npy_path = os.path.join(vis_dir, f'iter_{nb_iter}_{vis_name}_pred.npy')
                np.save(gt_npy_path, gt_data)
                np.save(pred_npy_path, pred_data)
                try:
                    visualize_npy_joints(gt_npy_path, output_dir=vis_dir, fps=30.0)
                except Exception as e:
                    logger.warning(f"Failed to visualize GT {vis_name}: {e}")
                try:
                    visualize_npy_joints(pred_npy_path, output_dir=vis_dir, fps=30.0)
                except Exception as e:
                    logger.warning(f"Failed to visualize Pred {vis_name}: {e}")

    if save:
        torch.save({'net': net.state_dict()}, os.path.join(out_dir, 'net_last.pth'))

    # ===== Save separate best checkpoints for FID, PCC, RMSE and R2 =====
    if fid < best_fid:
        msg = f"--> --> \t FID  Improved from {best_fid:.5f} to {fid:.5f} !!!"
        logger.info(msg)
        best_fid, best_iter = fid, nb_iter
        if save:
            torch.save({'net': net.state_dict()}, os.path.join(out_dir, 'net_best_fid.pth'))

    if pcc > best_pcc:
        msg = f"--> --> \t PCC  Improved from {best_pcc:.5f} to {pcc:.5f} !!!"
        logger.info(msg)
        best_pcc = pcc
        if save:
            torch.save({'net': net.state_dict()}, os.path.join(out_dir, 'net_best_pcc.pth'))

    if rmse < best_rmse:
        msg = f"--> --> \t RMSE Improved from {best_rmse:.5f} to {rmse:.5f} !!!"
        logger.info(msg)
        best_rmse = rmse
        if save:
            torch.save({'net': net.state_dict()}, os.path.join(out_dir, 'net_best_rmse.pth'))

    if r2 > best_r2:
        msg = f"--> --> \t R2   Improved from {best_r2:.5f} to {r2:.5f} !!!"
        logger.info(msg)
        best_r2 = r2
        if save:
            torch.save({'net': net.state_dict()}, os.path.join(out_dir, 'net_best_r2.pth'))

    net.train()
    return best_fid, best_pcc, best_rmse, best_r2, best_iter, writer, logger


# NeuroAction helpers for token prediction, reconstruction and EEG alignment.
def _calculate_token_accuracy(pred_tokens_list, gt_tokens_list):
    """Return token accuracy as a percentage.

    Compare each sequence in pred_tokens_list with the corresponding
    reference sequence in gt_tokens_list.
    """
    if len(pred_tokens_list) == 0 or len(gt_tokens_list) == 0:
        return 0.0
    
    correct_count, total_count = 0, 0
    for pred_tok, gt_tok in zip(pred_tokens_list, gt_tokens_list):
        if not isinstance(pred_tok, torch.Tensor):
            pred_tok = torch.tensor(pred_tok)
        if not isinstance(gt_tok, torch.Tensor):
            gt_tok = torch.tensor(gt_tok)
        
        min_len = min(len(pred_tok), len(gt_tok))
        assert len(pred_tok) == len(gt_tok), f"Pred len: {len(pred_tok)}, GT len: {len(gt_tok)}"

        if min_len > 0:
            correct_count += (pred_tok[:min_len] == gt_tok[:min_len]).sum().item()
            total_count += min_len
    
    return correct_count * 100 / total_count if total_count > 0 else 0.0


def _generate_motion_tokens(trans, feat_eeg, gt_tokens, use_parallel_decode, if_maxtest, subject_ids=None):
    """Generate motion tokens for a batch of EEG features.

    trans receives feat_eeg of shape [bs, eeg_token_num, clip_dim].
    For parallel decoding, gt_tokens of shape [bs, token_length] supplies
    only the target length, and integer subject_ids of shape [bs] select
    the subject-specific positions. use_parallel_decode selects parallel
    or autoregressive decoding. if_maxtest enables greedy selection.
    Return token indices of shape [bs, token_length].
    """
    bs = feat_eeg.shape[0]
    token_num = gt_tokens.shape[1]
    
    if use_parallel_decode:
        # Decode the entire batch in parallel.
        logits = trans.parallel_decode(feat_eeg, target_num=token_num, subject_ids=subject_ids)  # [bs, token_num, num_vq]
        if if_maxtest:
            _, index_motion = torch.max(logits, dim=-1)  # [bs, token_num]
        else:
            # Draw from the categorical distribution over codes.
            probs = torch.softmax(logits, dim=-1)  # [bs, token_num, num_vq]
            from torch.distributions import Categorical
            index_motion = Categorical(probs.view(-1, probs.shape[-1])).sample().view(bs, token_num)
    else:
        # Decode one sequence at a time autoregressively.
        index_motion_list = []
        for k in range(bs):
            idx = trans.sample(feat_eeg[k:k+1], if_categorial=(not if_maxtest))
            index_motion_list.append(idx)
        index_motion = torch.cat(index_motion_list, dim=0)  # [bs, token_length]
    
    return index_motion


def _decode_tokens_to_motion(net, token_indices):
    """Decode token_indices of shape [bs, token_length] with the VQ-VAE net.

    Use the quantizer and decoder directly to avoid the batching issue in
    forward_decoder. Return motion of shape [bs, seq_len, 263].
    """
    with torch.no_grad():
        # Step 1: dequantize token indices to embeddings
        token_emb = net.vqvae.quantizer.dequantize(token_indices)  # [bs, token_length, code_dim]
        
        # Step 2: permute to [bs, code_dim, token_length] for decoder
        token_emb_for_decoder = token_emb.permute(0, 2, 1).contiguous()
        
        # Step 3: decode to motion
        motion_decoded = net.vqvae.decoder(token_emb_for_decoder)  # [bs, 263, seq']
        
        # Step 4: postprocess
        pred_motion = net.vqvae.postprocess(motion_decoded)  # [bs, seq', 263]
    
    return pred_motion


def _calculate_eeg_alignment_accuracy(feat_eeg, gt_tokens, net, eeg_projection=None, eeg_norm=None):
    """Predict motion codes from EEG features for the alignment accuracy metric.

    feat_eeg has shape [bs, eeg_token_num, clip_dim] and gt_tokens has
    shape [bs, token_length]. Apply optional eeg_projection and eeg_norm
    layers before matching features to the VQ-VAE codebook in net. Return
    indices of shape [bs, token_length], or None when lengths differ.
    """
    if feat_eeg.shape[1] != gt_tokens.shape[1]:
        return None
    
    # Apply optional projection and normalization.
    feat_eeg_processed = feat_eeg
    if eeg_projection is not None:
        feat_eeg_processed = eeg_projection(feat_eeg_processed)
    if eeg_norm is not None:
        feat_eeg_processed = eeg_norm(feat_eeg_processed)
    
    # Compare features with the codebook by cosine similarity.
    import torch.nn.functional as F
    codebook = net.vqvae.quantizer.codebook  # [nb_code, code_dim]
    feat_eeg_norm = F.normalize(feat_eeg_processed, p=2, dim=-1)
    codebook_norm = F.normalize(codebook, p=2, dim=-1)
    similarity = torch.matmul(feat_eeg_norm, codebook_norm.t())  # [bs, token_length, nb_code]
    eeg_pred_tokens = torch.argmax(similarity, dim=-1)  # [bs, token_length]
    
    return eeg_pred_tokens


@torch.no_grad()        
def evaluation_transformer(out_dir, val_loader, net, trans, logger, writer, nb_iter, best_rmse, best_iter, 
                          eeg_encoder, eval_wrapper, draw=True, save=True, savegif=True, if_maxtest=False, 
                          use_parallel_decode=False, eeg_projection=None, eeg_norm=None, motion_fps=20.0,
                          eeg_feature_mode='align_only'): 
    """Evaluate the EEG-to-motion Transformer.

    eeg_encoder produces multiple EEG tokens per sample. if_maxtest selects
    greedy decoding when true and categorical sampling otherwise. Parallel
    decoding is optional and disabled by default. eeg_projection and eeg_norm
    are the EEGKinDecoder layers used to process the EEG features according
    to eeg_feature_mode ('align_only', 'trans_only' or 'raw').

    Lower RMSE improves best_rmse and determines the best checkpoint.
    motion_fps sets the sampling rate for motion quality metrics (default 20 Hz).
    """
    # Switch the models to evaluation mode.
    trans.eval()
    if eeg_encoder is not None:
        eeg_encoder.eval()
    if eeg_projection is not None:
        eeg_projection.eval()
    if eeg_norm is not None:
        eeg_norm.eval()
    
    # Initialize batch accumulators.
    motion_annotation_list, motion_pred_list = [], []
    all_pred_tokens, all_gt_tokens = [], []
    all_gt_motions, all_pred_motions = [], []
    all_eeg_pred_tokens, all_eeg_gt_tokens = [], []
    
    # Reserve samples for visualization.
    draw_org, draw_pred, draw_eeg_names, draw_eeg_names_pred = [], [], [], []
    
    num_joints = 22

    for batch in val_loader:
        # Unpack the batch.
        eeg, vec, global_data, session, subject = batch
        pose = vec.cuda().float()  # [bs, seq, 263]
        bs, seq = pose.shape[0], pose.shape[1]
        m_length = torch.full((bs,), seq, dtype=torch.long, device=pose.device)
        name = [f"{s}_{ss}" for s, ss in zip(subject, session)]
        
        # Extract subject IDs for the entire batch.
        subject_ids = torch.tensor([extract_subject_id(s) for s in subject], 
                                   dtype=torch.long, device=pose.device)  # [bs]
        
        # Encode EEG.
        eeg_batch = torch.stack([eeg[j].float().cuda() for j in range(bs)], dim=0)  # [bs, C_eeg, T] (C_eeg: 59 for FBM, 15 for Move4AS)
        feat_eeg_raw = eeg_encoder(eeg_batch)  # [bs, eeg_token_num, clip_dim] raw EEG features.
        
        # ============================================================
        # Match the EEG feature routing used during training.
        # ============================================================
        if eeg_feature_mode == 'align_only':
            # Process alignment features and pass raw features to the Transformer.
            feat_eeg_for_align = eeg_norm(eeg_projection(feat_eeg_raw)) if (eeg_projection is not None and eeg_norm is not None) else feat_eeg_raw
            feat_eeg_for_trans = feat_eeg_raw
        elif eeg_feature_mode == 'trans_only':
            # Pass raw features to alignment and process the Transformer input.
            feat_eeg_for_align = feat_eeg_raw
            feat_eeg_for_trans = eeg_norm(eeg_projection(feat_eeg_raw)) if (eeg_projection is not None and eeg_norm is not None) else feat_eeg_raw
        elif eeg_feature_mode == 'raw':
            # Use raw features for both paths.
            feat_eeg_for_align = feat_eeg_raw
            feat_eeg_for_trans = feat_eeg_raw
        else:
            raise ValueError(f"Unknown eeg_feature_mode: {eeg_feature_mode}")
        
        # Encode reference motion as VQ-VAE tokens.
        gt_tokens = net.encode(pose)  # [bs, token_length]
        
        # ===== 1. Compute EEG alignment accuracy using the alignment features =====
        eeg_pred_tokens = _calculate_eeg_alignment_accuracy(feat_eeg_for_align, gt_tokens, net, eeg_projection=None, eeg_norm=None)  # The features already follow the selected processing mode.
        if eeg_pred_tokens is not None:
            all_eeg_pred_tokens.extend(eeg_pred_tokens.cpu().unbind(0))
            all_eeg_gt_tokens.extend(gt_tokens.cpu().unbind(0))
        
        # ===== 2. Generate motion tokens using the Transformer features =====
        index_motion = _generate_motion_tokens(trans, feat_eeg_for_trans, gt_tokens, use_parallel_decode, if_maxtest, subject_ids)  # [bs, token_length]
        
        # ===== 3. Decode the VQ-VAE tokens =====
        pred_pose_eval = _decode_tokens_to_motion(net, index_motion)  # [bs, seq', 263]
        cur_len = pred_pose_eval.shape[1]
        
        # Verify that the decoded sequence matches the reference length.
        if cur_len != seq:
            raise ValueError(f"Length mismatch: GT seq={seq}, Pred seq={cur_len}, token_num={gt_tokens.shape[1]}, "
                          f"VQ down_t={net.vqvae.down_t if hasattr(net.vqvae, 'down_t') else 'N/A'}")
        
        pred_len = torch.full((bs,), cur_len, dtype=torch.long)
        
        # Accumulate the batch outputs.
        all_pred_tokens.extend(index_motion.cpu().unbind(0))
        all_gt_tokens.extend(gt_tokens.cpu().unbind(0))
        all_gt_motions.append(pose.detach().cpu())
        all_pred_motions.append(pred_pose_eval.detach().cpu())
        
        # Compute motion embeddings for FID.
        em_gt = eval_wrapper.get_motion_embeddings(pose, m_length)
        em_pred = eval_wrapper.get_motion_embeddings(pred_pose_eval, pred_len)
        motion_annotation_list.append(em_gt)
        motion_pred_list.append(em_pred)
        
        # Retain the first prediction for visualization.
        if draw and len(draw_pred) == 0:
            pred_denorm = val_loader.dataset.inv_transform(pred_pose_eval[0].detach().cpu().numpy())
            pred_xyz = recover_from_ric(torch.from_numpy(pred_denorm).float().cuda(), num_joints)
            draw_pred.append(pred_xyz.unsqueeze(0))
            draw_eeg_names_pred.append(name[0])
        
        # Retain the first reference motion for visualization.
        if draw and len(draw_org) == 0:
            pose_denorm = val_loader.dataset.inv_transform(pose[0].detach().cpu().numpy())
            pose_xyz = recover_from_ric(torch.from_numpy(pose_denorm).float().cuda(), num_joints)
            draw_org.append(pose_xyz.unsqueeze(0))
            draw_eeg_names.append(name[0])

    # ===== Compute evaluation metrics =====
    # 1. FID
    motion_annotation_np = torch.cat(motion_annotation_list, dim=0).cpu().float().numpy()
    motion_pred_np = torch.cat(motion_pred_list, dim=0).cpu().float().numpy()
    gt_mu, gt_cov = calculate_activation_statistics(motion_annotation_np)
    mu, cov = calculate_activation_statistics(motion_pred_np)
    fid = calculate_frechet_distance(gt_mu, gt_cov, mu, cov)
    
    # 2. Token Accuracy
    accuracy = _calculate_token_accuracy(all_pred_tokens, all_gt_tokens)
    eeg_accuracy = _calculate_token_accuracy(all_eeg_pred_tokens, all_eeg_gt_tokens)
    
    # 3. Compute R2, PCC, RMSE, MSE and MAE on the positions of ten end effectors.
    r2, pcc, rmse, mse_pos, mae_pos = 0.0, 0.0, 0.0, 0.0, 0.0
    if len(all_gt_motions) > 0 and len(all_pred_motions) > 0:
        gt_motions_2d = torch.cat(all_gt_motions, dim=0).numpy().reshape(-1, all_gt_motions[0].shape[-1])
        pred_motions_2d = torch.cat(all_pred_motions, dim=0).numpy().reshape(-1, all_pred_motions[0].shape[-1])
        
        # Select the ten end-effector positions within ric_data.
        # Lower body includes LKnee, RKnee, LHeel, RHeel, LFoot and RFoot.
        # Upper body includes LElbow, RElbow, LWrist and RWrist.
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
        ]  # 30 dimensions (10 joints x 3 coordinates).
        
        # Select only the end-effector coordinates.
        gt_end_effectors = gt_motions_2d[:, end_effector_pos_dims]  # [N*T, 30]
        pred_end_effectors = pred_motions_2d[:, end_effector_pos_dims]  # [N*T, 30]
        
        try:
            r2 = float(np.mean(r2_score(gt_end_effectors, pred_end_effectors, multioutput='raw_values')))
        except Exception as e:
            logger.warning(f"Failed to calculate R2: {e}")
        
        try:
            pcc_per_dim = [pearsonr(gt_end_effectors[:, i], pred_end_effectors[:, i])[0] 
                          for i in range(gt_end_effectors.shape[1])]
            pcc = float(np.mean([p for p in pcc_per_dim if not np.isnan(p)]))
        except Exception as e:
            logger.warning(f"Failed to calculate PCC: {e}")
        
        try:
            # Compute mean squared error on the same end-effector dimensions as PCC.
            mse_per_dim = mean_squared_error(gt_end_effectors, pred_end_effectors, multioutput='raw_values')
            mse_pos = float(np.mean(mse_per_dim))
        except Exception as e:
            logger.warning(f"Failed to calculate MSE: {e}")
        
        try:
            # Compute mean absolute error on the same end-effector dimensions as PCC.
            mae_per_dim = np.mean(np.abs(pred_end_effectors - gt_end_effectors), axis=0)  # [30]
            mae_pos = float(np.mean(mae_per_dim))
        except Exception as e:
            logger.warning(f"Failed to calculate MAE(pos): {e}")
        
        try:
            # RMSE: Root Mean Squared Error on end-effectors only
            if HAS_ROOT_MSE:
                rmse = float(np.mean(root_mean_squared_error(gt_end_effectors, pred_end_effectors, multioutput='raw_values')))
            else:
                mse_per_dim = mean_squared_error(gt_end_effectors, pred_end_effectors, multioutput='raw_values')
                rmse = float(np.mean(np.sqrt(mse_per_dim)))
        except Exception as e:
            logger.warning(f"Failed to calculate RMSE: {e}")
        
    # 4. Compute ADE, FDE and rotation error for the same ten end effectors.
    ade_val, fde_val, mae_val = 0.0, 0.0, 0.0
    if len(all_gt_motions) > 0 and len(all_pred_motions) > 0:
        # Concatenate all batches into [total_samples, motion_len, 263].
        gt_motions_full = torch.cat(all_gt_motions, dim=0)  # [N, 40, 263]
        pred_motions_full = torch.cat(all_pred_motions, dim=0)  # [N, 40, 263]
        
        # Select the ten end-effector position indices for ADE and FDE.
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
        ]  # 30 dimensions (10 joints x 3 coordinates).
        
        # Compute ADE on end-effector positions [N, 40, 30].
        gt_ric = gt_motions_full[:, :, end_effector_pos_dims]  # [N, 40, 30]
        pred_ric = pred_motions_full[:, :, end_effector_pos_dims]  # [N, 40, 30]
        
        # Average the per-frame Euclidean distances over time and samples.
        diff_ric = pred_ric - gt_ric  # [N, 40, 30]
        dist_per_frame = torch.linalg.norm(diff_ric, dim=-1)  # [N, 40]
        ade_val = float(dist_per_frame.mean())
        
        # Use only the last frame for FDE.
        fde_val = float(dist_per_frame[:, -1].mean())
        
        # Select rotation indices for the ten end effectors.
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
        ]  # 60 dimensions (10 joints x 6 rotation components).
        
        # Compute rotation error on end-effector features [N, 40, 60].
        gt_rot = gt_motions_full[:, :, end_effector_rot_dims]  # [N, 40, 60]
        pred_rot = pred_motions_full[:, :, end_effector_rot_dims]  # [N, 40, 60]
        
        # Take the Euclidean distance between the 6D rotation vectors for each joint.
        diff_rot = pred_rot - gt_rot  # [N, 40, 60]
        # Reshape to [N, 40, 10, 6] to compute errors per joint.
        diff_rot_reshaped = diff_rot.reshape(-1, diff_rot.shape[1], 10, 6)  # [N, 40, 10, 6]
        dist_rot_per_joint = torch.linalg.norm(diff_rot_reshaped, dim=-1)  # [N, 40, 10]
        mae_val = float(dist_rot_per_joint.mean())
    
    # 5. Compute motion quality metrics.
    # Use the full evaluation interface, including diversity, precision and recall.
    motion_quality_metrics = {}
    if len(all_gt_motions) > 0 and len(all_pred_motions) > 0:
        try:
            # All motion sequences have equal length.
            m_length_full = torch.full((pred_motions_full.shape[0],), pred_motions_full.shape[1], 
                                      dtype=torch.long, device=pred_motions_full.device)
            
            # Evaluate the full set of motion quality metrics.
            motion_quality_metrics = compute_all_motion_metrics(
                pred=pred_motions_full, 
                gt=gt_motions_full,
                eval_wrapper=eval_wrapper,
                m_length_pred=m_length_full,
                m_length_gt=m_length_full,
                fs=motion_fps,
                compute_diversity=True,
                compute_pr=True
            )
            
            # Format the motion quality metrics consistently.
            logger.info(f"--> Motion Quality Metrics: "
                       f"ContactF1={motion_quality_metrics.get('contact_f1', 0):.4f}, "
                       f"PSD={motion_quality_metrics.get('psd', 0):.4f}, "
                       f"Diversity={motion_quality_metrics.get('diversity', 0):.4f}, "
                       f"Precision={motion_quality_metrics.get('precision', 0):.4f}, "
                       f"Recall={motion_quality_metrics.get('recall', 0):.4f}")
                
        except Exception as e:
            logger.warning(f"Failed to compute motion quality metrics: {e}")
            import traceback
            logger.warning(traceback.format_exc())
    
    # ===== Log results =====
    msg = f"--> \t Eva. Iter {nb_iter} :, FID. {fid:.4f}, ACC. {accuracy:.4f}, EEG_ACC. {eeg_accuracy:.4f}, " \
          f"R2. {r2:.4f}, PCC. {pcc:.4f}, MSE. {mse_pos:.4f}, MAE(pos). {mae_pos:.4f}, " \
          f"RMSE. {rmse:.4f}, ADE. {ade_val:.4f}, FDE. {fde_val:.4f}, MAE(rot). {mae_val:.4f}"
    logger.info(msg)
    
    # Log any additional quality metrics on a separate line.
    if motion_quality_metrics:
        msg_motion = f"--> \t Motion Quality: " \
                    f"ContactF1. {motion_quality_metrics.get('contact_f1', 0):.4f}, " \
                    f"PSD. {motion_quality_metrics.get('psd', 0):.4f}, " \
                    f"Diversity. {motion_quality_metrics.get('diversity', 0):.4f}, " \
                    f"Precision. {motion_quality_metrics.get('precision', 0):.4f}, " \
                    f"Recall. {motion_quality_metrics.get('recall', 0):.4f}"
        logger.info(msg_motion)
    
    # ===== Write TensorBoard summaries =====
    if draw:
        writer.add_scalar('./Test/FID', fid, nb_iter)
        writer.add_scalar('./Test/ACC', accuracy, nb_iter)
        writer.add_scalar('./Test/EEG_ACC', eeg_accuracy, nb_iter)
        writer.add_scalar('./Test/R2', r2, nb_iter)
        writer.add_scalar('./Test/PCC', pcc, nb_iter)
        writer.add_scalar('./Test/MSE_pos', mse_pos, nb_iter)
        writer.add_scalar('./Test/MAE_pos', mae_pos, nb_iter)
        writer.add_scalar('./Test/RMSE', rmse, nb_iter)
        writer.add_scalar('./Test/ADE', ade_val, nb_iter)
        writer.add_scalar('./Test/FDE', fde_val, nb_iter)
        writer.add_scalar('./Test/MAE_rot', mae_val, nb_iter)
        
        # Record the motion quality metrics.
        if motion_quality_metrics:
            for metric_name, metric_value in motion_quality_metrics.items():
                writer.add_scalar(f'./Test/Motion/{metric_name}', metric_value, nb_iter)
        
        # ===== Render every 10,000 iterations or when savegif is enabled =====
        if HAS_VISUALIZE and (savegif or nb_iter % 10000 == 0) and len(draw_org) > 0 and len(draw_pred) > 0:
            vis_dir = os.path.join(out_dir, 'visualizations')
            os.makedirs(vis_dir, exist_ok=True)
            
            for data, names, suffix in [(draw_org, draw_eeg_names, 'gt'), (draw_pred, draw_eeg_names_pred, 'pred')]:
                if len(data) > 0 and len(names) > 0:
                    vis_data = data[0][0].cpu().numpy() if isinstance(data[0], torch.Tensor) else data[0][0]
                    npy_path = os.path.join(vis_dir, f'iter_{nb_iter}_{names[0]}_{suffix}.npy')
                    np.save(npy_path, vis_data)
                    try:
                        visualize_npy_joints(npy_path, output_dir=vis_dir, fps=30.0)
                        logger.info(f"Saved {suffix.upper()} visualization: {npy_path}")
                    except Exception as e:
                        logger.warning(f"Failed to visualize {suffix.upper()}: {e}")

    # Save the best model when RMSE decreases.
    if rmse < best_rmse: 
        msg = f"--> --> \t RMSE Improved from {best_rmse:.5f} to {rmse:.5f} !!!"
        logger.info(msg)
        best_rmse, best_iter = rmse, nb_iter
        if save:
            torch.save({'trans': trans.state_dict()}, os.path.join(out_dir, 'trans_best_rmse.pth'))
            # Save the EEG encoder with its projection and normalization layers.
            eeg_state_dict = {'eeg_encoder': eeg_encoder.state_dict()}
            if eeg_projection is not None:
                eeg_state_dict['eeg_projection'] = eeg_projection.state_dict()
            if eeg_norm is not None:
                eeg_state_dict['eeg_norm'] = eeg_norm.state_dict()
            torch.save(eeg_state_dict, os.path.join(out_dir, 'eeg_encoder_best_rmse.pth'))

    if save:
        torch.save({'trans': trans.state_dict()}, os.path.join(out_dir, 'trans_last.pth'))
        # Save the EEG encoder with its projection and normalization layers.
        eeg_state_dict = {'eeg_encoder': eeg_encoder.state_dict()}
        if eeg_projection is not None:
            eeg_state_dict['eeg_projection'] = eeg_projection.state_dict()
        if eeg_norm is not None:
            eeg_state_dict['eeg_norm'] = eeg_norm.state_dict()
        torch.save(eeg_state_dict, os.path.join(out_dir, 'eeg_encoder_last.pth'))
    
    # Restore training mode.
    trans.train()
    # Resume training only for a trainable EEG encoder.
    if any(p.requires_grad for p in eeg_encoder.parameters()):
        eeg_encoder.train()
    else:
        eeg_encoder.eval()  # Keep a frozen encoder in evaluation mode.
    
    return best_rmse, best_iter, writer, logger


# Unchanged T2M-GPT metric helpers through calculate_frechet_feature_distance.
def euclidean_distance_matrix(matrix1, matrix2):
    """
        Params:
        -- matrix1: N1 x D
        -- matrix2: N2 x D
        Returns:
        -- dist: N1 x N2
        dist[i, j] == distance(matrix1[i], matrix2[j])
    """
    assert matrix1.shape[1] == matrix2.shape[1]
    d1 = -2 * np.dot(matrix1, matrix2.T)    # shape (num_test, num_train)
    d2 = np.sum(np.square(matrix1), axis=1, keepdims=True)    # shape (num_test, 1)
    d3 = np.sum(np.square(matrix2), axis=1)     # shape (num_train, )
    dists = np.sqrt(d1 + d2 + d3)  # broadcasting
    return dists



def calculate_top_k(mat, top_k):
    size = mat.shape[0]
    gt_mat = np.expand_dims(np.arange(size), 1).repeat(size, 1)
    bool_mat = (mat == gt_mat)
    correct_vec = False
    top_k_list = []
    for i in range(top_k):
#         print(correct_vec, bool_mat[:, i])
        correct_vec = (correct_vec | bool_mat[:, i])
        # print(correct_vec)
        top_k_list.append(correct_vec[:, None])
    top_k_mat = np.concatenate(top_k_list, axis=1)
    return top_k_mat


def calculate_R_precision(embedding1, embedding2, top_k, sum_all=False):
    dist_mat = euclidean_distance_matrix(embedding1, embedding2)
    matching_score = dist_mat.trace()
    argmax = np.argsort(dist_mat, axis=1)
    top_k_mat = calculate_top_k(argmax, top_k)
    if sum_all:
        return top_k_mat.sum(axis=0), matching_score
    else:
        return top_k_mat, matching_score

def calculate_multimodality(activation, multimodality_times):
    assert len(activation.shape) == 3
    assert activation.shape[1] > multimodality_times
    num_per_sent = activation.shape[1]

    first_dices = np.random.choice(num_per_sent, multimodality_times, replace=False)
    second_dices = np.random.choice(num_per_sent, multimodality_times, replace=False)
    dist = linalg.norm(activation[:, first_dices] - activation[:, second_dices], axis=2)
    return dist.mean()


def calculate_diversity(activation, diversity_times):
    assert len(activation.shape) == 2
    assert activation.shape[0] > diversity_times
    num_samples = activation.shape[0]

    first_indices = np.random.choice(num_samples, diversity_times, replace=False)
    second_indices = np.random.choice(num_samples, diversity_times, replace=False)
    dist = linalg.norm(activation[first_indices] - activation[second_indices], axis=1)
    return dist.mean()



def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):

    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)

    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)

    assert mu1.shape == mu2.shape, \
        'Training and test mean vectors have different lengths'
    assert sigma1.shape == sigma2.shape, \
        'Training and test covariances have different dimensions'

    diff = mu1 - mu2

    # Product might be almost singular
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        msg = ('fid calculation produces singular product; '
               'adding %s to diagonal of cov estimates') % eps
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

    return (diff.dot(diff) + np.trace(sigma1)
            + np.trace(sigma2) - 2 * tr_covmean)



def calculate_activation_statistics(activations):

    mu = np.mean(activations, axis=0)
    cov = np.cov(activations, rowvar=False)
    return mu, cov


def calculate_frechet_feature_distance(feature_list1, feature_list2):
    feature_list1 = np.stack(feature_list1)
    feature_list2 = np.stack(feature_list2)

    # normalize the scale
    mean = np.mean(feature_list1, axis=0)
    std = np.std(feature_list1, axis=0) + 1e-10
    feature_list1 = (feature_list1 - mean) / std
    feature_list2 = (feature_list2 - mean) / std

    dist = calculate_frechet_distance(
        mu1=np.mean(feature_list1, axis=0), 
        sigma1=np.cov(feature_list1, rowvar=False),
        mu2=np.mean(feature_list2, axis=0), 
        sigma2=np.cov(feature_list2, rowvar=False),
    )
    return dist


# NeuroAction evaluation of EEG-to-motion retrieval within each batch.
@torch.no_grad()
def evaluation_encoder(out_dir, val_loader, eeg_encoder, eval_wrapper, logger, writer, 
                      nb_iter, best_r1=0.0, best_iter=0, save=True, eeg_projection=None, eeg_norm=None):
    """Evaluate within-batch retrieval for a contrastively trained EEG encoder.

    Use eeg_encoder and eval_wrapper to embed EEG and motion from val_loader.
    Compute retrieval accuracy within each batch and average over batches.
    logger and writer receive the results at nb_iter. Track the highest
    R@1 in best_r1 and its iteration in best_iter. If save is enabled, write
    checkpoints under out_dir, including optional eeg_projection and eeg_norm.

    Return best_r1, the current average R@3 and R@5, best_iter, writer and logger.
    """
    eeg_encoder.eval()
    
    # Accumulate retrieval statistics.
    total_r1 = 0.0
    total_r3 = 0.0
    total_r5 = 0.0
    total_batches = 0
    
    for batch in val_loader:
        eeg, vec, global_data, session, subject = batch
        bs = vec.shape[0]
        
        # Transfer the batch to the GPU.
        vec = vec.cuda().float()  # [B, window_size, 263]
        m_length = torch.full((bs,), vec.shape[1], dtype=torch.long, device=vec.device)
        
        # Prepare the EEG inputs.
        eeg_batch = torch.stack([eeg[j].float().cuda() for j in range(bs)], dim=0)  # [B, C_eeg, T] (C_eeg: 59 for FBM, 15 for Move4AS)
        
        # Extract EEG embeddings.
        # The Conformer emits multiple tokens per sample.
        eeg_tokens = eeg_encoder(eeg_batch)  # [B, eeg_token_num, clip_dim]
        # Mean-pool tokens into a single retrieval vector.
        eeg_embed = eeg_tokens.mean(dim=1)  # [B, clip_dim]
        
        # Extract motion embeddings.
        motion_embed = eval_wrapper.get_motion_embeddings(vec, m_length)  # [B, dim_coemb_hidden]
        
        # L2 normalize
        eeg_embed = torch.nn.functional.normalize(eeg_embed, dim=1)
        motion_embed = torch.nn.functional.normalize(motion_embed, dim=1)
        
        # Compute the within-batch similarity matrix [B, B].
        # sim[i, j] = similarity(eeg[i], motion[j])
        sim_matrix = torch.matmul(eeg_embed, motion_embed.t()) / 0.07  # Apply temperature scaling.
        
        # Measure within-batch retrieval accuracy.
        # Rank motion candidates for each EEG sample.
        # The correct motion for EEG sample i is at index i on the diagonal.
        
        # Top-k indices: [B, k]
        _, top_indices = torch.topk(sim_matrix, k=min(5, bs), dim=1)  # [B, min(5, B)]
        
        # Compute R@1, R@3 and R@5 within this batch.
        correct_indices = torch.arange(bs, device=eeg_embed.device).unsqueeze(1)  # [B, 1]
        
        # R@1
        batch_r1 = (top_indices[:, :1] == correct_indices).any(dim=1).float().mean().item()
        
        # Compute R@3 for batches of at least three.
        if bs >= 3:
            batch_r3 = (top_indices[:, :3] == correct_indices).any(dim=1).float().mean().item()
        else:
            batch_r3 = batch_r1  # Fall back to R@1 for smaller batches.
        
        # Compute R@5 for batches of at least five.
        if bs >= 5:
            batch_r5 = (top_indices[:, :5] == correct_indices).any(dim=1).float().mean().item()
        else:
            batch_r5 = batch_r3  # Fall back to R@3 for smaller batches.
        
        # Accumulate the batch scores.
        total_r1 += batch_r1
        total_r3 += batch_r3
        total_r5 += batch_r5
        total_batches += 1
    
    # Average recall across batches.
    avg_r1 = (total_r1 / total_batches) * 100  # Express recall as a percentage.
    avg_r3 = (total_r3 / total_batches) * 100
    avg_r5 = (total_r5 / total_batches) * 100
    
    msg = f"--> \t Eva. Iter {nb_iter} : R@1. {avg_r1:.2f}%, R@3. {avg_r3:.2f}%, R@5. {avg_r5:.2f}% (averaged over {total_batches} batches)"
    logger.info(msg)
    
    # Log recall to TensorBoard.
    writer.add_scalar('./Test/R@1', avg_r1, nb_iter)
    writer.add_scalar('./Test/R@3', avg_r3, nb_iter)
    writer.add_scalar('./Test/R@5', avg_r5, nb_iter)
    
    # Save the best model.
    if avg_r1 > best_r1:
        msg = f"--> --> \t R@1 Improved from {best_r1:.2f}% to {avg_r1:.2f}% !!!"
        logger.info(msg)
        best_r1 = avg_r1
        best_iter = nb_iter
        if save:
            # Save the EEG encoder with its projection and normalization layers.
            eeg_state_dict = {'eeg_encoder': eeg_encoder.state_dict()}
            if eeg_projection is not None:
                eeg_state_dict['eeg_projection'] = eeg_projection.state_dict()
            if eeg_norm is not None:
                eeg_state_dict['eeg_norm'] = eeg_norm.state_dict()
            torch.save(eeg_state_dict, os.path.join(out_dir, 'eeg_encoder_best_r1.pth'))
    
    # Save the latest model.
    if save:
        # Save the EEG encoder with its projection and normalization layers.
        eeg_state_dict = {'eeg_encoder': eeg_encoder.state_dict()}
        if eeg_projection is not None:
            eeg_state_dict['eeg_projection'] = eeg_projection.state_dict()
        if eeg_norm is not None:
            eeg_state_dict['eeg_norm'] = eeg_norm.state_dict()
        torch.save(eeg_state_dict, os.path.join(out_dir, 'eeg_encoder_last.pth'))
    
    return best_r1, avg_r3, avg_r5, best_iter, writer, logger