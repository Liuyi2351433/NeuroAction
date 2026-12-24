# Parse command-line options for EEG-to-motion Transformer training and fine-tuning.
# Adapted for NeuroAction from T2M-GPT by Jianrong Zhang et al. (CVPR 2023).
# https://github.com/Mael-zys/T2M-GPT/blob/main/options/option_transformer.py
# T2M-GPT is licensed under Apache-2.0. See the repository root LICENSE.
# NeuroAction adds EEG encoder settings, subject and session splits, and geometric fine-tuning options.

import argparse

def get_args_parser():
    parser = argparse.ArgumentParser(description='Optimal Transport AutoEncoder training for Amass',
                                     add_help=True,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    
    ## dataloader
    
    parser.add_argument('--dataname', type=str, default='t2m', help='dataset directory')
    parser.add_argument('--batch-size', default=256, type=int, help='batch size')
    parser.add_argument('--fps', default=[20], nargs="+", type=int, help='frames per second')
    parser.add_argument('--seq-len', type=int, default=40, help='training motion length')
    
    ## optimization
    parser.add_argument('--total-iter', default=10000, type=int, help='number of total iterations to run')
    parser.add_argument('--warm-up-iter', default=1000, type=int, help='number of total iterations for warmup')
    parser.add_argument('--lr', default=1e-4, type=float, help='max learning rate')
    parser.add_argument('--lr-scheduler', default=[5000,8000], nargs="+", type=int, help="learning rate schedule (iterations), used when --lr-scheduler-type=multistep")
    parser.add_argument('--gamma', default=0.1, type=float, help="learning rate decay")
    parser.add_argument('--lr-scheduler-type', type=str, default='multistep',
                        choices=['multistep', 'cosine', 'none'],
                        help='LR scheduler type: multistep uses --lr-scheduler milestones, '
                             'cosine uses CosineAnnealingLR with --min-lr, none disables scheduler')
    parser.add_argument('--min-lr', type=float, default=1e-6,
                        help='minimum learning rate for cosine annealing scheduler')
    parser.add_argument('--clip-grad', type=float, default=None,
                        help='Optional gradient clipping max norm')
    
    parser.add_argument('--weight-decay', default=1e-3, type=float, help='weight decay') 
    parser.add_argument('--decay-option',default='all', type=str, choices=['all', 'noVQ'], help='disable weight decay on codebook')
    parser.add_argument('--optimizer',default='adamw', type=str, choices=['adam', 'adamw'], help='disable weight decay on codebook')
    
    ## vqvae arch
    parser.add_argument("--code-dim", type=int, default=512, help="embedding dimension")
    parser.add_argument("--nb-code", type=int, default=16, help="nb of embedding")
    parser.add_argument("--gen-nb-code", type=int, default=16, help="nb of embedding for GENERATION VQ-VAE/codebook and Transformer output classes")
    parser.add_argument("--mu", type=float, default=0.99, help="exponential moving average to update the codebook")
    parser.add_argument("--down-t", type=int, default=2, help="downsampling rate")
    parser.add_argument("--stride-t", type=int, default=2, help="stride size")
    parser.add_argument("--width", type=int, default=512, help="width of the network")
    parser.add_argument("--depth", type=int, default=3, help="depth of the network")
    parser.add_argument("--dilation-growth-rate", type=int, default=3, help="dilation growth rate")
    parser.add_argument("--output-emb-width", type=int, default=512, help="output embedding width")
    parser.add_argument('--vq-act', type=str, default='relu', choices = ['relu', 'silu', 'gelu'], help='dataset directory')

    ## gpt arch
    parser.add_argument("--block-size", type=int, default=10, help="seq len")
    parser.add_argument("--embed-dim-gpt", type=int, default=1024, help="embedding dimension")
    parser.add_argument("--clip-dim", type=int, default=512, help="EEG encoder output dimension (formerly clip feature dimension)")
    parser.add_argument("--num-layers", type=int, default=8, help="nb of transformer layers")
    parser.add_argument("--n-head-gpt", type=int, default=8, help="nb of heads")
    parser.add_argument("--ff-rate", type=int, default=4, help="feedforward size")
    parser.add_argument("--drop-out-rate", type=float, default=0.5, help="dropout ratio in the pos encoding")
    
    ## eeg encoder arch (Conformer - multi-token output)
    parser.add_argument("--eeg-channels", type=int, default=None, help="Number of EEG channels (59 for FBM, 15 for Move4AS). If None, auto-detect from dataset name.")
    parser.add_argument("--eeg-token-num", type=int, default=10,
                        help=(
                            "Number of EEG tokens output by the Conformer encoder (N_eeg). "
                            "With dynamic alignment: N_eeg = motion_token_num + align_fore_tokens + align_back_tokens."
                        ))
    parser.add_argument("--motion-token-num", type=int, default=10,
                        help=(
                            "Number of aligned EEG condition tokens fed into the E2M Transformer (= M = motion token length). "
                            "This controls Transformer positional / attention capacity for EEG input. "
                            "If None, falls back to args.block_size. "
                            "Must equal the VQ-VAE output token count for each window."
                        ))
    parser.add_argument("--eeg-depth", type=int, default=6, help="Conformer transformer depth")
    parser.add_argument("--eeg-num-heads", type=int, default=8, help="Conformer number of attention heads")
    parser.add_argument("--eeg-attn-drop", type=float, default=0.5, help="Conformer attention dropout rate")
    parser.add_argument("--eeg-ff-expansion", type=int, default=4, help="Conformer feedforward expansion factor")
    parser.add_argument("--eeg-ff-drop", type=float, default=0.5, help="Conformer feedforward dropout rate")
    parser.add_argument("--eeg-patch-drop", type=float, default=0.5, help="Conformer patch dropout rate")
    parser.add_argument("--eeg-temporal-kernel", type=int, default=10, help="Conformer temporal kernel size")
    
    ## quantizer
    parser.add_argument("--quantizer", type=str, default='ema_reset', choices = ['ema', 'orig', 'ema_reset', 'reset'], help="eps for optimal transport")
    parser.add_argument('--quantbeta', type=float, default=1.0, help='dataset directory')

    ## resume
    parser.add_argument("--resume-pth", type=str, default="net_best_fid.pth", help='resume vq pth')
    parser.add_argument("--resume-gen-pth", type=str, default=None, help='resume GENERATION VQ-VAE pth; required in forced dual-codebook pipeline')
    parser.add_argument("--resume-trans", type=str, default=None, help='resume gpt pth')
    parser.add_argument("--resume-eeg-encoder", type=str, default=None, help='resume EEG encoder checkpoint')
    parser.add_argument("--freeze-eeg-encoder", action='store_true', help='freeze EEG encoder parameters (no gradients)')
    parser.add_argument("--eeg-encoder-lr", type=float, default=None, help='learning rate for EEG encoder (if None, use --lr)')
    
    
    ## output directory 
    parser.add_argument('--out-dir', type=str, default='/content/output_GPT_Final/', help='output directory')
    parser.add_argument('--exp-name', type=str, default='exp_debug', help='name of the experiment, will create a file inside out-dir')
    parser.add_argument('--vq-name', type=str, default='exp_debug', help='name of the generated dataset .npy, will create a file inside out-dir')
    ## other
    parser.add_argument('--print-iter', default=200, type=int, help='print frequency')
    parser.add_argument('--eval-iter', default=1000, type=int, help='evaluation frequency')
    parser.add_argument('--seed', default=123, type=int, help='seed for initializing training. ')
    parser.add_argument("--if-maxtest", action='store_true', help="use greedy sampling (max probability) during evaluation. If False, use categorical sampling (sample from distribution)")
    parser.add_argument('--pkeep', type=float, default=0.5, help='keep rate for gpt training')
    
    ## parallel decode mode
    parser.add_argument('--use-parallel-decode', action='store_true', help='use parallel decode mode (position embeddings instead of motion tokens) for both training and evaluation')
    
    ## per-subject position embedding
    parser.add_argument('--max-subjects', type=int, default=30, help='Maximum number of subjects for per-subject position embeddings')
    
    ## dataset subject and session filtering
    parser.add_argument('--train-subjects', type=str, nargs='+', default=None, help='List of subject IDs for training (e.g., "10" "11"). If None, use all subjects.')
    parser.add_argument('--train-sessions', type=str, nargs='+', default=None, help='List of session IDs for training (e.g., "01" "02"). If None, use all sessions.')
    parser.add_argument('--eval-subjects', type=str, nargs='+', default=None, help='List of subject IDs for evaluation (e.g., "10" "11"). If None, use all subjects.')
    parser.add_argument('--eval-sessions', type=str, nargs='+', default=None, help='List of session IDs for evaluation (e.g., "11"). If None, use all sessions.')

    ## TM/FR explicit data paths
    parser.add_argument('--tm-data-dir', type=str, default='/content/FR/',
                        help='TM/FR pkl data directory used by treadmill scripts')
    parser.add_argument('--tm-meta-dir', type=str, default='/content/FR_meta/',
                        help='TM/FR meta directory containing mean.npy/std.npy')
    
    ## EEG alignment loss (when EEG encoder is trainable)
    parser.add_argument('--eeg-align-loss-weight', type=float, default=0.0, help='Weight for EEG CE alignment loss (0 = disabled, >0 = enabled when EEG encoder is trainable)')
    parser.add_argument('--eeg-cosine-loss-weight', type=float, default=0.0, help='Weight for EEG cosine alignment loss')
    parser.add_argument('--eeg-l2-loss-weight', type=float, default=0.0, help='Weight for EEG L2 (MSE) alignment loss')
    parser.add_argument('--eeg-supcon-loss-weight', type=float, default=0.0, help='Weight for EEG supervised contrastive loss')
    parser.add_argument('--eeg-align-temperature', type=float, default=0.1, help='Temperature for EEG alignment loss (CE)')
    parser.add_argument('--eeg-supcon-temperature', type=float, default=0.07, help='Temperature for EEG SupCon loss')
    
    # Select which EEG features receive projection and normalization.
    parser.add_argument('--eeg-feature-mode', type=str, default='align_only', 
                       choices=['align_only', 'trans_only', 'raw'],
                       help='EEG feature processing mode: '
                            'align_only: projection+norm for alignment, raw for transformer (防止左右脑互搏); '
                            'trans_only: projection+norm for transformer, raw for alignment; '
                            'raw: raw features for both alignment and transformer (不使用projection和norm)')

    ## LaBraM EEG encoder pipeline
    parser.add_argument('--labram-ckpt', type=str, default=None,
                        help='Required for LaBraM EEG pipeline. Path to pretrained LaBraM checkpoint.')
    parser.add_argument('--labram-patch-size', type=int, default=200,
                        help='LaBraM EEG patch size. At 200 Hz, 200 points = 1 second.')
    parser.add_argument('--labram-time-window', type=int, default=2,
                        help='Number of LaBraM time patches. For 2s EEG at 200 Hz, use 2.')
    parser.add_argument('--labram-eeg-scale', type=float, default=100.0,
                        help='Scale applied by LaBraM data convention. Use 100.0 for uV input, 0 to disable.')
    parser.add_argument('--labram-drop-rate', type=float, default=0.0,
                        help='Dropout rate inside the LaBraM-Base backbone.')
    parser.add_argument('--labram-attn-drop-rate', type=float, default=0.0,
                        help='Attention dropout rate inside the LaBraM-Base backbone.')
    parser.add_argument('--labram-drop-path-rate', type=float, default=0.1,
                        help='Stochastic depth/drop-path rate inside the LaBraM-Base backbone.')
    parser.add_argument('--finetune-labram', action='store_true',
                        help='If set, update LaBraM backbone weights. Default keeps pretrained LaBraM frozen.')
    parser.add_argument('--labram-query-layers', type=int, default=2,
                        help='Number of TransformerEncoder layers after concatenating learnable EEG queries and LaBraM tokens.')
    parser.add_argument('--labram-query-heads', type=int, default=4,
                        help='Attention heads for query aggregation Transformer.')
    parser.add_argument('--labram-query-ff-rate', type=int, default=4,
                        help='Feed-forward expansion ratio for query aggregation Transformer.')
    parser.add_argument('--labram-query-dropout', type=float, default=0.1,
                        help='Dropout for query aggregation Transformer.')
    
    ## kinematics dimension (for VQVAE_NEW used in threadmill)
    parser.add_argument("--kin-dim", type=int, default=263,
                        help="kinematics feature dimension for VQVAE_NEW "
                             "(e.g. 6 for Treadmill joint angles)")

    # NeuroLM backbone replacing the Conformer EEG encoder.
    parser.add_argument('--neurolm-ckpt-path', type=str, 
                       help='NeuroLM 预训练 checkpoint 路径（必需），包含 tokenizer + GPT2 权重及 model_args')
    parser.add_argument('--adaptor-ckpt-path', type=str, default=None,
                       help='Adaptor checkpoint 路径（可选），格式：{eeg_projection, eeg_norm, adaptor_args}')
    
    # EEG feature aggregation mode and extraction path.
    parser.add_argument('--eeg-aggregation-mode', type=str, default='none',
                       choices=['none', 'gpt2_channel_pool', 
                               'tokenizer_encoder', 'tokenizer_encoder_channel_pool',
                               'tokenizer_codebook', 'tokenizer_codebook_channel_pool'],
                       help='EEG 特征聚合模式（6种）：'
                            'none: NeuroLM GPT2最后层所有token [num_chans×time, 768]; '
                            'gpt2_channel_pool: GPT2→channel pooling [time, 768]; '
                            'tokenizer_encoder: VQ encoder输出(不量化) [num_chans×time, 128]; '
                            'tokenizer_encoder_channel_pool: VQ encoder→channel pooling [time, 128]; '
                            'tokenizer_codebook: VQ codebook量化向量 [num_chans×time, 128]; '
                            'tokenizer_codebook_channel_pool: VQ codebook→channel pooling [time, 128]')
    parser.add_argument('--vq-tokenizer-ckpt-path', type=str, default=None,
                       help='VQ tokenizer checkpoint 路径（tokenizer_* 模式必需），'
                            '包含 encoder + codebook + decoder 权重及 encoder_args/decoder_args')
    
    # =========================
    # EEG ablation / control experiments
    # =========================
    parser.add_argument(
        '--eeg-shuffle-train',
        action='store_true',
        help='[Ablation] During training only, randomly shuffle EEG trials within each batch '
             'so EEG is mismatched with the motion target. '
             'Eval is unaffected (normal EEG-motion pairing).')
    parser.add_argument(
        '--eeg-zero-token',
        action='store_true',
        help='[Ablation] Replace the EEG encoder output with all-zeros before it is fed into '
             'the E2M Transformer (feat_eeg_for_trans → zeros). '
             'The EEG encoder still runs normally so alignment losses are unaffected. '
             'Applied in BOTH train and eval.')
    parser.add_argument(
        '--eeg-reverse',
        action='store_true',
        help='[Ablation] Reverse the EEG time axis (torch.flip on dim=-1) before encoding. '
             'Applied in BOTH train and eval.')

    ## ----------------------------------------------------------------
    ## Geometry Fine-tuning stage (train_threadmill_trans_GF.py)
    ## ----------------------------------------------------------------
    parser.add_argument(
        '--gf-geom-loss-weight', type=float, default=1.0,
        help='Weight for geometry reconstruction loss in GF stage. '
             '0 = disabled. Loss = SmoothL1/MSE(soft_decoded_kin, gt_kin).')
    parser.add_argument(
        '--gf-ce-loss-weight', type=float, default=1.0,
        help='Weight for CE token prediction loss in GF stage. '
             '0 = disable CE loss (pure geometry supervision).')
    parser.add_argument(
        '--gf-tau-start', type=float, default=1.0,
        help='Initial Gumbel-Softmax temperature for soft decode in GF stage. '
             'Larger value = softer distribution, stronger geometry signal early on.')
    parser.add_argument(
        '--gf-tau-end', type=float, default=0.1,
        help='Final temperature after exponential annealing in GF stage. '
             'Smaller value = sharper, closer to argmax.')
    parser.add_argument(
        '--gf-geom-loss-type', type=str, default='mse',
        choices=['smoothl1', 'mse'],
        help='Geometry loss type in GF stage: smoothl1 (robust to outliers) or mse.')
    parser.add_argument(
        '--gf-unfreeze-decoder', action='store_true',
        help='[GF] 解冻 VQ-VAE decoder（含 postprocess）参与几何微调。'
             'encoder 和 quantizer 始终冻结。'
             '解冻后 decoder 梯度通过几何损失直接更新，'
             '同时 STE 梯度仍回传到 Transformer。'
             '默认关闭（decoder 冻结，仅 STE 近似梯度更新 Transformer）。')
    parser.add_argument(
        '--gf-decoder-lr', type=float, default=None,
        help='[GF] 解冻 decoder 时的学习率。'
             '不指定则使用 --lr 的值。')
     
      ## dynamic EEG-motion token alignment (always enabled)
    parser.add_argument('--align-fore-tokens', type=int, default=1,
                        help='Number of extra EEG tokens before the synchronous token for each motion token')
    parser.add_argument('--align-back-tokens', type=int, default=1,
                        help='Number of extra EEG tokens after the synchronous token for each motion token')
    parser.add_argument('--align-score-mode', type=str, default='mlp',
                        choices=['mlp', 'cosine'],
                        help=(
                            'Training-time alpha computation. '
                            'mlp: softmax(MLP(mean_pool(candidates))); '
                            'cosine: softmax(cosine(candidate, GT_codebook_entry)/temp) '
                            '— requires GT motion tokens during training.'
                        ))
    parser.add_argument('--align-infer-mode', type=str, default='student',
                        choices=['student', 'ema'],
                        help=(
                            'How to obtain alpha at inference (no GT motion available). '
                            'student: use scorer MLP '
                            '(score_mode=mlp → same training MLP; '
                            'score_mode=cosine → separate student MLP trained by KL vs cosine). '
                            'ema: use EMA-buffered alpha distribution accumulated during training.'
                        ))
    parser.add_argument('--align-hidden-dim', type=int, default=None,
                        help='Hidden dim of the scorer/student MLP; None → clip_dim')
    parser.add_argument('--align-dropout', type=float, default=0.0,
                        help='Dropout inside the scorer/student MLP')
    parser.add_argument('--align-ema-momentum', type=float, default=0.99,
                        help='EMA momentum for the candidate-offset prior buffer (infer_mode=ema)')
    parser.add_argument('--align-cosine-temp', type=float, default=0.07,
                        help='Temperature for cosine scoring (score_mode=cosine)')
    parser.add_argument('--align-student-loss-weight', type=float, default=1.0,
                        help=(
                            'Weight for KL(cosine_teacher || student) distillation loss. '
                            'Only active when score_mode=cosine + infer_mode=student. '
                            'Other combinations have no extra alignment loss.'
                        ))
    parser.add_argument('--align-entropy-loss-weight', type=float, default=0.0,
                        help=(
                            'Weight for entropy loss on alpha, active for mlp modes '
                            '(score_mode=mlp, any infer_mode). '
                            'Positive value encourages sharper (peaked) alpha distributions, '
                            'providing explicit alignment supervision when no teacher is available.'
                        ))
    parser.add_argument('--align-teacher-mix', type=float, default=0.0,
                        help=(
                            'Teacher mixing ratio λ in [0, 1] for cosine+student mode. '
                            'alpha_for_trans = λ * cosine_teacher + (1-λ) * student. '
                            '0 = pure student (no train-test mismatch, recommended). '
                            '1 = pure teacher (old behaviour, has mismatch at inference). '
                            'Values in (0,1) provide a stable warm-start; decrease toward 0 over training.'
                        ))
    parser.add_argument('--resume-aligner', type=str, default=None,
                        help='Path to dynamic aligner checkpoint')
    parser.add_argument('--aligner-lr', type=float, default=None,
                        help='Learning rate for the dynamic aligner; None means --lr')

    # ============================================================
    # MoMask EEG generation options
    # Paste these lines into option_transformer.py inside get_args_parser().
    # ============================================================
    parser.add_argument('--momask-dataset-kind', type=str, default='fbm', choices=['fbm', 'tm'],
                        help='Dataset branch for MoMask EEG scripts: fbm uses dataset_TM_*; tm uses dataset_threadmill_*.')
    parser.add_argument('--momask-token-dir', type=str, default=None,
                        help='Directory for cached RVQ token npz files. If None, use a default path from --vq-name.')
    parser.add_argument('--momask-time-steps', type=int, default=18,
                        help='Number of iterative masked decoding steps for EEGMaskTransformer generation.')
    parser.add_argument('--momask-cond-scale', type=float, default=3.0,
                        help='Classifier-free guidance scale for EEGMaskTransformer generation.')
    parser.add_argument('--momask-res-cond-scale', type=float, default=2.0,
                        help='Classifier-free guidance scale for EEGResidualTransformer generation.')
    parser.add_argument('--momask-temperature', type=float, default=1.0,
                        help='Sampling temperature for MoMask-style generation.')
    parser.add_argument('--momask-topk', type=float, default=0.9,
                        help='Top-k filtering threshold used by MoMask generation.')
    parser.add_argument('--resume-base-trans', type=str, default=None,
                        help='Stage-1 EEGMaskTransformer checkpoint for residual training / full eval.')
    parser.add_argument('--resume-res-trans', type=str, default=None,
                        help='Stage-2 EEGResidualTransformer checkpoint for full eval.')
    parser.add_argument('--cond-drop-prob', type=float, default=0.1,
                        help='Classifier-free condition dropout probability for EEG-conditioned MoMask transformers.')
    # MoMask RVQ args, needed when loading RVQVAE opt from this parser
    parser.add_argument('--num-quantizers', type=int, default=4,
                        help='Number of residual quantizer layers in the frozen MoMask RVQVAE.')
    parser.add_argument('--shared-codebook', action='store_true',
                        help='Whether the frozen MoMask RVQVAE used shared codebook across RVQ layers.')
    parser.add_argument('--quantize-dropout-prob', type=float, default=0.2,
                        help='RVQ quantize dropout prob; must match RVQVAE config for model construction.')
    parser.add_argument('--quantize-dropout-cutoff-index', type=int, default=0,
                        help='RVQ quantize dropout cutoff; MoMask model.py may hard-code this to 0.')


    return parser.parse_args()