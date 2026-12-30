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
    parser.add_argument("--clip-dim", type=int, default=512, help="EEG encoder output dimension.")
    parser.add_argument("--num-layers", type=int, default=8, help="nb of transformer layers")
    parser.add_argument("--n-head-gpt", type=int, default=8, help="nb of heads")
    parser.add_argument("--ff-rate", type=int, default=4, help="feedforward size")
    parser.add_argument("--drop-out-rate", type=float, default=0.5, help="dropout ratio in the pos encoding")
    
    ## eeg encoder arch (Conformer - multi-token output)
    parser.add_argument("--eeg-channels", type=int, default=None, help="Number of EEG channels. Automatically inferred if unspecified.")
    parser.add_argument("--eeg-token-num", type=int, default=10,
                        help="Number of EEG tokens produced by the Conformer encoder.")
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
    parser.add_argument("--resume-trans", type=str, default=None, help='resume gpt pth')
    parser.add_argument("--resume-eeg-encoder", type=str, default=None, help='resume EEG encoder checkpoint')
    parser.add_argument("--freeze-eeg-encoder", action='store_true', help='freeze EEG encoder parameters (no gradients)')
    parser.add_argument("--eeg-encoder-lr", type=float, default=None, help='learning rate for EEG encoder (if None, use --lr)')
    
    
    ## output directory 
    parser.add_argument('--out-dir', type=str, default='/content/output_GPT_Final/', help='output directory')
    parser.add_argument('--exp-name', type=str, default='exp_debug', help='name of the experiment, will create a file inside out-dir')
    parser.add_argument('--vq-name', type=str, default='exp_debug', help='Directory name for cached motion tokens in NPZ format.')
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

    ## kinematics dimension (for VQVAE_NEW used in threadmill)
    parser.add_argument("--kin-dim", type=int, default=263,
                        help="kinematics feature dimension for VQVAE_NEW "
                             "(e.g. 6 for Treadmill joint angles)")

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
        help='Initial Gumbel-Softmax temperature for GF training.')
    parser.add_argument(
        '--gf-tau-end', type=float, default=0.1,
        help='Target temperature for exponential annealing in GF training.')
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

    return parser.parse_args()