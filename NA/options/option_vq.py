# Parse command-line options for motion VQ-VAE training and evaluation.
# Adapted for NeuroAction from T2M-GPT by Jianrong Zhang et al. (CVPR 2023).
# https://github.com/Mael-zys/T2M-GPT/blob/main/options/option_vq.py
# T2M-GPT is licensed under Apache-2.0. See the repository root LICENSE.
# NeuroAction adds dataset paths, kinematic dimensions and split settings for motion training.

import argparse

def get_args_parser():
    parser = argparse.ArgumentParser(description='Optimal Transport AutoEncoder training for AIST',
                                     add_help=True,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    ## dataloader  
    parser.add_argument('--dataname', type=str, default='T2M', help='dataset directory')
    parser.add_argument('--data-dir', type=str, default=None,
                        help='Optional low-dimensional motion data directory. If omitted, scripts choose by --dataname.')
    parser.add_argument('--meta-dir', type=str, default=None,
                        help='Optional directory containing mean.npy/std.npy. If omitted, scripts choose by --dataname.')
    parser.add_argument('--batch-size', default=128, type=int, help='batch size')
    parser.add_argument('--eval-batch-size', default=None, type=int, help='evaluation batch size; defaults to --batch-size')
    parser.add_argument('--window-size', type=int, default=80, help='training motion length')
    parser.add_argument('--num-workers', type=int, default=8, help='DataLoader worker processes')
    
    # Training subjects and sessions.
    # Stage 1 uses the split in dataset_VQ_FBM.py or train_threadmill_vq.py.
    parser.add_argument('--train-subjects', type=str, nargs='+', default=None,
                       help='List of subject IDs for training. If None, all available subjects will be used.')
    parser.add_argument('--train-sessions', type=str, nargs='+', default=None,
                       help='List of session IDs for training. If None, all available sessions for selected subjects will be used.')

    # Validation subjects and sessions.
    parser.add_argument('--eval-subjects', type=str, nargs='+', default=None, 
                       help='List of subject IDs for evaluation (e.g., 02 03 or S1 S3). If None, all available subjects will be used.')
    parser.add_argument('--eval-sessions', type=str, nargs='+', default=None, 
                       help='List of session IDs for evaluation (e.g., 01 11 or dance1 walk2). If None, all available sessions for selected subjects will be used.')

    ## optimization
    parser.add_argument('--total-iter', default=200000, type=int, help='number of total iterations to run')
    parser.add_argument('--warm-up-iter', default=1000, type=int, help='number of total iterations for warmup')
    parser.add_argument('--lr', default=2e-4, type=float, help='max learning rate')
    parser.add_argument('--lr-scheduler', default=[50000, 400000], nargs="+", type=int, help="learning rate schedule (iterations)")
    parser.add_argument('--gamma', default=0.05, type=float, help="learning rate decay")

    parser.add_argument('--weight-decay', default=0.0, type=float, help='weight decay')
    parser.add_argument("--commit", type=float, default=0.02, help="hyper-parameter for the commitment loss")
    parser.add_argument('--loss-vel', type=float, default=0.1, help='hyper-parameter for the velocity loss')
    parser.add_argument('--recons-loss', type=str, default='l2', help='reconstruction loss')
    
    ## vqvae arch
    parser.add_argument("--code-dim", type=int, default=512, help="embedding dimension")
    parser.add_argument("--nb-code", type=int, default=512, help="nb of embedding")
    parser.add_argument("--mu", type=float, default=0.99, help="exponential moving average to update the codebook")
    parser.add_argument("--down-t", type=int, default=2, help="downsampling rate")
    parser.add_argument("--stride-t", type=int, default=2, help="stride size")
    parser.add_argument("--width", type=int, default=512, help="width of the network")
    parser.add_argument("--depth", type=int, default=3, help="depth of the network")
    parser.add_argument("--dilation-growth-rate", type=int, default=3, help="dilation growth rate")
    parser.add_argument("--output-emb-width", type=int, default=512, help="output embedding width")
    parser.add_argument('--vq-act', type=str, default='relu', choices = ['relu', 'silu', 'gelu'], help='dataset directory')
    parser.add_argument('--vq-norm', type=str, default=None, help='dataset directory')
    parser.add_argument('--ae', action='store_true',
                        help='Train MoLingo as a deterministic autoencoder instead of a variational autoencoder')
    
    ## quantizer
    parser.add_argument("--quantizer", type=str, default='ema_reset', choices = ['ema', 'orig', 'ema_reset', 'reset'], help="eps for optimal transport")
    parser.add_argument('--beta', type=float, default=1.0, help='commitment loss in standard VQ')

    ## kinematics
    parser.add_argument("--kin-dim", type=int, default=6,
                        help="kinematics feature dimension for VQVAE_NEW (e.g. 6 for TM joint angles, 263 for HumanML3D)")

    ## lr scheduler
    parser.add_argument('--lr-scheduler-type', type=str, default='multistep',
                        choices=['multistep', 'cosine', 'none'],
                        help='LR scheduler type; "multistep" uses --lr-scheduler milestones, '
                             '"cosine" uses CosineAnnealingLR with --min-lr')
    parser.add_argument('--min-lr', type=float, default=1e-6,
                        help='minimum learning rate for cosine annealing scheduler')

    ## resume
    parser.add_argument("--resume-pth", type=str, default=None, help='resume pth for VQ')
    parser.add_argument("--resume-gpt", type=str, default=None, help='resume pth for GPT')
    
    
    ## output directory 
    parser.add_argument('--out-dir', type=str, default='output_vqfinal/', help='output directory')
    parser.add_argument('--results-dir', type=str, default='visual_results/', help='output directory')
    parser.add_argument('--visual-name', type=str, default='baseline', help='output directory')
    parser.add_argument('--exp-name', type=str, default='exp_debug', help='name of the experiment, will create a file inside out-dir')
    ## other
    parser.add_argument('--print-iter', default=200, type=int, help='print frequency')
    parser.add_argument('--eval-iter', default=1000, type=int, help='evaluation frequency')
    parser.add_argument('--seed', default=123, type=int, help='seed for initializing training.')
    
    parser.add_argument('--vis-gt', action='store_true', help='whether visualize GT motions')
    parser.add_argument('--nb-vis', default=20, type=int, help='nb of visualizations')
     
    # ============================================================
    # MoMask Residual VQ options
    # ============================================================
    parser.add_argument(
        "--num-quantizers",
        type=int,
        default=4,
        help=(
            "Number of residual quantizer layers for MoMask RVQ-VAE. "
            "Each layer uses the same --nb-code and --code-dim. "
            "For FBM, 4 or 6 is recommended. "
            "For TM/FR low-dimensional kinematics, 2 or 4 is recommended."
        )
    )

    parser.add_argument(
        "--shared-codebook",
        action="store_true",
        help=(
            "Share one codebook across all residual quantizer layers. "
            "Default False means each RVQ layer has an independent codebook."
        )
    )

    parser.add_argument(
        "--quantize-dropout-prob",
        type=float,
        default=0.2,
        help=(
            "Probability of applying RVQ quantizer-layer dropout during training. "
            "When triggered, later residual quantizer layers are dropped, forcing early layers "
            "to learn stronger coarse representations."
        )
    )

    parser.add_argument(
        "--quantize-dropout-cutoff-index",
        type=int,
        default=0,
        help=(
            "Minimum quantizer index before layer dropout can start. "
            "Default 0 means the first quantizer is always kept and later layers may be dropped."
        )
    )
    return parser.parse_args()