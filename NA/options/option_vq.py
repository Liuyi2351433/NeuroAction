# Parse command-line options for motion VQ-VAE training and evaluation.
# Adapted for NeuroAction from T2M-GPT by Jianrong Zhang et al. (CVPR 2023).
# https://github.com/Mael-zys/T2M-GPT/blob/main/options/option_vq.py
# T2M-GPT is licensed under Apache-2.0. See the repository root LICENSE.
# NeuroAction adds TM/FR data paths and motion dimensions, plus subject and session filters for evaluation.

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
     
    return parser.parse_args()