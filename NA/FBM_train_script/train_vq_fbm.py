# Train the FBM VQ-VAE to encode and reconstruct full-body motion windows.
# Parts of the VQ training loop are adapted from T2M-GPT for FBM.
# https://github.com/Mael-zys/T2M-GPT/blob/b1446f1239f0fce579f922b5b10dd1b1103669cc/train_vq.py
# See the repository root LICENSE for Apache-2.0 terms.

import json
import os
import warnings

import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

if not __package__:
    import _bootstrap_na_path  # noqa: F401

from NA.dataset.FBM_datasets import dataset_TM_eval, dataset_VQ_FBM
from NA.models import vqvae
from NA.models.evaluator_wrapper import EvaluatorModelWrapper
from NA.options import option_vq
from NA.options.get_eval_option import get_opt
from NA.utils import eval_trans, losses, utils_model

warnings.filterwarnings('ignore')

def update_lr_warm_up(optimizer, nb_iter, warm_up_iter, lr):
    current_lr = lr * (nb_iter + 1) / (warm_up_iter + 1)
    for param_group in optimizer.param_groups:
        param_group["lr"] = current_lr
    return optimizer, current_lr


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
        min_lr = getattr(args, 'min_lr', 1e-6)
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.total_iter, eta_min=min_lr
        )
    if t == 'none':
        return None
    raise ValueError(f"Unknown lr_scheduler_type: {t}")

##### ---- Exp dirs ---- #####
args = option_vq.get_args_parser()
torch.manual_seed(args.seed)

args.out_dir = os.path.join(args.out_dir, f'{args.exp_name}')
os.makedirs(args.out_dir, exist_ok = True)

##### ---- Logger ---- #####
logger = utils_model.get_logger(args.out_dir)
writer = SummaryWriter(args.out_dir)
logger.info(json.dumps(vars(args), indent=4, sort_keys=True))


args.nb_joints = 22

logger.info(f'Training on {args.dataname}, motions are with {args.nb_joints} joints')

##### ---- Dataloader ---- #####
train_loader = dataset_VQ_FBM.DATALoader(args.dataname,
                                        args.batch_size,
                                        num_workers=args.num_workers if hasattr(args, 'num_workers') else 8,
                                        window_size=args.window_size,
                                        unit_length=2**args.down_t)

train_loader_iter = dataset_VQ_FBM.cycle(train_loader)

# Use the configured subjects and sessions for validation.
logger.info(f"Validation set configuration:")
logger.info(f"  Subjects: {args.eval_subjects if args.eval_subjects else 'All available'}")
logger.info(f"  Sessions: {args.eval_sessions if args.eval_sessions else 'All available'}")

val_loader = dataset_TM_eval.DATALoader(args.dataname,
                                       batch_size=32,
                                       num_workers=4,
                                       window_size=args.window_size,
                                       unit_length=2**args.down_t,
                                       subjects=args.eval_subjects,
                                       sessions=args.eval_sessions)

# Evaluator wrapper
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
                       args.dilation_growth_rate,
                       args.vq_act,
                       args.vq_norm)


if args.resume_pth : 
    logger.info('loading checkpoint from {}'.format(args.resume_pth))
    ckpt = torch.load(args.resume_pth, map_location='cpu')
    net.load_state_dict(ckpt['net'], strict=True)
net.train()
net.cuda()

##### ---- Optimizer & Scheduler ---- #####
optimizer = optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=args.weight_decay)
scheduler = build_scheduler(args, optimizer)
logger.info(f"LR scheduler: {getattr(args, 'lr_scheduler_type', 'multistep')}")
  

Loss = losses.ReConsLoss(args.recons_loss, args.nb_joints)

##### ------ warm-up ------- #####
avg_recons, avg_perplexity, avg_commit = 0., 0., 0.

for nb_iter in range(1, args.warm_up_iter):
    
    optimizer, current_lr = update_lr_warm_up(optimizer, nb_iter, args.warm_up_iter, args.lr)
    
    gt_motion = next(train_loader_iter)
    gt_motion = gt_motion.cuda().float() # (bs, window_size, 263) - FBM vec format

    pred_motion, loss_commit, perplexity = net(gt_motion)
    loss_motion = Loss(pred_motion, gt_motion)
    loss_vel = Loss.forward_vel(pred_motion, gt_motion)
    
    loss = loss_motion + args.commit * loss_commit + args.loss_vel * loss_vel
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    # Set the learning rate manually during warm-up without calling scheduler.step().

    avg_recons += loss_motion.item()
    avg_perplexity += perplexity.item()
    avg_commit += loss_commit.item()
    
    if nb_iter % args.print_iter ==  0 :
        avg_recons /= args.print_iter
        avg_perplexity /= args.print_iter
        avg_commit /= args.print_iter
        
        logger.info(f"Warmup. Iter {nb_iter} :  lr {current_lr:.5f} \t Commit. {avg_commit:.5f} \t PPL. {avg_perplexity:.2f} \t Recons.  {avg_recons:.5f}")
        
        avg_recons, avg_perplexity, avg_commit = 0., 0., 0.

##### ---- Training ---- #####
avg_recons, avg_perplexity, avg_commit = 0., 0., 0.
best_fid  = 1000
best_pcc  = 0.0
best_rmse = float('inf')
best_r2   = -float('inf')
best_iter = 0

# Evaluate after warm-up and before the main training loop.
best_fid, best_pcc, best_rmse, best_r2, best_iter, writer, logger = eval_trans.evaluation_vqvae(
    args.out_dir, val_loader, net, logger, writer, 0,
    best_fid=best_fid, best_iter=best_iter, eval_wrapper=eval_wrapper,
    best_pcc=best_pcc, best_rmse=best_rmse, best_r2=best_r2,
)

for nb_iter in range(1, args.total_iter + 1):
    
    gt_motion = next(train_loader_iter)
    gt_motion = gt_motion.cuda().float() # (bs, window_size, 263) - FBM vec format
    
    pred_motion, loss_commit, perplexity = net(gt_motion)
    loss_motion = Loss(pred_motion, gt_motion)
    loss_vel = Loss.forward_vel(pred_motion, gt_motion)
    
    loss = loss_motion + args.commit * loss_commit + args.loss_vel * loss_vel
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if scheduler is not None:
        scheduler.step()
    
    avg_recons += loss_motion.item()
    avg_perplexity += perplexity.item()
    avg_commit += loss_commit.item()
    
    if nb_iter % args.print_iter ==  0 :
        avg_recons /= args.print_iter
        avg_perplexity /= args.print_iter
        avg_commit /= args.print_iter
        
        writer.add_scalar('./Train/L1', avg_recons, nb_iter)
        writer.add_scalar('./Train/PPL', avg_perplexity, nb_iter)
        writer.add_scalar('./Train/Commit', avg_commit, nb_iter)
        
        logger.info(f"Train. Iter {nb_iter} : \t Commit. {avg_commit:.5f} \t PPL. {avg_perplexity:.2f} \t Recons.  {avg_recons:.5f}")
        
        avg_recons, avg_perplexity, avg_commit = 0., 0., 0.

    # Evaluate the model.
    if hasattr(args, 'eval_iter') and args.eval_iter > 0 and nb_iter % args.eval_iter == 0:
        best_fid, best_pcc, best_rmse, best_r2, best_iter, writer, logger = eval_trans.evaluation_vqvae(
            args.out_dir, val_loader, net, logger, writer, nb_iter,
            best_fid, best_iter, eval_wrapper=eval_wrapper,
            best_pcc=best_pcc, best_rmse=best_rmse, best_r2=best_r2,
        )

        