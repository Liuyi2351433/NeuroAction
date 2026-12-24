"""
Classical decoder baselines (LR / RR / UKF) on FBM full-body motion (263-dim
HumanML3D features).

LR/Ridge default to whole-window regression: flatten all EEG samples in the
2-s window, then predict every motion frame in one multi-output regression.
EEG stays at its stored sampling rate unless --window_eeg_fs is specified.
--regression_mode frame restores the source-style lagged per-frame regression.
UKF consumes/returns full windows but filters recursively at the motion rate;
the two window-regression options do not change UKF. Data loading
(``prepare_FBM_dataset``) and evaluation (``evaluate``: end-effector R2 / PCC /
RMSE / MSE / MAE, ADE / FDE / MAE_rot, FID, motion quality metrics) are shared
with train_baseline.py. Run from the repository root so that the FID evaluator
at ./checkpoints/t2m/Comp_v6_KLD01/opt.txt is found.

Example:
    python -m NeuroDyGait.train_baseline_Linear --decode_type UKF \
        --dataset FBM --dataset_dir /content/FBM/ \
        --train_subjects 10 --test_subjects 10 \
        --train_sessions 01 02 03 04 05 06 07 08 09 --test_sessions 11

The existing loader uses /content/FBM_meta/{mean,std}.npy; these must be the
same metadata used by the deep baselines. Subject/session defaults also match
train_baseline.py. Hyperparameters are fixed CLI settings, never selected on
test. Optional low-frequency EEG: --eeg_lowpass_hz 3 --eeg_fs 100.

Outputs (``<out_dir>/<dataset>/<decode_type>/<run_id>/``):
    <decode_type>_<dataset>_<time>.txt   run log
    <decode_type>_<dataset>.sav          pickled {decoder, featurizer, args}
    summary_<decode_type>_<dataset>.json config, metrics, timings
    pred_<decode_type>_<dataset>.npz     normalised predictions (--save_pred)
    visualizations/                      GT / prediction skeleton of sample 0
"""

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from NeuroDyGait.models.linear_kalman_decoders import (
    REGRESSION_MODES,
    SUPPORTED_DECODERS,
    DecoderEvalAdapter,
    build_featurizer,
    check_dataset_pair,
    collect_window_arrays,
    define_model,
    init_evaluator,
)


class RunLogger:
    """Print to stdout and append to a log file."""

    def __init__(self, path):
        self.path = path

    def __call__(self, msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def main(args):
    from NeuroDyGait import train_baseline as base

    args.model_type = args.decode_type   # read by base.evaluate
    init_evaluator(base, args)

    run_id = time.strftime('%Y%m%d-%H%M%S') + f"-{time.time_ns() % 1000000000:09d}"
    out_dir = os.path.join(args.out_dir, args.dataset, args.decode_type, run_id)
    os.makedirs(out_dir, exist_ok=True)
    tag = f"{args.decode_type}_{args.dataset}"
    log = RunLogger(os.path.join(out_dir, f"{tag}_{time.strftime('%m-%d-%H-%M-%S')}.txt"))
    log(f"Config: {vars(args)}")
    timings = {}

    # ------------------------------------------------------------------
    # Data (same pipeline as train_baseline.py)
    # ------------------------------------------------------------------
    t0 = time.time()
    dataset_train, dataset_test = base.prepare_FBM_dataset(
        args.dataset_dir,
        train_subjects=args.train_subjects,
        test_subjects=args.test_subjects,
        train_sessions=args.train_sessions,
        test_sessions=args.test_sessions,
    )
    protocol = check_dataset_pair(dataset_train, dataset_test)
    log(f"Loaded split: {protocol}")
    sample = dataset_train[0]
    eeg_channels, eeg_time_steps = sample["EEG_X"].shape
    t_kin, motor_dim = sample["Y"].shape
    log(f"Train windows: {len(dataset_train)} | Test windows: {len(dataset_test)}")
    log(f"EEG [C={eeg_channels}, T={eeg_time_steps}] -> Y [T={t_kin}, D={motor_dim}]")
    if motor_dim != 263:
        raise ValueError(f"This FBM evaluator needs 263-dim vec targets; received {motor_dim}")

    loader_kwargs = dict(num_workers=args.num_workers, shuffle=False, drop_last=False)
    data_loader_train = torch.utils.data.DataLoader(dataset_train, batch_size=args.batch_size, **loader_kwargs)
    data_loader_test = torch.utils.data.DataLoader(dataset_test, batch_size=int(1.5 * args.batch_size), **loader_kwargs)

    # ------------------------------------------------------------------
    # Preprocess complete EEG windows or source-style lag features
    # ------------------------------------------------------------------
    featurizer = build_featurizer(args)
    frames_train, Y_train = collect_window_arrays(data_loader_train, featurizer, t_kin, fit_scaler=True, log_fn=log)
    X_train = featurizer.transform(frames_train)
    del frames_train
    timings["data_s"] = time.time() - t0
    log(f"Train features {X_train.shape} -> targets {Y_train.shape} ({timings['data_s']:.1f}s)")
    log("Fixed CLI hyperparameters; EEG and internal target scalers fit on training only")
    window_mode = args.decode_type in ("LR", "RR") and args.regression_mode == "window"
    protocol["training_mode"] = "window_regression" if window_mode else (
        "ukf_sequence_filter" if args.decode_type == "UKF" else "frame_regression")
    protocol["eeg_feature_shape"] = list(X_train.shape[1:])
    if window_mode:
        input_dim, output_dim = int(np.prod(X_train.shape[1:])), int(np.prod(Y_train.shape[1:]))
        protocol["regression_samples"] = len(X_train)
        protocol["regression_dimensions"] = [input_dim, output_dim]
        log(f"Whole-window regression: {len(X_train)} samples, {input_dim} inputs -> {output_dim} outputs; "
            f"{X_train.shape[1]} EEG samples/channel, {Y_train.shape[1]} motion frames; taps/lag are unused")
    else:
        log(f"{protocol['training_mode']}: EEG {eeg_time_steps} -> {X_train.shape[1]} frames/window; "
            f"lag={args.future_step}, taps={args.tap_size}, lowpass={args.eeg_lowpass_hz}")

    # ------------------------------------------------------------------
    # Train
    # ------------------------------------------------------------------
    t0 = time.time()
    decoder = define_model(args)
    decoder.fit_windows(X_train, Y_train)
    timings["train_s"] = time.time() - t0
    log(f"Trained {args.decode_type} in {timings['train_s']:.1f}s")
    del X_train, Y_train

    model_path = os.path.join(out_dir, f"{tag}.sav")
    with open(model_path, "wb") as f:
        pickle.dump({"decoder": decoder, "featurizer": featurizer, "args": vars(args),
                     "protocol": protocol, "t_kin": t_kin, "motor_dim": motor_dim}, f)
    log(f"Saved model to {model_path}")

    # ------------------------------------------------------------------
    # Evaluate (shared evaluate() from train_baseline.py)
    # ------------------------------------------------------------------
    t0 = time.time()
    adapter = DecoderEvalAdapter(decoder, featurizer, keep_predictions=args.save_pred)
    metrics = ["r2", "rmse", "pearsonr"] + ([] if args.skip_fid else ["fid"])
    results = base.evaluate(adapter, data_loader_test, metrics,
                            out_dir=out_dir, epoch=0)
    timings["eval_s"] = time.time() - t0
    for k, v in results.items():
        log(f"{k}: {v:.6f}" if isinstance(v, (int, float)) else f"{k}: {v}")
    log(f"Evaluation took {timings['eval_s']:.1f}s")
    if not args.skip_fid and "test/fid" not in results:
        log("[WARN] FID missing: check ./checkpoints/t2m/Comp_v6_KLD01/opt.txt relative to the working directory")
    if hasattr(decoder, "monitor_stats"):
        log(f"UKF monitor: {decoder.monitor_stats()}")

    if args.save_pred:
        pred_path = os.path.join(out_dir, f"pred_{tag}.npz")
        np.savez_compressed(pred_path, pred=np.concatenate(adapter.pred_list), gt=np.concatenate(adapter.gt_list))
        log(f"Saved predictions to {pred_path}")

    summary = {
        "config": vars(args),
        "results": {k: float(v) for k, v in results.items() if isinstance(v, (int, float, np.floating))},
        "timings": timings,
        "protocol": protocol,
        "source": "https://github.com/shonaka/EEG-neural-decoding",
        "evaluation": "train_baseline.evaluate; normalized end-effector dimensions",
        "prediction_space": "dataset-normalized Y",
    }
    if hasattr(decoder, "monitor_stats"):
        summary["ukf_monitor"] = decoder.monitor_stats()
    with open(os.path.join(out_dir, f"summary_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    log(f"Done. Results in {out_dir}")


def get_args(argv=None):
    parser = argparse.ArgumentParser("Classical decoder baselines (FBM 263-dim)")

    # Paths / dataset (same meaning as train_baseline.py)
    parser.add_argument("--out_dir", default="/content/results/")
    parser.add_argument("--dataset_dir", default="/content/FBM/")
    parser.add_argument("--dataset", default="FBM", help="Dataset name (logging / output folder)")
    parser.add_argument("--train_subjects", type=str, nargs="+", default=["10"])
    parser.add_argument("--test_subjects", type=str, nargs="+", default=["10"])
    parser.add_argument("--train_sessions", type=str, nargs="+",
                        default=["01", "02", "03", "04", "05", "06", "07", "08", "09"])
    parser.add_argument("--test_sessions", type=str, nargs="+", default=["11"])
    parser.add_argument("--motion_fps", type=float, default=20.0,
                        help="Stored motion rate for EEG time alignment and motion metrics")
    parser.add_argument("--batch_size", default=256, type=int, help="Loading / evaluation batch size")
    parser.add_argument("--num_workers", default=0, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--device", default="auto", help="Evaluation: auto, cpu or cuda[:i]")
    parser.add_argument("--save_pred", action="store_true", help="Save normalised test predictions (.npz)")
    parser.add_argument("--skip_fid", action="store_true", help="Skip FID (enabled by default, needs existing T2M checkpoint)")

    # EEG-neural-decoding preprocessing
    parser.add_argument("--decode_type", default="LR", choices=SUPPORTED_DECODERS)
    parser.add_argument("--regression_mode", default="window", choices=REGRESSION_MODES,
                        help="LR/Ridge: whole-window sequence regression (default), or per-frame regression; UKF stays recursive")
    parser.add_argument("--window_eeg_fs", default=None, type=float,
                        help="Optional EEG downsampling rate for LR/Ridge window mode; default keeps every stored EEG sample")
    parser.add_argument("--tap_size", default=4, type=int, help="EEG taps for frame regression/UKF; unused in window regression")
    parser.add_argument("--future_step", default=1, type=int, help="EEG lag for frame regression/UKF; unused in window regression")
    parser.add_argument("--standardize", default=1, type=int, choices=[0, 1], help="StandardScaler on EEG")
    parser.add_argument("--eeg_fs", default=100.0, type=float, help="Sampling rate of stored EEG")
    parser.add_argument("--eeg_lowpass_hz", default=None, type=float,
                        help="Optional extra EEG low-pass, e.g. 3 Hz; default keeps supplied preprocessing")

    # Linear decoders
    parser.add_argument("--rr_alpha", default=1.0, type=float, help="Ridge L2 strength")

    # UKF
    parser.add_argument("--kalman_order", default=1, type=int, choices=[1], help="Source default first-order UKF")
    parser.add_argument("--kalman_lambda_F", default=1.0, type=float, help="Ridge term for F")
    parser.add_argument("--kalman_lambda_B", default=5.0, type=float, help="Ridge term for B")
    parser.add_argument("--ukf_kappa", default=1.0, type=float)
    parser.add_argument("--ukf_decomp_type", default="cholesky", choices=["cholesky", "sqrtm"])
    parser.add_argument("--ukf_device", default="auto", help="'auto', 'cpu' or 'cuda[:i]'")
    parser.add_argument("--ukf_chunk", default=8, type=int, help="Windows filtered in parallel")
    parser.add_argument("--ukf_jitter", default=1e-8, type=float, help="UKF covariance numerical regularization")

    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.num_workers < 0 or args.ukf_chunk < 1:
        parser.error("batch_size/ukf_chunk must be positive; num_workers must be nonnegative")
    return args


if __name__ == "__main__":
    main(get_args())
