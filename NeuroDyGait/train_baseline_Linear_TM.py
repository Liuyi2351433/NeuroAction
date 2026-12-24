"""
Classical decoder baselines (LR / RR / UKF) on low-dimensional kinematics
(TM, FBM_8angle, FR, ...).

LR/Ridge default to whole-window regression: one complete EEG window predicts
one complete motion sequence. Every stored EEG sample is used unless the
optional --window_eeg_fs downsampling rate is supplied. --regression_mode frame
restores source-style per-frame regression. UKF takes/returns full windows but
retains within-window recursive filtering and ignores window-regression options.
Data loading and
evaluation are shared with train_baseline_TM.py (``prepare_lowdim_dataset``
and ``evaluate``), so the reported PCC / RMSE / R2 are computed by exactly the
same code as the deep baselines.

Example:
    python -m NeuroDyGait.train_baseline_Linear_TM --decode_type RR \
        --dataset TM --dataset_dir /content/TM/ --meta_dir /content/TM_meta/ \
        --train_subjects 07 --test_subjects 07 \
        --train_sessions 01 02 --test_sessions 03

Defaults for subject/session selection match train_baseline_TM.py (its default
is cross-subject). For the paper's last-session setting, explicitly supply the
same subject and session lists used by the deep baselines, as above.
Hyperparameters are fixed CLI settings; this script never selects them on test.
Optional low-frequency EEG control: --eeg_lowpass_hz 3 --eeg_fs 100.

Outputs (``<out_dir>/<dataset>/<decode_type>/<run_id>/``):
    <decode_type>_<dataset>_<time>.txt   run log
    <decode_type>_<dataset>.sav          pickled {decoder, featurizer, args}
    summary_<decode_type>_<dataset>.json config, metrics, timings
    pred_<decode_type>_<dataset>.npz     normalised predictions (--save_pred)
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


def main(cfg):
    from NeuroDyGait import train_baseline_TM as base

    cfg.model_type = cfg.decode_type   # read by base.evaluate
    init_evaluator(base, cfg)

    run_id = time.strftime('%Y%m%d-%H%M%S') + f"-{time.time_ns() % 1000000000:09d}"
    out_dir = os.path.join(cfg.out_dir, str(cfg.dataset), cfg.decode_type, run_id)
    os.makedirs(out_dir, exist_ok=True)
    tag = f"{cfg.decode_type}_{cfg.dataset}"
    log = RunLogger(os.path.join(out_dir, f"{tag}_{time.strftime('%m-%d-%H-%M-%S')}.txt"))
    log(f"Config: {vars(cfg)}")
    timings = {}

    # ------------------------------------------------------------------
    # Data (same pipeline as train_baseline_TM.py)
    # ------------------------------------------------------------------
    t0 = time.time()
    dataset_train, dataset_test = base.prepare_lowdim_dataset(
        data_dir=cfg.dataset_dir,
        meta_dir=cfg.meta_dir,
        train_subjects=cfg.train_subjects,
        test_subjects=cfg.test_subjects,
        train_sessions=cfg.train_sessions,
        test_sessions=cfg.test_sessions,
    )
    protocol = check_dataset_pair(dataset_train, dataset_test)
    log(f"Loaded split: {protocol}")
    sample = dataset_train[0]
    eeg_channels, eeg_time_steps = sample["EEG_X"].shape
    t_kin, motor_dim = sample["Y"].shape
    if cfg.motor_dim != motor_dim:
        log(f"[WARN] --motor_dim {cfg.motor_dim} does not match data ({motor_dim}); using {motor_dim}")
        cfg.motor_dim = motor_dim
    log(f"Train windows: {len(dataset_train)} | Test windows: {len(dataset_test)}")
    log(f"EEG [C={eeg_channels}, T={eeg_time_steps}] -> Y [T={t_kin}, D={motor_dim}]")

    loader_kwargs = dict(num_workers=cfg.num_workers, shuffle=False, drop_last=False)
    data_loader_train = torch.utils.data.DataLoader(dataset_train, batch_size=cfg.batch_size, **loader_kwargs)
    data_loader_test = torch.utils.data.DataLoader(dataset_test, batch_size=int(1.5 * cfg.batch_size), **loader_kwargs)

    # ------------------------------------------------------------------
    # Preprocess complete EEG windows or source-style lag features
    # ------------------------------------------------------------------
    featurizer = build_featurizer(cfg)
    frames_train, Y_train = collect_window_arrays(data_loader_train, featurizer, t_kin, fit_scaler=True, log_fn=log)
    X_train = featurizer.transform(frames_train)
    del frames_train
    timings["data_s"] = time.time() - t0
    log(f"Train features {X_train.shape} -> targets {Y_train.shape} ({timings['data_s']:.1f}s)")
    log("Fixed CLI hyperparameters; EEG and internal target scalers fit on training only")
    window_mode = cfg.decode_type in ("LR", "RR") and cfg.regression_mode == "window"
    protocol["training_mode"] = "window_regression" if window_mode else (
        "ukf_sequence_filter" if cfg.decode_type == "UKF" else "frame_regression")
    protocol["eeg_feature_shape"] = list(X_train.shape[1:])
    if window_mode:
        input_dim, output_dim = int(np.prod(X_train.shape[1:])), int(np.prod(Y_train.shape[1:]))
        protocol["regression_samples"] = len(X_train)
        protocol["regression_dimensions"] = [input_dim, output_dim]
        log(f"Whole-window regression: {len(X_train)} samples, {input_dim} inputs -> {output_dim} outputs; "
            f"{X_train.shape[1]} EEG samples/channel, {Y_train.shape[1]} motion frames; taps/lag are unused")
    else:
        log(f"{protocol['training_mode']}: EEG {eeg_time_steps} -> {X_train.shape[1]} frames/window; "
            f"lag={cfg.future_step}, taps={cfg.tap_size}, lowpass={cfg.eeg_lowpass_hz}")

    # ------------------------------------------------------------------
    # Train
    # ------------------------------------------------------------------
    t0 = time.time()
    decoder = define_model(cfg)
    decoder.fit_windows(X_train, Y_train)
    timings["train_s"] = time.time() - t0
    log(f"Trained {cfg.decode_type} in {timings['train_s']:.1f}s")
    del X_train, Y_train

    model_path = os.path.join(out_dir, f"{tag}.sav")
    with open(model_path, "wb") as f:
        pickle.dump({"decoder": decoder, "featurizer": featurizer, "args": vars(cfg),
                     "protocol": protocol, "t_kin": t_kin, "motor_dim": motor_dim}, f)
    log(f"Saved model to {model_path}")

    # ------------------------------------------------------------------
    # Evaluate (shared evaluate() from train_baseline_TM.py)
    # ------------------------------------------------------------------
    t0 = time.time()
    adapter = DecoderEvalAdapter(decoder, featurizer, keep_predictions=cfg.save_pred)
    results = base.evaluate(adapter, data_loader_test, metrics=["r2", "rmse", "pearsonr"])
    timings["eval_s"] = time.time() - t0
    for k, v in results.items():
        log(f"{k}: {v:.6f}")
    log(f"Evaluation took {timings['eval_s']:.1f}s")
    if hasattr(decoder, "monitor_stats"):
        log(f"UKF monitor: {decoder.monitor_stats()}")

    if cfg.save_pred:
        pred_path = os.path.join(out_dir, f"pred_{tag}.npz")
        np.savez_compressed(pred_path, pred=np.concatenate(adapter.pred_list), gt=np.concatenate(adapter.gt_list))
        log(f"Saved predictions to {pred_path}")

    summary = {"config": vars(cfg), "results": results, "timings": timings,
               "protocol": protocol,
               "source": "https://github.com/shonaka/EEG-neural-decoding",
               "evaluation": "train_baseline_TM.evaluate; original target units",
               "prediction_space": "dataset-normalized Y"}
    if hasattr(decoder, "monitor_stats"):
        summary["ukf_monitor"] = decoder.monitor_stats()
    with open(os.path.join(out_dir, f"summary_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    log(f"Done. Results in {out_dir}")


def get_args(argv=None):
    parser = argparse.ArgumentParser("Classical decoder baselines (low-dimensional kinematics)")

    # Paths / dataset (same meaning as train_baseline_TM.py)
    parser.add_argument("--out_dir", default="/content/results/")
    parser.add_argument("--dataset_dir", default="/content/TM/",
                        help="Low-dimensional data root, e.g. /content/TM/ or /content/FBM_8angle/")
    parser.add_argument("--meta_dir", default="/content/TM_meta/", help="Directory with Y mean/std")
    parser.add_argument("--dataset", default="TM", help="Dataset name (logging / output folder)")
    parser.add_argument("--train_subjects", nargs="+", default=["01", "02"])
    parser.add_argument("--test_subjects", nargs="+", default=["03"])
    parser.add_argument("--train_sessions", nargs="+", default=None, help="None = all sessions")
    parser.add_argument("--test_sessions", nargs="+", default=None, help="None = all sessions")
    parser.add_argument("--motor_dim", default=6, type=int, help="Kinematics dimension (auto-corrected from data)")
    parser.add_argument("--batch_size", default=256, type=int, help="Loading / evaluation batch size")
    parser.add_argument("--num_workers", default=0, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--device", default="auto", help="Evaluation: auto, cpu or cuda[:i]")
    parser.add_argument("--save_pred", action="store_true", help="Save normalised test predictions (.npz)")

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
    parser.add_argument("--motion_fps", default=20.0, type=float,
                        help="Stored motion sampling rate; used for physical-time EEG alignment")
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
    parser.add_argument("--ukf_chunk", default=32, type=int, help="Windows filtered in parallel")
    parser.add_argument("--ukf_jitter", default=1e-8, type=float, help="UKF covariance numerical regularization")

    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.num_workers < 0 or args.ukf_chunk < 1:
        parser.error("batch_size/ukf_chunk must be positive; num_workers must be nonnegative")
    return args


if __name__ == "__main__":
    main(get_args())
