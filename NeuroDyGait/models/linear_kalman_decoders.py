# Classical decoders adapted from Sho Nakagome et al., https://github.com/shonaka/EEG-neural-decoding

"""
Classical (non-deep) EEG -> kinematics decoders used as baselines.

Ported from EEG-neural-decoding (``models/linear_decoders.py`` and
``models/kalman_decoders.py``) and adapted to the windowed NeuroAction data
pipeline (EEG window ``[C, T_eeg]`` -> kinematics ``[T_kin, D]``):

    LinearRegression       ordinary least squares (whole-window or frame mode)
    RidgeRegression        L2-regularised linear regression (``rr_alpha``)
    UnscentedKalmanFilter  UKF of Li et al. (2009), PLoS ONE 4(7): e6243

Source: https://github.com/shonaka/EEG-neural-decoding
Files: models/linear_decoders.py, models/kalman_decoders.py,
       utils/preprocess.py, trainer/train_and_eval.py.
Reference: Nakagome et al., Scientific Reports 10, 4372 (2020),
doi:10.1038/s41598-020-60932-4. UKF equations follow Li et al. (2009),
doi:10.1371/journal.pone.0006243. Adapted from the user's supplied snapshot.

The original first-order F/Q/B/R estimators and sigma weights are retained.
Necessary adaptations (this is not a bit-for-bit historical reproduction):

* LR/Ridge support whole-window multi-output regression. In window mode a
  complete EEG window is one training sample, mapped to a flattened motion
  sequence; scripts default to this mode. The source-style frame mode remains
  available explicitly. UKF retains its within-window recursive state model.
* Every data window is treated as an independent short sequence. State
  transitions are only paired inside a window (never across window borders),
  and the filter is restarted for every test window from the training mean
  state, with covariance Q. The source process() prepends a supplied first
  state to its predictions; its main.py supplies a test label. Here every
  prediction, including the first, is computed without test labels.
* The training-only target scaler is inverted before returning predictions,
  preserving the dataset's Y normalization and the existing metric units.
* The observation and output at index t are paired consistently. future_step
  controls EEG feature lag only; it does not shift the UKF output a second time.
* Symmetric covariances, diagonal regularization and linear solves handle
  redundant CAR channels and constant motion coordinates without inverses.
* The UKF update is vectorised over windows and sigma points (torch, CPU or
  GPU). The math is the same as the original per-sigma-point loops.
* The UKF only supports ``kalman_order == 1`` (the default of the original
  config); the original augmentation is dimensionally inconsistent for n > 1.

Downsampling is offline (zero-phase filtering), like the supplied preprocessing;
the lag features alone do not imply a strictly causal online evaluation.

Shared helpers:

    EEGTapFeaturizer       whole-window or lagged-frame EEG preprocessing
    DecoderEvalAdapter     nn.Module wrapper exposing the ``(loss, pred)``
                           eval-mode interface expected by ``evaluate()`` in
                           train_baseline.py / train_baseline_TM.py
    define_model           factory mirroring EEG-neural-decoding's trainer
    collect_window_arrays  dataset -> (EEG frames, Y) numpy arrays
MIT License (upstream portions)
Copyright (c) 2019 Sho Nakagome

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import math
import os
import time
from contextlib import nullcontext
from fractions import Fraction

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import signal
from sklearn import linear_model
from sklearn.preprocessing import StandardScaler


SUPPORTED_DECODERS = ("LR", "RR", "UKF")
REGRESSION_MODES = ("window", "frame")


# =====================================================================
# Feature construction
# =====================================================================
class EEGTapFeaturizer:
    """Prepare complete EEG windows or lagged features for classical decoders.

    input_mode='window': keep every EEG sample (or optionally resample to
    window_eeg_fs), standardize channels, and return [N,T_eeg,C]. There is no
    tap embedding or within-window target lag in this mode.

    input_mode='tap' mirrors EEG-neural-decoding's ``preprocess_wrapper``:
      1. downsample EEG to the kinematics rate (``scipy.signal.decimate``),
      2. standardise each EEG channel with a train-fitted ``StandardScaler``,
      3. tap embedding (``chunking``): the feature of kinematics frame ``t`` is
         EEG frames ``[t - future_step - tap_size + 1, ..., t - future_step]``
         flattened time-major into ``tap_size * C`` values.

    Frames before the window start are filled by repeating the first frame, so
    every one of the ``T_kin`` frames gets a prediction.
    """

    def __init__(self, tap_size=4, future_step=1, standardize=True,
                 eeg_fs=100.0, lowpass_hz=None, motion_fps=None,
                 input_mode="tap", window_eeg_fs=None):
        if tap_size < 1:
            raise ValueError(f"tap_size must be >= 1, got {tap_size}")
        if future_step < 0:
            raise ValueError(f"future_step must be >= 0, got {future_step}")
        self.tap_size = int(tap_size)
        self.future_step = int(future_step)
        self.eeg_fs = float(eeg_fs)
        self.lowpass_hz = lowpass_hz
        self.motion_fps = None if motion_fps is None else float(motion_fps)
        if input_mode not in ("tap", "window"):
            raise ValueError("input_mode must be tap or window")
        self.input_mode = input_mode
        self.window_eeg_fs = None if window_eeg_fs is None else float(window_eeg_fs)
        if self.eeg_fs <= 0:
            raise ValueError("eeg_fs must be positive")
        if not np.isfinite(self.eeg_fs) or (self.motion_fps is not None and
                (not np.isfinite(self.motion_fps) or self.motion_fps <= 0)):
            raise ValueError("Sampling rates must be positive and finite")
        if lowpass_hz is not None and not 0 < lowpass_hz < self.eeg_fs / 2:
            raise ValueError("eeg_lowpass_hz must lie between 0 and eeg_fs / 2")
        if self.window_eeg_fs is not None and not 0 < self.window_eeg_fs <= self.eeg_fs:
            raise ValueError("window_eeg_fs must be positive and no greater than eeg_fs")
        self.scaler = StandardScaler() if standardize else None

    def downsample(self, eeg, t_kin):
        """EEG [B,C,T_eeg] -> [B,T_feature,C], preserving physical sample rates."""
        eeg = np.asarray(eeg, dtype=np.float64)
        if eeg.ndim != 3 or t_kin < 1 or not np.isfinite(eeg).all():
            raise ValueError("Expected finite EEG [N,C,T] and positive target length")
        if self.lowpass_hz is not None:
            sos = signal.butter(4, self.lowpass_hz, fs=self.eeg_fs, output="sos")
            eeg = signal.sosfiltfilt(sos, eeg, axis=-1)
        t_eeg = eeg.shape[-1]
        if self.motion_fps is not None:
            # HumanML3D vec can lose the final frame when velocities are formed.
            # Keep the physical sample spacing; do not time-warp EEG to fit T_kin.
            ratio = (Fraction(str(self.motion_fps)) / Fraction(str(self.eeg_fs))).limit_denominator(100000)
            up, down = ratio.numerator, ratio.denominator
            aligned_len = (t_eeg * up + down - 1) // down
            if aligned_len - t_kin not in (0, 1):
                raise ValueError(f"EEG duration/rates give {aligned_len} motion frames, but Y has {t_kin}. "
                                 "Check --eeg_fs and --motion_fps; automatic time stretching is disabled.")
        if getattr(self, "input_mode", "tap") == "window":
            feature_fs = self.window_eeg_fs or self.eeg_fs
            ratio = (Fraction(str(feature_fs)) / Fraction(str(self.eeg_fs))).limit_denominator(100000)
            up, down = ratio.numerator, ratio.denominator
            aligned_len = (t_eeg * up + down - 1) // down
        elif self.motion_fps is None:
            # General helper fallback when rates are unknown. Both CLI scripts
            # always supply rates and therefore use physical-time alignment.
            gcd = math.gcd(t_eeg, t_kin)
            up, down = t_kin // gcd, t_eeg // gcd
            aligned_len = t_kin
        if up == down:
            out = eeg
        elif up == 1:
            out = signal.decimate(eeg, down, axis=-1)
        else:
            out = signal.resample_poly(eeg, up, down, axis=-1)
        if out.shape[-1] != aligned_len:
            raise RuntimeError(f"Downsampling produced {out.shape[-1]} frames, expected {aligned_len}")
        if getattr(self, "input_mode", "tap") != "window":
            out = out[..., :t_kin]
        return np.ascontiguousarray(out.transpose(0, 2, 1), dtype=np.float32)

    def partial_fit(self, frames):
        """Update the EEG scaler with a batch of frames [B, T, C]."""
        if self.scaler is not None:
            self.scaler.partial_fit(frames.reshape(-1, frames.shape[-1]))

    def transform(self, frames):
        """Return standardized full windows or lag-embedded frame features."""
        frames = np.asarray(frames)
        if frames.ndim != 3 or not np.isfinite(frames).all():
            raise ValueError("Expected finite frames [N,T,C]")
        n, t, c = frames.shape
        if self.scaler is not None:
            frames = self.scaler.transform(frames.reshape(-1, c)).reshape(n, t, c)
        frames = frames.astype(np.float32, copy=False)
        if getattr(self, "input_mode", "tap") == "window":
            return np.ascontiguousarray(frames)

        pad = self.tap_size + self.future_step - 1
        if pad > 0:
            head = np.repeat(frames[:, :1], pad, axis=1)
            frames = np.concatenate([head, frames], axis=1)
        # [N, T + future_step, C, tap] -> keep the first T windows
        win = np.lib.stride_tricks.sliding_window_view(frames, self.tap_size, axis=1)[:, :t]
        return np.ascontiguousarray(win.transpose(0, 1, 3, 2)).reshape(n, t, self.tap_size * c)

    def transform_raw(self, eeg, t_kin):
        """Preprocess a raw batch using the training-fitted channel scaler."""
        return self.transform(self.downsample(eeg, t_kin))


def build_featurizer(args):
    """Use full EEG windows for window regression; use lag features for UKF."""
    window = (args.decode_type in ("LR", "RR") and
              getattr(args, "regression_mode", "frame") == "window")
    return EEGTapFeaturizer(
        args.tap_size, args.future_step, standardize=args.standardize,
        eeg_fs=args.eeg_fs, lowpass_hz=args.eeg_lowpass_hz,
        motion_fps=args.motion_fps, input_mode="window" if window else "tap",
        window_eeg_fs=getattr(args, "window_eeg_fs", None) if window else None,
    )


def collect_window_arrays(dataloader, featurizer, t_kin, fit_scaler=False, log_fn=print):
    """Read a whole dataset into memory as EEG frames and motion targets.

    Returns:
        frames: [N, T_feature, C] float32 (T_feature can differ from T_kin)
        Y:      [N, T_kin, D] float32 (normalised, as returned by the dataset)
    """
    frames_list, y_list = [], []
    t0 = time.time()
    for i, batch in enumerate(dataloader):
        fr = featurizer.downsample(batch["EEG_X"].numpy(), t_kin)
        if fit_scaler:
            featurizer.partial_fit(fr)
        frames_list.append(fr)
        y_list.append(batch["Y"].numpy().astype(np.float32))
        if (i + 1) % 50 == 0:
            log_fn(f"  loaded {i + 1}/{len(dataloader)} batches ({time.time() - t0:.1f}s)")
    if not frames_list:
        raise ValueError("Cannot train with an empty dataloader")
    Y = np.concatenate(y_list, axis=0)
    if Y.ndim != 3 or Y.shape[1] != t_kin or not np.isfinite(Y).all():
        raise ValueError("Expected finite Y [N,T_kin,D]")
    return np.concatenate(frames_list, axis=0), Y


# =====================================================================
# Linear decoders
# =====================================================================
class _WindowRegressor:
    """Shared whole-window and frame-wise multi-output regression interfaces."""

    def fit_windows(self, X, Y):
        """Window mode: [N,T_eeg,C] -> [N,T_motion,D]; one sample per window."""
        X, Y = np.asarray(X), np.asarray(Y)
        if X.ndim != 3 or Y.ndim != 3 or X.shape[0] != Y.shape[0]:
            raise ValueError("X/Y must be 3D arrays with matching window counts")
        if getattr(self, "regression_mode", "frame") == "window":
            self.input_window_shape_ = tuple(X.shape[1:])
            self.output_window_shape_ = tuple(Y.shape[1:])
            return self.train(X.reshape(X.shape[0], -1), Y.reshape(Y.shape[0], -1))
        if X.shape[1] != Y.shape[1]:
            raise ValueError("Frame regression needs matching X/Y time dimensions")
        return self.train(X.reshape(-1, X.shape[-1]), Y.reshape(-1, Y.shape[-1]))

    def predict_windows(self, X):
        """Return a complete predicted motion sequence for every EEG window."""
        X = np.asarray(X)
        if X.ndim != 3:
            raise ValueError("Expected X [N,T_feature,F]")
        if getattr(self, "regression_mode", "frame") == "window":
            if tuple(X.shape[1:]) != self.input_window_shape_:
                raise ValueError(f"Expected EEG feature shape {self.input_window_shape_}, got {X.shape[1:]}")
            return self.predict(X.reshape(X.shape[0], -1)).reshape(
                (X.shape[0],) + self.output_window_shape_)
        n, t, _ = X.shape
        return self.predict(X.reshape(n * t, -1)).reshape(n, t, -1)


class LinearRegression(_WindowRegressor):
    """Ordinary least-squares regression (source Wiener filter in frame mode).

    https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html
    """

    def __init__(self, args):
        self.args = args
        self.regression_mode = getattr(args, "regression_mode", "frame")
        if self.regression_mode not in REGRESSION_MODES:
            raise ValueError(f"regression_mode must be one of {REGRESSION_MODES}")

    def train(self, trainX, trainY):
        """trainX: [num_samples, features], trainY: [num_samples, joints]."""
        self.target_scaler = StandardScaler().fit(trainY)
        self.model = linear_model.LinearRegression()
        self.model.fit(trainX, self.target_scaler.transform(trainY))
        return self

    def predict(self, testX):
        return self.target_scaler.inverse_transform(self.model.predict(testX))


class RidgeRegression(_WindowRegressor):
    """Linear regression with L2 penalty ``args.rr_alpha``."""

    def __init__(self, args):
        self.args = args
        self.regression_mode = getattr(args, "regression_mode", "frame")
        if self.regression_mode not in REGRESSION_MODES:
            raise ValueError(f"regression_mode must be one of {REGRESSION_MODES}")

    def train(self, trainX, trainY):
        if self.args.rr_alpha < 0 or not np.isfinite(self.args.rr_alpha):
            raise ValueError("rr_alpha must be finite and nonnegative")
        self.target_scaler = StandardScaler().fit(trainY)
        self.model = linear_model.Ridge(alpha=self.args.rr_alpha)
        self.model.fit(trainX, self.target_scaler.transform(trainY))
        return self

    def predict(self, testX):
        return self.target_scaler.inverse_transform(self.model.predict(testX))


# =====================================================================
# Unscented Kalman Filter
# =====================================================================
class UnscentedKalmanFilter:
    """UKF decoder (Li et al. 2009), state = kinematics, measurement = EEG features.

    Models (kalman_order n = 1):
        x_{t+1} = F x_t + q,              q ~ N(0, Q)
        z_t     = B [x_t; ||x_t||] + r,   r ~ N(0, R)

    Args used (same names as EEG-neural-decoding):
        kalman_order, kalman_lambda_F, kalman_lambda_B, ukf_kappa,
        ukf_decomp_type ('cholesky' | 'sqrtm'), ukf_device, ukf_chunk.
    """

    def __init__(self, args):
        self.args = args
        if int(args.kalman_order) != 1:
            raise ValueError("UnscentedKalmanFilter only supports kalman_order = 1")
        if args.ukf_decomp_type not in ("cholesky", "sqrtm"):
            raise ValueError(f"Unknown ukf_decomp_type: {args.ukf_decomp_type}")
        if not np.isfinite(args.ukf_kappa) or args.ukf_kappa < 0:
            raise ValueError("ukf_kappa must be finite and nonnegative")
        for name in ("kalman_lambda_F", "kalman_lambda_B"):
            if not np.isfinite(getattr(args, name)) or getattr(args, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        self.jitter = float(getattr(args, "ukf_jitter", 1e-8))
        if not np.isfinite(self.jitter) or self.jitter <= 0:
            raise ValueError("ukf_jitter must be positive and finite")
        # Monitoring counters, accumulated over all process() calls
        self.positive_definite_count = 0
        self.cov_reinit_count = 0
        self.decomp_fallback_count = 0
        self.state_reset_count = 0

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    @staticmethod
    def _augment(X):
        """[d, T] states -> [d + 1, T] with the column norm appended (n = 1)."""
        return np.vstack((X, np.linalg.norm(X, axis=0, keepdims=True)))

    def train(self, trainX, trainY, chunk=2048):
        """Fit F, Q, B, R.

        Arguments:
            trainX: EEG features, [N, T, F] windows or one sequence [T, F]
            trainY: kinematics,   [N, T, D] windows or one sequence [T, D]

        Equations 18-23 of Li et al. are evaluated through sufficient statistics
        accumulated over windows (identical to stacking every within-window
        column pair into one matrix).
        """
        trainX, trainY = np.asarray(trainX), np.asarray(trainY)
        if trainX.ndim == 2:
            trainX, trainY = trainX[None], trainY[None]
        if (trainX.ndim != 3 or trainY.ndim != 3 or
                trainX.shape[:2] != trainY.shape[:2] or
                not np.isfinite(trainX).all() or not np.isfinite(trainY).all()):
            raise ValueError("UKF needs finite X/Y with matching [N,T] dimensions")
        n = 1
        num_win, t_len, _ = trainY.shape
        if t_len < 2:
            raise ValueError("UKF training needs at least 2 frames per window")
        d = trainY.shape[-1]
        m = trainX.shape[-1]
        if num_win * (t_len - 1) <= d + 1:
            raise ValueError("Too few within-window transitions for UKF covariance estimates")
        self.target_scaler = StandardScaler().fit(trainY.reshape(-1, d))

        S_lag = np.zeros((d, d))          # X_lag X_lag^T
        S_x_lag = np.zeros((d, d))        # X X_lag^T
        S_x = np.zeros((d, d))            # X X^T
        S_aug = np.zeros((d + 1, d + 1))  # X_aug X_aug^T
        S_z_aug = np.zeros((m, d + 1))    # Y X_aug^T
        S_z = np.zeros((m, m))            # Y Y^T
        num_samp = 0

        for s in range(0, num_win, chunk):
            Yw_raw = trainY[s:s + chunk].astype(np.float64)
            Yw = self.target_scaler.transform(Yw_raw.reshape(-1, d)).reshape(Yw_raw.shape)
            Zw = trainX[s:s + chunk].astype(np.float64)    # measurements
            # _state_model with n = 1: X = x_{1..T-1}, X_lag = x_{0..T-2}
            X = Yw[:, 1:].reshape(-1, d).T
            X_lag = Yw[:, :-1].reshape(-1, d).T
            # Feature/target pairs share output index t, independently of EEG lag.
            # For the source default future_step=1 this is its original slice.
            Z = Zw[:, :-1].reshape(-1, m).T
            X_aug = self._augment(X_lag)

            S_lag += X_lag @ X_lag.T
            S_x_lag += X @ X_lag.T
            S_x += X @ X.T
            S_aug += X_aug @ X_aug.T
            S_z_aug += Z @ X_aug.T
            S_z += Z @ Z.T
            num_samp += X.shape[1]

        self.state_dim = d
        self.dim = d * n

        # ===== F: transition matrix (eq. 18-19) =====
        self.F = np.linalg.solve(S_lag + self.args.kalman_lambda_F * np.eye(self.dim), S_x_lag.T).T
        # ===== Q: E_F E_F^T / (num_samp - n - dim) (eq. 20-21) =====
        EF = S_x - self.F @ S_x_lag.T - S_x_lag @ self.F.T + self.F @ S_lag @ self.F.T
        self.num_samp = num_samp
        self.Q = self._regularize_numpy(EF / (num_samp - n - self.dim))
        # ===== B: measurement matrix on augmented state (eq. 22) =====
        self.B = np.linalg.solve(S_aug + self.args.kalman_lambda_B * np.eye((d + 1) * n), S_z_aug.T).T
        # ===== R: E_B E_B^T / (num_samp - n + 1 - dim) (eq. 23) =====
        EB = S_z - self.B @ S_z_aug.T - S_z_aug @ self.B.T + self.B @ S_aug @ self.B.T
        self.R = self._regularize_numpy(EB / (num_samp - n + 1 - self.dim))

        self._calc_weights()
        return self

    def fit_windows(self, X, Y):
        return self.train(X, Y)

    def _regularize_numpy(self, matrix):
        """Repair roundoff and add a small, recorded covariance ridge."""
        matrix = (matrix + matrix.T) * 0.5
        floor = self.jitter * max(float(np.trace(matrix) / len(matrix)), 1.0)
        smallest = float(np.linalg.eigvalsh(matrix)[0])
        return matrix + max(floor, floor - smallest) * np.eye(len(matrix))

    def _calc_weights(self):
        """Sigma point weights (eq. 13a, 13b)."""
        kappa = self.args.ukf_kappa
        self.weights = np.full(2 * self.dim + 1, 0.5 / (self.dim + kappa))
        self.weights[0] = kappa / (self.dim + kappa)

    # ------------------------------------------------------------------
    # Filtering
    # ------------------------------------------------------------------
    def _device(self):
        dev = getattr(self.args, "ukf_device", "auto")
        if dev == "auto":
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        return torch.device(dev)

    def _decompose(self, matrix):
        """Return a covariance-consistent square root; repair only when needed."""
        matrix = (matrix + matrix.transpose(-1, -2)) * 0.5
        if self.args.ukf_decomp_type == "sqrtm":
            values, vectors = torch.linalg.eigh(matrix)
            values = values.clamp_min(self.jitter)
            root = (vectors * values.sqrt().unsqueeze(-2)) @ vectors.transpose(-1, -2)
            return root, (vectors * values.unsqueeze(-2)) @ vectors.transpose(-1, -2)
        root, info = torch.linalg.cholesky_ex(matrix)
        bad = info != 0
        if bool(bad.any()):
            self.decomp_fallback_count += int(bad.sum().item())
            values, vectors = torch.linalg.eigh(matrix[bad])
            repaired = (vectors * values.clamp_min(self.jitter).unsqueeze(-2)) @ vectors.transpose(-1, -2)
            eye = torch.eye(matrix.shape[-1], dtype=matrix.dtype, device=matrix.device)
            repaired = (repaired + repaired.transpose(-1, -2)) * 0.5 + self.jitter * eye
            matrix = matrix.clone()
            matrix[bad] = repaired
            root = root.clone()
            root[bad] = torch.linalg.cholesky(repaired)
        return root, matrix

    def _filter_chunk(self, Z_all, mats):
        """Run the UKF on a chunk of windows. Z_all: [N, T, m] -> [N, T, d]."""
        Fm, Q, Bm, R, w = mats
        n_win, t_len, _ = Z_all.shape
        d = self.dim
        mult = float(np.sqrt(self.dim + self.args.ukf_kappa))

        x_t = torch.zeros(n_win, d, dtype=Fm.dtype, device=Fm.device)
        P_t = Q.expand(n_win, d, d).clone()
        out = torch.empty(n_win, t_len, d, dtype=Fm.dtype, device=Fm.device)

        for t in range(t_len):
            # ===== Predict (Table 1, left) =====
            x_pt = x_t @ Fm.T
            P_pt = Fm @ P_t @ Fm.T + Q

            # ===== Sigma points (eq. 8a-8c) =====
            root, P_pt = self._decompose(P_pt)
            xc = x_pt.unsqueeze(-1)
            sigmas = torch.cat([xc, xc + mult * root, xc - mult * root], dim=2)   # [N, d, 2d+1]

            # ===== Unscented transform through the measurement model =====
            X_aug = torch.cat([sigmas, torch.linalg.norm(sigmas, dim=1, keepdim=True)], dim=1)
            Zs = Bm @ X_aug                                                       # [N, m, 2d+1]
            z_pt = Zs @ w                                                         # [N, m]
            Zc = Zs - z_pt.unsqueeze(-1)
            Sc = sigmas - xc
            P_zz = (Zc * w) @ Zc.transpose(1, 2) + R
            P_zz = (P_zz + P_zz.transpose(1, 2)) * 0.5
            P_xz = (Sc * w) @ Zc.transpose(1, 2)                                  # [N, d, m]

            # ===== Update =====
            K_t = torch.linalg.solve(P_zz, P_xz.transpose(1, 2)).transpose(1, 2)  # P_xz P_zz^-1
            x_t = x_pt + (K_t @ (Z_all[:, t] - z_pt).unsqueeze(-1)).squeeze(-1)
            P_t = P_pt - K_t @ P_xz.transpose(1, 2)

            P_t = (P_t + P_t.transpose(1, 2)) * 0.5
            if not bool(torch.isfinite(x_t).all() & torch.isfinite(P_t).all()):
                raise FloatingPointError("Non-finite UKF state/covariance; check input and regularization")
            # Like the source, reset invalid posterior covariances to Q.
            _, info = torch.linalg.cholesky_ex(P_t)
            bad = info != 0
            self.positive_definite_count += int((~bad).sum().item())
            if bool(bad.any()):
                self.cov_reinit_count += int(bad.sum().item())
                P_t[bad] = Q

            out[:, t] = x_t
        return out

    def process(self, testX):
        """Filter every window independently.

        Arguments:
            testX: EEG features [N, T, F] (or a single sequence [T, F])
        Returns:
            predicted kinematics [N, T, D] (or [T, D])
        """
        testX = np.asarray(testX)
        single = testX.ndim == 2
        if single:
            testX = testX[None]
        if (testX.ndim != 3 or testX.shape[0] < 1 or testX.shape[1] < 1 or
                testX.shape[-1] != self.B.shape[0] or not np.isfinite(testX).all()):
            raise ValueError("Expected nonempty finite testX [N,T,training_feature_dim]")
        dev = self._device()
        to_t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64, device=dev)
        mats = (to_t(self.F), to_t(self.Q), to_t(self.B), to_t(self.R), to_t(self.weights))
        chunk = int(getattr(self.args, "ukf_chunk", 128))
        if chunk < 1:
            raise ValueError("ukf_chunk must be positive")

        outs = []
        with torch.no_grad():
            for s in range(0, testX.shape[0], chunk):
                outs.append(self._filter_chunk(to_t(testX[s:s + chunk]), mats).cpu().numpy())
        pred = np.concatenate(outs, axis=0)[..., :self.state_dim]
        pred = self.target_scaler.inverse_transform(pred.reshape(-1, self.state_dim)).reshape(pred.shape)
        pred = pred.astype(np.float32)
        return pred[0] if single else pred

    def predict_windows(self, X):
        return self.process(X)

    def monitor_stats(self):
        return {
            "positive_definite_count": self.positive_definite_count,
            "cov_reinit_count": self.cov_reinit_count,
            "decomp_fallback_count": self.decomp_fallback_count,
            "state_reset_count": self.state_reset_count,
        }


# =====================================================================
# Factory and evaluation adapter
# =====================================================================
def define_model(args):
    """Instantiate the decoder selected by ``args.decode_type``."""
    if args.decode_type == "LR":
        return LinearRegression(args)
    if args.decode_type == "RR":
        return RidgeRegression(args)
    if args.decode_type == "UKF":
        return UnscentedKalmanFilter(args)
    raise ValueError(f"Unknown decode_type {args.decode_type}; choose from {SUPPORTED_DECODERS}")


class DecoderEvalAdapter(nn.Module):
    """Expose a fitted classical decoder through the deep-baseline eval interface.

    ``forward(data)`` takes ``{'EEG': [B, C, T_eeg], 'Y': [B, T_kin, D]}`` and
    returns ``(mse_loss_float, pred[B, T_kin, D])``, which is what ``evaluate``
    in train_baseline.py / train_baseline_TM.py expects in eval mode.
    """

    def __init__(self, decoder, featurizer, keep_predictions=False):
        super().__init__()
        self.decoder = decoder
        self.featurizer = featurizer
        self.keep_predictions = keep_predictions
        self.pred_list, self.gt_list = [], []

    def forward(self, data, metrics=None):
        Y = data["Y"]
        with torch.autocast(device_type=Y.device.type, enabled=False):
            feats = self.featurizer.transform_raw(data["EEG"].detach().float().cpu().numpy(), Y.shape[1])
            pred = torch.from_numpy(self.decoder.predict_windows(feats)).float().to(Y.device)
            if pred.shape != Y.shape or not bool(torch.isfinite(pred).all()):
                raise ValueError(f"Invalid prediction shape/value: {pred.shape}, expected {Y.shape}")
            loss = F.mse_loss(pred, Y.float()).item()
        if self.keep_predictions:
            self.pred_list.append(pred.cpu().numpy())
            self.gt_list.append(Y.detach().float().cpu().numpy())
        return loss, pred


def init_evaluator(base, args):
    """Set the existing evaluator's globals without its DDP/training setup.

    Configure both source evaluators consistently, with float32 evaluation and
    no autocast. Full-dataset classical fitting is single-process.
    """
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Run with python, not multi-process torchrun")
    requested = getattr(args, "device", "auto")
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(requested)
    if dev.type not in ("cpu", "cuda"):
        raise ValueError("device must be auto, cpu or cuda[:index]")
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA requested, but unavailable")
        # set_device requires an explicit index; torch.device('cuda') has None.
        if dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(dev)
    base.args = args
    base.model_name = args.decode_type
    base.device = str(dev)
    base.device_type = dev.type
    base.dtype = "float32"
    base.ddp = False
    base.ddp_rank = base.ddp_local_rank = 0
    base.ddp_world_size = 1
    base.master_process = True
    base.ctx = nullcontext()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)


def check_dataset_pair(train, test):
    """Audit the actual loaded sessions, not just the requested CLI lists."""
    if not len(train) or not len(test):
        raise ValueError("Both training and test datasets must contain windows")
    def session_keys(dataset):
        return sorted({(str(s["subject"]).zfill(2), str(s["session"]).zfill(2))
                       for s in dataset.samples})
    training, testing = session_keys(train), session_keys(test)
    overlap = sorted(set(training) & set(testing))
    if overlap:
        raise ValueError(f"Training/test subject-session overlap: {overlap}")
    for attr in ("mean", "std"):
        a, b = np.asarray(getattr(train, attr)), np.asarray(getattr(test, attr))
        if a.shape != b.shape or not np.array_equal(a, b) or not np.isfinite(a).all():
            raise ValueError(f"Incompatible target normalization: {attr}")
        if attr == "std" and np.any(a <= 0):
            raise ValueError("Dataset target std must be positive")
    sample, other = train[0], test[0]
    if sample["Y"].ndim != 2 or sample["EEG_X"].ndim != 2:
        raise ValueError("Expected EEG [C,T_eeg] and Y [T_kin,D]")
    if sample["Y"].shape != other["Y"].shape or sample["EEG_X"].shape != other["EEG_X"].shape:
        raise ValueError("Training/test window shapes differ")
    return {"train_subject_sessions": training, "test_subject_sessions": testing,
            "train_windows": len(train), "test_windows": len(test),
            "eeg_shape": list(sample["EEG_X"].shape),
            "target_shape": list(sample["Y"].shape)}
