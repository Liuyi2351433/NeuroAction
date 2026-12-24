# FR preprocessing for NeuroAction.

import os
import pickle
import re
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Tuple

import h5py
import mne
import numpy as np
import scipy.io
from scipy.signal import butter, filtfilt, hilbert, resample_poly

# ============================================================
# Freewill Reaching & Grasping preprocessing script
#
# Logic:
# 1) Normalize continuous raw ACC of each run to [-1, 1] per axis
# 2) Build velocity on segments:
#       TrialStartIndex[i] --> TrialStartIndex[i+1]
#    (last one goes to end_of_run), with v(segment_start)=0
# 3) Reassemble continuous ACC and VEL over the full run
# 4) Preprocess / resample continuous EEG, ACC, VEL
# 5) Slide windows continuously over the whole run, then apply shift_sec by
#    re-pairing EEG/KIN window indices so KIN windows remain a no-shift subset
# 6) For each 2 s window, compute relative displacement from x(window_start)=0
# 7) Normalize displacement inside each window to [-1,1] per axis
# 8) Optional:
#       - remove windows overlapping bad trials
#       - keep only trial-inside windows
#       - or keep only trial-outside windows
#
# Output:
#   EEG: (N, 31, 200)
#   Y  : (N, 40, 9) if kin_y_use_augmented_9ch=True  -> [acc(3), vel(3), disp(3)]
#        (N, 40, 3) if kin_y_use_augmented_9ch=False -> the same three ACC channels
# ============================================================

dataset_base = '/content/dataset_FR'
output_base = '/content/FR'
meta_output_dir = '/content/FR_meta'

# -----------------------------
# EEG config
# -----------------------------
eeg_l_freq = 0.1
eeg_h_freq = 48.0
eeg_rsfreq = 100
eeg_feature_mode = 'waveform'
apply_eeg_car = True

# -----------------------------
# KIN / ACC config
# -----------------------------
kin_rsfreq = 20
kin_lowpass_freq = 10.0
# True returns nine channels of run-normalized ACC, segment-based velocity and window-normalized displacement.
# False returns only ACC after the same low-pass filtering, run-level min-max scaling, resampling and windowing.
kin_y_use_augmented_9ch = False

# -----------------------------
# window config
# -----------------------------
window_time = 2.0
seg_freq = 20
shift_sec = 0.0

# -----------------------------
# For training-duration ablations, divide each session into N consecutive PKL files.
# A value of 1 keeps the original session intact.
# A value of 4 divides each session into four consecutive groups of windows.
# Each split uses the original session number plus 10 * i.
# For example, session "01" becomes "01", "11", "21" and "31".
#       session "02" -> "02","12","22","32"
# -----------------------------
session_n_splits = 1

# Use one worker for serial execution or multiple workers for file-level parallelism (default 12).
# Aggregate per-file statistics in mat_files order to match serial mean and standard deviation.
preprocess_num_workers = 1

# -----------------------------
# filtering options
# -----------------------------
mask_bad_trial_ranges = False
filter_by_trial_ranges = False
trial_filter_mode = 'inside'   # 'inside' or 'outside'

# -----------------------------
# stats subset
# -----------------------------
# These filters only select recordings for the motion mean and standard deviation.
calc_stats_subjects = None
calc_stats_sessions = None

# -----------------------------
# constants
# -----------------------------
EEG_CHANNELS = [
    'FP1', 'FP2', 'F7', 'F3', 'FZ', 'F4', 'F8', 'FT9',
    'FC5', 'FC1', 'FC2', 'FC6', 'FT10', 'T7', 'C3', 'C4',
    'T8', 'TP9', 'CP5', 'CP1', 'CP2', 'CP6', 'TP10',
    'P7', 'P3', 'PZ', 'P4', 'P8', 'O1', 'OZ', 'O2'
]
ACC_CHANNELS = ['X', 'Y', 'Z']
AUGMENTED_Y_NAMES = ['ACC_X', 'ACC_Y', 'ACC_Z',
                     'VEL_X', 'VEL_Y', 'VEL_Z',
                     'DISP_X', 'DISP_Y', 'DISP_Z']
ACC_ONLY_Y_NAMES = ['ACC_X', 'ACC_Y', 'ACC_Z']


def current_y_names() -> List[str]:
    return list(AUGMENTED_Y_NAMES) if kin_y_use_augmented_9ch else list(ACC_ONLY_Y_NAMES)


def natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', s)]


def lowpass_filter(data: np.ndarray, cutoff_freq: float, sample_rate: float, order: int = 4) -> np.ndarray:
    nyq = 0.5 * sample_rate
    normal_cutoff = min(cutoff_freq / nyq, 0.99)
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return filtfilt(b, a, data, axis=-1)


def load_mat_fallback(mat_path: str) -> Dict[str, Any]:
    try:
        obj = scipy.io.loadmat(mat_path, simplify_cells=True)
        return obj['data'] if 'data' in obj else obj
    except Exception:
        pass

    with h5py.File(mat_path, 'r') as f:
        if 'data' not in f:
            raise KeyError(f"'data' key not found in {mat_path}")
        g = f['data']
        out = {}
        for key in g.keys():
            out[key] = h5_to_python(g[key])
        return out


def h5_to_python(obj):
    if isinstance(obj, h5py.Dataset):
        arr = obj[()]
        if isinstance(arr, bytes):
            return arr.decode('utf-8')
        return np.array(arr)
    if isinstance(obj, h5py.Group):
        return {k: h5_to_python(obj[k]) for k in obj.keys()}
    return obj


def normalize_channel_name(name: Any) -> str:
    if isinstance(name, bytes):
        name = name.decode('utf-8')
    return str(name).strip().upper()


def normalize_channel_names(channel_name_field: Any) -> List[str]:
    arr = np.array(channel_name_field, dtype=object).reshape(-1)
    names = []
    for x in arr:
        if isinstance(x, np.ndarray) and x.size == 1:
            x = x.item()
        names.append(normalize_channel_name(x))
    return names


def normalize_raw_runs(rawEEG_field: Any) -> List[np.ndarray]:
    if isinstance(rawEEG_field, list):
        runs = rawEEG_field
    elif isinstance(rawEEG_field, np.ndarray) and rawEEG_field.dtype == object:
        runs = rawEEG_field.reshape(-1).tolist()
    elif isinstance(rawEEG_field, np.ndarray):
        runs = [rawEEG_field]
    else:
        raise TypeError(f'Unsupported rawEEG type: {type(rawEEG_field)}')

    out = []
    for run in runs:
        arr = np.asarray(run, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f'Each run must be 2D, got shape {arr.shape}')
        if arr.shape[1] in (39, 67) and arr.shape[0] > arr.shape[1]:
            arr = arr.T
        out.append(arr)
    return out


def dataframe_like_from_dataTable(dataTable_field: Any) -> List[Dict[str, Any]]:
    arr = np.array(dataTable_field, dtype=object)
    if arr.ndim != 2:
        raise ValueError(f'Unsupported dataTable shape: {arr.shape}')

    header = [str(x).strip() for x in arr[0].tolist()]
    rows = []
    for r in arr[1:-1]:
        row_dict = {}
        for k, v in zip(header, r.tolist()):
            row_dict[str(k).strip()] = v
        rows.append(row_dict)
    return rows


def safe_int(x: Any, default: int = 0) -> int:
    try:
        return int(round(float(x)))
    except Exception:
        return default


def find_session_mat_files(dataset_base: str) -> List[str]:
    base = os.path.join(dataset_base, 'derivatives', 'matfiles')
    if not os.path.isdir(base):
        raise FileNotFoundError(f'Cannot find derivatives/matfiles under {dataset_base}')
    mat_files = []
    for root, _, files in os.walk(base):
        for fn in files:
            if fn.endswith('_task-reachingandgrasping_eeg.mat'):
                mat_files.append(os.path.join(root, fn))
    mat_files = sorted(mat_files, key=natural_key)
    if not mat_files:
        raise FileNotFoundError(f'No session .mat files found under {base}')
    return mat_files


def parse_subject_session_from_path(mat_path: str) -> Tuple[str, str]:
    m = re.search(r'sub-(\d+)[/\\]ses-(\d+)[/\\].*?_task-reachingandgrasping_eeg\.mat$', mat_path, flags=re.IGNORECASE)
    if m:
        return m.group(1).zfill(2), m.group(2).zfill(2)
    base = os.path.basename(mat_path)
    m = re.search(r'sub-(\d+)_ses-(\d+)_task-reachingandgrasping_eeg\.mat$', base, flags=re.IGNORECASE)
    if m:
        return m.group(1).zfill(2), m.group(2).zfill(2)
    return '00', '00'


def sample_generation_ct(data: np.ndarray, samp_freq: int, seg_freq: int, t: float) -> np.ndarray:
    """
    data: (C, T)
    output: (N, C, L)
    """
    C, T = data.shape
    sample_length = int(round(samp_freq * t))
    hop = int(round(samp_freq / seg_freq))
    if T < sample_length:
        return np.zeros((0, C, sample_length), dtype=np.float32)

    num_samples = (T - sample_length) // hop + 1
    samples = np.zeros((num_samples, C, sample_length), dtype=np.float32)
    for i in range(num_samples):
        st = i * hop
        ed = st + sample_length
        samples[i] = data[:, st:ed]
    return samples


def preprocess_eeg_continuous(eeg_data: np.ndarray, fs: int) -> np.ndarray:
    info = mne.create_info(
        ch_names=[f'EEG{i:02d}' for i in range(eeg_data.shape[0])],
        sfreq=fs,
        ch_types='eeg'
    )
    raw = mne.io.RawArray(np.asarray(eeg_data, dtype=np.float64), info, verbose='ERROR')
    raw.filter(l_freq=eeg_l_freq, h_freq=eeg_h_freq, method='iir', verbose='ERROR')
    if apply_eeg_car:
        raw.set_eeg_reference('average', projection=False, verbose='ERROR')
    raw.resample(eeg_rsfreq, npad='auto', verbose='ERROR')
    eeg_proc = raw.get_data().astype(np.float32)

    if eeg_feature_mode == 'power':
        analytic = hilbert(eeg_proc, axis=-1)
        eeg_proc = np.log(np.abs(analytic) ** 2 + 1e-8).astype(np.float32)
    elif eeg_feature_mode != 'waveform':
        raise ValueError(f'Unknown eeg_feature_mode: {eeg_feature_mode}')

    return eeg_proc


def preprocess_acc_continuous(acc_data: np.ndarray, fs: int) -> np.ndarray:
    """
    acc_data: (3, T_raw) -> (3, T_20Hz)
    """
    acc_proc = np.asarray(acc_data, dtype=np.float64)
    if kin_lowpass_freq is not None and kin_lowpass_freq > 0:
        acc_proc = lowpass_filter(acc_proc, kin_lowpass_freq, sample_rate=fs, order=4)

    from math import gcd
    fs_int = int(round(fs))
    kin_int = int(round(kin_rsfreq))
    g = gcd(fs_int, kin_int)
    up = kin_int // g
    down = fs_int // g
    acc_rs = resample_poly(acc_proc, up=up, down=down, axis=-1)
    return np.asarray(acc_rs, dtype=np.float32)


def minmax_scale_per_channel_neg1_pos1(data: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    data: (C, T), channel-wise normalization to [-1,1]
    """
    arr = np.asarray(data, dtype=np.float64)
    dmin = np.min(arr, axis=1, keepdims=True)
    dmax = np.max(arr, axis=1, keepdims=True)
    denom = np.maximum(dmax - dmin, eps)
    scaled = 2.0 * (arr - dmin) / denom - 1.0
    return scaled.astype(np.float32)


def minmax_scale_window_disp(data: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    data: (T, 3), channel-wise normalization INSIDE ONE WINDOW to [-1,1]
    """
    arr = np.asarray(data, dtype=np.float64)
    dmin = np.min(arr, axis=0, keepdims=True)
    dmax = np.max(arr, axis=0, keepdims=True)
    denom = np.maximum(dmax - dmin, eps)
    scaled = 2.0 * (arr - dmin) / denom - 1.0
    return scaled.astype(np.float32)


def build_trial_rows_by_run(trial_rows: List[Dict[str, Any]]) -> Dict[int, List[Dict[str, Any]]]:
    out: Dict[int, List[Dict[str, Any]]] = {}
    for row in trial_rows:
        run_num = safe_int(row.get('Run', 0), 0)
        if run_num <= 0:
            continue
        out.setdefault(run_num, []).append(row)

    for run_num in out.keys():
        out[run_num] = sorted(out[run_num], key=lambda r: safe_int(r.get('TrialStartIndex', 0), 0))
    return out


def build_bad_intervals_by_run(trial_rows: List[Dict[str, Any]]) -> Dict[int, List[Tuple[int, int]]]:
    bads: Dict[int, List[Tuple[int, int]]] = {}
    for row in trial_rows:
        if safe_int(row.get('TrialDiscardIndex', 0), 0) != 1:
            continue
        run_num = safe_int(row.get('Run', 0), 0)
        s = safe_int(row.get('TrialStartIndex', 0), 0)
        e = safe_int(row.get('TrialEndIndex', 0), 0)
        if run_num <= 0 or e <= s:
            continue
        bads.setdefault(run_num, []).append((s, e))
    return bads


def build_trial_intervals_by_run(trial_rows: List[Dict[str, Any]]) -> Dict[int, List[Tuple[int, int]]]:
    intervals: Dict[int, List[Tuple[int, int]]] = {}
    for row in trial_rows:
        run_num = safe_int(row.get('Run', 0), 0)
        s = safe_int(row.get('TrialStartIndex', 0), 0)
        e = safe_int(row.get('TrialEndIndex', 0), 0)
        if run_num <= 0 or e <= s:
            continue
        intervals.setdefault(run_num, []).append((s, e))
    return intervals


def inside_any(intervals: List[Tuple[int, int]], start: int, end: int) -> bool:
    for s, e in intervals:
        if start >= s and end <= e:
            return True
    return False


def overlaps_any(intervals: List[Tuple[int, int]], start: int, end: int) -> bool:
    for s, e in intervals:
        if max(s, start) < min(e, end):
            return True
    return False


def build_segment_velocity_from_trial_starts(acc_run_norm: np.ndarray,
                                             trial_rows_run: List[Dict[str, Any]]) -> np.ndarray:
    """
    acc_run_norm: (3, T_raw), already normalized over the WHOLE RUN
    segments:
        start_i = TrialStartIndex[i]
        end_i   = TrialStartIndex[i+1] (or end_of_run for last)
    with v[start_i] = 0 in each segment
    """
    T = acc_run_norm.shape[1]
    vel = np.zeros_like(acc_run_norm, dtype=np.float32)

    if len(trial_rows_run) == 0:
        return vel

    starts = []
    for row in trial_rows_run:
        s = safe_int(row.get('TrialStartIndex', 0), 0)
        if 0 <= s < T:
            starts.append(s)
    starts = sorted(set(starts))
    if len(starts) == 0:
        return vel

    for i, seg_start in enumerate(starts):
        seg_end = starts[i + 1] if i + 1 < len(starts) else T
        seg_start = max(0, seg_start)
        seg_end = min(T, seg_end)
        if seg_end - seg_start <= 1:
            continue

        seg_acc = acc_run_norm[:, seg_start:seg_end]
        seg_vel = np.zeros_like(seg_acc, dtype=np.float32)
        seg_vel[:, 1:] = np.cumsum(seg_acc[:, :-1], axis=1).astype(np.float32)
        vel[:, seg_start:seg_end] = seg_vel

    return vel


def extract_windows_from_session(mat_path: str):
    data = load_mat_fallback(mat_path)
    fs = safe_int(data['fs'])
    channel_names = normalize_channel_names(data['channelName'])
    raw_runs = normalize_raw_runs(data['rawEEG'])
    trial_rows = dataframe_like_from_dataTable(data['dataTable'])

    ch_to_idx = {ch: i for i, ch in enumerate(channel_names)}
    missing_eeg = [ch for ch in EEG_CHANNELS if ch not in ch_to_idx]
    missing_acc = [ch for ch in ACC_CHANNELS if ch not in ch_to_idx]
    if missing_eeg:
        raise ValueError(f'Missing EEG channels: {missing_eeg}')
    if missing_acc:
        raise ValueError(f'Missing ACC channels: {missing_acc}')

    eeg_idx = [ch_to_idx[ch] for ch in EEG_CHANNELS]
    acc_idx = [ch_to_idx[ch] for ch in ACC_CHANNELS]

    trial_rows_by_run = build_trial_rows_by_run(trial_rows)
    bad_intervals_by_run = build_bad_intervals_by_run(trial_rows) if mask_bad_trial_ranges else {}
    trial_intervals_by_run = build_trial_intervals_by_run(trial_rows) if filter_by_trial_ranges else {}

    eeg_samples_all = []
    y_samples_all = []
    meta_rows = []

    shift_windows_float = shift_sec * seg_freq
    shift_windows = int(round(shift_windows_float))
    assert np.isclose(shift_windows_float, shift_windows, atol=1e-8), (
        f'shift_sec * seg_freq must be an integer, got '
        f'{shift_sec} * {seg_freq} = {shift_windows_float}'
    )

    win_len_raw = int(round(window_time * fs))
    hop_raw = int(round(fs / seg_freq))
    expected_eeg_T = int(round(eeg_rsfreq * window_time))
    expected_y_T = int(round(kin_rsfreq * window_time))

    for run_num, run_data in enumerate(raw_runs, start=1):
        eeg_run = run_data[eeg_idx, :]
        acc_run_raw = run_data[acc_idx, :]
        total_len_raw = run_data.shape[1]

        # 1) run-level channel-wise normalization of raw acc
        acc_run_norm = minmax_scale_per_channel_neg1_pos1(acc_run_raw)  # (3, T_raw)

        # 2) segment-wise velocity reset at TrialStart -> next TrialStart
        vel_run = build_segment_velocity_from_trial_starts(
            acc_run_norm=acc_run_norm,
            trial_rows_run=trial_rows_by_run.get(run_num, [])
        )

        # 3) run-level channel-wise normalization of velocity
        vel_run_norm = minmax_scale_per_channel_neg1_pos1(vel_run)

        # 4) preprocess / resample continuously
        eeg_proc = preprocess_eeg_continuous(eeg_run, fs=fs)
        acc_proc = preprocess_acc_continuous(acc_run_norm, fs=fs)
        vel_proc = preprocess_acc_continuous(vel_run_norm, fs=fs)

        full_dur_sec = total_len_raw / fs
        acc_keep = min(acc_proc.shape[1], int(np.floor(full_dur_sec * kin_rsfreq)))
        vel_keep = min(vel_proc.shape[1], int(np.floor(full_dur_sec * kin_rsfreq)))
        y_keep = min(acc_keep, vel_keep)
        eeg_keep = min(eeg_proc.shape[1], int(np.floor(full_dur_sec * eeg_rsfreq)))

        eeg_keep = min(eeg_keep, int(np.floor((y_keep / kin_rsfreq) * eeg_rsfreq)))
        y_keep = min(y_keep, int(np.floor((eeg_keep / eeg_rsfreq) * kin_rsfreq)))

        if eeg_keep < expected_eeg_T or y_keep < expected_y_T:
            continue

        eeg_proc = eeg_proc[:, :eeg_keep]
        acc_proc = acc_proc[:, :y_keep]
        vel_proc = vel_proc[:, :y_keep]

        eeg_windows = sample_generation_ct(eeg_proc, eeg_rsfreq, seg_freq, window_time)
        acc_windows = sample_generation_ct(acc_proc, kin_rsfreq, seg_freq, window_time)
        vel_windows = sample_generation_ct(vel_proc, kin_rsfreq, seg_freq, window_time)

        n = min(eeg_windows.shape[0], acc_windows.shape[0], vel_windows.shape[0])
        if n == 0:
            continue

        n_shifted = n - abs(shift_windows)
        if n_shifted <= 0:
            continue

        bad_intervals = bad_intervals_by_run.get(run_num, [])
        trial_intervals = trial_intervals_by_run.get(run_num, [])

        for pair_i in range(n_shifted):
            if shift_windows > 0:
                eeg_i = pair_i
                y_i = pair_i + shift_windows
            elif shift_windows < 0:
                eeg_i = pair_i - shift_windows
                y_i = pair_i
            else:
                eeg_i = pair_i
                y_i = pair_i

            start_raw = y_i * hop_raw
            end_raw = start_raw + win_len_raw
            eeg_start_raw = eeg_i * hop_raw
            eeg_end_raw = eeg_start_raw + win_len_raw

            if mask_bad_trial_ranges and overlaps_any(bad_intervals, start_raw, end_raw):
                continue

            if filter_by_trial_ranges:
                is_inside_trial = inside_any(trial_intervals, start_raw, end_raw)
                if trial_filter_mode == 'inside' and not is_inside_trial:
                    continue
                if trial_filter_mode == 'outside' and is_inside_trial:
                    continue

            acc_win = acc_windows[y_i].T.astype(np.float32)   # (40, 3)
            vel_win = vel_windows[y_i].T.astype(np.float32)   # (40, 3)

            disp_win = np.zeros_like(vel_win, dtype=np.float32)
            if vel_win.shape[0] > 1:
                disp_win[1:] = np.cumsum(vel_win[:-1], axis=0).astype(np.float32)

            # window-level channel-wise normalization of displacement
            disp_win_norm = minmax_scale_window_disp(disp_win)

            if kin_y_use_augmented_9ch:
                y_win = np.concatenate([acc_win, vel_win, disp_win_norm], axis=1).astype(np.float32)  # (40, 9)
            else:
                y_win = acc_win.astype(np.float32)  # (40, 3), matching the first three channels in nine-channel mode.

            eeg_samples_all.append(eeg_windows[eeg_i].astype(np.float32))
            y_samples_all.append(y_win)
            meta_rows.append({
                'run': run_num,
                'window_index_in_run': int(y_i),
                'pair_index_in_run': int(pair_i),
                'shift_windows': int(shift_windows),
                'eeg_window_index_in_run': int(eeg_i),
                'y_window_index_in_run': int(y_i),
                'y_start_raw': int(start_raw),
                'y_end_raw': int(end_raw),
                'eeg_start_raw': int(eeg_start_raw),
                'eeg_end_raw': int(eeg_end_raw),
                'start_sec_in_run': float(start_raw / fs),
                'end_sec_in_run': float(end_raw / fs),
                'inside_trial': bool(inside_any(trial_intervals, start_raw, end_raw)) if filter_by_trial_ranges else None,
            })

    if len(eeg_samples_all) == 0:
        y_ch = len(current_y_names())
        return (
            np.zeros((0, len(EEG_CHANNELS), expected_eeg_T), dtype=np.float32),
            np.zeros((0, expected_y_T, y_ch), dtype=np.float32),
            EEG_CHANNELS,
            [],
            fs,
        )

    return (
        np.stack(eeg_samples_all, axis=0).astype(np.float32),
        np.stack(y_samples_all, axis=0).astype(np.float32),
        EEG_CHANNELS,
        meta_rows,
        fs,
    )


def get_available_cpu_count() -> int:
    if hasattr(os, 'sched_getaffinity'):
        try:
            return len(os.sched_getaffinity(0))
        except Exception:
            pass
    return os.cpu_count() or 1


def process_one_mat_file(task: Tuple[int, int, str]) -> Dict[str, Any]:
    idx, total, mat_path = task
    sbj, session = parse_subject_session_from_path(mat_path)
    logs = [
        f'[{idx}/{total}] Processing {os.path.basename(mat_path)} -> subject={sbj}, session={session}'
    ]

    try:
        eeg_samples, y_samples, eeg_names, win_meta, fs = extract_windows_from_session(mat_path)
        n = eeg_samples.shape[0]
        if n == 0:
            raise ValueError('zero valid windows extracted')

        y_dim_stats = len(current_y_names())
        should_calc_stats = True
        if calc_stats_subjects is not None and sbj not in calc_stats_subjects:
            should_calc_stats = False
        if calc_stats_sessions is not None and session not in calc_stats_sessions:
            should_calc_stats = False

        if should_calc_stats:
            y_flat = y_samples.reshape(-1, y_samples.shape[-1]).astype(np.float64)
            y_stats_count = int(y_flat.shape[0])
            y_stats_sum = y_flat.sum(axis=0)
            y_stats_sumsq = (y_flat ** 2).sum(axis=0)
        else:
            y_stats_count = 0
            y_stats_sum = np.zeros(y_dim_stats, dtype=np.float64)
            y_stats_sumsq = np.zeros(y_dim_stats, dtype=np.float64)

        # Divide consecutive windows into session_n_splits groups and save one PKL per group.
        idx_splits = np.array_split(np.arange(n), session_n_splits)
        y_names_out = current_y_names()
        shift_desc = (
            '; shift_sec applied after windowing by re-pairing EEG/KIN window '
            'indices, so retained Y windows are a no-shift subset'
        )
        y_pre = (
            'run-level channel-wise minmax to [-1,1] on raw acc; velocity reset at each [TrialStartIndex_i, TrialStartIndex_{i+1}) segment; run-level channel-wise minmax to [-1,1] on velocity; continuous full-run sliding windows; per-window relative displacement with x0=0 and per-window channel-wise minmax to [-1,1]'
            if kin_y_use_augmented_9ch
            else 'same acc pipeline as 9ch mode: run-level channel-wise minmax to [-1,1] on raw acc; lowpass+resample; sliding windows (Y is ACC only, vel/disp not concatenated)'
        ) + shift_desc
        save_dir = os.path.join(output_base, f'{sbj}_01')
        os.makedirs(save_dir, exist_ok=True)

        logs.append(f'  source fs  : {fs}')
        logs.append(f'  total windows: {n}  ->  {session_n_splits} split(s)')

        total_samples_file = 0
        for split_i, split_idx in enumerate(idx_splits):
            split_session = f'{int(session) + 10 * split_i:02d}'
            split_eeg = eeg_samples[split_idx].astype(np.float32)
            split_y = y_samples[split_idx].astype(np.float32)
            split_meta = [win_meta[j] for j in split_idx]
            split_n = len(split_idx)

            dump_path = os.path.join(save_dir, f'{split_session}.pkl')
            session_data = {
                'EEG': split_eeg,
                'Y': split_y,
                'num_samples': int(split_n),
                'session': split_session,
                'subject': sbj,
                'source_fs': int(fs),
                'eeg_channels': eeg_names,
                'y_names': y_names_out,
                'y_dim': int(split_y.shape[-1]),
                'kin_y_use_augmented_9ch': bool(kin_y_use_augmented_9ch),
                'window_time': float(window_time),
                'seg_freq': int(seg_freq),
                'shift_sec': float(shift_sec),
                'shift_windows': int(round(shift_sec * seg_freq)),
                'window_meta': split_meta,
                'y_preprocess': y_pre,
                'mask_bad_trial_ranges': bool(mask_bad_trial_ranges),
                'filter_by_trial_ranges': bool(filter_by_trial_ranges),
                'trial_filter_mode': trial_filter_mode if filter_by_trial_ranges else None,
            }
            with open(dump_path, 'wb') as f:
                pickle.dump(session_data, f, protocol=4)

            total_samples_file += split_n
            logs.append(
                f'  [{split_i+1}/{session_n_splits}] session={split_session}  '
                f'EEG={split_eeg.shape}  Y={split_y.shape}  -> {dump_path}'
            )

        return {
            'ok': True,
            'idx': idx,
            'subject': sbj,
            'session': session,
            'logs': logs,
            'samples': int(total_samples_file),
            'y_stats_count': y_stats_count,
            'y_stats_sum': y_stats_sum,
            'y_stats_sumsq': y_stats_sumsq,
        }
    except Exception as e:
        logs.append(f'  SKIP due to error: {e}')
        return {
            'ok': False,
            'idx': idx,
            'subject': sbj,
            'session': session,
            'logs': logs,
            'samples': 0,
            'y_stats_count': 0,
            'y_stats_sum': np.zeros(len(current_y_names()), dtype=np.float64),
            'y_stats_sumsq': np.zeros(len(current_y_names()), dtype=np.float64),
            'error': str(e),
        }


def main():
    print('=' * 80)
    print('Freewill Reaching & Grasping preprocessing started')
    print('=' * 80)
    print(f'dataset_base            : {dataset_base}')
    print(f'output_base             : {output_base}')
    print(f'meta_output_dir         : {meta_output_dir}')
    print(f'window_time             : {window_time}s')
    print(f'seg_freq                : {seg_freq} Hz')
    print(f'shift_sec               : {shift_sec}')
    print(f'shift_windows           : {int(round(shift_sec * seg_freq))}  (shift_sec * seg_freq)')
    print(f'eeg_rsfreq              : {eeg_rsfreq} Hz')
    print(f'kin_rsfreq              : {kin_rsfreq} Hz')
    print(f'kin_y_use_augmented_9ch : {kin_y_use_augmented_9ch} (Y dim={9 if kin_y_use_augmented_9ch else 3})')
    print(f'session_n_splits        : {session_n_splits}')
    print(f'available_cpu_count     : {get_available_cpu_count()} (os.cpu_count={os.cpu_count()})')
    print(f'preprocess_num_workers  : {preprocess_num_workers}')
    print(f'mask_bad_trial_ranges   : {mask_bad_trial_ranges}')
    print(f'filter_by_trial_ranges  : {filter_by_trial_ranges}')
    if filter_by_trial_ranges:
        print(f'trial_filter_mode       : {trial_filter_mode}')
    print()

    if trial_filter_mode not in ('inside', 'outside'):
        raise ValueError(f"trial_filter_mode must be 'inside' or 'outside', got {trial_filter_mode}")

    os.makedirs(output_base, exist_ok=True)
    os.makedirs(meta_output_dir, exist_ok=True)

    mat_files = find_session_mat_files(dataset_base)
    print(f'Found {len(mat_files)} session .mat files')
    print()

    processed_count = 0
    skipped_count = 0
    total_samples = 0
    subject_count: Dict[str, int] = {}

    y_dim_stats = len(current_y_names())
    y_stats_count = 0
    y_stats_sum = np.zeros(y_dim_stats, dtype=np.float64)
    y_stats_sumsq = np.zeros(y_dim_stats, dtype=np.float64)

    tasks = [(idx, len(mat_files), mat_path) for idx, mat_path in enumerate(mat_files, 1)]
    max_workers = min(max(1, int(preprocess_num_workers)), get_available_cpu_count(), len(tasks))
    if max_workers <= 1:
        print('Running preprocessing serially.')
        results = [process_one_mat_file(task) for task in tasks]
    else:
        print(f'Running file-level parallel preprocessing with {max_workers} worker processes.')
        # executor.map preserves task order, so logs and floating-point stats are merged
        # in exactly the same mat_files order as the original serial loop.
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            results = list(executor.map(process_one_mat_file, tasks))

    for result in results:
        for line in result['logs']:
            print(line)
        if result['ok']:
            processed_count += 1
            total_samples += result['samples']
            sbj = result['subject']
            subject_count[sbj] = subject_count.get(sbj, 0) + result['samples']
            y_stats_count += result['y_stats_count']
            y_stats_sum += result['y_stats_sum']
            y_stats_sumsq += result['y_stats_sumsq']
        else:
            skipped_count += 1
        print()

    print('=' * 60)
    print('Compute Y stats')
    print('=' * 60)
    if y_stats_count > 0:
        y_mean = y_stats_sum / y_stats_count
        y_var = (y_stats_sumsq / y_stats_count) - (y_mean ** 2)
        y_std = np.sqrt(np.maximum(y_var, 0.0))
        y_std = np.maximum(y_std, 1e-6)

        mean_path = os.path.join(meta_output_dir, 'mean.npy')
        std_path = os.path.join(meta_output_dir, 'std.npy')
        np.save(mean_path, y_mean.astype(np.float32))
        np.save(std_path, y_std.astype(np.float32))

        print(f'y_dim         : {y_dim_stats}')
        print(f'total_frames  : {y_stats_count}')
        print(f'mean saved to : {mean_path}')
        print(f'std saved to  : {std_path}')
        print(f'mean values   : {y_mean}')
        print(f'std values    : {y_std}')
    else:
        print('No Y stats collected.')

    print()
    print('=' * 60)
    print('Done')
    print('=' * 60)
    print(f'processed files: {processed_count}')
    print(f'skipped files  : {skipped_count}')
    print(f'total samples  : {total_samples}')
    print('samples per subject:')
    for sbj in sorted(subject_count.keys(), key=natural_key):
        print(f'  {sbj}: {subject_count[sbj]}')


if __name__ == '__main__':
    main()