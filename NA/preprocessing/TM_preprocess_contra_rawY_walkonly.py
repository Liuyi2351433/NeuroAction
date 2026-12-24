# TM preprocessing for NeuroAction.

import os
import pickle
import re

import mne
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, hilbert

# ============================================================
# Treadmill preprocessing script
# - FIXED EEG channel parsing (strict 60 EEG channels)
# - Kinematic Y (see kin_y_use_augmented_12ch):
#     True  : Y = [6 normalized angles, 6 normalized first-order diff velocities]  (12-dim)
#     False : Y = 6 normalized angles only (same trim / lowpass / resample / minmax / windows)
# ============================================================

# -----------------------------
# paths
# -----------------------------
dataset_base = '/content/dataset/'
output_base = '/content/TM/'
meta_output_dir = '/content/TM_meta/'

# -----------------------------
# EEG config
# -----------------------------
eeg_l_freq = 0.1
eeg_h_freq = 48.0
eeg_rsfreq = 100
eeg_samp_rate = 100
eeg_feature_mode = 'waveform'   # 'waveform' or 'power'
apply_eeg_car = True

# -----------------------------
# KIN config
# -----------------------------
kin_rsfreq = 20
kin_lowpass_freq = 5.0
kin_sample_rate = 100
# True returns six angles and six first differences, each min-max scaled per channel.
# False returns only angles after the same filtering, trimming, resampling, scaling and windowing.
kin_y_use_augmented_12ch = False

# -----------------------------
# shared window config
# -----------------------------
seg_freq = 20
window_time = 2

# protocol: 2 min stand + 15 min walk + 5 min walk+BCI + 2 min stand
trim_start_sec = 120
trim_end_sec = 420

# optional EEG temporal shift against kinematics
shift_sec =0.0

# stats subset; None means all
# These filters only select recordings for the motion mean and standard deviation.
calc_stats_subjects = None
calc_stats_sessions = None

# diagnostics / checks
print_time_diagnostics = False
max_allowed_window_diff = 2
strict_channel_check = True
print_channel_debug = True

# -----------------------------
# constants
# -----------------------------
# original treadmill project maps 4 channels to 4 EOG labels
EOG_CHANNELS = {'HEOL', 'HEOR', 'VEOU', 'VEOL'}

# fixed 60 EEG order aligned with original treadmill code
TM_EEG_ORDER = [
    'FP1', 'FP2',
    'AF7', 'AF3', 'AFZ', 'AF4', 'AF8',
    'F7', 'F5', 'F3', 'F1', 'FZ', 'F2', 'F4', 'F6', 'F8',
    'FT7', 'FC5', 'FC3', 'FC1', 'FCZ', 'FC2', 'FC4', 'FC6', 'FT8',
    'C5', 'C3', 'C1', 'CZ', 'C2', 'C4', 'C6',
    'TP7', 'CP5', 'CP3', 'CP1', 'CPZ', 'CP2', 'CP4', 'CP6', 'TP8',
    'P7', 'P5', 'P3', 'P1', 'PZ', 'P2', 'P4', 'P6', 'P8',
    'PO9', 'PO7', 'PO3', 'POZ', 'PO4', 'PO8', 'PO10',
    'O1', 'OZ', 'O2'
]

DEFAULT_MEASURED_LABELS = ['GHR', 'GKR', 'GAR', 'GHL', 'GKL', 'GAL']
AUGMENTED_Y_NAMES = DEFAULT_MEASURED_LABELS + [f'{x}_VEL' for x in DEFAULT_MEASURED_LABELS]


def current_y_names():
    return list(AUGMENTED_Y_NAMES) if kin_y_use_augmented_12ch else list(DEFAULT_MEASURED_LABELS)


def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', s)]


def sample_generation(data, samp_freq, seg_freq, t):
    """
    data: (C, T)
    return: (num_samples, C, sample_length)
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


def lowpass_filter(data, cutoff_freq, sample_rate, order=4):
    nyq = 0.5 * sample_rate
    normal_cutoff = min(cutoff_freq / nyq, 0.99)
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return filtfilt(b, a, data, axis=0)


def minmax_scale_per_channel_neg1_pos1_time_major(data: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    data: (T, D), normalize each channel independently to [-1, 1]
    """
    arr = np.asarray(data, dtype=np.float64)
    dmin = np.min(arr, axis=0, keepdims=True)
    dmax = np.max(arr, axis=0, keepdims=True)
    denom = np.maximum(dmax - dmin, eps)
    scaled = 2.0 * (arr - dmin) / denom - 1.0
    return scaled.astype(np.float32)


def summarize_dt(times):
    if len(times) < 2:
        return None
    dt = np.diff(times)
    return {
        'min': float(np.min(dt)),
        'max': float(np.max(dt)),
        'mean': float(np.mean(dt)),
        'std': float(np.std(dt)),
    }


def parse_numeric_rows(txt_path):
    rows = []
    with open(txt_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            toks = line.split()
            try:
                vals = [float(x) for x in toks]
                rows.append(vals)
            except ValueError:
                continue
    if not rows:
        raise ValueError(f'No numeric rows found in {txt_path}')
    return np.asarray(rows, dtype=np.float64)


def normalize_channel_label(label: str) -> str:
    lab = label.strip()

    rename_map = {
        'T7': 'FCZ',
        'T8': 'AFZ',
        'TP9': 'VEOU',
        'TP10': 'VEOL',
        'FT9': 'HEOL',
        'FT10': 'HEOR',
    }

    lab = rename_map.get(lab, lab)
    return lab.upper()


def parse_channel_names_from_impedance(trial_dir):
    imp_path = os.path.join(trial_dir, 'impedances-before.txt')
    if not os.path.exists(imp_path):
        return None

    # aligned with original treadmill code: skip first 21 header lines
    skiprows = list(range(21))
    df = pd.read_csv(
        imp_path,
        sep=r'\s*\t\s*',
        skiprows=skiprows,
        engine='python',
        header=None
    )

    if df.shape[1] < 4:
        raise ValueError(f'impedance file format unexpected: {imp_path}, shape={df.shape}')

    df = df.iloc[:, :4].copy()
    df.columns = ['PhysChn', 'Name', 'LabelSet', 'ImpedanceValue']

    names = df['Name'].astype(str).tolist()[:64]
    names = [normalize_channel_label(x) for x in names]
    return names if names else None


def parse_channel_names_from_bvct(trial_dir):
    bvct_path = os.path.join(trial_dir, 'digitizer.bvct')
    if not os.path.exists(bvct_path):
        return None

    with open(bvct_path, 'r', encoding='utf-8', errors='ignore') as f:
        text = f.read()

    labels = [normalize_channel_label(x) for x in re.findall(r'<Name>(.*?)</Name>', text, flags=re.IGNORECASE)]
    return labels if labels else None


def parse_channel_names(trial_dir):
    labels = parse_channel_names_from_impedance(trial_dir)
    source = 'impedances-before.txt'
    if labels is None:
        labels = parse_channel_names_from_bvct(trial_dir)
        source = 'digitizer.bvct'
    if labels is None:
        raise FileNotFoundError(f'Cannot parse channel names in {trial_dir}')
    return labels, source


def build_strict_eeg_mapping(raw_names):
    if len(raw_names) < 64:
        raise ValueError(f'Parsed channel labels fewer than 64: got {len(raw_names)}')

    raw_names = raw_names[:64]
    non_eog = [(i, ch) for i, ch in enumerate(raw_names) if ch not in EOG_CHANNELS]

    name_to_idx = {}
    duplicates = []
    for i, ch in non_eog:
        if ch in name_to_idx:
            duplicates.append(ch)
        else:
            name_to_idx[ch] = i

    missing = [ch for ch in TM_EEG_ORDER if ch not in name_to_idx]
    extras = [ch for _, ch in non_eog if ch not in set(TM_EEG_ORDER)]

    eeg_idx = [name_to_idx[ch] for ch in TM_EEG_ORDER if ch in name_to_idx]
    eeg_names = [ch for ch in TM_EEG_ORDER if ch in name_to_idx]

    debug_info = {
        'raw_names_64': raw_names,
        'num_raw_64': len(raw_names),
        'num_non_eog': len(non_eog),
        'missing': missing,
        'extras': extras,
        'duplicates': duplicates,
        'selected_names': eeg_names,
    }
    return eeg_idx, eeg_names, debug_info


def load_eeg_txt(trial_dir):
    eeg_path = os.path.join(trial_dir, 'eeg.txt')
    arr = parse_numeric_rows(eeg_path)

    # expected: timestamp + 64 channels
    if arr.shape[1] < 65:
        raise ValueError(f'eeg.txt has too few columns: {arr.shape}, expected >= 65')
    if arr.shape[1] > 65:
        arr = arr[:, :65]

    times = arr[:, 0]
    data = arr[:, 1:]   # (T, 64)

    ch_names, source = parse_channel_names(trial_dir)
    eeg_idx, eeg_names, debug_info = build_strict_eeg_mapping(ch_names)

    if print_channel_debug:
        print(f'  channel meta src: {source}')
        print(f'  eeg.txt cols     : {data.shape[1]}')
        print(f'  parsed labels    : {len(ch_names)}')
        print(f'  non-EOG labels   : {debug_info["num_non_eog"]}')
        if debug_info['extras']:
            print(f'  extra labels     : {debug_info["extras"]}')
        if debug_info['duplicates']:
            print(f'  duplicate labels : {debug_info["duplicates"]}')
        if debug_info['missing']:
            print(f'  missing labels   : {debug_info["missing"]}')

    if strict_channel_check:
        if len(eeg_idx) != len(TM_EEG_ORDER):
            raise ValueError(
                f'EEG channel mapping failed: got {len(eeg_idx)} mapped channels, '
                f'expected {len(TM_EEG_ORDER)}. Missing={debug_info["missing"]}, '
                f'Extras={debug_info["extras"]}'
            )

    eeg_data = data[:, eeg_idx]

    if eeg_data.shape[1] != len(TM_EEG_ORDER):
        raise ValueError(f'Final EEG channel count is {eeg_data.shape[1]}, expected {len(TM_EEG_ORDER)}')

    return times, eeg_data, TM_EEG_ORDER[:]


def load_joints_txt(trial_dir):
    joints_path = os.path.join(trial_dir, 'joints.txt')
    with open(joints_path, 'r', encoding='utf-8', errors='ignore') as f:
        lines = [x.rstrip('\n') for x in f]

    header_labels = None
    for line in lines[:5]:
        toks = line.strip().split()
        if len(toks) >= 13 and any(tok.upper().startswith('GH') or tok.upper().startswith('PH') for tok in toks):
            maybe = toks[-12:]
            header_labels = [x.upper() for x in maybe]
            break

    arr = parse_numeric_rows(joints_path)
    times = arr[:, 0]
    vals = arr[:, 1:]

    if vals.shape[1] < 6:
        raise ValueError(f'joints.txt has fewer than 6 joint columns: {joints_path}')

    if header_labels is None or len(header_labels) < vals.shape[1]:
        header_labels = DEFAULT_MEASURED_LABELS + [f'P{i}' for i in range(max(0, vals.shape[1] - 6))]
    else:
        header_labels = header_labels[:vals.shape[1]]

    label_to_idx = {lab: i for i, lab in enumerate(header_labels)}

    measured = []
    for lab in DEFAULT_MEASURED_LABELS:
        if lab in label_to_idx:
            measured.append(vals[:, label_to_idx[lab]])
        else:
            measured = [vals[:, i] for i in range(6)]
            break
    measured = np.stack(measured, axis=1).astype(np.float64)  # (T, 6)
    return times, measured, header_labels


def crop_by_time(times, data, trim_start_sec, trim_end_sec, shift_sec=0.0):
    start_t = times[0] + trim_start_sec - shift_sec
    end_t = times[-1] - trim_end_sec - shift_sec
    mask = (times >= start_t) & (times <= end_t)
    return times[mask], data[mask]


def resample_multichannel(times, data, target_rate):
    """
    times: (T,)
    data: (T, D)
    """
    if len(times) < 2:
        return np.asarray([]), np.zeros((0, data.shape[1]), dtype=np.float32)

    duration = float(times[-1] - times[0])
    if duration <= 0:
        return np.asarray([]), np.zeros((0, data.shape[1]), dtype=np.float32)

    n_new = int(np.floor(duration * target_rate)) + 1
    new_times = times[0] + np.arange(n_new, dtype=np.float64) / float(target_rate)
    out = np.zeros((n_new, data.shape[1]), dtype=np.float32)
    for d in range(data.shape[1]):
        out[:, d] = np.interp(new_times, times, data[:, d]).astype(np.float32)
    return new_times, out


def preprocess_eeg(trial_dir):
    times, eeg_data, eeg_names = load_eeg_txt(trial_dir)

    cropped_times, eeg_crop = crop_by_time(
        times, eeg_data,
        trim_start_sec=trim_start_sec,
        trim_end_sec=trim_end_sec,
        shift_sec=shift_sec,
    )
    if len(cropped_times) == 0:
        raise ValueError(f'No EEG samples left after trimming: {trial_dir}')

    eeg_rs_times, eeg_rs = resample_multichannel(cropped_times, eeg_crop, eeg_rsfreq)
    if len(eeg_rs_times) == 0:
        raise ValueError(f'No EEG samples left after timestamp-based resampling: {trial_dir}')

    if print_time_diagnostics:
        raw_span = float(times[-1] - times[0]) if len(times) >= 2 else 0.0
        crop_span = float(cropped_times[-1] - cropped_times[0]) if len(cropped_times) >= 2 else 0.0
        rs_span = float(eeg_rs_times[-1] - eeg_rs_times[0]) if len(eeg_rs_times) >= 2 else 0.0
        dt_stats = summarize_dt(cropped_times)
        print(f'  EEG raw rows    : {len(times)}, span={raw_span:.3f}s')
        print(f'  EEG cropped rows: {len(cropped_times)}, span={crop_span:.3f}s')
        if dt_stats is not None:
            print(
                '  EEG cropped dt  : '
                f"min={dt_stats['min']:.5f}, max={dt_stats['max']:.5f}, "
                f"mean={dt_stats['mean']:.5f}, std={dt_stats['std']:.5f}"
            )
        print(f'  EEG resampled   : {eeg_rs.shape}, span={rs_span:.3f}s @ {eeg_rsfreq}Hz')

    info = mne.create_info(ch_names=eeg_names, sfreq=eeg_rsfreq, ch_types='eeg')
    raw = mne.io.RawArray(eeg_rs.T, info, verbose='ERROR')
    raw.filter(l_freq=eeg_l_freq, h_freq=eeg_h_freq, method='iir', verbose='ERROR')
    if apply_eeg_car:
        raw.set_eeg_reference('average', projection=False, verbose='ERROR')

    eeg_proc = raw.get_data().astype(np.float32)

    if eeg_feature_mode == 'power':
        analytic = hilbert(eeg_proc, axis=-1)
        eeg_proc = np.log(np.abs(analytic) ** 2 + 1e-8).astype(np.float32)
    elif eeg_feature_mode != 'waveform':
        raise ValueError(f'Unknown eeg_feature_mode: {eeg_feature_mode}')

    eeg_samples = sample_generation(eeg_proc, eeg_rsfreq, seg_freq, window_time)
    return eeg_samples, eeg_names


def preprocess_kin(trial_dir):
    """
    1) load 6 measured joint angles
    2) trim to walk-only period
    3) low-pass + timestamp-resample to kin_rsfreq
    4) channel-wise normalize angles to [-1, 1]
    5) if kin_y_use_augmented_12ch: first-order diff velocity vel[0]=0; minmax velocity; concat -> (T,12)
       else: kin stream is angles only -> (T, 6)
    6) cut windows

    Returns:
        kin_samples: (N, 12, T) or (N, 6, T) per kin_y_use_augmented_12ch
    """
    jt_times, measured_angles, _ = load_joints_txt(trial_dir)

    jt_times, measured_angles = crop_by_time(
        jt_times, measured_angles,
        trim_start_sec=trim_start_sec,
        trim_end_sec=trim_end_sec,
        shift_sec=0.0,
    )
    if len(jt_times) == 0:
        raise ValueError(f'No joint samples left after trimming: {trial_dir}')

    if print_time_diagnostics:
        raw_span = float(jt_times[-1] - jt_times[0]) if len(jt_times) >= 2 else 0.0
        dt_stats = summarize_dt(jt_times)
        print(f'  Y cropped rows  : {len(jt_times)}, span={raw_span:.3f}s')
        if dt_stats is not None:
            print(
                '  Y cropped dt    : '
                f"min={dt_stats['min']:.5f}, max={dt_stats['max']:.5f}, "
                f"mean={dt_stats['mean']:.5f}, std={dt_stats['std']:.5f}"
            )

    if kin_lowpass_freq is not None and kin_lowpass_freq > 0:
        measured_angles = lowpass_filter(measured_angles, kin_lowpass_freq, sample_rate=kin_sample_rate, order=4)

    kin_rs_times, kin_angles_rs = resample_multichannel(jt_times, measured_angles, kin_rsfreq)

    if print_time_diagnostics:
        rs_span = float(kin_rs_times[-1] - kin_rs_times[0]) if len(kin_rs_times) >= 2 else 0.0
        print(f'  Y resampled     : {kin_angles_rs.shape}, span={rs_span:.3f}s @ {kin_rsfreq}Hz')

    kin_angles_norm = minmax_scale_per_channel_neg1_pos1_time_major(kin_angles_rs)  # (T, 6)

    if kin_y_use_augmented_12ch:
        kin_vel = np.zeros_like(kin_angles_norm, dtype=np.float32)
        if kin_angles_norm.shape[0] > 1:
            kin_vel[1:] = kin_angles_norm[1:] - kin_angles_norm[:-1]

        kin_vel_norm = minmax_scale_per_channel_neg1_pos1_time_major(kin_vel)  # (T, 6)
        kin_aug = np.concatenate([kin_angles_norm, kin_vel_norm], axis=1).astype(np.float32)  # (T, 12)
    else:
        kin_aug = kin_angles_norm.astype(np.float32)  # (T, 6)

    kin_samples = sample_generation(kin_aug.T, kin_rsfreq, seg_freq, window_time)  # (N, C, T)
    return kin_samples.astype(np.float32)


def find_trial_dirs(dataset_base):
    trial_dirs = []
    if not os.path.isdir(dataset_base):
        raise FileNotFoundError(f'dataset_base does not exist: {dataset_base}')

    for name in sorted(os.listdir(dataset_base), key=natural_key):
        full = os.path.join(dataset_base, name)
        if not os.path.isdir(full):
            continue
        if os.path.exists(os.path.join(full, 'eeg.txt')) and os.path.exists(os.path.join(full, 'joints.txt')):
            trial_dirs.append(full)

    if not trial_dirs:
        for root, _, files in os.walk(dataset_base):
            if 'eeg.txt' in files and 'joints.txt' in files:
                trial_dirs.append(root)
        trial_dirs = sorted(trial_dirs, key=natural_key)

    if not trial_dirs:
        raise FileNotFoundError(f'No trial directories with eeg.txt and joints.txt found under {dataset_base}')

    return trial_dirs


def parse_subject_session_from_dirname(trial_dir):
    base = os.path.basename(trial_dir.rstrip('/\\'))
    m = re.search(r'SL(\d+)[-_]?T(\d+)', base, flags=re.IGNORECASE)
    if m:
        sbj = m.group(1).zfill(2)
        sess = m.group(2).zfill(2)
        return sbj, sess
    return '00', base


def main():
    print('=' * 80)
    print('Treadmill preprocessing started (fixed EEG, configurable Y dim)')
    print('=' * 80)
    print(f'dataset_base   : {dataset_base}')
    print(f'output_base    : {output_base}')
    print(f'meta_output_dir: {meta_output_dir}')
    print(f'window_time    : {window_time}s')
    print(f'seg_freq       : {seg_freq} Hz')
    print(f'trim_start_sec : {trim_start_sec}')
    print(f'trim_end_sec   : {trim_end_sec}')
    print(f'shift_sec      : {shift_sec}')
    print(f'eeg channels   : {len(TM_EEG_ORDER)} fixed channels')
    print(f'kin_y_use_augmented_12ch: {kin_y_use_augmented_12ch} (Y dim={12 if kin_y_use_augmented_12ch else 6})')
    print()

    os.makedirs(output_base, exist_ok=True)
    os.makedirs(meta_output_dir, exist_ok=True)

    trial_dirs = find_trial_dirs(dataset_base)
    print(f'Found {len(trial_dirs)} trial folders')
    print()

    processed_count = 0
    skipped_count = 0
    total_samples = 0
    subject_count = {}

    y_dim_stats = len(current_y_names())
    y_stats_count = 0
    y_stats_sum = np.zeros(y_dim_stats, dtype=np.float64)
    y_stats_sumsq = np.zeros(y_dim_stats, dtype=np.float64)

    for idx, trial_dir in enumerate(trial_dirs, 1):
        sbj, session = parse_subject_session_from_dirname(trial_dir)
        print(f'[{idx}/{len(trial_dirs)}] Processing {os.path.basename(trial_dir)} -> subject={sbj}, session={session}')

        try:
            eeg_samples, eeg_names = preprocess_eeg(trial_dir)
            kin_samples = preprocess_kin(trial_dir)

            kin_samples = np.transpose(kin_samples, (0, 2, 1))  # (N, T, 12)

            n_eeg = eeg_samples.shape[0]
            n_kin = kin_samples.shape[0]
            min_n = min(n_eeg, n_kin)
            max_diff = abs(n_eeg - n_kin)

            print(f'  window counts  : EEG={n_eeg}, Y={n_kin}, diff={max_diff}')

            if max_diff > max_allowed_window_diff:
                raise ValueError(f'sample count mismatch too large: EEG={n_eeg}, KIN={n_kin}')

            eeg_samples = eeg_samples[:min_n]
            kin_samples = kin_samples[:min_n]

            if min_n == 0:
                raise ValueError('zero aligned samples')

            should_calc_stats = True
            if calc_stats_subjects is not None and sbj not in calc_stats_subjects:
                should_calc_stats = False
            if calc_stats_sessions is not None and session not in calc_stats_sessions:
                should_calc_stats = False

            if should_calc_stats:
                y_flat = kin_samples.reshape(-1, kin_samples.shape[-1]).astype(np.float64)
                if y_flat.shape[1] != y_dim_stats:
                    raise ValueError(f'KIN dim changed across files: got {y_flat.shape[1]}, expected {y_dim_stats}')
                y_stats_count += y_flat.shape[0]
                y_stats_sum += y_flat.sum(axis=0)
                y_stats_sumsq += (y_flat ** 2).sum(axis=0)

            save_dir = os.path.join(output_base, f'{sbj}_01')
            os.makedirs(save_dir, exist_ok=True)
            dump_path = os.path.join(save_dir, f'{session}.pkl')

            y_names_out = current_y_names()
            y_pre = (
                'channel-wise minmax to [-1,1] on resampled 6 angles; first-order diff velocity with vel[0]=0; channel-wise minmax to [-1,1] on velocity'
                if kin_y_use_augmented_12ch
                else 'channel-wise minmax to [-1,1] on resampled 6 angles only (no velocity concat; same trim/lowpass/resample/windowing as 12ch mode)'
            )
            session_data = {
                'EEG': eeg_samples.astype(np.float32),   # (N, 60, 200)
                'Y': kin_samples.astype(np.float32),     # (N, 40, 12) or (N, 40, 6)
                'num_samples': int(min_n),
                'session': session,
                'subject': sbj,
                'eeg_channels': eeg_names,
                'measured_angle_names': DEFAULT_MEASURED_LABELS,
                'y_names': y_names_out,
                'y_dim': int(kin_samples.shape[-1]),
                'kin_y_use_augmented_12ch': bool(kin_y_use_augmented_12ch),
                'y_preprocess': y_pre,
            }
            with open(dump_path, 'wb') as f:
                pickle.dump(session_data, f, protocol=4)

            processed_count += 1
            total_samples += int(min_n)
            subject_count[sbj] = subject_count.get(sbj, 0) + int(min_n)

            print(f'  EEG   : {eeg_samples.shape}')
            print(f'  Y     : {kin_samples.shape}')
            print(f'  saved : {dump_path}')
            print()

        except Exception as e:
            skipped_count += 1
            print(f'  SKIP due to error: {e}')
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
    for sbj in sorted(subject_count.keys()):
        print(f'  {sbj}: {subject_count[sbj]}')


if __name__ == '__main__':
    main()