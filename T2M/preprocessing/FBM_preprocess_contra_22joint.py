# FBM preprocessing for NeuroAction.

import multiprocessing as mp
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mne
import numpy as np
import scipy.io
import torch
from scipy.interpolate import interp1d
from scipy.signal import butter, filtfilt, hilbert

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from T2M.preprocessing.convert_fbm_to_amass_format import convert_fbm_kin_file_to_amass
from T2M.preprocessing.sd_sk import joints_num, kinematic_chain, n_raw_offsets, process_file
from T2M.utils.skeleton import Skeleton

# Load the optional SkeletonDiffusion skeleton for input-space conversion.
# Try the local package first, then a sibling checkout.
try:
    # Look for SkeletonDiffusion-main under the project root.
    skeleton_diffusion_path = os.path.join(os.path.dirname(__file__), '..', '..', 'SkeletonDiffusion-main')
    if os.path.exists(skeleton_diffusion_path) and skeleton_diffusion_path not in sys.path:
        sys.path.insert(0, skeleton_diffusion_path)
    from src.data import create_skeleton
    SKELETON_AVAILABLE = True
except ImportError:
    # Fall back to the parent of the project root.
    try:
        skeleton_diffusion_path = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'SkeletonDiffusion-main')
        if os.path.exists(skeleton_diffusion_path) and skeleton_diffusion_path not in sys.path:
            sys.path.insert(0, skeleton_diffusion_path)
        from src.data import create_skeleton
        SKELETON_AVAILABLE = True
    except ImportError:
        print("⚠️  警告: 无法导入create_skeleton，将跳过input space转换")
        SKELETON_AVAILABLE = False
        create_skeleton = None

# ============================================================================
# Data paths
# ============================================================================
# Directory containing the raw FBM MAT files.
# Keep the trailing slash because filenames are appended directly.
dataset_base = '/content/dataset_f/'
# dataset_base = '/EEG_TOP/FBM/'

# Session output directory
# Option 1. Colab path used by the data loaders.
output_base = '/content/FBM/'
# Option 2. Local dataset directory under the project root.
# output_base = './dataset/'
# Option 3. Custom path.
# output_base = 'F:/eeg_top/FBM/FBM_59ch/'

# Directory for mean.npy and std.npy.
# Option 1. Default path used by the data loaders.
meta_output_dir = '/content/FBM_meta/'
# Option 2. Place the statistics next to the session output directory.
# meta_output_dir = os.path.join(os.path.dirname(output_base.rstrip('/')), 'meta')
# Option 3. Custom path.
# meta_output_dir = 'F:/eeg_top/FBM/meta'
# ============================================================================

channel_names = {}

standard_1020 = [
    'FP1', 'FPZ', 'FP2', 
    'AF9', 'AF7', 'AF5', 'AF3', 'AF1', 'AFZ', 'AF2', 'AF4', 'AF6', 'AF8', 'AF10', \
    'F9', 'F7', 'F5', 'F3', 'F1', 'FZ', 'F2', 'F4', 'F6', 'F8', 'F10', \
    'FT9', 'FT7', 'FC5', 'FC3', 'FC1', 'FCZ', 'FC2', 'FC4', 'FC6', 'FT8', 'FT10', \
    'T9', 'T7', 'C5', 'C3', 'C1', 'CZ', 'C2', 'C4', 'C6', 'T8', 'T10', \
    'TP9', 'TP7', 'CP5', 'CP3', 'CP1', 'CPZ', 'CP2', 'CP4', 'CP6', 'TP8', 'TP10', \
    'P9', 'P7', 'P5', 'P3', 'P1', 'PZ', 'P2', 'P4', 'P6', 'P8', 'P10', \
    'PO9', 'PO7', 'PO5', 'PO3', 'PO1', 'POZ', 'PO2', 'PO4', 'PO6', 'PO8', 'PO10', \
    'O1', 'OZ', 'O2', 'O9', 'CB1', 'CB2', \
    'IZ', 'O10', 'T3', 'T5', 'T4', 'T6', 'M1', 'M2', 'A1', 'A2', \
    'T1', 'T2', 'I1', 'I2', 'HEO', 'VEO', 'ECG', 'EMG', \
    'F3-C3', 'F4-C4', 'F7-T3', 'F8-T4', 'FP1-F3', 'P3-O1', 'P4-O2', 'T3-T5', 'T4-T6', \
    'C3-P3', 'C4-A1', 'C4-P4', 'F2-F4'
]


GPP_ch_names = ['FP1', 'FZ', 'F3', 'F7', 'FC5', 'FC1', 'C3', 'T7', 'CP5', 'CP1',
                'PZ', 'P3', 'P7', 'O1', 'OZ', 'O2', 'P4', 'P8', 'CP6', 'CP2',
                'CZ', 'C4', 'T8', 'FC6', 'FC2', 'F4', 'F8', 'FP2', 'AF7', 'AF3',
                'AFZ', 'F1', 'F5', 'FT7', 'FC3', 'C1', 'C5', 'TP7', 'CP3', 'P1',
                'P5', 'PO7', 'PO3', 'POZ', 'PO4', 'PO8', 'P6', 'P2', 'CPZ', 'CP4',
                'TP8', 'C6', 'C2', 'FC4', 'FT8', 'F6', 'AF8', 'AF4', 'F2']

FBM_ch_names = ['FP1', 'FP2', 'AF7', 'AF3', 'AFZ', 'AF4', 'AF8', 'F7', 'F5', 'F3', \
               'F1', 'FZ', 'F2', 'F4', 'F6', 'F8', 'FT7', 'FC5', 'FC3', 'FC1', \
                'FCZ', 'FC2', 'FC4', 'FC6', 'FT8', 'T7', 'C5', 'C3', 'C1', 'CZ', \
                'C2', 'C4', 'C6', 'T8', 'TP7', 'CP5', 'CP3', 'CP1', 'CPZ', 'CP2', \
                'CP4', 'CP6', 'TP8', 'P7', 'P5', 'P3', 'P1', 'PZ', 'P2', 'P4', \
                'P6', 'P8', 'PO7', 'PO3', 'POZ', 'PO4', 'PO8', 'O1', 'OZ', 'O2']

EEG_order = ['FP1', 'FP2', 'AF7', 'AF3', 'AFZ', 'AF4', 'AF8', 'F7', 'F5', 'F3', \
               'F1', 'FZ', 'F2', 'F4', 'F6', 'F8', 'FT7', 'FC5', 'FC3', 'FC1', \
                'FCZ', 'FC2', 'FC4', 'FC6', 'FT8', 'T7', 'C5', 'C3', 'C1', 'CZ', \
                'C2', 'C4', 'C6', 'T8', 'TP7', 'CP5', 'CP3', 'CP1', 'CPZ', 'CP2', \
                'CP4', 'CP6', 'TP8', 'P7', 'P5', 'P3', 'P1', 'PZ', 'P2', 'P4', \
                'P6', 'P8', 'PO7', 'PO3', 'POZ', 'PO4', 'PO8', 'O1', 'OZ', 'O2'
            ]
# joint_names = ['jL5S1', 'jL4L3', 'jL1T12', 'jT9T8', 'jT1C7', 'jC1Head', \
#                     'jRightC7Shoulder', 'jRightShoulder', 'jRightElbow', 'jRightWrist', \
#                     'jLeftC7Shoulder', 'jLeftShoulder', 'jLeftElbow', 'jLeftWrist', \
#                     'jRightHip', 'jRightKnee', 'jRightAnkle', 'jRightBallFoot', \
#                     'jLeftHip', 'jLeftKnee', 'jLeftAnkle', 'jLeftBallFoot']
joint_names = ['jRightHip', 'jRightKnee', 'jRightAnkle', 'jRightBallFoot', \
                    'jLeftHip', 'jLeftKnee', 'jLeftAnkle', 'jLeftBallFoot']
EOG_channels = ['VEO', 'HEO']
for dim in ['X', 'Y', 'Z']:
    for name in joint_names:
        standard_1020.append(name + dim)
eeg_l_freq = 0.1
eeg_h_freq = 48.0
eeg_rsfreq = 100
eeg_samp_rate = 1000

emg_l_freq = 5
emg_h_freq = 200
emg_rsfreq = 500
emg_samp_rate = 1000

eog_l_freq = 0.1
eog_h_freq = 75.0
eog_rsfreq = 200
eog_samp_rate = 1000

kin_rsfreq = 20
klf=5.0
seg_freq = 2
window_time = 2

# At seg_freq=20, per-window skeleton processing dominates runtime.
# Set 1 for serial processing or try 2 to 4 workers on Colab.
std_skeleton_workers = 12

# Remove stationary portions at both ends of each session.
trim_start_sec = 10  # Trim the first 10 seconds.
trim_end_sec = 8     # Trim the last 8 seconds.

# EEG time shift in seconds.
# Positive values select earlier EEG samples and negative values select later samples.
# Experimental range [-0.2, 0.8], with 0.0 for no shift.
# Keep trim_start_sec > shift_sec and trim_end_sec > -shift_sec.
shift_sec = 0 # EEG offset in seconds.

# EEG feature mode
# 'waveform' preserves the time-domain signal.
# 'power' uses the log of the squared Hilbert envelope.
# The main experiments use waveforms. Power is available for ablations.
eeg_feature_mode = 'waveform'  # Choose 'waveform' or 'power'.

# Select the subjects and sessions used for the motion mean and standard deviation.
# None includes all available values for that filter.
calc_stats_subjects = None  # Example ['02', '03', '04'] or None for all subjects.
calc_stats_sessions = None  # Example ['01', '02', '03'] or None for all sessions.

print("=" * 60)
print("Step 1: 读取通道配置信息...")
print("=" * 60)
for file in os.listdir(dataset_base):
    if not file.endswith('.bvct'):
        continue
    sbj = file.split('-')[0].split('_')[-1]
    channel_names[sbj] = []
    with open(dataset_base + file, 'r') as f:
        lines = f.readlines()[:640]
        for i in range(len(lines)):
            lines[i] = lines[i].replace(' ', ',')
            if not '<Name>' in lines[i]:
                continue
            channel_name = lines[i].split('<Name>')[1].split('</Name>')[0]
            if (not channel_name.upper() in standard_1020) or channel_name.upper() == 'A1' or channel_name.upper() == 'A2':
                # print(channel_name.upper())
                continue
            if channel_name.upper() == 'FT9':
                channel_name = 'AFZ'
            if channel_name.upper() == 'FT10':
                channel_name = 'FCZ'
            channel_names[sbj].append(channel_name.upper())
    print(f"  被试 {sbj}: 找到 {len(channel_names[sbj])} 个通道")
print(f"完成！共读取 {len(channel_names)} 个被试的通道配置")
print()

info = mne.create_info(ch_names=GPP_ch_names, sfreq=1000, ch_types='eeg')    


def _profile_seconds(start_time):
    return time.perf_counter() - start_time


def _print_profile(title, timings, indent="    "):
    total = sum(timings.values())
    parts = []
    for name, seconds in timings.items():
        ratio = (seconds / total * 100.0) if total > 0 else 0.0
        parts.append(f"{name}={seconds:.2f}s({ratio:.1f}%)")
    print(f"{indent}[TIME] {title}: total={total:.2f}s | " + " | ".join(parts))


def get_available_cpu_count():
    """Return visible CPU cores in Colab/Linux, falling back to os.cpu_count()."""
    if hasattr(os, "sched_getaffinity"):
        try:
            return len(os.sched_getaffinity(0))
        except Exception:
            pass
    return os.cpu_count() or 1


def build_tgt_offsets(std_id="000021", std_dir=Path(__file__).resolve().parents[1] / "visualization" / "example"):
    """Cache the target skeleton offsets once per KIN file instead of per window."""
    std_path = os.path.join(std_dir, f"{std_id}.npy")
    example_data = np.load(std_path)
    if example_data.ndim == 2:
        example_data = example_data.reshape(len(example_data), -1, 3)
    if example_data.shape[1] > joints_num:
        example_data = example_data[:, :joints_num, :]
    example_data_t = torch.from_numpy(example_data).float()
    tgt_skel = Skeleton(n_raw_offsets, kinematic_chain, 'cpu')
    return tgt_skel.get_offsets_joints(example_data_t[0])


_STD_SKELETON_TGT_OFFSETS = None


def _init_std_skeleton_worker(tgt_offsets):
    global _STD_SKELETON_TGT_OFFSETS
    _STD_SKELETON_TGT_OFFSETS = tgt_offsets


def _process_std_skeleton_window(window_data):
    tgt_offsets = _STD_SKELETON_TGT_OFFSETS
    if tgt_offsets is None:
        raise RuntimeError("std_skeleton worker was not initialized with target offsets.")
    vec_window, global_positions_window, _positions_local, _l_velocity = process_file(
        window_data,
        0.002,
        tgt_offsets,
    )
    return vec_window.T, global_positions_window


def sample_generation(data, samp_freq, seg_freq, t):
    """Split a (C, T) array of channels and time points into fixed-length windows.

    samp_freq is the sampling rate in Hz, seg_freq is the number of windows
    started per second and t is the duration of each window in seconds.
    Return an array of shape (num_samples, C, samp_freq * t).
    """
    C, T = data.shape

    # Number of time points per window.
    sample_length = samp_freq * t

    # Count complete windows and discard any partial tail.
    num_samples = (T - sample_length ) // int(samp_freq / seg_freq) + 1

    # Store windows as float32 to reduce memory and disk usage.
    samples = np.zeros((num_samples, C, sample_length), dtype=np.float32)

    # Fill each window from its start index.
    for i in range(num_samples):
        start_idx = int(i * (samp_freq / seg_freq))
        end_idx = start_idx + sample_length

        samples[i] = data[:, start_idx:end_idx]

    return samples

def process_fbm_eeg(eeg_data, fbm_order, target_order):
    """Remove FCZ from the 60 FBM channels and reorder the other 59 for GPP.

    eeg_data has shape (60, T). fbm_order gives the corresponding channel
    names and target_order specifies the output order (GPP_ch_names).
    Return the reordered EEG array of shape (59, T).
    """
    # 1. Remove FCZ.
    if 'FCZ' in fbm_order:
        idx_fcz = fbm_order.index('FCZ')
        eeg_data = np.delete(eeg_data, idx_fcz, axis=0)
        fbm_order = fbm_order[:idx_fcz] + fbm_order[idx_fcz+1:]

    # 2. Map each remaining channel name to its index.
    ch_to_idx = {ch: i for i, ch in enumerate(fbm_order)}

    # 3. Arrange the channels in target_order.
    eeg_out = np.stack([eeg_data[ch_to_idx[ch]] for ch in target_order], axis=0)

    return eeg_out

def preprocessing_EEG(eeg_file, eeg_l_freq=0.1, eeg_h_freq=75.0, eeg_rsfreq=200, eeg_samp_rate=1000, seg_freq=10, t=2, trim_start_sec=10, trim_end_sec=8, shift_sec=0.0, feature_mode='waveform'):
    """Filter, resample and window an EEG recording.

    eeg_file identifies the input recording under dataset_base. eeg_l_freq
    and eeg_h_freq specify the lower and upper band-pass edges in Hz.
    eeg_samp_rate and eeg_rsfreq are the original and target rates in Hz.
    Start seg_freq windows per second, each t seconds long.

    trim_start_sec and trim_end_sec remove 10 and 8 seconds by default.
    A positive shift_sec selects earlier EEG and a negative value selects
    later EEG. For the experimental range [-0.2, 0.8] seconds, keep
    trim_start_sec > shift_sec and trim_end_sec > -shift_sec.

    feature_mode selects 'waveform' or log instantaneous 'power'.
    Return windows of shape (num_samples, C, eeg_rsfreq * t).
    """
    timings = {}
    t_stage = time.perf_counter()
    mat = scipy.io.loadmat(dataset_base + eeg_file)
    eeg_data = mat['eeg'][0][0]['rawdata']  # (60, T)
    original_shape = eeg_data.shape
    eeg_data = process_fbm_eeg(eeg_data, channel_names[sbj], GPP_ch_names)
    timings["load+reorder"] = _profile_seconds(t_stage)
    
    # Trim both stationary segments and apply the requested EEG time shift.
    t_stage = time.perf_counter()
    trim_start_frames = int(np.round(trim_start_sec * eeg_samp_rate))
    trim_end_frames = int(np.round(trim_end_sec * eeg_samp_rate))
    shift_frames = int(np.round(shift_sec * eeg_samp_rate))
    total_frames = eeg_data.shape[1]
    
    # Compute the shifted interval.
    start_idx = trim_start_frames - shift_frames  # Positive shifts select earlier samples.
    end_idx = total_frames - trim_end_frames - shift_frames
    
    # Reject empty or out-of-bounds intervals.
    if start_idx < 0 or end_idx > total_frames or start_idx >= end_idx:
        raise ValueError(
            f"截取参数非法: total_frames={total_frames}, "
            f"trim_start={trim_start_frames}, trim_end={trim_end_frames}, shift={shift_frames}, "
            f"计算得到 start_idx={start_idx}, end_idx={end_idx}。"
            f"请确保: trim_start_sec > shift_sec, trim_end_sec > -shift_sec"
        )
    
    eeg_data = eeg_data[:, start_idx:end_idx]
    timings["trim+shift"] = _profile_seconds(t_stage)
    
    # Report the retained duration.
    shift_info = ""
    if shift_sec != 0:
        direction = "前移" if shift_sec > 0 else "后移"
        shift_info = f", EEG {direction}{abs(shift_sec)}秒({abs(shift_frames)}帧)"
    print(f"    [TRIM+SHIFT] 去掉前面{trim_start_sec}秒({trim_start_frames}帧)和结尾{trim_end_sec}秒({trim_end_frames}帧){shift_info}, "
          f"剩余: {eeg_data.shape[1]}帧 ({eeg_data.shape[1]/eeg_samp_rate:.2f}秒)")
    # channel_order = channel_names[sbj]
    # ordered_data = []
    # for channel in standard_1020:
    #     if channel in channel_order:
    #         idx = channel_order.index(channel)
    #         ordered_data.append(eeg_data[idx])
    # eeg_data = np.array(ordered_data)
    # print(eeg_data.shape)
    t_stage = time.perf_counter()
    eeg_mne_data = mne.io.RawArray(eeg_data, info)
    timings["mne_raw"] = _profile_seconds(t_stage)
    # Apply the configured EEG band-pass filter.
    t_stage = time.perf_counter()
    eeg_mne_data.filter(l_freq=eeg_l_freq, h_freq=eeg_h_freq, method='iir')
    timings["bandpass"] = _profile_seconds(t_stage)
    # Apply a notch filter at 50Hz to remove power line noise
    t_stage = time.perf_counter()
    eeg_mne_data.notch_filter(freqs=50, method='iir')
    timings["notch"] = _profile_seconds(t_stage)
    # Apply the common average reference.
    t_stage = time.perf_counter()
    eeg_mne_data.set_eeg_reference('average', projection=False)
    timings["avg_ref"] = _profile_seconds(t_stage)


    # Resample the EEG data
    t_stage = time.perf_counter()
    eeg_mne_data.resample(eeg_rsfreq, npad="auto")
    timings["resample"] = _profile_seconds(t_stage)

    t_stage = time.perf_counter()
    eeg_data = eeg_mne_data.get_data()
    del eeg_mne_data
    timings["get_data"] = _profile_seconds(t_stage)
    
    # ============================================================
    # Select waveform or instantaneous power features.
    # ============================================================
    if feature_mode == 'power':
        print(f"    [FEATURE] 计算瞬时功率（Hilbert包络）...")
        
        # Compute the analytic signal with the Hilbert transform.
        # analytic_signal = signal + j * hilbert_transform(signal)
        t_stage = time.perf_counter()
        analytic = hilbert(eeg_data, axis=-1)  # [C, T]
        
        # Instantaneous power is the squared envelope.
        # power = |analytic_signal|^2
        power_data = np.abs(analytic) ** 2  # [C, T]
        
        # Compress the range to reduce the influence of extreme values.
        # Add 1e-8 to avoid log(0).
        power_data = np.log(power_data + 1e-8)  # [C, T]
        timings["feature_power"] = _profile_seconds(t_stage)
        
        print(f"    [FEATURE] 功率数据: shape={power_data.shape}, "
              f"range=[{power_data.min():.2f}, {power_data.max():.2f}]")
        
        # Window the power features.
        t_stage = time.perf_counter()
        eeg_samples = sample_generation(power_data, eeg_rsfreq, seg_freq, t)
        timings["cut_windows"] = _profile_seconds(t_stage)
        
    elif feature_mode == 'waveform':
        # Window the resampled waveforms (default).
        t_stage = time.perf_counter()
        eeg_samples = sample_generation(eeg_data, eeg_rsfreq, seg_freq, t)
        timings["cut_windows"] = _profile_seconds(t_stage)
        
    else:
        raise ValueError(f"未知的feature_mode: {feature_mode}。可选: 'waveform' 或 'power'")
    
    _print_profile("EEG stages", timings)
    return eeg_samples


def lowpass_filter_kin(data, cutoff_freq, sample_rate):
    """Apply a zero-phase low-pass filter to [T, 22, 3] joint coordinates.

    cutoff_freq and sample_rate are in Hz. The reference implementation
    in wayeegdal_dataloader.py uses a 2 Hz cutoff. The output retains the
    input shape.
    """
    # Design a Butterworth low-pass filter.
    nyq = 0.5 * sample_rate
    normal_cutoff = cutoff_freq / nyq
    b, a = butter(4, normal_cutoff, btype='low', analog=False)
    
    # Filter each joint coordinate independently in both directions.
    filtered_data = np.zeros_like(data)
    for j in range(data.shape[1]):  # Iterate over 22 joints.
        for d in range(data.shape[2]):  # Iterate over X, Y and Z.
            filtered_data[:, j, d] = filtfilt(b, a, data[:, j, d])
    
    return filtered_data



def preprocessing_KIN(kin_file, kin_rsfreq=10, seg_freq=10, t=2, kin_lowpass_freq=2.0, trim_start_sec=10, trim_end_sec=8):
    """Prepare windows of FBM kinematics for the HumanML3D motion representation.

    Convert kin_file to AMASS coordinates, trim the stationary intervals,
    low-pass filter each trajectory and interpolate to kin_rsfreq Hz.
    Start seg_freq windows per second, each t seconds long. kin_lowpass_freq
    is the cutoff in Hz. The function defaults to 10 Hz resampling and a
    2 Hz cutoff, while the caller supplies the experiment settings.
    trim_start_sec and trim_end_sec default to 10 and 8 seconds.

    Standardize the skeleton separately for each window, placing the initial
    root at XZ = 0 and the floor at Y = 0. Defer z-score normalization to
    the data loader.

    For N windows of length L, return three arrays. The first holds motion
    features of shape (N, 263, L), with the last frame repeated to pad
    the L - 1 velocity samples. The other two hold standardized global
    positions and unstandardized joint positions of shape (N, 22, 3, L).
    The session loop moves time to axis 1 before saving vec and global.
    """
    # 1. Convert joint order and coordinates to the 22-joint AMASS format.
    timings = {}
    t_stage = time.perf_counter()
    amass_data, metadata = convert_fbm_kin_file_to_amass(
        kin_file=dataset_base + kin_file,
        output_file=None,
        convert_coords=True,  # Use AMASS coordinates.
    )  # [T, 22, 3]
    kin_samp_rate = float(metadata.get("fps", 30.0))
    T = amass_data.shape[0]
    timings["convert_amass"] = _profile_seconds(t_stage)
    
    # 2. Trim stationary intervals at the start and end.
    t_stage = time.perf_counter()
    trim_start_frames = int(np.round(trim_start_sec * kin_samp_rate))
    trim_end_frames = int(np.round(trim_end_sec * kin_samp_rate))
    
    if trim_start_frames + trim_end_frames >= T:
        raise ValueError(
            f"截取长度超过总长度: 总长度={T}帧, "
            f"要去掉前面{trim_start_frames}帧和结尾{trim_end_frames}帧。"
        )
    
    amass_data = amass_data[trim_start_frames:T - trim_end_frames]
    T = amass_data.shape[0]  # Update the frame count.
    timings["trim"] = _profile_seconds(t_stage)
    print(f"    [TRIM] 去掉前面{trim_start_sec}秒({trim_start_frames}帧)和结尾{trim_end_sec}秒({trim_end_frames}帧), "
          f"剩余: {T}帧 ({T/kin_samp_rate:.2f}秒)")
    
    # 3. Apply the configured low-pass filter.

    # The reference implementation in wayeegdal_dataloader.py uses 2 Hz.
    # Keep the cutoff below the target Nyquist frequency when downsampling.
    t_stage = time.perf_counter()
    if kin_lowpass_freq is not None and kin_lowpass_freq > 0:
        # Limit the cutoff before downsampling to reduce aliasing.
        if kin_rsfreq < kin_samp_rate:
            nyquist_new = kin_rsfreq / 2.0
            effective_cutoff = min(kin_lowpass_freq, nyquist_new * 0.8)  # Leave a 20% margin below Nyquist.
            if effective_cutoff < kin_lowpass_freq:
                print(f"    ⚠️  向下重采样 ({kin_samp_rate}Hz -> {kin_rsfreq}Hz): 调整低通滤波截止频率 {kin_lowpass_freq}Hz -> {effective_cutoff:.2f}Hz")
            amass_data = lowpass_filter_kin(amass_data, effective_cutoff, kin_samp_rate)
        else:
            amass_data = lowpass_filter_kin(amass_data, kin_lowpass_freq, kin_samp_rate)
    timings["lowpass"] = _profile_seconds(t_stage)

    # 4. Resample to kin_rsfreq Hz while preserving shape [T, 22, 3].
    # Interpolate linearly on the new time grid.
    t_stage = time.perf_counter()
    time_original = np.linspace(0, T / kin_samp_rate, T).flatten()
    num_new_samples = int(T * kin_rsfreq / kin_samp_rate)
    time_new = np.linspace(0, T / kin_samp_rate, num_new_samples)
    
    # Allocate [num_new_samples, 22, 3].
    kin_data_resampled = np.zeros((num_new_samples, 22, 3), dtype=np.float32)
    
    # Interpolate each joint coordinate separately.
    for joint_idx in range(22):
        for coord_idx in range(3):
            y = amass_data[:, joint_idx, coord_idx].flatten()
            interp_func = interp1d(time_original, y, kind='linear', fill_value="extrapolate")
            kin_data_resampled[:, joint_idx, coord_idx] = interp_func(time_new)
    timings["resample_interp"] = _profile_seconds(t_stage)
    
    # 5. Window the resampled motion before skeleton standardization.
    # Move time to the last axis for slicing (22, 3, T).
    t_stage = time.perf_counter()
    kin_data_resampled_transposed = kin_data_resampled.transpose(1, 2, 0)  # [22, 3, T]
    
    # Flatten to (C, T) with C = 22 * 3 = 66.
    C = 22 * 3
    kin_data_resampled_flat = kin_data_resampled_transposed.reshape(C, num_new_samples)  # [66, T]
    
    # Build fixed windows of shape (num_samples, C, samp_freq * t).
    kin_samples_flat = sample_generation(kin_data_resampled_flat, kin_rsfreq, seg_freq, t)
    # kin_samples_flat: [num_samples, 66, samp_freq * t]
    timings["cut_windows"] = _profile_seconds(t_stage)
    
    # Restore joint dimensions (num_samples, 22, 3, window_length).
    t_stage = time.perf_counter()
    num_samples_kin = kin_samples_flat.shape[0]
    window_length = kin_samples_flat.shape[2]
    kin_samples_reshaped = kin_samples_flat.reshape(num_samples_kin, 22, 3, window_length)
    # Keep float32 to limit memory use.
    kin_samples_reshaped = kin_samples_reshaped.astype(np.float32)
    timings["reshape"] = _profile_seconds(t_stage)
    
    # 6. Standardize the skeleton separately in each window.
    # Collect feature and position windows.
    vec_samples_list = []
    global_samples_list = []
    
    # Compute reference offsets once to avoid loading the same skeleton for each window.
    t_stage = time.perf_counter()
    tgt_offsets = build_tgt_offsets(std_id="000021")
    timings["build_tgt_offsets"] = _profile_seconds(t_stage)

    # executor.map preserves the original window order.
    t_stage = time.perf_counter()
    window_iter = [
        kin_samples_reshaped[sample_idx].transpose(2, 0, 1)
        for sample_idx in range(num_samples_kin)
    ]
    max_workers = min(max(1, int(std_skeleton_workers)), get_available_cpu_count(), num_samples_kin)
    use_parallel = max_workers > 1 and "fork" in mp.get_all_start_methods()
    if use_parallel:
        print(f"    [STD] std_skeleton窗口并行: workers={max_workers}, windows={num_samples_kin}")
        ctx = mp.get_context("fork")
        with ProcessPoolExecutor(
            max_workers=max_workers,
            mp_context=ctx,
            initializer=_init_std_skeleton_worker,
            initargs=(tgt_offsets,),
        ) as executor:
            for vec_window_T, global_positions_window in executor.map(_process_std_skeleton_window, window_iter):
                vec_samples_list.append(vec_window_T)
                global_samples_list.append(global_positions_window)
    else:
        if max_workers > 1:
            print("    [STD] 当前环境不支持fork多进程，std_skeleton退回串行。")
        _init_std_skeleton_worker(tgt_offsets)
        for window_data in window_iter:
            vec_window_T, global_positions_window = _process_std_skeleton_window(window_data)
            vec_samples_list.append(vec_window_T)
            global_samples_list.append(global_positions_window)
    timings["std_skeleton_loop"] = _profile_seconds(t_stage)
    
    # 7. Assemble motion features and standardized global joint positions.
    # Root and local velocities span consecutive frames and have length window_length - 1.
    # Pad the features to align them with global_samples.
    # vec_samples changes from (N, 263, L - 1) to (N, 263, L).
    # - global_samples: (num_samples, 22, 3, window_length)
    t_stage = time.perf_counter()
    
    vec_window_length = window_length - 1  # Unpadded motion feature length.
    
    # Stack feature windows before padding.
    vec_samples = np.zeros((num_samples_kin, 263, vec_window_length), dtype=np.float32)
    for i, vec_T in enumerate(vec_samples_list):
        vec_samples[i] = vec_T  # [263, window_length-1]
    
    # Repeat the final feature frame to match the original window length.
    vec_samples_padded = np.zeros((num_samples_kin, 263, window_length), dtype=np.float32)
    vec_samples_padded[:, :, :vec_window_length] = vec_samples  # Copy the original features.
    vec_samples_padded[:, :, vec_window_length:] = vec_samples[:, :, -1:]  # Repeat the last frame.
    vec_samples = vec_samples_padded  # [num_samples, 263, window_length]

    
    # Stack global joint positions.
    global_samples = np.zeros((num_samples_kin, 22, 3, window_length), dtype=np.float32)
    for i, global_window in enumerate(global_samples_list):
        # Transpose global_window from (L, 22, 3) to (22, 3, L).
        global_samples[i] = global_window.transpose(1, 2, 0)  # [22, 3, window_length]
    timings["pack_outputs"] = _profile_seconds(t_stage)
    
    # 8. Each window must have both motion features and joint positions.
    num_samples_vec = vec_samples.shape[0]
    num_samples_global = global_samples.shape[0]
    
    if num_samples_vec != num_samples_global:
        raise ValueError(
            f"vec和global_positions的样本数不一致: "
            f"vec={num_samples_vec}, global={num_samples_global}。"
            f"这不应该发生，请检查代码。"
        )
    
    num_samples = num_samples_kin
    
    _print_profile("KIN stages", timings)
    return vec_samples, global_samples, kin_samples_reshaped

# num_sessions = [0, 11, 9, 10, 9, 10, 11, 11, 10, 11]  # Deprecated.
flag = {}

print("=" * 80)
print("配置信息")
print("=" * 80)
print(f"数据输入目录: {dataset_base}")
print(f"数据输出目录: {output_base}")
print(f"Meta文件目录: {meta_output_dir}")
print(f"EEG特征模式: {eeg_feature_mode}")
print(f"  - waveform: 原始时域波形（默认）")
print(f"  - power: Hilbert瞬时功率 + log压缩")
print(f"当前可用CPU核数: {get_available_cpu_count()} (os.cpu_count={os.cpu_count()})")
print(f"std_skeleton窗口并行workers: {std_skeleton_workers}")
print()

print("=" * 60)
print("Step 2: 开始处理数据文件...")
print("=" * 60)

# Count the available EEG recordings.
all_eeg_files = [f for f in os.listdir(dataset_base) if f.endswith('-eeg.mat')]
total_files = len(all_eeg_files)
print(f"找到 {total_files} 个EEG文件，开始处理...")
print()

processed_count = 0
skipped_count = 0
total_samples = 0
actual_file_idx = 0  # One-based index of the current recording after filtering.

# Accumulate global moments without keeping all windows in memory.
# Track the frame count, sums and squared sums for all 263 features.
vec_stats_count = 0  # Total frame count.
vec_stats_sum = np.zeros(263, dtype=np.float64)  # Feature sums.
vec_stats_sumsq = np.zeros(263, dtype=np.float64)  # Feature sums of squares.

for file_idx, file in enumerate(all_eeg_files, 1):
    file_timings = {}
    t_file_total = time.perf_counter()
    session = file.split('-')[1][1:]
    if session == '00':
        skipped_count += 1
        continue
    sbj = file.split('-')[0].split('_')[-1]
    if sbj < '02':
        skipped_count += 1
        continue
    
    # Count only recordings that pass the subject and session filters.
    actual_file_idx += 1
    print(f"[{actual_file_idx}/{total_files}] 处理: {file} (被试{sbj}, session {session})")
    
    if sbj not in flag:
        flag[sbj] = 0
    
    emg_file = file.replace('-eeg.mat', '-emg.mat')
    if not os.path.exists(dataset_base + emg_file):
        print(f"  ⚠️  跳过: 缺少EMG文件 {emg_file}")
        skipped_count += 1
        continue

    kin_file = file.replace('-eeg.mat', '-kin.mat')
    if not os.path.exists(dataset_base + kin_file):
        print(f"  ⚠️  跳过: 缺少KIN文件 {kin_file}")
        skipped_count += 1
        continue
    
    # Preprocess the kinematics.
    print(f"  → 预处理KIN数据...", end=' ')
    t_stage = time.perf_counter()
    vec_samples, global_samples, kin_samples = preprocessing_KIN(
        kin_file, kin_rsfreq, seg_freq, window_time, 
        kin_lowpass_freq=klf, 
        trim_start_sec=trim_start_sec, 
        trim_end_sec=trim_end_sec
    )
    file_timings["preprocess_KIN"] = _profile_seconds(t_stage)
    # vec_samples has shape (num_samples, 263, window_length) after padding.
    # global_samples: (num_samples, 22, 3, window_length)
    
    # Move time to the first axis after the sample index.
    t_stage = time.perf_counter()
    # vec_samples changes from (N, 263, L) to (N, L, 263).
    vec_samples = np.transpose(vec_samples, (0, 2, 1))
    # global_samples changes from (N, 22, 3, L) to (N, L, 22, 3).
    global_samples = np.transpose(global_samples, (0, 3, 1, 2))

    kin_samples = np.transpose(kin_samples, (0, 3, 1, 2))
    file_timings["transpose_KIN_outputs"] = _profile_seconds(t_stage)
    print(f"完成: vec={vec_samples.shape}, global={global_samples.shape}, kin={kin_samples.shape}")
    
    # Preprocess EEG.
    print(f"  → 预处理EEG数据...", end=' ')
    t_stage = time.perf_counter()
    eeg_samples = preprocessing_EEG(
        file, eeg_l_freq, eeg_h_freq, eeg_rsfreq, eeg_samp_rate, seg_freq, window_time,
        trim_start_sec=trim_start_sec, 
        trim_end_sec=trim_end_sec,
        shift_sec=shift_sec,
        feature_mode=eeg_feature_mode  # Select EEG features.
    )
    file_timings["preprocess_EEG"] = _profile_seconds(t_stage)
    print(f"完成: {eeg_samples.shape}")

    # EEG can have one fewer window than the kinematic data.
    # Align vec_samples, global_samples and eeg_samples to the shortest sequence.
    num_samples_vec = vec_samples.shape[0]
    num_samples_global = global_samples.shape[0]
    num_samples_eeg = eeg_samples.shape[0]

    min_samples = min(num_samples_vec, num_samples_global, num_samples_eeg)
    
    # Measure the largest difference in window counts.
    t_stage = time.perf_counter()
    max_diff = max(
        abs(num_samples_vec - num_samples_global),
        abs(num_samples_vec - num_samples_eeg),
        abs(num_samples_global - num_samples_eeg)
    )
    
    if max_diff > 2:
        # Skip recordings with a discrepancy of more than two windows.
        print(f"  ⚠️  跳过: 样本数差异过大（>2）: vec={num_samples_vec}, global={num_samples_global}, EEG={num_samples_eeg}")
        skipped_count += 1
        continue
    elif max_diff > 0:
        # Keep the common prefix when the difference is at most two windows.
        vec_samples = vec_samples[:min_samples]
        global_samples = global_samples[:min_samples]
        eeg_samples = eeg_samples[:min_samples]
        print(f"  [INFO] 样本数已对齐到{min_samples}个 (vec={num_samples_vec}, global={num_samples_global}, EEG={num_samples_eeg})")
    
    # Check the expected window shapes.
    expected_T = int(kin_rsfreq * window_time)  # For example, 20 Hz * 2 s = 40 frames.
    expected_vec_shape = (min_samples, expected_T, 263)  # Includes the repeated final frame.
    expected_global_shape = (min_samples, expected_T, 22, 3)
    
    if vec_samples.shape != expected_vec_shape:
        print(f"  ⚠️  跳过: vec形状错误: 期望 {expected_vec_shape}，实际 {vec_samples.shape}")
        skipped_count += 1
        continue
    
    if global_samples.shape != expected_global_shape:
        print(f"  ⚠️  跳过: global形状错误: 期望 {expected_global_shape}，实际 {global_samples.shape}")
        skipped_count += 1
        continue
    file_timings["align+shape_check"] = _profile_seconds(t_stage)
    
    # Update the running feature statistics.
    # Include only selected subjects and sessions in the statistics.
    should_calc_stats = True
    if calc_stats_subjects is not None and sbj not in calc_stats_subjects:
        should_calc_stats = False
    if calc_stats_sessions is not None and session not in calc_stats_sessions:
        should_calc_stats = False
    
    if should_calc_stats:
        t_stage = time.perf_counter()
        # vec_samples: (min_samples, window_length, 263)
        # Combine sample and time axes into (total_frames, 263).
        vec_flat = vec_samples.reshape(-1, 263)  # [total_frames, 263]
        
        # Accumulate frame counts and feature moments.
        vec_stats_count += vec_flat.shape[0]
        vec_stats_sum += vec_flat.sum(axis=0)  # [263]
        vec_stats_sumsq += (vec_flat ** 2).sum(axis=0)  # [263]
        file_timings["update_stats"] = _profile_seconds(t_stage)
    else:
        file_timings["update_stats"] = 0.0
    
    emg_labels = [''] + [str(i) for i in range(2, 13)]
    # Write to {output_base}/{sbj}_01/.
    # Configure output_base at the top of the script.
    save_path = os.path.join(output_base, f"{sbj}_01")
    if not os.path.exists(save_path):
        os.makedirs(save_path)
        print(f"  → 创建目录: {save_path}")
    
    num_samples_this_file = eeg_samples.shape[0]
    
    # ============================================================
    # Follow the compact storage convention used in MindEyeV2.
    # Store all windows of a session in one file.
    # Use {session}.pkl, analogous to MindEyeV2's {0..39}.tar naming.
    # ============================================================
    session_filename = f'{session}.pkl'
    dump_path = os.path.join(save_path, session_filename)
    
    print(f"  → 保存 {num_samples_this_file} 个样本到 {session_filename}...", end=' ')
    
    # Retain the fields needed by the loaders.
    session_data = {
        "EEG": eeg_samples,        # [num_samples, 59, T_eeg] - float32
        "vec": vec_samples,         # [num_samples, T, 263] - float32 HumanML3D motion features.
        "global": global_samples,   # [num_samples, T, 22, 3] - float32 global positions including GlobalRoot.
        "num_samples": num_samples_this_file,
        "session": session,
        "subject": sbj,
    }
    """
     session_data = {
        "EEG": eeg_samples,        # [num_samples, 59, T_eeg] - float32
        "vec": vec_samples,         # [num_samples, T, 263] - float32 (HumanML3D motion features)
        "global": global_samples,   # [num_samples, T, 22, 3] - float32 (global positions, including GlobalRoot)
        "kin": kin_samples,         # [num_samples, T, 22, 3] - float32 (joint positions)
        "num_samples": num_samples_this_file,
        "session": session,
        "subject": sbj,
    }
    """
    # Use pickle protocol 4 to support large files.
    t_stage = time.perf_counter()
    with open(dump_path, 'wb') as f:
        pickle.dump(session_data, f, protocol=4)
    file_timings["save_pkl"] = _profile_seconds(t_stage)
    
    flag[sbj] += num_samples_this_file
    total_samples += num_samples_this_file
    processed_count += 1
    print(f"完成 ({num_samples_this_file} 个样本)")
    file_timings["file_total"] = _profile_seconds(t_file_total)
    total_for_ratio = file_timings["file_total"]
    parts = []
    for name, seconds in file_timings.items():
        if name == "file_total":
            continue
        ratio = seconds / total_for_ratio * 100.0 if total_for_ratio > 0 else 0.0
        parts.append(f"{name}={seconds:.2f}s({ratio:.1f}%)")
    print(f"  [TIME] File total={total_for_ratio:.2f}s | " + " | ".join(parts))
    print()

# Compute the global mean and standard deviation from the accumulated moments.
print("=" * 60)
print("计算全局统计量...")
print("=" * 60)

if vec_stats_count > 0:
    print(f"  统计范围: subjects={calc_stats_subjects if calc_stats_subjects else '全部'}, "
          f"sessions={calc_stats_sessions if calc_stats_sessions else '全部'}")
    print(f"  总帧数: {vec_stats_count}")
    
    # Compute one mean and standard deviation per feature.
    # mean = sum / count
    vec_mean = vec_stats_sum / vec_stats_count  # (263,)
    
    # var = (sumsq / count) - mean^2
    # std = sqrt(var)
    vec_var = (vec_stats_sumsq / vec_stats_count) - (vec_mean ** 2)
    vec_std = np.sqrt(np.maximum(vec_var, 0))  # (263,) population standard deviation with nonnegative variance.
    vec_std = np.maximum(vec_std, 1e-6)
    
    print(f"  Mean 形状: {vec_mean.shape}")
    print(f"  Std 形状: {vec_std.shape}")
    print(f"  Mean 范围: [{vec_mean.min():.6f}, {vec_mean.max():.6f}]")
    print(f"  Std 范围: [{vec_std.min():.6f}, {vec_std.max():.6f}]")
    print(f"  Mean 每个元素:")
    for i, v in enumerate(vec_mean):
        print(f"    mean[{i}] = {v:.8f}")
    print(f"  Std 每个元素:")
    for i, v in enumerate(vec_std):
        print(f"    std[{i}] = {v:.8f}")
    
    # Create the configured statistics directory.
    os.makedirs(meta_output_dir, exist_ok=True)
    
    # Save the mean and standard deviation.
    mean_path = os.path.join(meta_output_dir, 'mean.npy')
    std_path = os.path.join(meta_output_dir, 'std.npy')
    
    np.save(mean_path, vec_mean.astype(np.float32))
    np.save(std_path, vec_std.astype(np.float32))
    
    print(f"  ✅ 已保存到: {mean_path}")
    print(f"  ✅ 已保存到: {std_path}")
else:
    print("  ⚠️  警告: 没有收集到任何 vec 数据，无法计算统计量")

print()

# Report the final processing totals.
print("=" * 60)
print("处理完成！")
print("=" * 60)
print(f"成功处理: {processed_count} 个文件")
print(f"跳过文件: {skipped_count} 个")
print(f"总样本数: {total_samples} 个")
print()
print("各被试样本统计:")
for sbj in sorted(flag.keys()):
    print(f"  被试 {sbj}: {flag[sbj]} 个样本")
print("=" * 60)
