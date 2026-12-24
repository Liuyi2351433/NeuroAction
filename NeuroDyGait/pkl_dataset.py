# Load preprocessed EEG and movement samples for the NeuroDyGait baseline training scripts.
# NeuroAction baseline adapted from NeuroDyGait by Xi Fu et al. (https://arxiv.org/abs/2506.22488).
# https://github.com/FuXi1999/NeuroDyGait/blob/main/pkl_dataset.py

import os
import pickle
import re
from typing import List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

# Standard 10–20 channel list used for indexing
standard_1020 = [
    'FP1', 'FPZ', 'FP2',
    'AF9', 'AF7', 'AF5', 'AF3', 'AF1', 'AFZ', 'AF2', 'AF4', 'AF6', 'AF8', 'AF10',
    'F9', 'F7', 'F5', 'F3', 'F1', 'FZ', 'F2', 'F4', 'F6', 'F8', 'F10',
    'FT9', 'FT7', 'FC5', 'FC3', 'FC1', 'FCZ', 'FC2', 'FC4', 'FC6', 'FT8', 'FT10',
    'T9', 'T7', 'C5', 'C3', 'C1', 'CZ', 'C2', 'C4', 'C6', 'T8', 'T10',
    'TP9', 'TP7', 'CP5', 'CP3', 'CP1', 'CPZ', 'CP2', 'CP4', 'CP6', 'TP8', 'TP10',
    'P9', 'P7', 'P5', 'P3', 'P1', 'PZ', 'P2', 'P4', 'P6', 'P8', 'P10',
    'PO9', 'PO7', 'PO5', 'PO3', 'PO1', 'POZ', 'PO2', 'PO4', 'PO6', 'PO8', 'PO10',
    'O1', 'OZ', 'O2', 'O9', 'CB1', 'CB2',
    'IZ', 'O10', 'T3', 'T5', 'T4', 'T6', 'M1', 'M2', 'A1', 'A2',
    'T1', 'T2', 'I1', 'I2', 'HEO', 'VEO', 'ECG', 'EMG', 'EMG2', 'EMG3', 'EMG4', 'EMG5', 'EMG6',
    'EMG7', 'EMG8', 'EMG9', 'EMG10', 'EMG11', 'EMG12',
    'F3-C3', 'F4-C4', 'F7-T3', 'F8-T4', 'FP1-F3', 'P3-O1', 'P4-O2', 'T3-T5', 'T4-T6',
    'C3-P3', 'C4-A1', 'C4-P4', 'F2-F4', 'FPZ-CZ', 'PZ-OZ', 'FP2-F4', 'F1-F3'
]


def extract_domain_from_subject_id(subject_num: str) -> int:
    """
    Extract domain ID from subject identifier.
    
    Args:
        subject_num: Subject identifier string
            - FBM format: '02', '03', '10', etc.
            - Move4AS format: 'S1', 'S2', 'S20', 'P1', 'P2', etc.
    
    Returns:
        domain: Integer domain ID (0-indexed)
            - FBM: domain = int(subject_num) - 2  (e.g., '02'→0, '03'→1, '10'→8)
            - Move4AS: domain = int(subject_num[1:]) - 1  (e.g., 'S1'→0, 'S2'→1)
    """
    if subject_num.startswith('S'):
        # Move4AS: 'S1', 'S2', ..., 'S20' → domain = 0, 1, ..., 19
        return int(subject_num[1:]) - 1
    elif subject_num.startswith('P'):
        # Move4AS (alternative): 'P1', 'P2', ..., 'P14' → domain = 0, 1, ..., 13
        return int(subject_num[1:]) - 1
    else:
        # FBM: '02', '03', '10' → domain = 0, 1, 8
        return int(subject_num) - 2


def extract_last_number(filename: str) -> int:
    """Extract the last integer found in a filename."""
    numbers = re.findall(r'\d+', filename)
    return int(numbers[-1]) if numbers else float('inf')


def get_chans(ch_names):
    """Map channel names to indices in standard_1020."""
    chans = []
    for ch_name in ch_names:
        chans.append(standard_1020.index(ch_name))
    return chans


def extract_session_and_number(path: str):
    """
    Extract session (s_major, s_minor) and file number from a path.

    Expected format: .../<s_major>_<s_minor>/<number>.pkl
    """
    path = os.path.normpath(path)
    parts = path.strip().split(os.sep)
    session = parts[-2]          # e.g. "6_1"
    filename = parts[-1]         # e.g. "3425.pkl"

    s_major, s_minor = map(int, session.split('_'))
    number = int(os.path.splitext(filename)[0])
    return (s_major, s_minor, number)


def extract_number_then_session(path: str):
    """
    Extract file number first, then session (s_major, s_minor).

    Expected format: .../<s_major>_<s_minor>/<number>.pkl
    """
    path = os.path.normpath(path)
    parts = path.strip().split(os.sep)
    session = parts[-2]
    filename = parts[-1]

    s_major, s_minor = map(int, session.split('_'))
    number = int(os.path.splitext(filename)[0])
    return (number, s_major, s_minor)


# ---------------------------------------------------------------------
# NPY Loaders
# ---------------------------------------------------------------------

class NPYLoader(Dataset):
    def __init__(self, data_base, session2use, start, end):
        self.data_base = os.path.join(data_base, session2use)
        self.start = start
        self.end = end
        self.EEG = []
        self.goni = []
        self.phase = []

        for i in range(start, end):
            eeg_path = os.path.join(self.data_base, f'EEG_trial_{i}.npy')
            if os.path.exists(eeg_path):
                EEG_file = eeg_path
                goni_file = os.path.join(self.data_base, f'goni_trial_{i}.npy')
                phase_file = os.path.join(self.data_base, f'phase_trial_{i}.npy')

                EEG = np.load(EEG_file).astype(np.float32)
                goni = np.load(goni_file).astype(np.float32)
                phase = np.load(phase_file).astype(np.float32)
                self.EEG.append(EEG)
                self.goni.append(goni)
                self.phase.append(phase)

        self.EEG = np.concatenate(self.EEG, axis=0)
        self.goni = np.concatenate(self.goni, axis=0)
        self.phase = np.concatenate(self.phase, axis=0)

        ch_names = [
            'FP1', 'FZ', 'F3', 'F7', 'FC5', 'FC1', 'C3', 'T7', 'CP5', 'CP1',
            'PZ', 'P3', 'P7', 'O1', 'OZ', 'O2', 'P4', 'P8', 'CP6', 'CP2',
            'CZ', 'C4', 'T8', 'FC6', 'FC2', 'F4', 'F8', 'FP2', 'AF7', 'AF3',
            'AFZ', 'F1', 'F5', 'FT7', 'FC3', 'C1', 'C5', 'TP7', 'CP3', 'P1',
            'P5', 'PO7', 'PO3', 'POZ', 'PO4', 'PO8', 'P6', 'P2', 'CPZ', 'CP4',
            'TP8', 'C6', 'C2', 'FC4', 'FT8', 'F6', 'AF8', 'AF4', 'F2'
        ]
        self.EEG_input_chans = get_chans(ch_names)

    def __len__(self):
        return self.EEG.shape[0]

    def __getitem__(self, index):
        sample = {}
        EEG_X = self.EEG[index]
        Y = self.goni[index]
        phase = self.phase[index]
        Y = Y[-1, :]

        sample['EEG_X'] = torch.from_numpy(EEG_X).float()
        sample['Y'] = torch.from_numpy(Y).float()
        sample['phase'] = torch.from_numpy(phase).float()
        return sample


class NPYLoader_MoBI_ss(Dataset):
    def __init__(self, data_base, session2use, file_name='train_eeg.npy'):
        self.root = os.path.join(data_base, session2use)
        self.EEG = np.load(os.path.join(self.root, file_name))
        self.goni = np.load(os.path.join(self.root, file_name.replace('eeg', 'goni')))
        print(self.EEG.shape, self.goni.shape)

        ch_names = [
            'FP1', 'FZ', 'F3', 'F7', 'FC5', 'FC1', 'C3', 'T7', 'CP5', 'CP1',
            'PZ', 'P3', 'P7', 'O1', 'OZ', 'O2', 'P4', 'P8', 'CP6', 'CP2',
            'CZ', 'C4', 'T8', 'FC6', 'FC2', 'F4', 'F8', 'FP2', 'AF7', 'AF3',
            'AFZ', 'F1', 'F5', 'FT7', 'FC3', 'C1', 'C5', 'TP7', 'CP3', 'P1',
            'P5', 'PO7', 'PO3', 'POZ', 'PO4', 'PO8', 'P6', 'P2', 'CPZ', 'CP4',
            'TP8', 'C6', 'C2', 'FC4', 'FT8', 'F6', 'AF8', 'AF4', 'F2'
        ]
        self.EEG_input_chans = get_chans(ch_names)

    def __len__(self):
        return self.EEG.shape[0]

    def __getitem__(self, index):
        sample = {}
        EEG_X = self.EEG[index]
        Y = self.goni[index]
        Y = Y[-1, :]

        sample['EEG_X'] = torch.from_numpy(EEG_X).float()
        sample['Y'] = torch.from_numpy(Y).float()
        return sample


# ---------------------------------------------------------------------
# Pickle Loaders (GPP / MoBI / FBM)
# ---------------------------------------------------------------------

def _normalize_sessions2use(sessions2use):
    """Allow sessions2use to be either a string or an iterable."""
    if isinstance(sessions2use, str):
        return [sessions2use]
    return list(sessions2use)


class PickleLoader(Dataset):
    def __init__(self, root, sessions2use, sub_dir='normal', sort=False, is_train=True):
        self.root = root
        self.sessions = os.listdir(root)
        self.train_files = []
        self.is_train = is_train

        sessions2use = _normalize_sessions2use(sessions2use)

        for session in self.sessions:
            if session in sessions2use:
                if sub_dir is not None:
                    cur_dir = os.path.join(root, session, sub_dir)
                else:
                    cur_dir = os.path.join(root, session)

                for file in os.listdir(cur_dir):
                    full_path = os.path.join(cur_dir, file)
                    # skip empty files
                    if os.path.getsize(full_path) > 0:
                        self.train_files.append(full_path)

        if sort == 'number':
            self.train_files = sorted(self.train_files, key=extract_number_then_session)
        elif sort:
            self.train_files = sorted(self.train_files, key=extract_session_and_number)

        ch_names = [
            'FP1', 'FZ', 'F3', 'F7', 'FC5', 'FC1', 'C3', 'T7', 'CP5', 'CP1',
            'PZ', 'P3', 'P7', 'O1', 'OZ', 'O2', 'P4', 'P8', 'CP6', 'CP2',
            'CZ', 'C4', 'T8', 'FC6', 'FC2', 'F4', 'F8', 'FP2', 'AF7', 'AF3',
            'AFZ', 'F1', 'F5', 'FT7', 'FC3', 'C1', 'C5', 'TP7', 'CP3', 'P1',
            'P5', 'PO7', 'PO3', 'POZ', 'PO4', 'PO8', 'P6', 'P2', 'CPZ', 'CP4',
            'TP8', 'C6', 'C2', 'FC4', 'FT8', 'F6', 'AF8', 'AF4', 'F2'
        ]
        self.EEG_input_chans = get_chans(ch_names)

    def __len__(self):
        return len(self.train_files)

    def __getitem__(self, index):
        file_path = self.train_files[index]
        path = os.path.normpath(file_path)
        parts = path.split(os.sep)
        session = parts[-2].split('_')
        domain = int(session[0]) * 2 + int(session[1]) - 3
        domain = torch.tensor(domain, dtype=torch.int64)

        try:
            with open(file_path, "rb") as f:
                sample = pickle.load(f)
        except (EOFError, pickle.UnpicklingError):
            print(f"Warning: skipping corrupted file {file_path}")
            return self.__getitem__((index + 1) % len(self.train_files))

        EEG_X = sample["EEG"]      # (59, 400)
        Y = sample["goni"]         # (400, 6)
        phase = sample["phase"]    # (400,)

        EEG_X = torch.FloatTensor(EEG_X)
        EEG_X = EEG_X - EEG_X.mean(dim=0, keepdim=True)
        Y = torch.FloatTensor(Y)
        phase = torch.FloatTensor(phase)

        if not self.is_train:
            Y = Y[-1, :]

        sample.pop('EEG', None)
        sample['EEG_X'] = EEG_X
        sample['Y'] = Y
        sample['phase'] = phase
        sample['domain'] = domain

        return sample


class PickleLoader_MoBI(Dataset):
    def __init__(self, root, sessions2use, sub_dir=None, sort=False, is_train=True):
        self.root = root
        self.sessions = os.listdir(root)
        self.train_files = []
        self.is_train = is_train

        sessions2use = _normalize_sessions2use(sessions2use)

        for session in self.sessions:
            if session in sessions2use:
                if sub_dir is not None:
                    cur_dir = os.path.join(root, session, sub_dir)
                else:
                    cur_dir = os.path.join(root, session)

                for file in os.listdir(cur_dir):
                    full_path = os.path.join(cur_dir, file)
                    if os.path.getsize(full_path) > 0:
                        self.train_files.append(full_path)

        if sort:
            self.train_files = sorted(self.train_files, key=extract_session_and_number)

        ch_names = [
            'FP1', 'FZ', 'F3', 'F7', 'FC5', 'FC1', 'C3', 'T7', 'CP5', 'CP1',
            'PZ', 'P3', 'P7', 'O1', 'OZ', 'O2', 'P4', 'P8', 'CP6', 'CP2',
            'CZ', 'C4', 'T8', 'FC6', 'FC2', 'F4', 'F8', 'FP2', 'AF7', 'AF3',
            'AFZ', 'F1', 'F5', 'FT7', 'FC3', 'C1', 'C5', 'TP7', 'CP3', 'P1',
            'P5', 'PO7', 'PO3', 'POZ', 'PO4', 'PO8', 'P6', 'P2', 'CPZ', 'CP4',
            'TP8', 'C6', 'C2', 'FC4', 'FT8', 'F6', 'AF8', 'AF4', 'F2'
        ]
        self.EEG_input_chans = get_chans(ch_names)

    def __len__(self):
        return len(self.train_files)

    def __getitem__(self, index):
        file_path = self.train_files[index]
        path = os.path.normpath(file_path)
        parts = path.split(os.sep)
        session = parts[-2].split('_')
        domain = int(session[0]) * 3 + int(session[1])
        domain = torch.tensor(domain, dtype=torch.int64)

        try:
            with open(file_path, "rb") as f:
                sample = pickle.load(f)
        except (EOFError, pickle.UnpicklingError):
            print(f"Warning: skipping corrupted file {file_path}")
            return self.__getitem__((index + 1) % len(self.train_files))

        EEG_X = sample["EEG"]
        Y = sample["goni"]

        EEG_X = torch.FloatTensor(EEG_X)
        Y = torch.FloatTensor(Y)
        if not self.is_train:
            Y = Y[-1, :]

        sample.pop('EEG', None)
        sample['EEG_X'] = EEG_X
        sample['Y'] = Y
        sample['domain'] = domain
        return sample


class PickleLoader_FBM(Dataset):
    """Load FBM windows from session-level PKL files.

    FBM_preprocess_contra_22joint.py writes one file per session under
    root/{subject}_01/{session}.pkl. For example, 02_01/01.pkl and
    02_01/02.pkl hold the first two sessions of subject 02.

    Each file contains N windows and the following fields.

        EEG          [N, 59, T_eeg] waveforms
        vec          [N, T, 263] HumanML3D motion vectors
        global       [N, T, 22, 3] positions including the root
        num_samples  Number of windows
        session      Session ID string
        subject      Subject ID string

    The current preprocessor repeats the last vector to match the number
    of motion frames. The loader returns a normalized [T, 263] target for
    both training and evaluation. Legacy files may supply joint positions
    in Y instead.

    Following WAY-EEG-GAL, the loader caches NumPy arrays in CPU memory
    at initialization so each batch can be assembled without file I/O.
    """
    def __init__(
        self, 
        root: str,
        subjects: List[str],                      # Subject IDs, e.g. ['02', '03', '04'].
        sessions: Optional[List[str]] = None,    # Session IDs, e.g. ['01', '02', '03']. None includes all sessions.
        sort: bool = False,
        is_train: bool = True
    ):
        """Load the requested subject and session files.

        Args:
            root: Directory containing one {subject}_01 folder per subject.
            subjects: Subject IDs such as ['02', '03', '04'].
            sessions: Session IDs such as ['01', '02', '03'], or None for all.
            sort: Sort by session ID and then sample index.
            is_train: Retained for compatibility. Both modes return full windows.
        """
        self.root = root
        self.samples = []  # Cache NumPy arrays in memory as in WAY-EEG-GAL.
        # ============================================================
        # Select subjects and sessions.
        # ============================================================
        # Use the {subject}_01 naming convention for subject directories.
        target_subject_dirs = [f"{s}_01" for s in subjects]
        target_sessions = sessions  # None includes all sessions.

        # Collect session PKL files.
        all_pkl_files = []
        available_subject_dirs = os.listdir(root)
        self.joints_num = 22
        self.meta_dir = r'/content/FBM_meta/'

        # Load the mean and standard deviation for each motion feature.
        self.mean = np.load(os.path.join(self.meta_dir, 'mean.npy'))  # (263,)
        self.std = np.load(os.path.join(self.meta_dir, 'std.npy'))    # (263,)

        for subject_dir_name in available_subject_dirs:
            if subject_dir_name not in target_subject_dirs:
                continue
                
            cur_dir = os.path.join(root, subject_dir_name)

            if not os.path.exists(cur_dir):
                print(f"Warning: Directory not found: {cur_dir}")
                continue

            for file in os.listdir(cur_dir):
                if file.endswith('.pkl') and not file.endswith('.meta.json'):
                    # Read the session ID from the filename.
                    session_num = os.path.splitext(file)[0]
                    
                    # Skip sessions outside the requested set.
                    if target_sessions is not None and session_num not in target_sessions:
                        continue
                    
                    full_path = os.path.join(cur_dir, file)
                    if os.path.getsize(full_path) > 0:
                        all_pkl_files.append((full_path, subject_dir_name))

        if len(all_pkl_files) == 0:
            raise ValueError(f"No pkl files found in {root} for subjects {subjects}, sessions {sessions}")

        # ============================================================
        # Following WAY-EEG-GAL, load all selected samples into CPU memory at initialization.
        # ============================================================
        print(f"\n[INFO] Starting to load data to CPU memory (WAY-EEG-GAL design)...")
        total_samples_loaded = 0
        
        for pkl_file, subject_dir_name in all_pkl_files:
            try:
                # Read one session.
                with open(pkl_file, 'rb') as f:
                    session_data = pickle.load(f)
                
                if "num_samples" not in session_data:
                    raise ValueError(f"Invalid session format in {pkl_file}: missing 'num_samples' field")
                
                num_samples = session_data.get("num_samples", 0)
                
                # Support both current and legacy motion formats.
                if "vec" in session_data:
                    # Current files contain vec and optional global positions.
                    EEG_all = session_data["EEG"]      # [num_samples, 59, T_eeg]
                    vec_all = session_data["vec"]      # [num_samples, T, 263] (T = window_length-1)
                    global_all = session_data.get("global", None)  # Optional array of shape [num_samples, T, 22, 3].
                    
                    # Infer the sample count from the array when num_samples is absent.
                    if num_samples == 0:
                        num_samples = vec_all.shape[0]
                elif "Y" in session_data:
                    # Legacy files store target positions in Y.
                    EEG_all = session_data["EEG"]  # [num_samples, 59, 400]
                    Y_all = session_data["Y"]      # [num_samples, 400, 21, 3]
                    vec_all = None
                    global_all = None
                    
                    if num_samples == 0:
                        num_samples = Y_all.shape[0]
                else:
                    raise ValueError(f"Invalid session format in {pkl_file}: missing 'vec' or 'Y' field")
                
                # Derive the domain ID from the subject.
                subject_dir_parts = subject_dir_name.split('_')
                subject_num = subject_dir_parts[0]  # Subject ID, e.g. '02' for FBM or 'S1' for Move4AS.
                domain = extract_domain_from_subject_id(subject_num)
                
                # Use the filename stem as the session ID.
                session_num = os.path.splitext(os.path.basename(pkl_file))[0]
                
                # Keep each window in memory as NumPy arrays.
                for sample_idx in range(num_samples):
                    EEG_X = EEG_all[sample_idx]  # [59, T_eeg] - numpy array
                    
                    # Choose the target according to the session format.
                    if vec_all is not None:
                        # Use the motion vectors from the current format.
                        vec = vec_all[sample_idx]  # [T, 263] - numpy array
                        global_pos = global_all[sample_idx] if global_all is not None else None  # Optional array of shape [T, 22, 3].
                        
                        # Cache the NumPy arrays in CPU memory.
                        self.samples.append({
                            'eeg': EEG_X,           # [59, T_eeg] - numpy array
                            'target': vec,          # Keep the shared target key for both formats.
                            'domain': domain,       # int
                            'subject': subject_num,
                            'session': session_num,
                            'sample_idx': sample_idx,
                        })
                    else:
                        # Use Y from the legacy format.
                        Y = Y_all[sample_idx]  # [400, 21, 3] - numpy array
                        
                        # Cache the NumPy arrays in CPU memory.
                        self.samples.append({
                            'eeg': EEG_X,           # [59, 400] - numpy array
                            'target': Y,            # [400, 21, 3] - numpy array
                            'domain': domain,       # int
                            'subject': subject_num,
                            'session': session_num,
                            'sample_idx': sample_idx,
                        })
                    total_samples_loaded += 1
                    
            except (EOFError, pickle.UnpicklingError, KeyError) as e:
                print(f"Warning: skipping corrupted session file {pkl_file}: {e}")
                continue
        
        # Optionally sort by session and sample index.
        if sort:
            def sort_key(sample):
                return (sample['session'], sample['sample_idx'])
            self.samples = sorted(self.samples, key=sort_key)
        
        print(f"[OK] Data loading completed: {total_samples_loaded} samples loaded to CPU memory")
        print(f"   [INFO] All samples stored in CPU memory, no file I/O during runtime")

        ch_names = [
            'FP1', 'FZ', 'F3', 'F7', 'FC5', 'FC1', 'C3', 'T7', 'CP5', 'CP1',
            'PZ', 'P3', 'P7', 'O1', 'OZ', 'O2', 'P4', 'P8', 'CP6', 'CP2',
            'CZ', 'C4', 'T8', 'FC6', 'FC2', 'F4', 'F8', 'FP2', 'AF7', 'AF3',
            'AFZ', 'F1', 'F5', 'FT7', 'FC3', 'C1', 'C5', 'TP7', 'CP3', 'P1',
            'P5', 'PO7', 'PO3', 'POZ', 'PO4', 'PO8', 'P6', 'P2', 'CPZ', 'CP4',
            'TP8', 'C6', 'C2', 'FC4', 'FT8', 'F6', 'AF8', 'AF4', 'F2'
        ]
        self.EEG_input_chans = get_chans(ch_names)

    def __len__(self):
        return len(self.samples)

    def inv_transform(self, data):
        """Undo feature normalization by computing data * std + mean."""
        return data * self.std + self.mean

    def __getitem__(self, index):
        """Return one EEG window and its target from the in-memory cache.

        Convert the NumPy arrays to PyTorch tensors on the CPU without
        reopening the session file.
        """
        # Fetch the cached NumPy arrays.
        sample = self.samples[index]
        
        # Convert to PyTorch tensors on the CPU.
        EEG_X = torch.from_numpy(sample['eeg']).float()      # [59, T_eeg]
        
        # At each time step, subtract the average across EEG channels.
        EEG_X = EEG_X - EEG_X.mean(dim=0, keepdim=True)
        
        # The target holds either vec [T, 263] or legacy positions [400, 21, 3].
        Y = torch.from_numpy(sample['target']).float()
        
        # Normalize current motion vectors and flatten legacy joint positions.
        if Y.ndim == 2 and Y.shape[1] == 263:
            Y = (Y - self.mean) / self.std
        else:
            # Flatten the joint and coordinate axes from [400, 21, 3] to [400, 63].
            Y = Y.reshape(Y.shape[0], -1)  # [400, 63]
        
        domain = torch.tensor(sample['domain'], dtype=torch.int64)
        session = sample.get('session', '01')  # Session ID
        subject = sample.get('subject', '02')  # Subject ID

        return {
            'EEG_X': EEG_X,
            'Y': Y,
            'domain': domain,
            'session': session,  # The session identifies the action label.
            'subject': subject   # Subject ID
        }


# ---------------------------------------------------------------------
# Stage-II (p2) Pickle Loaders
# ---------------------------------------------------------------------

class PickleLoader_p2(Dataset):
    def __init__(self, root, sessions2use, sub_dir='normal', sort=False, mode='all'):
        self.root = root
        self.sessions = os.listdir(root)
        self.train_files = []

        sessions2use = _normalize_sessions2use(sessions2use)

        start_pkl = 200
        end_pkl = 400

        for session in self.sessions:
            if session in sessions2use:
                if sub_dir is not None:
                    base_dir = os.path.join(root, session, sub_dir)
                else:
                    base_dir = os.path.join(root, session)

                if mode == 'all':
                    for file in os.listdir(base_dir):
                        full_path = os.path.join(base_dir, file)
                        if os.path.getsize(full_path) > 0:
                            self.train_files.append(full_path)
                elif mode == 'vis':
                    for i in range(start_pkl, end_pkl):
                        full_path = os.path.join(base_dir, f'{i}.pkl')
                        if os.path.exists(full_path) and os.path.getsize(full_path) > 0:
                            self.train_files.append(full_path)

        if sort == 'number':
            self.train_files = sorted(self.train_files, key=extract_number_then_session)
        elif sort:
            self.train_files = sorted(self.train_files, key=extract_session_and_number)

        ch_names = [
            'FP1', 'FZ', 'F3', 'F7', 'FC5', 'FC1', 'C3', 'T7', 'CP5', 'CP1',
            'PZ', 'P3', 'P7', 'O1', 'OZ', 'O2', 'P4', 'P8', 'CP6', 'CP2',
            'CZ', 'C4', 'T8', 'FC6', 'FC2', 'F4', 'F8', 'FP2', 'AF7', 'AF3',
            'AFZ', 'F1', 'F5', 'FT7', 'FC3', 'C1', 'C5', 'TP7', 'CP3', 'P1',
            'P5', 'PO7', 'PO3', 'POZ', 'PO4', 'PO8', 'P6', 'P2', 'CPZ', 'CP4',
            'TP8', 'C6', 'C2', 'FC4', 'FT8', 'F6', 'AF8', 'AF4', 'F2'
        ]
        self.EEG_input_chans = get_chans(ch_names)

    def __len__(self):
        return len(self.train_files)

    def __getitem__(self, index):
        file_path = self.train_files[index]
        path = os.path.normpath(file_path)
        parts = path.split(os.sep)
        session = parts[-2].split('_')
        domain = int(session[0]) * 2 + int(session[1]) - 3
        domain = torch.tensor(domain, dtype=torch.int64)

        try:
            with open(file_path, "rb") as f:
                sample = pickle.load(f)
        except (EOFError, pickle.UnpicklingError):
            print(f"Warning: skipping corrupted file {file_path}")
            return self.__getitem__((index + 1) % len(self.train_files))

        EEG_X = sample["EEG"]
        Y = sample["goni"]

        EEG_X = torch.FloatTensor(EEG_X)
        Y = torch.FloatTensor(Y)
        Y = Y[-1, :]

        sample.pop('EEG', None)
        sample['EEG_X'] = EEG_X
        sample['Y'] = Y
        sample['domain'] = domain
        return sample


class PickleLoader_MoBI_p2(Dataset):
    def __init__(self, root, sessions2use, sub_dir='normal', sort=False):
        self.root = root
        self.sessions = os.listdir(root)
        self.train_files = []

        sessions2use = _normalize_sessions2use(sessions2use)

        for session in self.sessions:
            if session in sessions2use:
                if sub_dir is not None:
                    base_dir = os.path.join(root, session, sub_dir)
                else:
                    base_dir = os.path.join(root, session)

                for file in os.listdir(base_dir):
                    full_path = os.path.join(base_dir, file)
                    if os.path.getsize(full_path) > 0:
                        self.train_files.append(full_path)

        if sort:
            self.train_files = sorted(self.train_files, key=extract_session_and_number)

        ch_names = [
            'FP1', 'FZ', 'F3', 'F7', 'FC5', 'FC1', 'C3', 'T7', 'CP5', 'CP1',
            'PZ', 'P3', 'P7', 'O1', 'OZ', 'O2', 'P4', 'P8', 'CP6', 'CP2',
            'CZ', 'C4', 'T8', 'FC6', 'FC2', 'F4', 'F8', 'FP2', 'AF7', 'AF3',
            'AFZ', 'F1', 'F5', 'FT7', 'FC3', 'C1', 'C5', 'TP7', 'CP3', 'P1',
            'P5', 'PO7', 'PO3', 'POZ', 'PO4', 'PO8', 'P6', 'P2', 'CPZ', 'CP4',
            'TP8', 'C6', 'C2', 'FC4', 'FT8', 'F6', 'AF8', 'AF4', 'F2'
        ]
        self.EEG_input_chans = get_chans(ch_names)

    def __len__(self):
        return len(self.train_files)

    def __getitem__(self, index):
        file_path = self.train_files[index]
        path = os.path.normpath(file_path)
        parts = path.split(os.sep)
        session = parts[-2].split('_')
        domain = int(session[0]) * 3 + int(session[1])
        domain = torch.tensor(domain, dtype=torch.int64)

        try:
            with open(file_path, "rb") as f:
                sample = pickle.load(f)
        except (EOFError, pickle.UnpicklingError):
            print(f"Warning: skipping corrupted file {file_path}")
            return self.__getitem__((index + 1) % len(self.train_files))

        EEG_X = sample["EEG"]
        Y = sample["goni"]

        EEG_X = torch.FloatTensor(EEG_X)
        Y = torch.FloatTensor(Y)
        Y = Y[-1, :]

        sample.pop('EEG', None)
        sample['EEG_X'] = EEG_X
        sample['Y'] = Y
        sample['domain'] = domain
        return sample


class PickleLoader_FBM_p2(Dataset):
    """Load legacy FBM targets for Stage II training.

    As in PickleLoader_FBM, cache the session arrays in CPU memory.
    Legacy Y has shape [N, 400, 21, 3]. Each sample uses only the last
    frame and flattens the coordinates of 21 joints into 63 values.
    """
    def __init__(
        self,
        root: str,
        subjects: List[str],                      # Subject IDs, e.g. ['02', '03', '04'].
        sessions: Optional[List[str]] = None,    # Session IDs, e.g. ['01', '02', '03']. None includes all sessions.
        sort: bool = False
    ):
        """Load the requested subject and session files.

        Args:
            root: Directory containing one {subject}_01 folder per subject.
            subjects: Subject IDs such as ['02', '03', '04'].
            sessions: Session IDs such as ['01', '02', '03'], or None for all.
            sort: Sort by session ID and then sample index.
        """
        self.root = root
        self.samples = []  # Cache NumPy arrays in memory as in WAY-EEG-GAL.

        # ============================================================
        # Select subjects and sessions.
        # ============================================================
        # Use the {subject}_01 naming convention for subject directories.
        target_subject_dirs = [f"{s}_01" for s in subjects]
        target_sessions = sessions  # None includes all sessions.

        # Collect session PKL files.
        all_pkl_files = []
        available_subject_dirs = os.listdir(root)
        
        for subject_dir_name in available_subject_dirs:
            if subject_dir_name not in target_subject_dirs:
                continue
                
            base_dir = os.path.join(root, subject_dir_name)

            if not os.path.exists(base_dir):
                print(f"Warning: Directory not found: {base_dir}")
                continue

            for file in os.listdir(base_dir):
                if file.endswith('.pkl') and not file.endswith('.meta.json'):
                    # Read the session ID from the filename.
                    session_num = os.path.splitext(file)[0]
                    
                    # Skip sessions outside the requested set.
                    if target_sessions is not None and session_num not in target_sessions:
                        continue
                    
                    full_path = os.path.join(base_dir, file)
                    if os.path.getsize(full_path) > 0:
                        all_pkl_files.append((full_path, subject_dir_name))

        if len(all_pkl_files) == 0:
            raise ValueError(f"No pkl files found in {root} for subjects {subjects}, sessions {sessions}")

        # ============================================================
        # Following WAY-EEG-GAL, load all selected samples into CPU memory at initialization.
        # ============================================================
        print(f"\n[INFO] Starting to load data to CPU memory (WAY-EEG-GAL design)...")
        total_samples_loaded = 0
        
        for pkl_file, subject_dir_name in all_pkl_files:
            try:
                # Read one session.
                with open(pkl_file, 'rb') as f:
                    session_data = pickle.load(f)
                
                if "num_samples" not in session_data:
                    raise ValueError(f"Invalid session format in {pkl_file}: missing 'num_samples' field")
                
                num_samples = session_data.get("num_samples", session_data["Y"].shape[0])
                EEG_all = session_data["EEG"]  # [num_samples, 59, 400]
                Y_all = session_data["Y"]       # [num_samples, 400, 21, 3], excluding GlobalRoot.
                
                # Derive the domain ID from the subject.
                subject_dir_parts = subject_dir_name.split('_')
                subject_num = subject_dir_parts[0]  # Subject ID, e.g. '02' for FBM or 'S1' for Move4AS.
                domain = extract_domain_from_subject_id(subject_num)
                
                # Use the filename stem as the session ID.
                session_num = os.path.splitext(os.path.basename(pkl_file))[0]
                
                # Keep each window in memory as NumPy arrays.
                for sample_idx in range(num_samples):
                    EEG_X = EEG_all[sample_idx]  # [59, 400] - numpy array
                    Y = Y_all[sample_idx]         # NumPy array of shape [400, 21, 3], excluding GlobalRoot.
                    
                    # Cache the NumPy arrays in CPU memory.
                    self.samples.append({
                        'eeg': EEG_X,           # [59, 400] - numpy array
                        'target': Y,            # [400, 22, 3] - numpy array
                        'domain': domain,       # int
                        'subject': subject_num,
                        'session': session_num,
                        'sample_idx': sample_idx,
                    })
                    total_samples_loaded += 1
                    
            except (EOFError, pickle.UnpicklingError, KeyError) as e:
                print(f"Warning: skipping corrupted session file {pkl_file}: {e}")
                continue
        
        # Optionally sort by session and sample index.
        if sort:
            def sort_key(sample):
                return (sample['session'], sample['sample_idx'])
            self.samples = sorted(self.samples, key=sort_key)
        
        print(f"[OK] Data loading completed: {total_samples_loaded} samples loaded to CPU memory")
        print(f"   [INFO] All samples stored in CPU memory, no file I/O during runtime")

        ch_names = [
            'FP1', 'FZ', 'F3', 'F7', 'FC5', 'FC1', 'C3', 'T7', 'CP5', 'CP1',
            'PZ', 'P3', 'P7', 'O1', 'OZ', 'O2', 'P4', 'P8', 'CP6', 'CP2',
            'CZ', 'C4', 'T8', 'FC6', 'FC2', 'F4', 'F8', 'FP2', 'AF7', 'AF3',
            'AFZ', 'F1', 'F5', 'FT7', 'FC3', 'C1', 'C5', 'TP7', 'CP3', 'P1',
            'P5', 'PO7', 'PO3', 'POZ', 'PO4', 'PO8', 'P6', 'P2', 'CPZ', 'CP4',
            'TP8', 'C6', 'C2', 'FC4', 'FT8', 'F6', 'AF8', 'AF4', 'F2'
        ]
        self.EEG_input_chans = get_chans(ch_names)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        """Return a cached sample with the target taken from its last frame."""
        # Fetch the cached NumPy arrays.
        sample = self.samples[index]
        
        # Convert to PyTorch tensors on the CPU.
        EEG_X = torch.from_numpy(sample['eeg']).float()      # [59, 400]
        Y = torch.from_numpy(sample['target']).float()       # [400, 21, 3]
        
        # At each time step, subtract the average across EEG channels.
        EEG_X = EEG_X - EEG_X.mean(dim=0, keepdim=True)
        
        Y = Y[-1, :]  # The p2 loader always selects the last frame [21, 3].
        # Flatten the coordinates of 21 joints into 63 values.
        Y = Y.reshape(-1)  # [63]
        
        domain = torch.tensor(sample['domain'], dtype=torch.int64)

        return {
            'EEG_X': EEG_X,
            'Y': Y,
            'domain': domain
        }


# =====================================================================
# PickleLoader_TM
# Treadmill EEG and kinematics loader (He et al., 2018)
#
# Directory structure
#   data_dir/{subject}_01/{session}.pkl
#
# Session fields from TM_preprocess_contra_rawY_walkonly.py
#   'EEG'  : [N, C, T_eeg]     EEG waveform with 200 samples. C varies by subject.
#   'Y'    : [N, T_kin, 6]     Joint angles sampled at 20 Hz for 2 s (40 frames).
#                               Channel order is GHR, GKR, GAR, GHL, GKL, GAL.
#   'session', 'subject', 'eeg_channels', 'y_dim', ...
#
# The TM statistics directory contains mean.npy and std.npy, each of shape (6,).
#
# __getitem__ returns the same dictionary keys as PickleLoader_FBM.
#   {EEG_X, Y, domain, session, subject}
# =====================================================================
class PickleLoader_TM(Dataset):
    """Load EEG and low-dimensional kinematics from session files.

    Args:
        data_dir: Directory containing {subject}_01/{session}.pkl files.
        meta_dir: Directory containing mean.npy and std.npy with one
            value per target channel (six for TM).
        subjects: Subject IDs such as ['01', '02'].
        sessions: Session IDs such as ['01', '02'], or None for all
            sessions of each selected subject.
        sort: Sort by session ID and then sample index.
    """

    def __init__(
        self,
        data_dir: str,
        meta_dir: str,
        subjects: List[str],
        sessions: Optional[List[str]] = None,
        sort: bool = False,
    ):
        self.data_dir = data_dir
        self.meta_dir = meta_dir
        self.samples: list = []

        # Target means and standard deviations, one value per output channel.
        self.mean = np.load(os.path.join(meta_dir, 'mean.npy'))  # (6,)
        self.std  = np.load(os.path.join(meta_dir, 'std.npy'))   # (6,)

        target_subject_dirs = [f"{s}_01" for s in subjects]
        target_sessions     = sessions

        # Collect the session PKL files.
        all_pkl_files: list = []
        for subject_dir_name in os.listdir(data_dir):
            if subject_dir_name not in target_subject_dirs:
                continue
            cur_dir = os.path.join(data_dir, subject_dir_name)
            if not os.path.isdir(cur_dir):
                continue
            for file in os.listdir(cur_dir):
                if not file.endswith('.pkl'):
                    continue
                session_num = os.path.splitext(file)[0]
                if target_sessions is not None and session_num not in target_sessions:
                    continue
                full_path = os.path.join(cur_dir, file)
                if os.path.getsize(full_path) > 0:
                    all_pkl_files.append((full_path, subject_dir_name))

        if not all_pkl_files:
            raise ValueError(
                f"No pkl files found in {data_dir} "
                f"for subjects={subjects}, sessions={sessions}"
            )

        print(f"\n[INFO] Loading low-dimensional Y data from {len(all_pkl_files)} pkl files...")
        total_loaded = 0
        eeg_ch_names: Optional[list] = None
        y_names: Optional[list] = None

        for pkl_path, subject_dir_name in all_pkl_files:
            try:
                with open(pkl_path, 'rb') as f:
                    sd = pickle.load(f)

                if 'Y' not in sd:
                    print(f"Warning: skipping {pkl_path}: missing 'Y' field")
                    continue

                eeg_all    = sd['EEG']              # [N, C, T_eeg]
                y_all      = sd['Y']                # [N, T_kin, 6]
                n_samples  = sd.get('num_samples', y_all.shape[0])
                session    = sd.get('session', os.path.splitext(os.path.basename(pkl_path))[0])
                subject    = sd.get('subject', subject_dir_name.split('_')[0])

                # Retain the first available list of EEG channel names for downstream models.
                if eeg_ch_names is None and 'eeg_channels' in sd:
                    eeg_ch_names = sd['eeg_channels']
                if y_names is None and 'y_names' in sd:
                    y_names = sd['y_names']

                # Use the numeric part of the subject ID as a zero-based domain index.
                digits = [c for c in subject if c.isdigit()]
                domain = max(int(''.join(digits)) - 1, 0) if digits else 0

                for i in range(n_samples):
                    self.samples.append({
                        'eeg':     eeg_all[i],   # [C, T_eeg]  numpy float32
                        'y':       y_all[i],     # [T_kin, 6]  numpy float32
                        'domain':  domain,
                        'session': session,
                        'subject': subject,
                        'sample_idx': i,
                    })
                    total_loaded += 1

            except (EOFError, pickle.UnpicklingError, KeyError) as e:
                print(f"Warning: skipping corrupted file {pkl_path}: {e}")
                continue

        if sort:
            self.samples.sort(key=lambda s: (s['session'], s['sample_idx']))

        print(f"[OK] Loaded {total_loaded} low-dimensional samples to CPU memory")

        # Expose EEG channel metadata to models such as LaBraM.
        self.eeg_ch_names: Optional[list] = eeg_ch_names
        self.y_names: Optional[list] = y_names
        # Map channel names to standard_1020 indices or fall back to consecutive indices.
        if eeg_ch_names is not None:
            try:
                self.EEG_input_chans = [standard_1020.index(ch.upper()) for ch in eeg_ch_names]
            except ValueError:
                n = eeg_all.shape[1] if len(self.samples) > 0 else len(eeg_ch_names)
                self.EEG_input_chans = list(range(n))
        else:
            n = self.samples[0]['eeg'].shape[0] if self.samples else 0
            self.EEG_input_chans = list(range(n))

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.samples)

    def inv_transform(self, data):
        """Undo target normalization with data * std + mean for arrays or tensors."""
        if isinstance(data, np.ndarray):
            return data * self.std + self.mean
        # Tensor
        mean_t = torch.from_numpy(self.mean).float()
        std_t  = torch.from_numpy(self.std).float()
        return data * std_t + mean_t

    def __getitem__(self, index: int) -> dict:
        """Return a dictionary for a single window.

        EEG_X is a common-average referenced float tensor [C, T_eeg].
        Y is a standardized float tensor [T_kin, D], with D = 6 for TM.
        The domain ID is an int64 tensor. Session and subject IDs are strings.
        """
        s = self.samples[index]

        eeg = torch.from_numpy(s['eeg'].copy()).float()   # [C, T_eeg]
        eeg = eeg - eeg.mean(dim=0, keepdim=True)         # Apply a common average reference across channels.

        y   = torch.from_numpy(s['y'].copy()).float()     # [T_kin, 6]
        y   = (y - torch.from_numpy(self.mean).float()) / torch.from_numpy(self.std).float()

        return {
            'EEG_X':   eeg,
            'Y':       y,
            'domain':  torch.tensor(s['domain'],  dtype=torch.int64),
            'session': s['session'],
            'subject': s['subject'],
        }


# ---------------------------------------------------------------------
# Simple usage example
# ---------------------------------------------------------------------
if __name__ == '__main__':
    root = '/home/intern/data/'
    val_session = '7_1'
    test_session = '7_2'

    # Example: use both sessions in one dataset
    dataset = PickleLoader(root, sessions2use=[val_session, test_session], sub_dir='normal', sort=True, is_train=True)
    print("Number of samples:", len(dataset))
    first_sample = dataset[0]
    print(first_sample['EEG_X'].shape, first_sample['Y'].shape, first_sample['domain'])
