# Load TM or FR evaluation windows with paired EEG and kinematic targets.

import os
import pickle
from os.path import join as pjoin
from typing import List, Optional

import numpy as np
import torch
from torch.utils import data
from tqdm import tqdm


class TMMotionDataset(data.Dataset):
    """Load paired TM or FR windows for evaluation.

    Session files follow data_dir/{subject}_01/{session}.pkl. The TM
    preprocessor (TM_preprocess_contra_rawY_walkonly.py) and FR preprocessor
    (FR_preprocess_contra_rawXYZ.py) store EEG [N, C, T_eeg], Y [N, T_kin, D],
    num_samples, session, subject, eeg_channels, y_names, and y_dim.

    With two-second windows, T_eeg = 200 at 100 Hz and T_kin = 40 at 20 Hz.
    The channel count C may vary by subject. By default TM uses six joint
    angles (GHR, GKR, GAR, GHL, GKL, GAL in measured_angle_names) and FR
    uses three wrist acceleration channels. The mean.npy and std.npy files
    in meta_dir each hold D values for the selected targets.

    Evaluation preserves the dataset order and includes the last partial batch.
    """

    def __init__(
        self,
        dataset_name: str,
        window_size: int = 40,          # T_kin = kin_rsfreq (20) × window_time (2) = 40
        unit_length: int = 4,
        data_dir: str = '/content/TM/',
        meta_dir: str = '/content/TM_meta/',
        subjects: Optional[List[str]] = None,
        sessions: Optional[List[str]] = None,
    ):
        self.window_size   = window_size
        self.unit_length   = unit_length
        self.dataset_name  = dataset_name
        self.motion_dir    = data_dir
        self.meta_dir      = meta_dir
        self.y_dim         = 6   # GHR, GKR, GAR, GHL, GKL, GAL

        # Load the training mean and standard deviation for each feature.
        mean = np.load(pjoin(self.meta_dir, 'mean.npy'))  # (D,)
        std  = np.load(pjoin(self.meta_dir, 'std.npy'))   # (D,)
        self.mean = torch.from_numpy(mean).float()
        self.std  = torch.from_numpy(std).float()

        # Find subject directories named {subject}_01.
        if subjects is None:
            available_dirs = [
                d for d in os.listdir(self.motion_dir)
                if os.path.isdir(pjoin(self.motion_dir, d)) and '_01' in d
            ]
            subjects = [d.split('_')[0] for d in available_dirs]

        target_subject_dirs = [f"{s}_01" for s in subjects]
        target_sessions     = sessions

        # Collect the paths of the selected session files.
        all_pkl_files = []
        for subject_dir_name in os.listdir(self.motion_dir):
            if subject_dir_name not in target_subject_dirs:
                continue
            cur_dir = pjoin(self.motion_dir, subject_dir_name)
            if not os.path.isdir(cur_dir):
                continue
            for file in os.listdir(cur_dir):
                if not file.endswith('.pkl'):
                    continue
                session_num = os.path.splitext(file)[0]
                if target_sessions is not None and session_num not in target_sessions:
                    continue
                full_path = pjoin(cur_dir, file)
                if os.path.getsize(full_path) > 0:
                    all_pkl_files.append(full_path)

        if not all_pkl_files:
            raise ValueError(
                f"No pkl files found in {self.motion_dir} "
                f"for subjects={subjects}, sessions={sessions}"
            )

        # Add each window to the sample list.
        print(f"\n[INFO] Loading TM eval data from {len(all_pkl_files)} pkl files...")
        self.data: list = []
        total_loaded = 0

        for pkl_file in tqdm(all_pkl_files, desc="Loading pkl files"):
            try:
                with open(pkl_file, 'rb') as f:
                    session_data = pickle.load(f)

                if 'Y' not in session_data:
                    print(f"Warning: skipping {pkl_file}: missing 'Y' field")
                    continue

                eeg_all     = session_data.get('EEG', None)   # [N, C, T_eeg] or None
                y_all       = session_data['Y']                # [N, T_kin, D]
                num_samples = session_data.get('num_samples', y_all.shape[0])
                session     = session_data.get(
                    'session', os.path.splitext(os.path.basename(pkl_file))[0]
                )
                subject     = session_data.get(
                    'subject', os.path.basename(os.path.dirname(pkl_file)).split('_')[0]
                )

                t_kin = y_all.shape[1]
                if t_kin != window_size:
                    print(
                        f"Warning: skipping {pkl_file}: "
                        f"Y time-length {t_kin} != window_size {window_size}"
                    )
                    continue

                for i in range(num_samples):
                    self.data.append({
                        'eeg':     eeg_all[i] if eeg_all is not None else None,  # [C, T_eeg]
                        'y':       y_all[i],   # [T_kin, D]
                        'session': session,
                        'subject': subject,
                    })
                    total_loaded += 1

            except (EOFError, pickle.UnpicklingError, KeyError) as e:
                print(f"Warning: skipping corrupted file {pkl_file}: {e}")
                continue

        print(f"[OK] Loaded {total_loaded} TM eval samples")

    # ------------------------------------------------------------------
    def inv_transform(self, data):
        """Undo normalization on a NumPy array or tensor with data * std + mean."""
        if isinstance(data, np.ndarray):
            return data * self.std.cpu().numpy() + self.mean.cpu().numpy()
        return data * self.std + self.mean

    def __len__(self):
        return len(self.data)

    def __getitem__(self, item):
        """Return (eeg, y, session, subject) for one window.

        The float EEG tensor [C, T_eeg] uses a common average reference
        and may be None. The standardized target is a float tensor of
        shape [T_kin, D]. Session and subject IDs are strings.
        """
        d = self.data[item]

        eeg = d['eeg']
        if eeg is not None:
            eeg = torch.from_numpy(eeg).float()              # [C, T_eeg]
            eeg = eeg - eeg.mean(dim=0, keepdim=True)        # Subtract the mean across channels at each EEG time step.

        y = torch.from_numpy(d['y']).float()     # [T_kin, D]
        y = (y - self.mean) / self.std           # Standardize each target channel using the training statistics.

        return eeg, y, d['session'], d['subject']


# ------------------------------------------------------------------
def DATALoader(
    dataset_name: str,
    batch_size: int,
    num_workers: int = 8,
    window_size: int = 40,
    unit_length: int = 4,
    data_dir: str = '/content/TM/',
    meta_dir: str = '/content/TM_meta/',
    subjects: Optional[List[str]] = None,
    sessions: Optional[List[str]] = None,
):
    dataset = TMMotionDataset(
        dataset_name,
        window_size=window_size,
        unit_length=unit_length,
        data_dir=data_dir,
        meta_dir=meta_dir,
        subjects=subjects,
        sessions=sessions,
    )
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,    # Keep the dataset order during evaluation.
        num_workers=num_workers,
        drop_last=False,  # Include the final incomplete batch.
    )


def cycle(iterable):
    while True:
        for x in iterable:
            yield x
