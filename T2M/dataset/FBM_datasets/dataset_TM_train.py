# Load aligned FBM EEG and motion windows for token generation and geometric fine-tuning.

import os
import pickle
from os.path import join as pjoin
from typing import List, Optional

import numpy as np
import torch
from torch.utils import data
from tqdm import tqdm


class VQMotionDataset(data.Dataset):
    """Load paired EEG and motion windows for FBM training.

    FBM_preprocess_contra_22joint.py writes one session to
    {motion_dir}/{subject}_01/{session}.pkl. With N windows, the file
    contains EEG [N, C_eeg, T_eeg], vec [N, T, 263], global [N, T, 22, 3],
    num_samples, and the session and subject IDs as strings.

    FBM uses 59 channels and 200 samples per two-second EEG window.
    The motion representation contains 40 frames after the last of
    39 HumanML3D feature vectors is repeated. Pass window_size=40 for
    these files. The loader skips sessions with a different frame count.
    """
    def __init__(self, dataset_name, window_size=64, unit_length=4, 
                 subjects: Optional[List[str]] = None, 
                 sessions: Optional[List[str]] = None):
        # Apply the subject and session filters supplied by the caller.
        # A filter set to None includes every available ID.
        self.window_size = window_size
        self.unit_length = unit_length
        self.dataset_name = dataset_name

        self.motion_dir = r'/content/FBM/'
        self.joints_num = 22
        self.meta_dir = r'/content/FBM_meta/'

        # Load the training mean and standard deviation for each feature.
        mean = np.load(pjoin(self.meta_dir, 'mean.npy'))  # (263,)
        std = np.load(pjoin(self.meta_dir, 'std.npy'))    # (263,)
        
        self.mean = torch.from_numpy(mean).float()
        self.std = torch.from_numpy(std).float()
        
        # Cache the windows from each selected session.
        self.data = []  # One dictionary per window with EEG, motion vectors, coordinates, and IDs.
        
        # Use every available subject when no list was provided.
        if subjects is None:
            # Discover subject directories under the motion root.
            available_dirs = [d for d in os.listdir(self.motion_dir) 
                            if os.path.isdir(pjoin(self.motion_dir, d)) and '_01' in d]
            subjects = [d.split('_')[0] for d in available_dirs]
        
        # Subject directories follow the {subject}_01 naming convention.
        target_subject_dirs = [f"{s}_01" for s in subjects]
        target_sessions = sessions  # None selects all sessions.
        
        # Collect the paths of the selected session files.
        all_pkl_files = []
        for subject_dir_name in os.listdir(self.motion_dir):
            if subject_dir_name not in target_subject_dirs:
                continue
                
            cur_dir = pjoin(self.motion_dir, subject_dir_name)
            if not os.path.isdir(cur_dir):
                continue

            for file in os.listdir(cur_dir):
                if file.endswith('.pkl') and not file.endswith('.meta.json'):
                    # Use the filename stem as the session ID.
                    session_num = os.path.splitext(file)[0]
                    
                    # Skip sessions outside the requested set.
                    if target_sessions is not None and session_num not in target_sessions:
                        continue
                    full_path = pjoin(cur_dir, file)
                    if os.path.getsize(full_path) > 0:
                        all_pkl_files.append(full_path)
        
        if len(all_pkl_files) == 0:
            raise ValueError(f"No pkl files found in {self.motion_dir} for subjects {subjects}, sessions {sessions}")
        
        # Load the matching session files into memory.
        print(f"\n[INFO] Loading all data fields from {len(all_pkl_files)} pkl files...")
        total_samples_loaded = 0
        
        for pkl_file in tqdm(all_pkl_files, desc="Loading pkl files"):
            try:
                with open(pkl_file, 'rb') as f:
                    session_data = pickle.load(f)
                
                if "vec" not in session_data:
                    print(f"Warning: skipping {pkl_file}: missing 'vec' field")
                    continue
                
                # Read the motion vectors, available EEG and joint coordinates, and metadata.
                eeg_all = session_data.get("EEG", None)  # [num_samples, C_eeg, T_eeg] (C_eeg: 59 for FBM, 15 for Move4AS)
                vec_all = session_data["vec"]  # [num_samples, T, 263]
                global_all = session_data.get("global", None)  # [num_samples, T, 22, 3]
                num_samples = session_data.get("num_samples", vec_all.shape[0])
                session = session_data.get("session", os.path.splitext(os.path.basename(pkl_file))[0])
                subject = session_data.get("subject", os.path.basename(os.path.dirname(pkl_file)).split('_')[0])
                
                vec_length = vec_all.shape[1]  # Number of motion frames per window in this file.
                
                # Skip any file whose motion length differs from window_size.
                # A mismatch across all sessions leaves the dataset empty.
                # Match window_size to the number of frames saved by preprocessing,
                # or regenerate the sessions with the desired window length.
                if vec_length != window_size:
                    print(f"Warning: skipping {pkl_file}: vec length {vec_length} != window_size {window_size}")
                    print(f"  -> Data was preprocessed with window_size={vec_length}, but current window_size={window_size}")
                    print(f"  -> Please check: down_t parameter should be set so that 2**down_t == {vec_length}")
                    continue
                
                # Add each window to the sample list.
                for sample_idx in range(num_samples):
                    data_item = {
                        'eeg': eeg_all[sample_idx] if eeg_all is not None else None,  # [C_eeg, T_eeg] or None
                        'vec': vec_all[sample_idx],  # [T, 263]
                        'global': global_all[sample_idx] if global_all is not None else None,  # [T, 22, 3] or None
                        'session': session,
                        'subject': subject,
                        'num_samples': num_samples
                    }
                    self.data.append(data_item)
                    total_samples_loaded += 1
                    
            except (EOFError, pickle.UnpicklingError, KeyError) as e:
                print(f"Warning: skipping corrupted file {pkl_file}: {e}")
                continue
        
        print(f"[OK] Loaded {total_samples_loaded} samples")
        print(f"Total number of samples: {len(self.data)}")

    def inv_transform(self, data):
        """Undo normalization by computing data * std + mean."""
        return data * self.std + self.mean
    
    def __len__(self):
        return len(self.data)

    def __getitem__(self, item):
        """Return (eeg, vec, global_data, session, subject) for one window.

        The EEG tensor [C_eeg, T_eeg] uses a common average reference.
        The standardized motion tensor has shape [window_size, 263], and
        global_data contains joint positions [T, 22, 3]. EEG or positions
        can be None when absent. Session and subject IDs are strings.
        """
        data_item = self.data[item]
        
        eeg = data_item['eeg']  # [C_eeg, T_eeg] or None
        vec = data_item['vec']  # [T, 263]
        global_data = data_item['global']  # [T, 22, 3] or None
        session = data_item['session']
        subject = data_item['subject']
        
        # Use the same common average reference as the baseline loader.
        if eeg is not None:
            eeg = torch.from_numpy(eeg).float()  # [C_eeg, T_eeg]
            # Subtract the mean across channels at each EEG time step.
            eeg = eeg - eeg.mean(dim=0, keepdim=True)
            #eeg = eeg/100.0 
        
        # Standardize the motion features using the training statistics.
        vec = torch.from_numpy(vec).float()  # [window_size, 263]
        vec = (vec - self.mean) / self.std
        
        # Keep the global joint coordinates in their original scale.
        if global_data is not None:
            global_data = torch.from_numpy(global_data).float()  # [T, 22, 3]

        return eeg, vec, global_data, session, subject

def DATALoader(dataset_name,
               batch_size,
               num_workers = 8,
               window_size = 64,
               unit_length = 4,
               subjects: Optional[List[str]] = None,
               sessions: Optional[List[str]] = None):
    
    trainSet = VQMotionDataset(dataset_name, window_size=window_size, unit_length=unit_length, 
                               subjects=subjects, sessions=sessions)
    train_loader = torch.utils.data.DataLoader(trainSet,
                                              batch_size,
                                              shuffle=True,
                                              #sampler=sampler,
                                              num_workers=num_workers,
                                              #collate_fn=collate_fn,
                                              drop_last = True)
    
    return train_loader

def cycle(iterable):
    while True:
        for x in iterable:
            yield x
