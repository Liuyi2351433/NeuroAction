# Load and normalize FBM motion windows for VQ-VAE training.
# Adapts the T2M-GPT VQ dataset interface and sampling helpers for FBM sessions.
# https://github.com/Mael-zys/T2M-GPT/blob/b1446f1239f0fce579f922b5b10dd1b1103669cc/dataset/dataset_VQ.py
# See the repository root LICENSE for Apache-2.0 terms.

import os
import pickle
from os.path import join as pjoin

import numpy as np
import torch
from torch.utils import data
from tqdm import tqdm


class VQMotionDataset(data.Dataset):
    """Load motion vectors for FBM VQ-VAE training.

    FBM_preprocess_contra_22joint.py writes one session to
    {motion_dir}/{subject}_01/{session}.pkl. With N windows, the file
    contains EEG [N, C_eeg, T_eeg], vec [N, T, 263], global [N, T, 22, 3],
    num_samples, and the session and subject IDs as strings.

    FBM uses 59 channels and 200 samples per two-second EEG window.
    The motion representation contains 40 frames after the last of
    39 HumanML3D feature vectors is repeated. Pass window_size=40 for
    these files. The loader skips sessions with a different frame count.

    Only vec is cached for training. The training split is controlled by
    the subjects and sessions variables in this loader.
    """
    def __init__(self, dataset_name, window_size=64, unit_length=4):
        
        # Select the subjects and sessions used to train the motion prior.
        subjects = None  # None selects all subjects.
        sessions = ['01','02','03','04','05','06','07','08','09','10'] # Set to None to include all sessions.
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
        
        # Cache only the motion vectors.
        self.data = []  # Each entry is a NumPy array of shape [T, 263].
        self.lengths = []  # Reserved for sequence lengths. The current loader uses fixed-size windows.
        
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
        print(f"\n[INFO] Loading vec data from {len(all_pkl_files)} pkl files...")
        total_samples_loaded = 0
        
        for pkl_file in tqdm(all_pkl_files, desc="Loading pkl files"):
            try:
                with open(pkl_file, 'rb') as f:
                    session_data = pickle.load(f)
                
                if "vec" not in session_data:
                    print(f"Warning: skipping {pkl_file}: missing 'vec' field")
                    continue
                
                vec_all = session_data["vec"]  # [num_samples, T, 263]
                num_samples = vec_all.shape[0]
                vec_length = vec_all.shape[1]  # Number of motion frames per window in this file.
                
                # Skip any file whose motion length differs from window_size.
                if vec_length != window_size:
                    print(f"Warning: skipping {pkl_file}: vec length {vec_length} != window_size {window_size}")
                    continue
                
                # Append one vector sequence per window.
                for sample_idx in range(num_samples):
                    vec = vec_all[sample_idx]  # [T, 263] - numpy array
                    self.data.append(vec)  # [T, 263]
                    total_samples_loaded += 1
                    
            except (EOFError, pickle.UnpicklingError, KeyError) as e:
                print(f"Warning: skipping corrupted file {pkl_file}: {e}")
                continue
        
        print(f"[OK] Loaded {total_samples_loaded} motion sequences")
        print(f"Total number of motions: {len(self.data)}")

    def inv_transform(self, data):
        """Undo normalization by computing data * std + mean."""
        return data * self.std + self.mean
    
    def __len__(self):
        return len(self.data)

    def __getitem__(self, item):
        """Return one standardized motion window of shape [window_size, 263]."""
        motion = self.data[item]  # [T, 263] - numpy array
        
        # Convert the selected motion window to a float tensor.
        motion = torch.from_numpy(motion).float()  # [window_size, 263]
        
        # Standardize each motion feature.
        motion = (motion - self.mean) / self.std

        return motion

def DATALoader(dataset_name,
               batch_size,
               num_workers = 8,
               window_size = 64,
               unit_length = 4):
    
    trainSet = VQMotionDataset(dataset_name, window_size=window_size, unit_length=unit_length)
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
