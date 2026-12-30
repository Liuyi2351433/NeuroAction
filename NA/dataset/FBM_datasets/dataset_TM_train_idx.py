# Load cached FBM motion tokens and their EEG windows for Transformer training.

import os
from os.path import join as pjoin

import numpy as np
import torch
from torch.utils import data
from tqdm import tqdm


class EEG2MotionTokenDataset(data.Dataset):
    """Cache FBM motion tokens and EEG windows for Transformer training.

    train_t2m_trans.py saves each window in
    data_dir/{subject}_{session}_{sample_idx}.npz. The target array
    contains VQ-VAE indices [token_length]. Each file also records the
    subject and session IDs. Fetching a sample requires the cached EEG
    waveforms in eeg [59, T_eeg] and joint positions in global [T, 22, 3].

    All NPZ files in the directory are loaded into memory. Use a separate
    cache for each subject, split, and VQ checkpoint.
    """
    def __init__(self, data_dir, codebook_size=1024, max_motion_length=51, unit_length=4):
        self.data_dir = data_dir
        self.codebook_size = codebook_size
        self.mot_end_idx = codebook_size
        self.mot_pad_idx = codebook_size + 1
        self.max_motion_length = max_motion_length
        self.unit_length = unit_length
        
        # Collect the cached windows in this directory.
        data_files = []
        if os.path.exists(data_dir):
            for file in os.listdir(data_dir):
                if file.endswith('.npz'):
                    data_files.append(pjoin(data_dir, file))
        
        if len(data_files) == 0:
            raise ValueError(f"No npz files found in {data_dir}")
        
        # Load the cache into CPU memory, as in dataset_VQ_FBM.py.
        print(f"\n[INFO] Loading tokenized data from {len(data_files)} npz files into memory...")
        self.data = []  # Keep one dictionary per window with tokens, EEG, coordinates, and IDs.
        total_samples_loaded = 0
        
        for data_file in tqdm(data_files, desc="Loading npz files"):
            try:
                data = np.load(data_file, allow_pickle=True)
                
                target = data['target']  # [token_length]
                eeg = data.get('eeg', None)  # [59, T_eeg] or None
                global_data = data.get('global', None)  # [T, 22, 3] or None
                session = str(data.get('session', ''))
                subject = str(data.get('subject', ''))
                
                # Copy arrays before moving to the next file.
                data_item = {
                    'target': target.copy() if isinstance(target, np.ndarray) else np.array(target),
                    'eeg': eeg.copy() if eeg is not None else None,
                    'global': global_data.copy() if global_data is not None else None,
                    'session': session,
                    'subject': subject
                }
                
                self.data.append(data_item)
                total_samples_loaded += 1
                
            except (EOFError, KeyError) as e:
                print(f"Warning: skipping corrupted file {data_file}: {e}")
                continue
        
        print(f"[OK] Loaded {total_samples_loaded} samples into memory")
        print(f"Total number of samples: {len(self.data)}")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, item):
        """Return (eeg, m_tokens, m_tokens_len, global_data, subject).

        The float tensors contain EEG [59, T_eeg] and joint positions
        [T, 22, 3]. The token tensor contains the cached integer indices
        without padding. Its length is m_tokens_len. The subject ID is a string.
        """
        data_item = self.data[item]
        
        target = data_item['target']  # [token_length] - numpy array
        eeg = data_item['eeg']  # [59, T_eeg] or None
        global_data = data_item['global']  # [T, 22, 3] or None
        subject = data_item['subject']  # str
        
        # Keep the cached target unchanged.
        m_tokens = target.copy()
        m_tokens_len = m_tokens.shape[0]
        
        # Convert the arrays to tensors without padding the token sequence.
        m_tokens = torch.from_numpy(m_tokens).long()  # [token_length]
        eeg = torch.from_numpy(eeg).float()  # [59, T_eeg]
        global_data = torch.from_numpy(global_data).float()  # [T, 22, 3]

        return eeg, m_tokens, m_tokens_len, global_data, subject


def DATALoader(data_dir, batch_size, codebook_size=1024, max_motion_length=51, 
               unit_length=4, num_workers=8):
    
    trainSet = EEG2MotionTokenDataset(data_dir, codebook_size=codebook_size, 
                                     max_motion_length=max_motion_length, 
                                     unit_length=unit_length)
    train_loader = torch.utils.data.DataLoader(trainSet,
                                              batch_size,
                                              shuffle=True,
                                              num_workers=num_workers,
                                              drop_last=True)
    
    return train_loader


def cycle(iterable):
    while True:
        for x in iterable:
            yield x

