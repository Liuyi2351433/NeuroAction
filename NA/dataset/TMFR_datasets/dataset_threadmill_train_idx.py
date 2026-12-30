# Read cached TM or FR motion tokens and EEG windows for Transformer training.

import os
from os.path import join as pjoin
from typing import List

import numpy as np
import torch
from torch.utils import data
from tqdm import tqdm


class TMTokenDataset(data.Dataset):
    """Load cached TM or FR motion tokens for Transformer training.

    train_threadmill_trans.py encodes Y using the frozen VQ-VAE and
    writes one data_dir/{subject}_{session}_{sample_idx}.npz file per
    window. Each file contains token indices in target [token_length],
    the session and subject IDs, and the EEG array [C, T_eeg] when
    available. TM and FR use low-dimensional targets and omit global
    joint positions.

    For 40 kinematic frames and unit_length=4, the encoder produces
    10 tokens. The default max_motion_length of 11 allows for an end
    token. This loader returns the cached sequence unchanged, without
    padding or appending a token. Adjust the nominal length if the
    VQ-VAE downsampling factor changes.
    """

    def __init__(
        self,
        data_dir: str,
        codebook_size: int = 1024,
        max_motion_length: int = 11,   # Nominal capacity for T_kin / unit_length tokens plus one end token.
        unit_length: int = 4,
    ):
        self.data_dir         = data_dir
        self.codebook_size    = codebook_size
        self.mot_end_idx      = codebook_size        # end-of-sequence token id
        self.mot_pad_idx      = codebook_size + 1    # padding token id
        self.max_motion_length = max_motion_length
        self.unit_length      = unit_length

        # Collect all NPZ windows in the cache directory.
        data_files: List[str] = []
        if os.path.exists(data_dir):
            for file in os.listdir(data_dir):
                if file.endswith('.npz'):
                    data_files.append(pjoin(data_dir, file))

        if not data_files:
            raise ValueError(f"No npz files found in {data_dir}")

        # Load token sequences and metadata into CPU memory.
        print(f"\n[INFO] Loading TM tokenized data from {len(data_files)} npz files...")
        self.data: list = []
        total_loaded = 0

        for data_file in tqdm(data_files, desc="Loading npz files"):
            try:
                d = np.load(data_file, allow_pickle=True)

                target  = d['target']                          # [token_length]
                eeg     = d['eeg'] if 'eeg' in d else None    # [C, T_eeg] or None
                session = str(d['session']) if 'session' in d else ''
                subject = str(d['subject']) if 'subject' in d else ''

                self.data.append({
                    'target':  target.copy() if isinstance(target, np.ndarray) else np.array(target),
                    'eeg':     eeg.copy() if eeg is not None else None,
                    'session': session,
                    'subject': subject,
                })
                total_loaded += 1

            except (EOFError, KeyError) as e:
                print(f"Warning: skipping corrupted file {data_file}: {e}")
                continue

        print(f"[OK] Loaded {total_loaded} TM tokenized samples")

    # ------------------------------------------------------------------
    def __len__(self):
        return len(self.data)

    def __getitem__(self, item):
        """Return (eeg, m_tokens, m_tokens_len, subject).

        EEG is a float tensor [C, T_eeg] or None. The unpadded long tensor
        m_tokens has m_tokens_len elements. The subject ID is a string.
        """
        d = self.data[item]

        target  = d['target'].copy()   # [token_length]
        eeg     = d['eeg']
        subject = d['subject']

        m_tokens_len = int(target.shape[0])
        m_tokens     = torch.from_numpy(target).long()                            # [token_length]
        eeg          = torch.from_numpy(eeg).float() if eeg is not None else None # [C, T_eeg]

        return eeg, m_tokens, m_tokens_len, subject


# ------------------------------------------------------------------
def DATALoader(
    data_dir: str,
    batch_size: int,
    codebook_size: int = 1024,
    max_motion_length: int = 11,
    unit_length: int = 4,
    num_workers: int = 8,
):
    dataset = TMTokenDataset(
        data_dir,
        codebook_size=codebook_size,
        max_motion_length=max_motion_length,
        unit_length=unit_length,
    )
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
    )


def cycle(iterable):
    while True:
        for x in iterable:
            yield x
