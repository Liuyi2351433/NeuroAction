# FBM preprocessed data format

The [preprocessing script](NA/preprocessing/FBM_preprocess_contra_22joint.py) saves a Python dictionary for each valid session. One PKL file contains all windows from that session. The shapes below assume the current `waveform` configuration. The sampling rates, window duration, and stride depend on the constants you set for each run. See the [FBM dataset guide](FBM_Dataset_Guide.md) for the input files and training splits.

## File layout

```text
/content/
├── FBM/                 # output_base
│   └── 05_01/
│       ├── 08.pkl
│       └── 09.pkl
└── FBM_meta/            # meta_output_dir
    ├── mean.npy
    └── std.npy
```

The preprocessor writes `<output_base>/<subject>_01/<session>.pkl`. The directory suffix `_01` is fixed. For example, `05_01/08.pkl` contains all of session `08` for subject `05`. The number of windows retained after alignment, `N`, may differ across sessions.

Run the file check below before [renaming the last session for Stage 1](FBM_Dataset_Guide.md#4-train-neuroaction-in-three-stages). After renaming, the filename may be `11.pkl` while the stored `session` field still holds the original ID.

## Six fields in each session PKL file

| Field | Type | Shape or example | Description |
| --- | --- | --- | --- |
| `EEG` | NumPy `float32` | `(N, 59, 200)` | Windows, channels, and samples |
| `vec` | NumPy `float32` | `(N, 40, 263)` | Windows, motion frames, and HumanML3D features. The script saves these features before applying the feature means and standard deviations. |
| `global` | NumPy `float32` | `(N, 40, 22, 3)` | Windows, motion frames, joints, and XYZ coordinates. Joint index 0 is the root. |
| `num_samples` | `int` | `N` | Size of the first dimension of all three arrays |
| `subject` | `str` | `"05"` | Subject ID with the leading zero preserved |
| `session` | `str` | `"08"` | Session ID with the leading zero preserved |

For each index `i`, `EEG[i]`, `vec[i]`, and `global[i]` describe the same window. The PKL file does not contain `kin`, `EEG_X`, or `Y`. The baseline loader supplies `EEG_X` and `Y` when it reads the file.

## How the script creates windows

- **Timing.** The current configuration removes the first 10 seconds and the last 8 seconds and applies no EEG offset. Each window spans 2 seconds (`window_time = 2`). Two windows start every second (`seg_freq = 2`), giving a stride of 0.5 seconds. If the window counts across modalities differ by one or two, the script trims the ends to match the smallest count. It skips the session if the difference exceeds two windows.
- **EEG.** The script reads waveforms from `eeg.rawdata`, drops FCZ, and orders the remaining 59 channels according to `GPP_ch_names`. It applies a 0.1–48 Hz band-pass filter, a 50 Hz notch filter, and common average referencing, then resamples to 100 Hz. Each window contains 200 samples per channel.
- **Motion.** The script reads 23 joints from `kin.data.position`. The [coordinate conversion](NA/preprocessing/convert_fbm_to_amass_format.py) removes L3, reorders the remaining 22 joints to match AMASS, and maps the coordinates to `(-Y, Z, X)`. A 5 Hz low-pass filter followed by interpolation to 20 Hz yields 40 frames per window.
- **Coordinate system.** For each window, the [skeleton processing code](NA/preprocessing/sd_sk.py) matches the motion to the [reference skeleton](NA/visualization/example/000021.npy), places the soles on the floor, moves the root's initial XZ position to the origin, and aligns the initial facing direction with +Z. The `global` array retains root motion within the window. Adjacent windows have their own origins and orientations, so concatenating them directly can introduce abrupt jumps.

## 263-dimensional motion representation

The `vec` array includes differences between consecutive frames, so 40 coordinate frames yield 39 feature frames. The script repeats the last feature frame once to restore the length to 40. The `global` array retains all 40 coordinate frames directly. The table uses Python slices with an inclusive start and exclusive stop.

| `vec[..., start:stop]` | Dimensions | Contents |
| --- | ---: | --- |
| `0:4` | 4 | Change in root rotation around the Y axis, root velocity in the XZ plane, and root height |
| `4:67` | 63 | Local positions of the 21 non-root joints |
| `67:193` | 126 | 6D rotations of the 21 non-root joints |
| `193:259` | 66 | Local velocities of all 22 joints |
| `259:263` | 4 | Two contact flags per foot |

## Statistics and training interfaces

Both `mean.npy` and `std.npy` contain `float32` arrays of shape `(263,)`. The script flattens `vec` across the selected sessions to `(total_frames, 263)` and computes the mean and population standard deviation of each feature. Both overlapping windows and repeated final frames contribute to the statistics. The minimum standard deviation is `1e-6`. If no valid frames meet the selection criteria, the script does not write new statistics.

Compute the statistics on training sessions only and reuse them for evaluation. The loaders apply `(vec - mean) / std` and restore the original scale with `normalized * std + mean`. For each `(59, 200)` EEG window, the EEG loader subtracts the mean across channels at each time point.

| Loader | Return value for one sample |
| --- | --- |
| [VQ training](NA/dataset/FBM_datasets/dataset_VQ_FBM.py) | Standardized motion window `motion` |
| [EEG training](NA/dataset/FBM_datasets/dataset_TM_train.py) and [evaluation](NA/dataset/FBM_datasets/dataset_TM_eval.py) | `(eeg, vec, global_data, session, subject)` with standardized `vec` |
| [Stage 2 cache](NA/dataset/FBM_datasets/dataset_TM_train_idx.py) | `(eeg, m_tokens, m_tokens_len, global_data, subject)` from one NPZ file per window. The `target` field supplies the motion token sequence. |
| [PickleLoader_FBM](NeuroDyGait/pkl_dataset.py) | A dictionary containing `EEG_X`, `Y`, `domain`, `session`, and `subject`. The `Y` field holds the standardized `vec` array. |

## Check a single session

Run this code only on PKL files you created yourself or obtained from a trusted source. Update both paths to point to the session file and the training statistics directory. If you changed the sampling rates or window duration, adjust the expected shapes accordingly.

```python
import pickle
from pathlib import Path

import numpy as np

path = Path("/content/FBM/05_01/08.pkl")
meta = Path("/content/FBM_meta")
with path.open("rb") as f:
    data = pickle.load(f)

assert set(data) == {"EEG", "vec", "global", "num_samples", "subject", "session"}
assert path.parent.name == f"{data['subject']}_01"
assert data["session"] == path.stem
n = data["num_samples"]
assert isinstance(n, int) and n > 0
shapes = {"EEG": (n, 59, 200), "vec": (n, 40, 263), "global": (n, 40, 22, 3)}
for key, shape in shapes.items():
    x = data[key]
    assert x.shape == shape and x.dtype == np.float32, (key, x.shape, x.dtype)
    assert np.isfinite(x).all(), key

np.testing.assert_array_equal(data["vec"][:, -1], data["vec"][:, -2])
mean = np.load(meta / "mean.npy")
std = np.load(meta / "std.npy")
assert mean.shape == std.shape == (263,)
assert mean.dtype == std.dtype == np.float32
assert np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all()
print(path, n, "windows passed the format checks")
```
