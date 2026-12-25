# FBM dataset guide for NeuroAction

Run the commands below from the repository root. See the [project README](README.md) for dependencies and the full training workflow. The [FBM data format guide](FBM_Preprocessed_Data_Format.md) describes each session file and includes a script to check its contents.

## 1. Select subjects and sessions

FBM includes subjects `02` through `10`. The available sessions can vary by subject. **Use the last valid session for testing and all other valid sessions for training.** Train one subject at a time in Stages 2 and 3 and for each baseline. Enter the same split manually for each run. Keep the two-digit IDs and use separate output directories for each subject and experiment.

The example below uses subject `05`, training on session `08` and testing on session `09` to check the workflow. To reproduce the experiments, list all training sessions for that subject. Stage 1 learns a VQ motion prior shared across subjects and has its own training split.

## 2. Prepare and preprocess the recordings

Place each subject's channel file and the matching files for every session directly in `dataset_base`. The example shows session `08` for subject `05`. Provide the same three MAT files for session `09`.

```text
/content/dataset_f/
├── AB_UH_05-chanlocs.bvct
├── AB_UH_05-T08-eeg.mat
├── AB_UH_05-T08-kin.mat
└── AB_UH_05-T08-emg.mat
```

Set the following variables in [FBM_preprocess_contra_22joint.py](NA/preprocessing/FBM_preprocess_contra_22joint.py) for your environment. The script locates the [reference skeleton](NA/visualization/example/000021.npy) relative to its own directory.

| Variable | Current value | Purpose |
| --- | --- | --- |
| `dataset_base` | `/content/dataset_f/` | Raw data directory. Keep the trailing `/` because the script appends filenames directly. |
| `output_base` | `/content/FBM/` | Output directory for one PKL file per valid session |
| `meta_output_dir` | `/content/FBM_meta/` | Output directory for the motion feature statistics `mean.npy` and `std.npy` |
| `calc_stats_subjects` | `None` | Subjects included in the statistics |
| `calc_stats_sessions` | `None` | Sessions included in the statistics |

**Compute statistics from training data only.** When both filters are `None`, all valid sessions contribute to the statistics, including the held-out test session. For this example, set the two filters as follows before running the script.

```python
calc_stats_subjects = ["05"]
calc_stats_sessions = ["08"]
```

These filters affect only the statistics. The script still writes `09.pkl`, and evaluation uses the same statistics as training. If subjects have different training sessions, the two lists cannot specify individual subject–session pairs. To compute shared statistics, prepare an input directory containing only the training sessions for each subject and keep a separate copy of the resulting statistics files.

```bash
python -m NA.preprocessing.FBM_preprocess_contra_22joint
```

The script skips session `00`, subjects with IDs below `02`, and sessions missing a matching KIN or EMG file. It only checks whether the EMG file exists. After preprocessing, check for `05_01/08.pkl`, `05_01/09.pkl`, and both NPY files in the statistics directory. Rerunning the script may overwrite files with the same names.

## 3. Check the data paths

| Component | Paths to check |
| --- | --- |
| NeuroAction | Set `self.motion_dir` and `self.meta_dir` separately in the loaders for [VQ training](NA/dataset/FBM_datasets/dataset_VQ_FBM.py), [EEG training](NA/dataset/FBM_datasets/dataset_TM_train.py), and [evaluation](NA/dataset/FBM_datasets/dataset_TM_eval.py). The defaults are `/content/FBM/` and `/content/FBM_meta/`. |
| Both baseline families | Point `--dataset_dir` to the PKL root directory. Set `self.meta_dir` separately in [PickleLoader_FBM](NeuroDyGait/pkl_dataset.py). It is independent of `--dataset_dir`. |
| Deep learning baselines | When running locally, make sure `log_txt` in [train_baseline.py](NeuroDyGait/train_baseline.py) points to a writable location. |
| FBM evaluator | The evaluator reads [opt.txt](checkpoints/t2m/Comp_v6_KLD01/opt.txt) and `checkpoints/t2m/text_mot_match/model/finest.tar` relative to the repository root. Git ignores `*.tar`, so place the weights there separately after cloning. |

## 4. Train NeuroAction in three stages

1. [Learn the VQ motion prior](NA/FBM_train_script/train_vq_fbm.py) once across all subjects. After preprocessing, manually rename each subject's last valid session file to `11.pkl`. For example, if subject `05` ends at session `09`, rename `05_01/09.pkl` to `05_01/11.pkl`. Leave an existing final `11.pkl` as is. Keep the original session ID inside the PKL and record the filename change so you can restore it for the subject-specific examples below.

   The [VQ training loader](NA/dataset/FBM_datasets/dataset_VQ_FBM.py) uses `subjects = None` and filters by filename, pooling the available sessions `01` through `10` across all subjects. Pass `--window-size 40 --eval-sessions 11` and leave `--eval-subjects` unset to evaluate on each subject's last session. The [FBM Stage 1 log](log/run_32_3.log) shows this configuration.

2. [Train the EEG encoder and Transformer](NA/FBM_train_script/train_t2m_trans.py). Set `--resume-pth` to the VQ checkpoint. The `--vq-name` option determines the cache directory `/content/HumanML3D/<vq-name>/`. The [cache loader](NA/dataset/FBM_datasets/dataset_TM_train_idx.py) reads every NPZ file in that directory. Use a fresh, empty directory whenever the subject, split, or VQ checkpoint changes.
3. [Refine the motion geometry](NA/FBM_train_script/train_t2m_trans_GF.py). This stage reads session PKL files directly. Use the same split and VQ weights as in Stage 2. Pass the matching Stage 2 checkpoints for this subject via `--resume-trans` and `--resume-eeg-encoder`. The training logs contain the evaluation results. The script does not save the refined VQ decoder separately.

The split arguments for Stages 2 and 3 use hyphens. Add the following arguments to the corresponding training commands.

```text
--train-subjects 05 --train-sessions 08 --eval-subjects 05 --eval-sessions 09
```

## 5. Run the baselines

Both baseline families use underscores in their split arguments. These examples use the same subject and split as the main model. The baseline option `--test_sessions` corresponds to NeuroAction's `--eval-sessions`.

The [deep learning example](NeuroDyGait/train_baseline.py) runs a small MTRT model for one epoch to check the data and output paths.

```bash
python -m NeuroDyGait.train_baseline --model_type MTRT --model_name MTRT --dataset_dir /content/FBM/ --train_subjects 05 --train_sessions 08 --test_subjects 05 --test_sessions 09 --epochs 1 --warmup_epochs 0 --batch_size 16 --mtrt_model_dim 32 --mtrt_n_heads 4 --mtrt_num_encoder_layers 1 --mtrt_num_decoder_layers 1 --out_dir results
```

The [classical decoder example](NeuroDyGait/train_baseline_Linear.py) uses LR to predict all 40 motion frames jointly from one EEG window. You can also select RR or UKF. UKF updates its estimate one frame at a time within each window.

```bash
python -m NeuroDyGait.train_baseline_Linear --decode_type LR --regression_mode window --dataset_dir /content/FBM/ --train_subjects 05 --train_sessions 08 --test_subjects 05 --test_sessions 09 --out_dir results
```
