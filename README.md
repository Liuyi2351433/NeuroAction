<h1 align="center">NeuroAction</h1>

<p align="center">
  <strong>Aligning EEG to Discrete Motion Primitives for Continuous Motion Decoding</strong>
</p>

<p align="center">
  Yi Liu &nbsp;·&nbsp; Qi Zhang &nbsp;·&nbsp; HaoLin Li &nbsp;·&nbsp; Lai Zhong Yuan &nbsp;·&nbsp; Lei Zhu &nbsp;·&nbsp; Heng Tao Shen
</p>

<p align="center">
  <strong><a href="https://iclr.cc/Conferences/2027">ICLR 2027</a></strong><br>
  The Fifteenth International Conference on Learning Representations
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.30817"><strong>arXiv</strong></a> &nbsp;·&nbsp;
  <a href="https://arxiv.org/pdf/2611.30817"><strong>Paper PDF</strong></a> &nbsp;·&nbsp;
  <a href="#paper-figures"><strong>Figures</strong></a> &nbsp;·&nbsp;
  <a href="log/README.md"><strong>Training logs</strong></a> &nbsp;·&nbsp;
  <a href="#citation"><strong>BibTeX</strong></a>
</p>

<p align="center">
  <a href="assets/demo2.pdf"><img src=".github/teaser.png" width="100%" alt="Four pairs of skeleton sequences compare recorded motion with NeuroAction predictions for descending stairs, turning left, turning right and walking forward."></a>
  <br>
  <em>Figure 1. Each pair shows recorded motion on the left and motion decoded from EEG on the right (FBM, subject 10, session 11).</em>
</p>

This repository contains the official PyTorch implementation of **NeuroAction**. Given two seconds of scalp EEG, NeuroAction decodes 40 frames of motion. We evaluate the model on full-body movement, treadmill walking, and upper-limb reaching and grasping.

[Results](#main-results) · [Installation](#installation) · [Data](#data) · [Training](#training) · [Baselines](#baselines) · [Evaluation and visualization](#evaluation-and-visualization) · [Credits and licenses](#credits-and-licenses)

## How it works

1. **Learn a motion vocabulary.** A VQ-VAE learns a shared set of motion primitives from the training recordings of each dataset.
2. **Predict primitives from EEG.** A prototype loss aligns EEG features with the motion codebook. A supervised contrastive loss brings EEG features for the same primitive closer together. The EEG-to-motion Transformer predicts all motion tokens in a window in parallel.
3. **Refine the trajectory.** A geometric loss on decoded motion improves reconstruction while the motion encoder and codebook stay fixed.

See the [model architecture](assets/model_full_nips.pdf) and [eight decoded primitives](assets/fbm_codebook_decodings.pdf).

## Main results

Stage 3 reconstruction scores from Table 1 of the [paper](https://arxiv.org/abs/2611.30817). Each value is the mean ± standard deviation across subjects.

| Dataset | Subjects | PCC ↑ | R² ↑ | RMSE ↓ |
| :--- | ---: | ---: | ---: | ---: |
| Full-body movement (FBM) | 9 | 0.522 ± 0.238 | 0.110 ± 0.354 | 0.718 ± 0.229 |
| Reaching and grasping (FR) | 5 | 0.657 ± 0.152 | 0.250 ± 0.340 | 0.230 ± 0.038 |
| Treadmill walking (TM) | 6 | 0.485 ± 0.211 | 0.184 ± 0.148 | 0.404 ± 0.052 |

FBM scores cover 30 end-effector coordinates, FR scores cover three wrist acceleration components, and TM scores cover six joint angles. RMSE values are specific to each dataset.

## Installation

Run the commands from the repository root. The main training scripts require a CUDA-capable GPU. The example uses Bash, Python 3.10 and PyTorch 2.5.1 with CUDA 11.8. For a different CUDA build, choose the corresponding wheel from the [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/#v251).

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -c "import torch, mne, h5py, tensorboard; print(torch.__version__, torch.cuda.is_available())"
```

Check that the last command prints `True` for CUDA. The root [requirements.txt](requirements.txt) covers preprocessing, NeuroAction, all nine baselines and visualization.

## Data

Obtain each dataset from its original provider. The repository includes the processing scripts and an FBM reference skeleton. You will need the raw recordings to train the models. The [example logs](log/README.md) document runs without bundling the trained NeuroAction weights.

| Dataset | EEG per window | Motion per window | Subjects | Test session |
| --- | --- | --- | --- | --- |
| FBM · full-body movement | 59 × 200 | 40 × 263 motion features | 02–10 | Last valid session for each subject |
| TM · treadmill walking | 60 × 200 | 40 × 6 bilateral hip, knee and ankle angles | 01, 02, 05, 06, 07, 08 | 03 |
| FR · reaching and grasping | 31 × 200 | 40 × 3 wrist acceleration | 05, 07, 13, 15, 22 | 03 |

### Prepare the recordings

Edit `dataset_base`, `output_base` and `meta_output_dir` at the top of the relevant script. Keep the original subject and session numbering, including leading zeros.

| Dataset | Input files | Preprocessing script |
| --- | --- | --- |
| FBM | Matching `-eeg.mat`, `-kin.mat`, `-emg.mat` and channel information in `.bvct` files | [FBM preprocessing](T2M/preprocessing/FBM_preprocess_contra_22joint.py) |
| TM | Trial folders such as `SL07-T01` with `eeg.txt`, `joints.txt` and channel metadata | [TM preprocessing](T2M/preprocessing/TM_preprocess_contra_rawY_walkonly.py) |
| FR | Session files ending in `_task-reachingandgrasping_eeg.mat` | [FR preprocessing](T2M/preprocessing/FR_preprocess_contra_rawXYZ.py) |

For the paper's two-second windows and 0.5-second stride, set `window_time = 2` and `seg_freq = 2`. Use `eeg_feature_mode = 'waveform'`. For TM and FR, use `kin_lowpass_freq = 5.0`, leave the augmented targets disabled and set `calc_stats_sessions = ['01', '02']`. Limit `calc_stats_subjects` to the selected subjects.

Run the command for the dataset you prepared.

```bash
python -m T2M.preprocessing.FBM_preprocess_contra_22joint
python -m T2M.preprocessing.TM_preprocess_contra_rawY_walkonly
python -m T2M.preprocessing.FR_preprocess_contra_rawXYZ
```

The training example below assumes `output_base = 'data/TM/'` and `meta_output_dir = 'data/TM_meta/'`. After preprocessing, subject 07 should have the following files.

```text
data/
├── TM/
│   └── 07_01/
│       ├── 01.pkl
│       ├── 02.pkl
│       └── 03.pkl
└── TM_meta/
    ├── mean.npy
    └── std.npy
```

Each session pairs EEG windows with motion windows in the same order. The motion field is `vec` for FBM and `Y` for TM and FR.

### FBM setup

- Keep the [reference skeleton](T2M/visualization/example/README.md) in `T2M/visualization/example/` and [SkeletonDiffusion-main](SkeletonDiffusion-main/README.md) next to `T2M/`.
- The FBM loaders use `/content/FBM/` and `/content/FBM_meta/` by default. If you change these paths, update the [FBM loaders](T2M/dataset/FBM_datasets) and the [baseline loader](NeuroDyGait/pkl_dataset.py). Check the cache and log paths under `/content/` as well.
- Download the pretrained motion evaluator using the [checkpoint instructions](checkpoints/README.md). Place `finest.tar` in `checkpoints/t2m/text_mot_match/model/`. Git excludes this archive. The evaluator is required for FBM training and distributional metrics.
- The [FBM data guide](FBM数据集使用说明.md) and [session format guide](FBM预处理数据格式说明.md) provide additional setup and inspection examples in Chinese.

## Training

**Train the motion tokenizer once per dataset. Train the EEG decoder separately for each subject.** Set the subject and session lists manually for each run. Use the same split for NeuroAction and every baseline.

| Stage | FBM | TM and FR |
| --- | --- | --- |
| 1 · Learn motion primitives | [train_vq_fbm.py](T2M/FBM_train_script/train_vq_fbm.py) | [train_threadmill_vq.py](T2M/TMFR_train_script/train_threadmill_vq.py) |
| 2 · Predict motion tokens from EEG | [train_t2m_trans.py](T2M/FBM_train_script/train_t2m_trans.py) | [train_threadmill_trans.py](T2M/TMFR_train_script/train_threadmill_trans.py) |
| 3 · Refine the decoded motion | [train_t2m_trans_GF.py](T2M/FBM_train_script/train_t2m_trans_GF.py) | [train_threadmill_trans_GF.py](T2M/TMFR_train_script/train_threadmill_trans_GF.py) |

Stage 1 has its own data selection. For TM and FR it reads sessions 01 and 02 from every subject in the input directory. Include only the intended subjects. For FBM, check the subject and session lists in [dataset_VQ_FBM.py](T2M/dataset/FBM_datasets/dataset_VQ_FBM.py). When last sessions differ across subjects, prepare a training-only directory that excludes each subject's test session.

### Worked example · TM subject 07

Run the blocks in order in a single Bash session. Stage 1 illustrates how to produce a compatible tokenizer. Stages 2 and 3 use the training settings from the [TM logs](log/README.md) with local paths and new experiment names. Reduce the batch size if needed for GPU memory or small training sets. Training loaders drop incomplete batches.

#### Stage 1 · Motion tokenizer

Use the same VQ settings in all three stages. This example monitors reconstruction on sessions 01 and 02 and keeps session 03 out of tokenizer training. The Stage 1 evaluation loader needs at least 32 windows for a full batch.

```bash
VQ=(--dataname t2m --kin-dim 6 --nb-code 16 --code-dim 256
    --output-emb-width 256 --width 256 --down-t 2 --stride-t 2
    --lr-scheduler-type cosine --weight-decay 0.001 --out-dir runs)

python -m T2M.TMFR_train_script.train_threadmill_vq "${VQ[@]}" \
  --data-dir data/TM --meta-dir data/TM_meta --eval-sessions 01 02 \
  --window-size 40 --recons-loss l1 --loss-vel 0 --commit 0.02 \
  --exp-name TM_VQ --lr 2e-4 --batch-size 128 --total-iter 100000 \
  --warm-up-iter 1000 --eval-iter 1000
```

#### Stage 2 · EEG-to-motion alignment

Keep the tokenizer fixed. The two alignment losses use the motion codebook as the source of prototypes and token assignments as labels. Choose a fresh `--vq-name` whenever the subject, sessions or tokenizer change. The loader reads all cached windows in that directory.

```bash
export TM_TOKEN_DIR=runs/token_cache
EEG=(--tm-data-dir data/TM --tm-meta-dir data/TM_meta
     --train-subjects 07 --train-sessions 01 02 --eval-subjects 07 --eval-sessions 03
     --seq-len 40 --eeg-channels 60 --eeg-token-num 10 --motion-token-num 10
     --block-size 10 --clip-dim 256 --embed-dim-gpt 256 --num-layers 8
     --use-parallel-decode --if-maxtest --eeg-feature-mode trans_only --eeg-align-temperature 0.07
     --resume-pth runs/TM_VQ/net_best.pth)

python -m T2M.TMFR_train_script.train_threadmill_trans "${VQ[@]}" "${EEG[@]}" \
  --vq-name TM_07_01_02_v1 --exp-name TM_07_S2 --pkeep 1 \
  --eeg-align-loss-weight 1 --eeg-supcon-loss-weight 1 \
  --eeg-supcon-temperature 0.07 \
  --lr 1e-3 --batch-size 512 --total-iter 9000 --eval-iter 100 --print-iter 100
```

#### Stage 3 · Geometric refinement

Load the paired EEG encoder and Transformer checkpoints from the same Stage 2 run. The VQ encoder and codebook remain fixed while the motion decoder is updated.

```bash
python -m T2M.TMFR_train_script.train_threadmill_trans_GF "${VQ[@]}" "${EEG[@]}" \
  --resume-trans runs/TM_07_S2/trans_best_rmse.pth \
  --resume-eeg-encoder runs/TM_07_S2/eeg_encoder_best_rmse.pth \
  --gf-unfreeze-decoder --gf-geom-loss-type mse \
  --gf-ce-loss-weight 0 --gf-geom-loss-weight 1 \
  --gf-tau-start 0.1 --gf-tau-end 0.05 --pkeep 0.3 \
  --drop-out-rate 0.9 --eeg-attn-drop 0.9 --eeg-ff-drop 0.9 --eeg-patch-drop 0.9 \
  --exp-name TM_07_S3 --lr 1e-5 --batch-size 32 --total-iter 1000 \
  --eval-iter 5 --print-iter 5
```

Keep the Stage 3 evaluation logs. The scripts evaluate the refined decoder in memory and do not save its updated weights as a separate checkpoint.

### Switching datasets or subjects

Change both subject lists, the session lists, the token cache name and the experiment directories together. Keep the tokenizer settings consistent across stages. With stride 2 the main configurations are as follows.

| Dataset | Motion features | Codes | `--down-t` | Tokens per window | EEG and Transformer width |
| --- | ---: | ---: | ---: | ---: | ---: |
| FBM | 263 | 32 | 2 | 10 | 512 |
| TM | 6 | 16 | 2 | 10 | 256 |
| FR | 3 | 12 | 3 | 5 | 256 |

For FR, change the TM paths and checkpoint, use `--nb-code 12 --down-t 3`, set `--kin-dim 3` and `--eeg-channels 31`, and set `--eeg-token-num`, `--motion-token-num` and `--block-size` to 5. For FBM, use the FBM entry points with 59 EEG channels, `--window-size 40` in Stage 1 and `--seq-len 40` in Stages 2 and 3. Check the [VQ options](T2M/options/option_vq.py) and [Transformer options](T2M/options/option_transformer.py) before starting a run.

### Representative runs

The [log index](log/README.md) links to the original runs. Each file begins with its configuration. The paths in those files belong to the original training environment. The shared scripts may print `t2m` or `TM` even for FR. Use the data paths, channel counts and codebook size to identify the run. Pass the matching local VQ checkpoint to `--resume-pth`. The iteration counts below are configured budgets. Individual logs may end earlier.

#### Stage 1 · Motion tokenizer training

Each VQ-VAE learns a motion vocabulary shared across subjects. Both runs used 40-frame windows, Smooth L1 reconstruction loss and a velocity loss weight of 0.5.

| Dataset | Training log | Codes | Code dimension | Batch size | Learning rate | Iteration budget | Last logged iteration |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FBM | [run_32_3.log](log/run_32_3.log) | 32 | 512 | 256 | 2e-4 | 400,000 | 400,000 |
| FR | [run_FR_VQ12.log](log/run_FR_VQ12.log) | 12 | 256 | 1,024 | 2e-4 | 50,000 | 31,700 |

#### Subject-specific EEG decoding

| Dataset · subject | Run | Train → test sessions | Batch size | Learning rate | Iterations | VQ checkpoint filename |
| --- | --- | --- | ---: | ---: | ---: | --- |
| FBM · 10 | [Stage 2](log/run_nips_10_fbm.log) | 01–10 → 11 | 512 | 5e-4 | 12,000 | `net_last_32_3.pth` |
| FBM · 10 | [Stage 3](log/run_nips_GF10_fbm.log) | 01–10 → 11 | 256 | 1e-5 | 3,000 | `net_last_32_3.pth` |
| TM · 07 | [Stage 2](log/run_nips_07_TM.log) | 01, 02 → 03 | 512 | 1e-3 | 9,000 | `net_best_blk10_16_TM.pth` |
| TM · 07 | [Stage 3](log/run_nips_f07_TM.log) | 01, 02 → 03 | 32 | 1e-5 | 1,000 | `net_best_blk10_16_TM.pth` |
| FR · 05 | [Stage 2](log/run_nips_05_FR.log) | 01, 02 → 03 | 512 | 1e-3 | 12,000 | `net_best_FR_VQ12.pth` |
| FR · 05 | [Additional fine-tuning](log/run_05_finetune_5_FR.log) | 01, 11, 21, 31, 41 → 03, 13, 23, 33, 43 | 512 | 5e-4 | 3,000 | `net_best_blk5_16_FR.pth` |

The additional FR run resumes token prediction with a separate 16-code tokenizer and split sessions. Keep its weights and token cache separate from the 12-code FR run.

## Baselines

Use the same subject and sessions as in Stages 2 and 3. The baseline scripts use underscores in their argument names.

| Family | FBM | TM and FR | Model selector |
| --- | --- | --- | --- |
| Deep learning | [train_baseline.py](NeuroDyGait/train_baseline.py) | [train_baseline_TM.py](NeuroDyGait/train_baseline_TM.py) | `--model_type` |
| Classical decoding | [train_baseline_Linear.py](NeuroDyGait/train_baseline_Linear.py) | [train_baseline_Linear_TM.py](NeuroDyGait/train_baseline_Linear_TM.py) | `--decode_type` |

Deep models accept `EEGMotorContrastive` (NeuroDyGait), `MTRT`, `ContraWR`, `deepConvNet`, `EEGConformer` or `STTransformer`. Classical decoders accept `LR`, `RR` or `UKF`. LR and RR predict the whole window. UKF updates its state one frame at a time and resets at each window.

The example below trains MTRT and fits ridge regression on sessions 01 and 02 of TM subject 07, then evaluates both on session 03.

```bash
SPLIT=(--dataset TM --dataset_dir data/TM --meta_dir data/TM_meta
       --train_subjects 07 --train_sessions 01 02 --test_subjects 07 --test_sessions 03
       --motor_dim 6 --out_dir runs/baselines/07)

python -m NeuroDyGait.train_baseline_TM "${SPLIT[@]}" \
  --model_type MTRT --model_name MTRT --batch_size 32

python -m NeuroDyGait.train_baseline_Linear_TM "${SPLIT[@]}" \
  --decode_type RR --regression_mode window
```

For FR, set `--dataset FR`, `--motor_dim 3` and the corresponding data and metadata paths. On FBM, the four general-purpose EEG models use a `256 → 2048 → 10520` readout and reshape its output to 40 frames of 263 features each.

## Evaluation and visualization

Logs report per-subject results. Keep each run's split and configuration with its logs.

- **PCC, R² and RMSE** use 30 end-effector coordinates on FBM and all six or three motion channels on TM or FR.
- **FID and Diversity** use the full FBM motion sequence and [Guo et al.'s pretrained evaluator](checkpoints/README.md).
- **Motion previews** use [SkeletonDiffusion](SkeletonDiffusion-main/README.md) to render a joint array of shape `[frames, 22, 3]`. Supply your own array path when rendering a sequence.

```bash
python -m T2M.visualization.visualize_npy_joints \
  --npy_file path/to/joints.npy --output_dir visualizations --fps 20
```

To inspect individual FBM motion primitives, match `CONFIG` in the [codebook visualization script](T2M/visualize_fbm_codebook_units.py) to your FBM tokenizer. Replace the checkpoint and metadata paths below. Omit `--code-ids` to render every code.

```bash
python -m T2M.visualize_fbm_codebook_units \
  --ckpt runs/FBM_VQ/net_last.pth --meta-dir /content/FBM_meta \
  --out-dir runs/codebook --code-ids 0 1
```

Each code directory contains the decoded motion, a GIF and individual PNG frames. The second frame, `frame_001.png`, corresponds to the view used in Figure 10.

## Paper figures

| Main paper | Appendix |
| :--- | :--- |
| [Fig. 1 · Full-body motion decoded from EEG](assets/demo2.pdf) | [Fig. 7 · EEG frequency bands on FBM](assets/freqband_analysis.png) |
| [Fig. 2 · NeuroAction architecture](assets/model_full_nips.pdf) | [Fig. 8 · Token-level RSA across subjects](assets/RSA_FULL_NIPS.pdf) |
| [Fig. 3 · Hip angle and wrist acceleration](assets/TMFR_COM.pdf) | [Fig. 9 · t-SNE of motion trajectories](assets/motion_tsne_nips.pdf) |
| [Fig. 4 · Full-body predictions across methods](assets/big_comp_nips_crop.pdf) | [Fig. 10 · Poses decoded from the FBM codebook](assets/fbm_codebook_decodings.pdf) |
| [Fig. 5 · EEG–motion representational similarity analysis (RSA)](assets/RSA.pdf) | |
| [Fig. 6 · t-SNE of EEG token embeddings](assets/TSNE.pdf) | |

## Citation

If you use NeuroAction in your research, please cite our paper.

```bibtex
@inproceedings{liu2027neuroaction,
  title     = {{NeuroAction}: Aligning {EEG} to Discrete Motion Primitives for Continuous Motion Decoding},
  author    = {Liu, Yi and Zhang, Qi and Li, HaoLin and Yuan, Lai Zhong and Zhu, Lei and Shen, Heng Tao},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year      = {2027},
  url       = {https://arxiv.org/abs/2611.30817}
}
```

## Credits and licenses

The [root LICENSE](LICENSE) identifies third-party code, its sources and applicable terms. It does not grant a separate license for original NeuroAction contributions. Check the terms for datasets and pretrained weights with their respective providers.

- **Motion modeling.** [T2M-GPT](https://github.com/Mael-zys/T2M-GPT) by [Zhang et al.](https://arxiv.org/abs/2301.06052) supplies the basis for the tokenizer, Transformer, training loops and evaluation utilities. NeuroAction adds EEG conditioning, parallel motion-token prediction and dataset-specific motion dimensions.
- **Motion processing.** [HumanML3D](https://github.com/EricGuo5513/HumanML3D) and [text-to-motion](https://github.com/EricGuo5513/text-to-motion) by Guo et al. underpin the FBM representation and evaluator. The quaternion utilities include [QuaterNet](https://github.com/facebookresearch/QuaterNet) code under CC BY-NC 4.0. [SkeletonDiffusion](https://github.com/Ceveloper/SkeletonDiffusion) provides the skeleton and drawing utilities.
- **EEG models.** Baseline implementations draw on [NeuroDyGait](https://github.com/FuXi1999/NeuroDyGait) by [Fu et al.](https://arxiv.org/abs/2506.22488), [MTR](https://github.com/Jacoo-Zhao/MTR) for [MTRT](MTRT/README.md), [FBCNet](https://github.com/ravikiran-mane/FBCNet), [PyHealth](https://github.com/sunlabuiuc/PyHealth) and [EEG-Transformer](https://github.com/eeyhsong/EEG-Transformer). The EEG encoder follows the [EEG-Conformer](https://github.com/eeyhsong/EEG-Conformer) architecture.
- **Classical decoders.** The windowed implementations of LR, RR and UKF adapt [EEG-neural-decoding](https://github.com/shonaka/EEG-neural-decoding) by Nakagome et al.

The reviewed NeuroDyGait and MTR repositories did not specify redistribution terms. Confirm permission with the respective authors before redistributing those portions. See the upstream notices in [LICENSE](LICENSE) for the EEG-Transformer and EEG-Conformer commercial-use provisions.
