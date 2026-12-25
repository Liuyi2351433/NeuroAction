<h1 align="center">NeuroAction</h1>

<p align="center">
  <strong>Aligning EEG to Discrete Motion Primitives for Continuous Motion Decoding</strong>
</p>

<p align="center">
  Yi Liu &nbsp;·&nbsp; Qi Zhang &nbsp;·&nbsp; HaoLin Li &nbsp;·&nbsp; Lai Zhong Yuan &nbsp;·&nbsp; Lei Zhu &nbsp;·&nbsp; Heng Tao Shen
</p>

<p align="center">
  <strong><a href="https://iclr.cc/Conferences/2027">ICLR 2027</a></strong> &nbsp;·&nbsp;
  <a href="https://arxiv.org/abs/2611.30817"><strong>arXiv</strong></a> &nbsp;·&nbsp;
  <a href="https://arxiv.org/pdf/2611.30817"><strong>Paper PDF</strong></a> &nbsp;·&nbsp;
  <a href="assets/"><strong>Figures</strong></a> &nbsp;·&nbsp;
  <a href="#training"><strong>Training</strong></a> &nbsp;·&nbsp;
  <a href="log/README.md"><strong>Training logs</strong></a> &nbsp;·&nbsp;
  <a href="#citation"><strong>BibTeX</strong></a>
</p>

<p align="center">
  <a href="assets/demo2.pdf"><img src=".github/teaser.png" width="100%" alt="Four pairs of skeleton sequences compare recorded motion with NeuroAction predictions for descending stairs, turning left, turning right and walking forward."></a>
  <br>
  <em>Recorded motion (left) and motion decoded from EEG (right) for FBM subject 10, session 11.</em>
</p>

Official PyTorch implementation of [**NeuroAction**](assets/model_full_nips.pdf). Given two seconds of scalp EEG, the model predicts discrete motion primitives and decodes them into 40 frames of motion.

## Main results

Stage 3 results from Table 1, reported as mean ± standard deviation across subjects. RMSE is specific to each motion target.

| Dataset | Subjects | PCC ↑ | R² ↑ | RMSE ↓ |
| :--- | ---: | ---: | ---: | ---: |
| Full-body movement (FBM) | 9 | 0.522 ± 0.238 | 0.110 ± 0.354 | 0.718 ± 0.229 |
| Reaching and grasping (FR) | 5 | 0.657 ± 0.152 | 0.250 ± 0.340 | 0.230 ± 0.038 |
| Treadmill walking (TM) | 6 | 0.485 ± 0.211 | 0.184 ± 0.148 | 0.404 ± 0.052 |

## Installation

Run from the repository root with Bash and a CUDA GPU. This example uses Python 3.10 and CUDA 11.8.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

## Data

Obtain the raw recordings separately. Set `dataset_base`, `output_base` and `meta_output_dir` in the linked script. For two-second windows with a 0.5-second stride, use `window_time = 2` and `seg_freq = 2`.

| Dataset | Preprocessing command | Motion target | Test session |
| --- | --- | --- | --- |
| [FBM](NA/preprocessing/FBM_preprocess_contra_22joint.py) | `python -m NA.preprocessing.FBM_preprocess_contra_22joint` | 263 features | Last valid session |
| [TM](NA/preprocessing/TM_preprocess_contra_rawY_walkonly.py) | `python -m NA.preprocessing.TM_preprocess_contra_rawY_walkonly` | 6 joint angles | `03` |
| [FR](NA/preprocessing/FR_preprocess_contra_rawXYZ.py) | `python -m NA.preprocessing.FR_preprocess_contra_rawXYZ` | 3-axis wrist acceleration | `03` |

### FBM setup

Follow the [FBM data guide](FBM_Dataset_Guide.md) and install the [pretrained motion evaluator](checkpoints/README.md) before training. The loaders default to `/content/FBM/` and `/content/FBM_meta/`. Keep the [reference skeleton](NA/visualization/example/README.md) in place.

## Training

| Stage | FBM | TM and FR |
| --- | --- | --- |
| 1 · Learn motion primitives | [train_vq_fbm.py](NA/FBM_train_script/train_vq_fbm.py) | [train_threadmill_vq.py](NA/TMFR_train_script/train_threadmill_vq.py) |
| 2 · Predict motion tokens from EEG | [train_t2m_trans.py](NA/FBM_train_script/train_t2m_trans.py) | [train_threadmill_trans.py](NA/TMFR_train_script/train_threadmill_trans.py) |
| 3 · Refine the decoded motion | [train_t2m_trans_GF.py](NA/FBM_train_script/train_t2m_trans_GF.py) | [train_threadmill_trans_GF.py](NA/TMFR_train_script/train_threadmill_trans_GF.py) |

**Stage 1** trains one tokenizer per dataset across **all subjects** (`subjects = None`).

- **FBM** — After preprocessing, manually rename each subject’s last valid session file to `11.pkl` (the highest session ID). The [loader](NA/dataset/FBM_datasets/dataset_VQ_FBM.py) reads `01.pkl` through `10.pkl` for training. Use `--eval-sessions 11` for evaluation.
- **TM and FR** — Use sessions `01` and `02` for training.

**Stages 2 and 3** run **one subject at a time**. Set the subject and session lists manually. Use a fresh `--vq-name` for each split or tokenizer. Stage 3 loads the EEG encoder and Transformer from the same Stage 2 run and reports results without saving a new checkpoint.

<details>
<summary><strong>Training example · TM subject 07, all three stages</strong></summary>

Set `output_base = 'data/TM/'` and `meta_output_dir = 'data/TM_meta/'` during preprocessing. Run these commands in one Bash session.

```bash
VQ=(--dataname t2m --kin-dim 6 --nb-code 16 --code-dim 256
    --output-emb-width 256 --width 256 --down-t 2 --stride-t 2
    --lr-scheduler-type cosine --weight-decay 0.001 --out-dir runs)

python -m NA.TMFR_train_script.train_threadmill_vq "${VQ[@]}" \
  --data-dir data/TM --meta-dir data/TM_meta --eval-sessions 01 02 \
  --window-size 40 --recons-loss l1 --loss-vel 0 --commit 0.02 \
  --exp-name TM_VQ --lr 2e-4 --batch-size 128 --total-iter 100000 \
  --warm-up-iter 1000 --eval-iter 1000
```

```bash
export TM_TOKEN_DIR=runs/token_cache
EEG=(--tm-data-dir data/TM --tm-meta-dir data/TM_meta
     --train-subjects 07 --train-sessions 01 02 --eval-subjects 07 --eval-sessions 03
     --seq-len 40 --eeg-channels 60 --eeg-token-num 10 --motion-token-num 10
     --block-size 10 --clip-dim 256 --embed-dim-gpt 256 --num-layers 8
     --use-parallel-decode --if-maxtest --eeg-feature-mode trans_only --eeg-align-temperature 0.07
     --resume-pth runs/TM_VQ/net_best.pth)

python -m NA.TMFR_train_script.train_threadmill_trans "${VQ[@]}" "${EEG[@]}" \
  --vq-name TM_07_01_02_v1 --exp-name TM_07_S2 --pkeep 1 \
  --eeg-align-loss-weight 1 --eeg-supcon-loss-weight 1 \
  --eeg-supcon-temperature 0.07 \
  --lr 1e-3 --batch-size 512 --total-iter 9000 --eval-iter 100 --print-iter 100
```

```bash
python -m NA.TMFR_train_script.train_threadmill_trans_GF "${VQ[@]}" "${EEG[@]}" \
  --resume-trans runs/TM_07_S2/trans_best_rmse.pth \
  --resume-eeg-encoder runs/TM_07_S2/eeg_encoder_best_rmse.pth \
  --gf-unfreeze-decoder --gf-geom-loss-type mse \
  --gf-ce-loss-weight 0 --gf-geom-loss-weight 1 \
  --gf-tau-start 0.1 --gf-tau-end 0.05 --pkeep 0.3 \
  --drop-out-rate 0.9 --eeg-attn-drop 0.9 --eeg-ff-drop 0.9 --eeg-patch-drop 0.9 \
  --exp-name TM_07_S3 --lr 1e-5 --batch-size 32 --total-iter 1000 \
  --eval-iter 5 --print-iter 5
```

</details>

### Representative runs

Pass the matching local VQ checkpoint to `--resume-pth`. See the [training logs](log/README.md) for run settings.

| Dataset | Subject | Train → test | Codes | VQ checkpoint in the logs |
| --- | --- | --- | ---: | --- |
| FBM | 10 | 01–10 → 11 | 32 | `net_last_32_3.pth` |
| TM | 07 | 01, 02 → 03 | 16 | `net_best_blk10_16_TM.pth` |
| FR | 05 | 01, 02 → 03 | 12 | `net_best_FR_VQ12.pth` |

## Baselines

Use the same subject and sessions as in Stages 2 and 3.

| Family | FBM | TM and FR | Model selector |
| --- | --- | --- | --- |
| Deep learning | [train_baseline.py](NeuroDyGait/train_baseline.py) | [train_baseline_TM.py](NeuroDyGait/train_baseline_TM.py) | `--model_type` |
| Classical decoding | [train_baseline_Linear.py](NeuroDyGait/train_baseline_Linear.py) | [train_baseline_Linear_TM.py](NeuroDyGait/train_baseline_Linear_TM.py) | `--decode_type` |

<details>
<summary><strong>Baseline example · MTRT and ridge regression on TM subject 07</strong></summary>

```bash
SPLIT=(--dataset TM --dataset_dir data/TM --meta_dir data/TM_meta
       --train_subjects 07 --train_sessions 01 02 --test_subjects 07 --test_sessions 03
       --motor_dim 6 --out_dir runs/baselines/07)

python -m NeuroDyGait.train_baseline_TM "${SPLIT[@]}" \
  --model_type MTRT --model_name MTRT --batch_size 32

python -m NeuroDyGait.train_baseline_Linear_TM "${SPLIT[@]}" \
  --decode_type RR --regression_mode window
```

</details>

## Evaluation and visualization

See the [evaluation metrics](Evaluation_Metrics.md) and [motion formats](Motion_Data_Formats_and_Conversions.md). The following command renders an FBM joint array of shape `[frames, 22, 3]`.

```bash
python -m NA.visualization.visualize_npy_joints \
  --npy_file path/to/joints.npy --output_dir visualizations --fps 20
```

## Citation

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

NeuroAction builds on [T2M-GPT](https://github.com/Mael-zys/T2M-GPT), [HumanML3D](https://github.com/EricGuo5513/HumanML3D), [text-to-motion](https://github.com/EricGuo5513/text-to-motion) and [EEG-Conformer](https://github.com/eeyhsong/EEG-Conformer). See [LICENSE](LICENSE) for all third-party credits and terms, including unconfirmed redistribution permissions for [NeuroDyGait](https://github.com/FuXi1999/NeuroDyGait) and [MTR](https://github.com/Jacoo-Zhao/MTR). The file grants no separate license for original NeuroAction contributions.
