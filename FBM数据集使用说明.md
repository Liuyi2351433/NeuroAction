# NeuroAction 的 FBM 数据集使用说明

从仓库根目录运行以下命令。环境依赖和完整的训练流程见[项目说明](README.md)，每个会话的文件结构和检查脚本见 [FBM 预处理数据格式说明](FBM预处理数据格式说明.md)。

## 1. 确定被试和会话

FBM 使用被试 `02` 至 `10`。每名被试的有效会话可能不同，**将最后一个有效会话留作测试，其余有效会话用于训练**。第 2、3 阶段和各个 baseline 每次只训练一名被试，手动填写同一套划分。编号保留两位，输出目录按被试和实验区分。

下文用被试 `05` 的 `08` 会话训练、`09` 会话测试，演示如何检查流程。复现实验时要列出该被试的全部训练会话。第 1 阶段的 VQ 运动先验由多个被试共享，单独配置训练范围。

## 2. 准备原始文件并预处理

将同一被试的通道文件和各会话的配对文件放在 `dataset_base` 同一层。以 `05` 的 `08` 会话为例，`09` 会话同样准备三份 MAT 文件。

```text
/content/dataset_f/
├── AB_UH_05-chanlocs.bvct
├── AB_UH_05-T08-eeg.mat
├── AB_UH_05-T08-kin.mat
└── AB_UH_05-T08-emg.mat
```

在 [FBM_preprocess_contra_22joint.py](T2M/preprocessing/FBM_preprocess_contra_22joint.py) 中按运行环境设置以下变量。脚本根据自身位置读取[标准骨架样例](T2M/visualization/example/000021.npy)。

| 变量 | 当前值 | 用途 |
| --- | --- | --- |
| `dataset_base` | `/content/dataset_f/` | 原始文件目录。脚本直接拼接文件名，保留末尾的 `/` |
| `output_base` | `/content/FBM/` | 每个有效会话生成一个 PKL |
| `meta_output_dir` | `/content/FBM_meta/` | 保存动作特征的 `mean.npy` 和 `std.npy` |
| `calc_stats_subjects` | `None` | 参与计算统计量的被试列表 |
| `calc_stats_sessions` | `None` | 参与计算统计量的会话列表 |

**只用训练数据计算统计量。** 上述两个筛选项均为 `None` 时，所有有效会话都会参与统计，包括留出的测试会话。对本例，在运行前将脚本中的两项设为以下值。

```python
calc_stats_subjects = ["05"]
calc_stats_sessions = ["08"]
```

这两项只筛选统计数据。`09.pkl` 仍会写出，测试时与训练时共用同一份统计量。若多个被试的训练会话列表不同，两个列表无法逐一指定被试和会话的配对。计算共享统计量时，可先准备只包含各被试训练会话的输入目录，并单独保留这次生成的统计文件。

```bash
python -m T2M.preprocessing.FBM_preprocess_contra_22joint
```

脚本跳过 `00` 会话、编号小于 `02` 的被试以及缺少配对 KIN 或 EMG 文件的会话。EMG 只检查文件是否存在。运行后核对 `05_01/08.pkl`、`05_01/09.pkl` 和统计目录中的两个 NPY 文件。重复运行可能覆盖同名文件。

## 3. 对齐数据路径

| 使用方 | 需要核对的位置 |
| --- | --- |
| 主模型 | [VQ 训练](T2M/dataset/FBM_datasets/dataset_VQ_FBM.py)、[EEG 训练](T2M/dataset/FBM_datasets/dataset_TM_train.py)和[评估](T2M/dataset/FBM_datasets/dataset_TM_eval.py)分别设置 `self.motion_dir` 与 `self.meta_dir`，默认读取 `/content/FBM/` 和 `/content/FBM_meta/` |
| 两类 baseline | `--dataset_dir` 指向 PKL 根目录。还需在 [PickleLoader_FBM](NeuroDyGait/pkl_dataset.py) 中设置 `self.meta_dir`，它独立于 `--dataset_dir` |
| 深度 baseline | 本地运行时检查 [train_baseline.py](NeuroDyGait/train_baseline.py) 里的 `log_txt` 是否指向可写位置 |
| FBM 评估器 | 从仓库根目录读取 [opt.txt](checkpoints/t2m/Comp_v6_KLD01/opt.txt) 和 `checkpoints/t2m/text_mot_match/model/finest.tar`。Git 忽略 `*.tar`，克隆后需单独放置该权重 |

## 4. 主模型的三个阶段

1. [训练 VQ 运动先验](T2M/FBM_train_script/train_vq_fbm.py)。当前每窗 40 帧，传入 `--window-size 40`。训练加载器默认扫描全部被试的 `01` 至 `10` 会话，在 [dataset_VQ_FBM.py](T2M/dataset/FBM_datasets/dataset_VQ_FBM.py) 内手动核对 `subjects`、`sessions` 和 `self.motion_dir`。若各被试留出的会话不同，可将训练加载器指向仅含训练 PKL 的目录。`--eval-subjects` 与 `--eval-sessions` 只控制评估集。
2. [训练 EEG 编码器与 Transformer](T2M/FBM_train_script/train_t2m_trans.py)。用 `--resume-pth` 指定 VQ 权重。`--vq-name` 决定缓存目录 `/content/HumanML3D/<vq-name>/`。[缓存加载器](T2M/dataset/FBM_datasets/dataset_TM_train_idx.py) 会读取目录下的全部 NPZ。切换被试、划分或 VQ 权重时使用新的空目录。
3. [几何微调](T2M/FBM_train_script/train_t2m_trans_GF.py)。直接读取会话 PKL，沿用第 2 阶段的划分和 VQ 权重。用 `--resume-trans` 和 `--resume-eeg-encoder` 加载该被试第 2 阶段的配套权重。评估结果见训练日志，微调后的 VQ 解码器不另存。

第 2、3 阶段的划分参数用连字符。下面是添加到相应训练命令的参数片段。

```text
--train-subjects 05 --train-sessions 08 --eval-subjects 05 --eval-sessions 09
```

## 5. Baseline 运行示例

两类 baseline 的划分参数用下划线。以下命令演示同一被试、同一划分下的两条入口。主模型的 `--eval-sessions` 对应这里的 `--test_sessions`。

[深度模型](NeuroDyGait/train_baseline.py)示例使用小规模 MTRT 跑一轮，便于检查数据和输出路径。

```bash
python -m NeuroDyGait.train_baseline --model_type MTRT --model_name MTRT --dataset_dir /content/FBM/ --train_subjects 05 --train_sessions 08 --test_subjects 05 --test_sessions 09 --epochs 1 --warmup_epochs 0 --batch_size 16 --mtrt_model_dim 32 --mtrt_n_heads 4 --mtrt_num_encoder_layers 1 --mtrt_num_decoder_layers 1 --out_dir results
```

[传统解码器](NeuroDyGait/train_baseline_Linear.py)示例使用 LR 从整个 EEG 窗口联合预测 40 帧动作。也可选择 RR 或 UKF，UKF 在窗口内逐帧递推。

```bash
python -m NeuroDyGait.train_baseline_Linear --decode_type LR --regression_mode window --dataset_dir /content/FBM/ --train_subjects 05 --train_sessions 08 --test_subjects 05 --test_sessions 09 --out_dir results
```
