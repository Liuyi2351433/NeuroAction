# FBM 预处理数据格式说明

[预处理脚本](T2M/preprocessing/FBM_preprocess_contra_22joint.py)为每个有效会话保存一个 Python 字典，同一会话的全部窗口共享一个 PKL。下文的形状对应当前 `waveform` 配置。切换实验时，采样率、窗口时长和步长以运行时填写的常量为准。输入文件和训练划分见 [FBM 数据集使用说明](FBM数据集使用说明.md)。

## 文件组织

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

规则为 `<output_base>/<subject>_01/<session>.pkl`。目录后缀 `_01` 固定，实际会话号取自文件名。例如，`05_01/08.pkl` 包含被试 `05` 的整个 `08` 会话。`N` 表示这个会话对齐后保留的窗口数，各会话可以不同。

## 会话 PKL 的六个字段

| 字段 | 类型 | 形状或示例 | 含义 |
| --- | --- | --- | --- |
| `EEG` | NumPy `float32` | `(N, 59, 200)` | 窗口、通道、采样点 |
| `vec` | NumPy `float32` | `(N, 40, 263)` | 窗口、动作帧、HumanML3D 特征，保存时尚未做均值和标准差归一化 |
| `global` | NumPy `float32` | `(N, 40, 22, 3)` | 窗口、动作帧、关节、XYZ 坐标，索引 0 为根关节 |
| `num_samples` | `int` | `N` | 与三个数组的第 0 维相同 |
| `subject` | `str` | `"05"` | 被试编号，保留前导零 |
| `session` | `str` | `"08"` | 会话编号，保留前导零 |

同一索引 `i` 的 `EEG[i]`、`vec[i]` 和 `global[i]` 对应同一窗口。PKL 不保存 `kin`、`EEG_X` 或 `Y`。后两个名称是 baseline 加载器返回的字段。

## 窗口怎样生成

- **时间轴**。当前配置去掉开头 10 秒和末尾 8 秒，EEG 偏移量为 0。`window_time = 2` 表示每窗 2 秒，`seg_freq = 2` 表示每秒开始 2 个窗口，步长为 0.5 秒。各模态的窗口数相差 1 至 2 时，从尾部裁至最小数量。相差超过 2 时跳过该会话。
- **EEG**。从 `eeg.rawdata` 读取波形，去掉 FCZ，按 `GPP_ch_names` 排列 59 个通道。经过 0.1–48 Hz 带通、50 Hz 陷波和平均参考后重采样到 100 Hz，每窗得到 200 个采样点。
- **动作**。从 `kin.data.position` 读取 23 个关节。[坐标转换](T2M/preprocessing/convert_fbm_to_amass_format.py)去掉 L3，按 AMASS 的 22 关节顺序重排，坐标变换为 `(-Y, Z, X)`。经 5 Hz 低通后插值到 20 Hz，每窗得到 40 帧。
- **坐标系**。[骨架处理](T2M/preprocessing/sd_sk.py)逐窗匹配[标准骨架](T2M/visualization/example/000021.npy)，将脚底对齐地面、首帧根关节的 XZ 坐标移到原点，初始朝向对齐 +Z。`global` 保留窗内的根关节运动。相邻窗口有各自的原点和朝向，直接拼接会产生跳变。

## 263 维动作表示

`vec` 包含相邻帧的变化量，40 帧坐标生成 39 帧特征。脚本将最后一帧特征复制一次，补齐到 40 帧。`global` 直接保留 40 帧坐标。下表使用 Python 左闭右开的切片。

| `vec[..., start:stop]` | 维数 | 内容 |
| --- | ---: | --- |
| `0:4` | 4 | 根关节绕 Y 轴的旋转变化、XZ 平面速度和高度 |
| `4:67` | 63 | 21 个非根关节的局部位置 |
| `67:193` | 126 | 21 个非根关节的 6D 旋转 |
| `193:259` | 66 | 22 个关节的局部速度 |
| `259:263` | 4 | 左右脚各两个接触标记 |

## 统计量和训练接口

`mean.npy` 和 `std.npy` 均为形状 `(263,)` 的 `float32` 数组。脚本将选中会话的 `vec` 展平为 `(总帧数, 263)`，按特征计算均值和总体标准差。重叠窗口与补齐的末帧均计入统计。标准差下限为 `1e-6`。没有符合条件的有效帧时不会生成新的统计量。

仅选择训练会话计算统计量，评估沿用训练统计量。加载时使用 `(vec - mean) / std`，恢复原尺度时使用 `normalized * std + mean`。EEG 加载器对单窗 `(59, 200)` 在每个采样时刻减去跨通道均值。

| 加载器 | 单个样本的返回值 |
| --- | --- |
| [VQ 训练](T2M/dataset/FBM_datasets/dataset_VQ_FBM.py) | 归一化后的动作窗口 `motion` |
| [EEG 训练](T2M/dataset/FBM_datasets/dataset_TM_train.py)和[评估](T2M/dataset/FBM_datasets/dataset_TM_eval.py) | `(eeg, vec, global_data, session, subject)`，其中 `vec` 已归一化 |
| [第 2 阶段缓存](T2M/dataset/FBM_datasets/dataset_TM_train_idx.py) | 从逐窗 NPZ 读取 `(eeg, m_tokens, m_tokens_len, global_data, subject)`，运动单元序列来自 `target` |
| [PickleLoader_FBM](NeuroDyGait/pkl_dataset.py) | 字典含 `EEG_X`、`Y`、`domain`、`session`、`subject`，其中 `Y` 为归一化后的 `vec` |

## 检查单个会话

仅对自己生成或可信的 PKL 运行以下代码。将两个路径改成对应的会话和训练统计目录。若修改过采样率或窗口时长，同步调整预期形状。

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
print(path, n, "个窗口，格式检查通过")
```
