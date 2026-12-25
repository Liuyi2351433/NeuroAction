# Data sources for motion evaluation metrics

This guide explains how each metric uses motion features, embeddings and sequence lengths. The code examples illustrate the calculations. See [FBM evaluation](NA/utils/eval_trans.py) and [motion metrics](NA/utils/metrics_motion.py) for the implementations.

---

## Metric inputs at a glance

| Metric | Input | Feature indices or extraction method | Range | Shape | Quantity measured |
|------|---------|-----------------|---------|---------|---------|
| **FID** | Motion embeddings | Encode the full sequence | — | `[N, D_emb]` | Distance between the feature distributions that `eval_wrapper` extracts from reference and predicted motion |
| **PCC** | End-effector positions | `[13,14,15, 16,17,18, 22,23,24, 25,26,27, 31,32,33, 34,35,36, 55,56,57, 58,59,60, 61,62,63, 64,65,66]` | 30 selected indices | `[N×T, 30]` | Correlation of the xyz coordinates of 10 joints (LKnee, RKnee, LHeel, RHeel, LFoot, RFoot, LElbow, RElbow, LWrist, RWrist) |
| **ADE** | End-effector positions | Same as PCC | 30 selected indices | `[N, T, 30]` | Average displacement along the trajectories of the 10 selected joints |
| **FDE** | End-effector positions | Same as PCC | 30 selected indices | `[N, T, 30]` | Displacement of the selected joints in the final frame |
| **Diversity** | Motion embeddings | Encode the full sequence | — | `[N, D_emb]` | Mean pairwise distance between generated motion embeddings |
| **Contact-F1** | Foot contact labels | `[259, 260, 261, 262]` | `[259:263]`, end exclusive | `[N, T, 4]` | Agreement of four binary contact sequences in the order LHeel, LFoot, RHeel, RFoot |
| **Precision** | Motion embeddings | Encode the full sequence | — | `[N_real, D_emb]` and `[N_gen, D_emb]` | Fraction of generated samples covered by the real motion manifold |
| **Recall** | Motion embeddings | Encode the full sequence | — | `[N_real, D_emb]` and `[N_gen, D_emb]` | Fraction of real samples covered by the generated motion manifold |
| **PSD** | Hand and foot velocities | `[214,215,216, 217,218,219, 223,224,225, 226,227,228, 253,254,255, 256,257,258]` | 18 selected indices | `[N, T, 18]` | Differences in the velocity spectra of six points (four on the feet and two on the hands) |

---

## Metric definitions and calculations

### 1. FID (Fréchet Inception Distance)

FID uses **motion embeddings**.

**Data extraction**
```python
# Extract motion features with the pretrained encoder in eval_wrapper.
em_gt = eval_wrapper.get_motion_embeddings(gt_motion, m_length)     # [N, D]
em_pred = eval_wrapper.get_motion_embeddings(pred_motion, m_length) # [N, D]

# Inputs
# - gt_motion [N, T, 263] holds ground-truth motion in the 263-dimensional representation.
# - pred_motion [N, T, 263] holds the predicted motion sequences.
# - m_length [N] gives the valid length of each sequence.
```

**Features used**
- FID compares features derived from the raw motion channels.
- The **pretrained motion encoder** maps each full sequence to a high-dimensional feature vector, yielding a batch of shape `[N, D]`.
- The embedding dimension `D` is typically 512 or 1024, depending on the architecture of `eval_wrapper`.

**Calculation**
```python
# Compute the mean and covariance for each set of embeddings.
mu_gt, cov_gt = np.mean(em_gt, axis=0), np.cov(em_gt, rowvar=False)
mu_pred, cov_pred = np.mean(em_pred, axis=0), np.cov(em_pred, rowvar=False)

# Fréchet distance between the two distributions
FID = ||mu_gt - mu_pred||² + Tr(cov_gt) + Tr(cov_pred) - 2*Tr(√(cov_gt @ cov_pred))
```

**Interpretation**
- The embeddings capture global features of each motion sequence.
- FID measures similarity at the distribution level, without pairing individual frames.
- It is sensitive to mode collapse.

---

### 2. PCC (Pearson Correlation Coefficient)

PCC uses **root-relative end-effector positions**.

**Data extraction**
```python
# Extract end-effector positions from the 263-dimensional motion representation.
# Select indices within the root-relative position block (RIC) at [4:67].

# See end_effector_pos_dims in NA/utils/eval_trans.py.
end_effector_pos_dims = [
    # Lower limbs (6 joints × 3 coordinates = 18 dimensions)
    13, 14, 15,  # LKnee xyz
    16, 17, 18,  # RKnee xyz
    22, 23, 24,  # LHeel xyz
    25, 26, 27,  # RHeel xyz
    31, 32, 33,  # LFoot xyz
    34, 35, 36,  # RFoot xyz

    # Upper limbs (4 joints × 3 coordinates = 12 dimensions)
    55, 56, 57,  # LElbow xyz
    58, 59, 60,  # RElbow xyz
    61, 62, 63,  # LWrist xyz
    64, 65, 66   # RWrist xyz
]  # 30 dimensions in total (10 joints × 3 coordinates)

gt_ee = gt_motion[:, :, end_effector_pos_dims]    # [N, T, 30]
pred_ee = pred_motion[:, :, end_effector_pos_dims]  # [N, T, 30]
```

**Features used**
- Select **30 indices** from the RIC block `[4:67]` of the 263-dimensional representation.
- The 10 selected joints are LKnee, RKnee, LHeel, RHeel, LFoot, RFoot, LElbow, RElbow, LWrist and RWrist.
- Each joint contributes its three coordinates (x, y, z).
- The coordinates occupy the slices `[13:19]`, `[22:28]`, `[31:37]` and `[55:67]`.

**Calculation**
```python
# Flatten the sample and time axes to form a 2D array.
gt_2d = gt_ee.reshape(-1, 30)    # [N*T, 30]
pred_2d = pred_ee.reshape(-1, 30)

# Compute the Pearson correlation for each coordinate.
from scipy.stats import pearsonr
pcc_per_dim = [pearsonr(gt_2d[:, i], pred_2d[:, i])[0] for i in range(30)]
PCC = np.mean([p for p in pcc_per_dim if not np.isnan(p)])
```

**Interpretation**
- The calculation focuses on **10 joints** chosen to reflect the intended movement.
- PCC measures linear correlation, indicating how closely the two trajectories follow the same trend.
- Constant offsets do not affect the correlation.

---

### 3. ADE (Average Displacement Error)

ADE uses the **same end-effector positions as PCC**.

**Data extraction**
```python
# Select the same positions used for PCC.
gt_ee = gt_motion[:, :, end_effector_pos_dims]    # [N, T, 30]
pred_ee = pred_motion[:, :, end_effector_pos_dims]  # [N, T, 30]
```

**Features used**
- Each frame contains the same 30 coordinates as PCC (10 end effectors × 3 coordinates).
- The shape `[N, T, 30]` preserves the time axis.

**Calculation**
```python
# Compute the displacement for each frame.
diff = pred_ee - gt_ee  # [N, T, 30]

# Method 1 computes a single Euclidean distance across all 30 coordinates.
dist_per_frame = torch.linalg.norm(diff, dim=-1)  # [N, T]

# Method 2 computes a separate Euclidean distance for each of the 10 joints.
diff_reshaped = diff.reshape(N, T, 10, 3)  # [N, T, 10, 3]
dist_per_joint = torch.linalg.norm(diff_reshaped, dim=-1)  # [N, T, 10]
dist_per_frame = dist_per_joint.mean(dim=-1)  # [N, T]

# Average over all samples and frames.
ADE = dist_per_frame.mean()
```

**Interpretation**
- ADE measures the average error along the entire trajectory.
- Each time step carries equal weight.
- The distance uses the same units as the input positions, typically meters.

---

### 4. FDE (Final Displacement Error)

FDE uses the **same end-effector positions as ADE**.

**Data extraction**
```python
# Use the ADE inputs and evaluate only the last frame.
gt_ee = gt_motion[:, :, end_effector_pos_dims]    # [N, T, 30]
pred_ee = pred_motion[:, :, end_effector_pos_dims]  # [N, T, 30]
```

**Features used**
- Each sample has the same 30 coordinates used for ADE.
- Only the **final frame** at `t = -1` contributes to FDE.

**Calculation**
```python
# Compute the distance at the last frame.
diff = pred_ee[:, -1, :] - gt_ee[:, -1, :]  # [N, 30]
dist_final = torch.linalg.norm(diff, dim=-1)  # [N]

# Average over all samples.
FDE = dist_final.mean()
```

**Interpretation**
- FDE highlights errors that accumulate over long prediction horizons.
- It measures how accurately a model predicts the endpoint of a movement.
- Endpoint accuracy is particularly important in trajectory planning.

---

### 5. Diversity (APD, Average Pairwise Distance)

Diversity uses **motion embeddings**.

**Data extraction**
```python
# Extract features with the same pretrained encoder used for FID.
embeddings = eval_wrapper.get_motion_embeddings(pred_motion, m_length)  # [N, D]

# Inputs
# - pred_motion [N, T, 263] holds the predicted motion sequences.
# - m_length [N] gives the valid length of each sequence.
```

**Features used**
- The raw motion channels serve as input to the encoder.
- The distance calculation uses **motion embeddings** of shape `[N, D]`, as in FID.
- Only **predicted samples** are required. Ground-truth motion is optional.

**Calculation**
```python
# Compute Euclidean distances between all pairs of samples.
dist_matrix = torch.cdist(embeddings, embeddings)  # [N, N]

# Keep the upper triangle and exclude the diagonal.
upper_tri = dist_matrix.triu(diagonal=1)

# Compute the mean pairwise distance.
diversity = upper_tri.sum() * 2.0 / (N * (N - 1))
```

**Interpretation**
- Diversity can be computed from generated samples alone.
- It quantifies the average distance between generated samples.
- Low diversity can indicate mode collapse.

---

### 6. Contact-F1

Contact-F1 uses **foot contact labels**.

**Data extraction**
```python
# Extract foot contact labels from the 263-dimensional motion representation.
# The foot contact (FC) channels occupy [259:263].

contact_dims = [259, 260, 261, 262]  # 4 dimensions
# Binary contact states (0 or 1) for LHeel, LFoot, RHeel and RFoot, in that order.

gt_contact = gt_motion[:, :, 259:263]      # [N, T, 4]
pred_contact = pred_motion[:, :, 259:263]  # [N, T, 4]
```

**Features used**
- The slice **`[259:263]`** selects four channels from the 263-dimensional representation. It includes 259 and excludes 263.
- Each channel records whether a point on the foot touches the ground.
  - `259` records left heel contact (LHeel).
  - `260` records left forefoot contact (LFoot).
  - `261` records right heel contact (RHeel).
  - `262` records right forefoot contact (RFoot).
- Values in `[0, 1]` become 0 or 1 after thresholding.
- The [motion preprocessor](NA/preprocessing/sd_sk.py) appends the two left-foot channels before the two right-foot channels.

**Calculation**
```python
# Apply a threshold of 0.5 to obtain binary contact labels.
pred_contact_binary = (pred_contact > 0.5).float()  # [N, T, 4]
gt_contact_binary = (gt_contact > 0.5).float()

# Pool all four contact points to compute micro-averaged TP, FP and FN counts.
tp = (pred_contact_binary * gt_contact_binary).sum()
fp = (pred_contact_binary * (1 - gt_contact_binary)).sum()
fn = ((1 - pred_contact_binary) * gt_contact_binary).sum()

# Compute precision, recall and F1.
precision = tp / (tp + fp + 1e-8)
recall = tp / (tp + fn + 1e-8)
f1 = 2 * precision * recall / (precision + recall + 1e-8)
```

**Interpretation**
- Only the four foot contact channels contribute to this score.
- Contact-F1 measures how accurately the model predicts the timing of ground contact.
- Contact errors can indicate physically implausible motion, such as foot sliding.

---

### 7. Precision

Precision uses **real and generated motion embeddings**.

**Data extraction**
```python
# Extract embeddings separately for real and generated samples.
real_emb = eval_wrapper.get_motion_embeddings(real_motion, real_length)  # [N_real, D]
gen_emb = eval_wrapper.get_motion_embeddings(gen_motion, gen_length)     # [N_gen, D]

# Inputs
# - real_motion [N_real, T, 263] contains ground-truth sequences from the test set.
# - gen_motion [N_gen, T, 263] contains sequences generated by the model.
```

**Features used**
- **Real embeddings** of shape `[N_real, D]` come from test-set motion.
- **Generated embeddings** of shape `[N_gen, D]` come from model predictions.
- Precision requires **both sets** of embeddings.

**Calculation**
```python
# 1. Compute real-to-real and real-to-generated distances.
d_rr = torch.cdist(real_emb, real_emb)  # [N_real, N_real]
d_rg = torch.cdist(real_emb, gen_emb)   # [N_real, N_gen]

# 2. Sort each row including the self-distance. With k = 5 and at least
# seven real samples, the radius reaches the sixth other sample.
k = 5
d_sorted, _ = torch.sort(d_rr, dim=1)
kk = min(k + 1, d_sorted.shape[1] - 1)
eps = d_sorted[:, kk]  # [N_real]

# 3. Check whether each generated sample lies within any real sample's radius.
covered_gen = (d_rg <= eps[:, None]).any(dim=0)  # [N_gen]

# 4. Precision is the fraction of generated samples covered.
precision = covered_gen.float().mean()
```

**Interpretation**
- Precision requires real and generated motion.
- It estimates the fraction of generated samples that fall within the real motion distribution.
- High precision indicates good sample quality, with few implausible predictions.

---

### 8. Recall

Recall uses the **same real and generated motion embeddings as precision**.

**Data extraction**
```python
# Use the same two embedding sets as for precision.
real_emb = eval_wrapper.get_motion_embeddings(real_motion, real_length)  # [N_real, D]
gen_emb = eval_wrapper.get_motion_embeddings(gen_motion, gen_length)     # [N_gen, D]
```

**Features used**
- Recall also requires **both real and generated embeddings**.

**Calculation**
```python
# Reuse the distance matrix and radii from the precision calculation.
# Check whether a generated sample lies within the radius of each real sample.
covered_real = (d_rg <= eps[:, None]).any(dim=1)  # [N_real]

# Recall is the fraction of real samples covered.
recall = covered_real.float().mean()
```

**Interpretation**
- Recall requires real and generated motion.
- It estimates how much of the real distribution the generated samples cover.
- High recall indicates broad coverage and good diversity.

**Interpreting precision and recall together**
- **High precision and low recall** suggest good sample quality with limited diversity, a sign of mode collapse.
- **Low precision and high recall** suggest broad diversity with many implausible samples.
- **High precision and high recall** are ideal.

---

### 9. PSD (Power Spectral Density Distance)

PSD distance uses **hand and foot velocities**.

**Data extraction**
```python
# Extract velocity features from the 263-dimensional motion representation.
# Select hand and foot velocities within the velocity block (VEL) at [193:259].

# See the VEL_* slices in NA/utils/metrics_motion.py.
velocity_dims = [
    # Foot velocities (4 points × 3 coordinates = 12 dimensions)
    214, 215, 216,  # LHeel velocity xyz [VEL_LHEEL]
    217, 218, 219,  # RHeel velocity xyz [VEL_RHEEL]
    223, 224, 225,  # LFoot velocity xyz [VEL_LFOOT]
    226, 227, 228,  # RFoot velocity xyz [VEL_RFOOT]

    # Hand velocities (2 points × 3 coordinates = 6 dimensions)
    253, 254, 255,  # LHand velocity xyz [VEL_LHAND]
    256, 257, 258,  # RHand velocity xyz [VEL_RHAND]
]  # 18 dimensions in total (6 end effectors × 3 coordinates)

gt_vel = gt_motion[:, :, velocity_dims]    # [N, T, 18]
pred_vel = pred_motion[:, :, velocity_dims]  # [N, T, 18]
```

**Features used**
- Select **18 indices** within the velocity block `[193:259]` of the 263-dimensional representation.
- **Foot velocities** occupy 12 dimensions across `[214:217]`, `[217:220]`, `[223:226]` and `[226:229]`.
- **Hand velocities** occupy six dimensions across `[253:256]` and `[256:259]`.
- Together these give 18 velocity components for six end effectors.

**Calculation**
```python
from scipy.signal import welch

psd_dists = []
for b in range(N):  # Iterate over samples.
    for dim in range(pred_vel.shape[-1]):  # Index the 18 channels selected above.
        # 1. Estimate power spectral density with Welch's method.
        f_pred, P_pred = welch(pred_vel[b, :, dim], fs=20.0, nperseg=256)
        f_gt, P_gt = welch(gt_vel[b, :, dim], fs=20.0, nperseg=256)

        # 2. Scale each spectrum to a probability distribution.
        p_pred = P_pred / (P_pred.sum() + 1e-12)
        p_gt = P_gt / (P_gt.sum() + 1e-12)

        # 3. Compute the root mean squared L2 difference between spectra.
        dist = np.sqrt(np.mean((p_pred - p_gt) ** 2))
        psd_dists.append(dist)

# Average over all samples and velocity components.
PSD_distance = np.mean(psd_dists)
```

**Interpretation**
- The metric uses only hand and foot velocities.
- It captures differences in the frequency and rhythm of motion.
- It is sensitive to periodicity and smoothness.

---

## Layout of the 263-dimensional motion representation

The HumanML3D motion representation groups its 263 features into the following blocks.

```text
Motion representation [263 dimensions]

[0:4]     Root (4 dims)
    [0]     Root angular velocity around the Y axis
    [1]     Root velocity X
    [2]     Root velocity Z
    [3]     Root Y (height)

[4:67]    RIC - Root-relative Position (63 dims = 21 joints × 3)
    [4:67]  Root-relative xyz positions of 21 non-root joints
    # PCC, ADE and FDE use the end-effector indices in this block.
    # Selected slices include [13:19], [22:28], [31:37] and [55:67].

[67:193]  ROT6D - Local Rotation (126 dims = 21 joints × 6)
    [67:193] Local rotations of 21 joints in the 6D rotation representation

[193:259] VEL - Local Velocity (66 dims = 22 joints × 3)
    [193:259] Local xyz velocities of all 22 joints
    # PSD uses the hand and foot velocity indices in this block.
    #   [214:217] LHeel, [217:220] RHeel
    #   [223:226] LFoot, [226:229] RFoot
    #   [253:256] LHand, [256:259] RHand

[259:263] FC - Foot Contact (4 dims, binary)
    # The first two channels belong to the left foot, followed by the right foot.
    [259]   LHeel contact (left heel, 0 or 1)
    [260]   LFoot contact (left forefoot, 0 or 1)
    [261]   RHeel contact (right heel, 0 or 1)
    [262]   RFoot contact (right forefoot, 0 or 1)
    # Contact-F1 uses all four channels.
```

---

## Metrics grouped by input

### A. Motion embeddings

This group includes **FID, Diversity, Precision and Recall**.

**Characteristics**
- The metrics operate on features derived from the 263 motion channels.
- The pretrained encoder in `eval_wrapper` extracts high-dimensional embeddings of shape `[N, D]`.
- These embeddings capture the meaning of an entire motion sequence.
- The metrics evaluate distributions of motion sequences.

**Advantages**
- Embeddings capture global movement patterns.
- Small shifts in individual coordinates have limited influence.
- The comparison emphasizes the type and style of motion.

---

### B. End-effector positions

This group includes **PCC, ADE and FDE**.

**Characteristics**
- The metrics use a subset of the position block **`[4:67]`** in the 263-dimensional representation.
- They focus on 10 selected joints across 30 coordinates.
- They compare corresponding xyz coordinates frame by frame.
- They measure trajectory accuracy.

**Advantages**
- Position errors give a direct measure of spatial accuracy.
- FDE is particularly sensitive to errors at the endpoint.
- The results are easy to relate to visible movement.

---

### C. Foot contact labels

This group covers **Contact-F1**.

**Characteristics**
- Contact-F1 uses the four channels in **`[259:263]`** of the 263-dimensional representation.
- Labels are binary (0 or 1).
- The score measures the timing of contact events.
- It helps assess physical plausibility.

**Advantages**
- Contact errors can reveal foot sliding or floating.
- The metric is sensitive to small errors in contact timing.
- The timing of ground contact directly affects perceived realism.

---

### D. Velocity

This group covers **PSD distance**.

**Characteristics**
- The metric uses hand and foot velocity channels from the 263-dimensional representation.
- It extracts a frequency-domain feature, the power spectral density.
- It measures rhythm and periodicity.
- It helps assess motion smoothness.

**Advantages**
- Spectra reveal which frequencies are present in a movement.
- They are sensitive to jitter and other irregularities.
- They provide a way to evaluate periodic patterns and rhythm.

---

## Choosing metrics for an evaluation

### 1. Quick evaluation with three core metrics
```python
# Minimal set
metrics = {
    'FID': ...,        # Distribution quality
    'ADE': ...,        # Trajectory accuracy
    'Contact-F1': ...  # Physical plausibility
}
```

### 2. Standard evaluation with six metrics
```python
# Recommended set
metrics = {
    'FID': ...,        # Distribution quality
    'PCC': ...,        # Correlation
    'ADE': ...,        # Average displacement error
    'FDE': ...,        # Endpoint error
    'Diversity': ...,  # Sample diversity
    'Contact-F1': ...  # Physical plausibility
}
```

### 3. Full evaluation with nine metrics
```python
# Complete set
metrics = {
    'FID': ...,
    'PCC': ...,
    'ADE': ...,
    'FDE': ...,
    'Diversity': ...,
    'Contact-F1': ...,
    'Precision': ...,
    'Recall': ...,
    'PSD': ...
}
```

---

## Data requirements

### Data needed to compute all nine metrics

**Inputs**
1. **Ground-truth motion** of shape `[N, T, 263]` contains the reference sequences.
2. **Predicted motion** of shape `[N, T, 263]` contains the predicted sequences.
3. **Motion lengths** of shape `[N]` give the valid length of each sequence.
4. **The evaluation wrapper** uses a pretrained motion encoder to extract embeddings.

**Intermediate data**
- **Motion embeddings** are computed automatically by `eval_wrapper`.
- **End-effector positions** come from selected channels in `[4:67]`.
- **Foot contact labels** come from `[259:263]`.
- **Velocities** come from selected channels in `[214:229]` and `[253:259]`.

---

**Document version** v1.0<br>
**Created** 2026-02-09<br>
**Purpose** Reference for the paper's methods and experimental setup.
