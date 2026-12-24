# Motion datasets and format conversions across projects

## Contents

1. [Datasets by project](#datasets-by-project)
2. [Source skeletons and joint coordinates](#source-skeletons-and-joint-coordinates)
3. [Format conversions](#format-conversions)
4. [Data flow by project](#data-flow-by-project)
5. [Where to find the conversion code](#where-to-find-the-conversion-code)
6. [Key conversion functions](#key-conversion-functions)
7. [Implementation notes](#implementation-notes)
8. [Summary](#summary)

---

## Datasets by project

| Project | Dataset | Source joints | Input format | Input shape | Output shape |
|------|--------|-----------|---------|---------|---------|
| **MotionCLIP** | AMASS | 22 (SMPL) | rot6d | `[B, 22, 6, T]` | `[B, T, 22, 3]` |
| **MotionGPT** | HumanML3D / KIT | 22 / 21 | hml_vec (features) | `[B, T, 263/251]` | `[B, T, 22/21, 3]` |
| **MotionGPT3** | HumanML3D / KIT | 22 / 21 | hml_vec (features) | `[B, T, 263/251]` | `[B, T, 22/21, 3]` |
| **MDM** | HumanML3D / KIT / AMASS | 22 / 21 / 22 | hml_vec / rot6d / xyz | `[B, T, 263/251]` or `[B, njoints, nfeats, T]` | `[B, T, njoints, 3]` |
| **T2M** | HumanML3D / KIT | 22 / 21 | hml_vec (features) | `[B, T, 263/251]` | `[B, T, 22/21, 3]` |
| **SkeletonDiffusion** | AMASS | 22 | xyz (joint coordinates) | `[B, T, 22, 3]` | `[B, T, 22, 3]` |

---

## Source skeletons and joint coordinates

### 1. AMASS

**Source format**

```python
# AMASS uses the SMPL model.
# The inputs are SMPL pose, shape and translation parameters.
# The output consists of joint coordinates.

# Raw joint coordinates
joints: [T, 22, 3]  # or [T, 24, 3] with additional joints
# T is the number of frames and varies by sequence.
# 22 is the number of joints in the standard SMPL skeleton used here.
# 3 represents x, y and z coordinates in meters.

# SMPL joint order for the 22-joint skeleton
# 0: Pelvis (root)
# 1: L_Hip, 2: R_Hip
# 3: Spine1, 4: L_Knee, 5: R_Knee
# 6: Spine2, 7: L_Ankle, 8: R_Ankle
# 9: Spine3, 10: L_Foot, 11: R_Foot
# 12: Neck, 13: L_Collar, 14: R_Collar
# 15: Head, 16: L_Shoulder, 17: R_Shoulder
# 18: L_Elbow, 19: R_Elbow
# 20: L_Wrist, 21: R_Wrist
```

**Characteristics**

- AMASS uses the parametric SMPL body model.
- Joint positions are expressed in global (world) coordinates.
- Preprocessing typically centers the skeleton on the root joint.

### 2. HumanML3D

**Source format**

```python
# HumanML3D draws on several sources, including Human3.6M and CMU MoCap.
# Preprocessing brings their joint coordinates into a common format.

# Raw joint coordinates
joints: [T, 22, 3]
# T varies by sequence, typically from 20 to 196 frames.
# 22 is the number of joints.
# 3 represents the x, y and z coordinates.

# The 22-joint ordering is similar to AMASS, with possible minor differences.
# 0: Pelvis (root)
# 1-21: Remaining joints, whose order may differ from AMASS.
```

**Characteristics**

- Data from multiple sources share a common format.
- Motion sequences include text descriptions.
- Preprocessing includes skeleton alignment and normalization.

### 3. KIT

**Source format**

```python
# KIT-ML (KIT Motion Language Dataset)

# Raw joint coordinates
joints: [T, 21, 3]
# T is the number of frames and varies by sequence.
# 21 is the number of joints, one fewer than in HumanML3D.
# 3 represents the x, y and z coordinates.
```

**Characteristics**

- Each skeleton has 21 joints, one fewer than in HumanML3D.
- Motion sequences include text descriptions.
- KIT uses the same feature extraction method as HumanML3D.

---

## Format conversions

These examples use pseudocode to show the order of operations and the expected tensor shapes.

### 1. Joint coordinates → `rot6d` (AMASS and MotionCLIP)

```python
# Files: MotionCLIP/src/datasets/dataset.py, src/models/rotation2xyz.py

# Input joint coordinates
joints: [T, 22, 3]  # Raw joint coordinates

# Step 1. Inverse kinematics (IK)
# Compute rotations from joint coordinates.
from src.models.smpl import SMPL
smpl_model = SMPL()

# Use SMPL for IK and express rotations in axis-angle form.
rotations = smpl_model.inverse_kinematics(joints)
# rotations: [T, 22, 3]  # axis-angle representation

# Step 2. Convert to rot6d.
import src.utils.rotation_conversions as geometry

# axis-angle → rotation matrix
rot_mat = geometry.axis_angle_to_matrix(rotations)
# rot_mat: [T, 22, 3, 3]

# rotation matrix → rot6d
rot6d = geometry.matrix_to_rotation_6d(rot_mat)
# rot6d: [T, 22, 6]

# Step 3. Include translation if enabled.
if translation:
    root_translation = joints[:, 0, :]  # root position
    # Append the translation.
    data = torch.cat([rot6d, root_translation.unsqueeze(1)], dim=1)
    # data: [T, 23, 6]  # 22 joint rotations in rot6d plus 1 translation
else:
    data = rot6d  # [T, 22, 6]

# Step 4. Reorder the dimensions for the model input.
data = data.permute(1, 2, 0).contiguous()
# Output data has shape [22, 6, T] or [23, 6, T].
# Batched data has shape [B, 22, 6, T].
```

**Inverse conversion from `rot6d` to joint coordinates**

```python
# File: MotionCLIP/src/models/rotation2xyz.py

def __call__(self, x, mask, pose_rep, translation, glob, jointstype, ...):
    # Input x has shape [B, njoints, nfeats, T] or [B, T, njoints, nfeats].
    # For rot6d, nfeats = 6.

    # Step 1. Extract the rotations.
    x_rotations = x.permute(0, 3, 1, 2)  # [B, T, njoints, 6]

    # Step 2. Convert rot6d to rotation matrices.
    rotations = geometry.rotation_6d_to_matrix(x_rotations[mask])
    # rotations: [N, njoints, 3, 3]  # N counts entries selected by the mask.

    # Step 3. Apply SMPL forward kinematics.
    out = self.smpl_model(body_pose=rotations[:, 1:],
                          global_orient=rotations[:, 0],
                          betas=betas)

    # Step 4. Retrieve joint coordinates.
    joints = out[jointstype]  # [N, njoints, 3]

    # Step 5. Apply translation.
    if translation:
        x_translations = x[:, -1, :3]  # root translation
        joints = joints + x_translations[:, None, :]

    # Output joints have shape [B, T, njoints, 3].
    return joints
```

---

### 2. Joint coordinates → `hml_vec` (HumanML3D and KIT)

MotionGPT, MotionGPT3, MDM and T2M use this conversion. It involves the most steps of the conversions described here.

```python
# File: MotionGPT/mGPT/data/humanml/scripts/motion_process.py
# File: MDM/data_loaders/humanml/scripts/motion_process.py

def process_file(positions, feet_thre, n_raw_offsets, kinematic_chain, face_joint_indx, fid_r, fid_l):
    # Input positions have shape [T, 22, 3] and contain the raw joint coordinates.

    # ========== Step 1. Align the skeletons ==========
    positions = uniform_skeleton(positions, tgt_offsets)
    # Map each source skeleton to a standard skeleton using offsets from a reference example.

    # ========== Step 2. Preprocess the positions ==========
    # 2.1 Place the skeleton on the ground.
    floor_height = positions.min(axis=0).min(axis=0)[1]
    positions[:, :, 1] -= floor_height  # Subtract the lowest y value.

    # 2.2 Move the initial root position to the origin in the XZ plane.
    root_pos_init = positions[0]
    root_pose_init_xz = root_pos_init[0] * np.array([1, 0, 1])
    positions = positions - root_pose_init_xz

    # 2.3 Align the sequence so the initial pose faces +Z.
    r_hip, l_hip, sdr_r, sdr_l = face_joint_indx
    across1 = root_pos_init[r_hip] - root_pos_init[l_hip]
    across2 = root_pos_init[sdr_r] - root_pos_init[sdr_l]
    across = (across1 + across2) / np.linalg.norm(across1 + across2)
    forward_init = np.cross([0, 1, 0], across)
    forward_init = forward_init / np.linalg.norm(forward_init)
    target = [0, 0, 1]
    root_quat_init = qbetween_np(forward_init, target)
    positions = qrot_np(root_quat_init, positions)

    global_positions = positions.copy()  # Keep a copy of the global positions.

    # ========== Step 3. Extract features ==========

    # 3.1 Compute continuous 6D rotations (cont6d).
    skel = Skeleton(n_raw_offsets, kinematic_chain, "cpu")
    quat_params = skel.inverse_kinematics_np(positions, face_joint_indx, smooth_forward=True)
    cont_6d_params = quaternion_to_cont6d_np(quat_params)
    # cont_6d_params: [T, 22, 6]

    # 3.2 Compute root rotation and velocity.
    r_rot = quat_params[:, 0]  # root orientation as a quaternion
    velocity = (positions[1:, 0] - positions[:-1, 0])  # root linear velocity
    velocity = qrot_np(r_rot[1:], velocity)  # Convert to the local coordinate frame.
    r_velocity = qmul_np(r_rot[1:], qinv_np(r_rot[:-1]))  # root angular velocity

    # 3.3 Assemble the root features.
    r_velocity_y = np.arcsin(r_velocity[:, 2:3])  # angular velocity around the Y axis
    l_velocity = velocity[:, [0, 2]]  # linear velocity in the XZ plane
    root_y = positions[:, 0, 1:2]  # root height
    root_data = np.concatenate([r_velocity_y, l_velocity, root_y[:-1]], axis=-1)
    # root_data: [T-1, 4]  # 1 + 2 + 1

    # 3.4 Compute local joint positions in rotation-invariant coordinates (RIC).
    # Subtract the root position in the XZ plane.
    positions_local = positions.copy()
    positions_local[..., 0] -= positions[:, 0:1, 0]  # Subtract root X.
    positions_local[..., 2] -= positions[:, 0:1, 2]  # Subtract root Z.
    # Apply the root rotation to make each pose face +Z.
    positions_local = qrot_np(np.repeat(r_rot[:, None], positions.shape[1], axis=1), positions_local)
    ric_data = positions_local[:, 1:].reshape(T, -1)  # Exclude the root and flatten the remaining coordinates.
    # ric_data: [T, 21*3] = [T, 63]  # (joints_num-1)*3

    # 3.5 Extract joint rotations in cont6d form.
    rot_data = cont_6d_params[:, 1:].reshape(T, -1)  # Exclude the root.
    # rot_data: [T, 21*6] = [T, 126]  # (joints_num-1)*6

    # 3.6 Compute local velocities.
    local_vel = qrot_np(np.repeat(r_rot[:-1, None], global_positions.shape[1], axis=1),
                        global_positions[1:] - global_positions[:-1])
    local_vel = local_vel.reshape(T-1, -1)
    # local_vel: [T-1, 22*3] = [T-1, 66]  # joints_num*3

    # 3.7 Detect foot contact.
    feet_l, feet_r = foot_detect(positions, feet_thre)
    # Each foot contributes two contact channels, so feet_l and feet_r each have shape [T-1, 2].

    # ========== Step 4. Concatenate all features ==========
    data = root_data  # [T-1, 4]
    data = np.concatenate([data, ric_data[:-1]], axis=-1)  # [T-1, 4+63]
    data = np.concatenate([data, rot_data[:-1]], axis=-1)  # [T-1, 4+63+126]
    data = np.concatenate([data, local_vel], axis=-1)  # [T-1, 4+63+126+66]
    data = np.concatenate([data, feet_l, feet_r], axis=-1)  # [T-1, 4+63+126+66+4]

    # The final output data has shape [T-1, 263].
    # 263 = 1 (root_rot_vel) + 2 (root_lin_vel) + 1 (root_y) + 63 (RIC) + 126 (rot) + 66 (local_vel) + 4 (feet)

    return data, global_positions, positions, l_velocity
```

**HumanML3D feature layout (263 dimensions)**

```python
# Feature groups in the [T-1, 263] representation
# Index   0        Root angular velocity around the y-axis         [1 dimension]
# Indices 1-2      Root linear velocity in the xz plane            [2 dimensions]
# Index   3        Root height                                     [1 dimension]
# Indices 4-66     RIC local joint positions (21 joints × 3)      [63 dimensions]
# Indices 67-192   Joint rotations in cont6d (21 joints × 6)     [126 dimensions]
# Indices 193-258  Local velocity (22 joints × 3)                 [66 dimensions]
# Indices 259-262  Foot contact (two points per foot)              [4 dimensions]
# Total width = 1 + 2 + 1 + 63 + 126 + 66 + 4 = 263.
# The contact channels cover the left heel, left forefoot, right heel and right forefoot.
```

**KIT feature layout (251 dimensions, 21 joints)**

```python
# Feature groups in the [T-1, 251] representation
# Index   0        Root angular velocity                          [1 dimension]
# Indices 1-2      Root linear velocity                           [2 dimensions]
# Index   3        Root height                                    [1 dimension]
# Indices 4-63     RIC local joint positions (20 joints × 3)     [60 dimensions]
# Indices 64-183   Joint rotations (20 joints × 6)              [120 dimensions]
# Indices 184-246  Local velocity (21 joints × 3)                [63 dimensions]
# Indices 247-250  Foot contact (two points per foot)              [4 dimensions]
# Total width = 1 + 2 + 1 + 60 + 120 + 63 + 4 = 251.
# The 21-joint layout has one fewer set of joint positions, rotations and velocities.
```

**Inverse conversion from `hml_vec` to joint coordinates**

```python
# File: MotionGPT/mGPT/data/humanml/scripts/motion_process.py

def recover_from_ric(data, joints_num):
    # Input data has shape [B, T, 263] or [T, 263].

    # Step 1. Recover the root rotation and position.
    r_rot_quat, r_pos = recover_root_rot_pos(data)
    # r_rot_quat: [B, T, 4]  # root orientation as a quaternion
    # r_pos: [B, T, 3]  # root position

    # Step 2. Extract RIC features (local joint positions).
    positions = data[..., 4:(joints_num - 1) * 3 + 4]
    positions = positions.view(positions.shape[:-1] + (-1, 3))
    # positions: [B, T, 21, 3]  # local coordinates excluding the root

    # Step 3. Apply the inverse root rotation to the local joint coordinates.
    positions = qrot(qinv(r_rot_quat[..., None, :]).expand(positions.shape[:-1] + (4,)), positions)

    # Step 4. Restore the root position in the XZ plane.
    positions[..., 0] += r_pos[..., 0:1]  # x
    positions[..., 2] += r_pos[..., 2:3]  # z

    # Step 5. Prepend the root to the other joints.
    positions = torch.cat([r_pos.unsqueeze(-2), positions], dim=-2)
    # Output positions have shape [B, T, 22, 3].

    return positions
```

---

## Data flow by project

### 1. MotionCLIP

```python
# ========== Input ==========
# Source data consists of AMASS SMPL parameters.
smpl_params = {
    'body_pose': [T, 21, 3],  # axis-angle
    'global_orient': [T, 3],   # axis-angle
    'betas': [10],             # shape parameters
    'translation': [T, 3]      # root translation
}

# Step 1. Compute joint coordinates with SMPL forward kinematics.
joints = smpl_model(**smpl_params)['joints']
# joints: [T, 22, 3]

# Step 2. Convert joint coordinates to rot6d.
rotations = smpl_model.inverse_kinematics(joints)  # axis-angle
rot_mat = axis_angle_to_matrix(rotations)  # [T, 22, 3, 3]
rot6d = matrix_to_rotation_6d(rot_mat)  # [T, 22, 6]

# Step 3. Prepare the model input.
input_data = rot6d.permute(1, 2, 0)  # [22, 6, T]
# Batched input_data has shape [B, 22, 6, T].

# ========== Model ==========
# Transformer encoder and decoder
latent = encoder(input_data)  # [B, latent_dim]
output = decoder(latent)  # [B, 22, 6, T]

# ========== Output ==========
# Step 1. Convert rot6d to rotation matrices.
rot_mat = rotation_6d_to_matrix(output)  # [B, T, 22, 3, 3]

# Step 2. Compute joint coordinates with SMPL forward kinematics.
joints = smpl_model(body_pose=rot_mat[:, :, 1:],
                    global_orient=rot_mat[:, :, 0])['joints']
# Output joints have shape [B, T, 22, 3].
```

### 2. MotionGPT / MotionGPT3 / T2M

```python
# ========== Input ==========
# The source data consists of HumanML3D joint coordinates.
joints: [T, 22, 3]  # Load from a .npy file.

# Step 1. Convert joint coordinates to hml_vec features.
features = process_file(joints, ...)
# features: [T-1, 263]

# Step 2. Normalize the features.
features = (features - mean) / std
# features: [T-1, 263]

# Step 3. Pad the sequence to a fixed length.
features = pad_sequence(features, max_len=196)
# features: [T, 263]  # T <= 196

# Step 4. Batch the features.
batch_features: [B, T, 263]

# ========== Model ==========
# MotionGPT/T2M: VQ-VAE + GPT
motion_tokens = vae.encode(batch_features)  # [B, T_token]
output_tokens = gpt.generate(text_tokens, motion_tokens)  # [B, T_token]
output_features = vae.decode(output_tokens)  # [B, T, 263]

# MotionGPT3: VAE + GPT + Diffusion
motion_latents = vae.encode(batch_features)  # [latent_size, B, T_latent]
output_latents = gpt.generate(text_tokens, motion_latents)  # [latent_size, B, T_latent]
output_features = vae.decode(output_latents)  # [B, T, 263]

# ========== Output ==========
# Step 1. Undo feature normalization.
features = features * std + mean
# features: [B, T, 263]

# Step 2. Recover joint coordinates from hml_vec.
joints = recover_from_ric(features, joints_num=22)
# Output joints have shape [B, T, 22, 3].
```

### 3. MDM

```python
# ========== Input in hml_vec mode ==========
# The source data consists of HumanML3D joint coordinates.
joints: [T, 22, 3]

# Step 1. Convert joint coordinates to hml_vec features as in MotionGPT.
features = process_file(joints, ...)
# features: [T-1, 263]

# Step 2. Normalize the features.
features = (features - mean) / std

# Step 3. Prepare the model input.
input_data = features.reshape(B, 263, 1, T)  # [B, 263, 1, T]
# Alternatively, reshape to [B, njoints, nfeats, T].

# ========== Model ==========
# Diffusion process
x_t = add_noise(input_data, t)  # Add noise.
x_0_pred = denoiser(x_t, t, text_emb)  # Denoise.
# Output x_0_pred has shape [B, 263, 1, T] or [B, njoints, nfeats, T].

# ========== Output ==========
# Step 1. Undo feature normalization.
features = x_0_pred * std + mean
# features: [B, T, 263]

# Step 2. Recover joint coordinates from hml_vec as in MotionGPT.
joints = recover_from_ric(features, joints_num=22)
# Output joints have shape [B, T, 22, 3].

# ========== Input in rot6d mode ==========
# The source data consists of AMASS SMPL parameters.
# Step 1. Compute joint coordinates from SMPL parameters.
joints = smpl_model(**smpl_params)['joints']

# Step 2. Convert joint coordinates to rot6d as in MotionCLIP.
rot6d = joints_to_rot6d(joints)  # [T, 22, 6]

# Step 3. Prepare the model input.
input_data = rot6d.permute(1, 2, 0)  # [22, 6, T]
# Batched input_data has shape [B, 22, 6, T].

# ========== Output in rot6d mode ==========
# Step 1. Convert rot6d to rotation matrices.
rot_mat = rotation_6d_to_matrix(output)  # [B, T, 22, 3, 3]

# Step 2. Compute joint coordinates with SMPL forward kinematics.
joints = smpl_model(body_pose=rot_mat[:, :, 1:],
                    global_orient=rot_mat[:, :, 0])['joints']
# Output joints have shape [B, T, 22, 3].
```

---

## Where to find the conversion code

Paths and line numbers in this section refer to the respective upstream projects.

### MotionCLIP

- **Joint coordinates → rot6d** in `src/datasets/dataset.py` (lines 103–142)
- **rot6d → joint coordinates** in `src/models/rotation2xyz.py` (lines 8–88)
- **SMPL model** in `src/models/smpl.py`

### MotionGPT / MotionGPT3

- **Joint coordinates → hml_vec** in `mGPT/data/humanml/scripts/motion_process.py` (lines 169–351)
- **hml_vec → joint coordinates** in `mGPT/data/humanml/scripts/motion_process.py` (lines 415–430)
- **Data module** in `mGPT/data/HumanML3D.py` (lines 82–93)

### MDM

- **Joint coordinates → hml_vec** in `data_loaders/humanml/scripts/motion_process.py` (lines 169–351)
- **hml_vec → joint coordinates** in `data_loaders/humanml/scripts/motion_process.py` (lines 437–450)
- **rot6d conversion** in `model/rotation2xyz.py` (lines 1–93)
- **Data loading** in `data_loaders/humanml/data/dataset.py`

### T2M

- **Joint coordinates → hml_vec** uses HumanML3D’s `process_file()`, as in MotionGPT.
- **hml_vec → joint coordinates** uses HumanML3D’s `recover_from_ric()`, as in MotionGPT.
- **VQ-VAE** in `models/vqvae.py`
- **Data loading** in `dataset/dataset_TM_train.py`

---

## Key conversion functions

### 1. Joint coordinates → `rot6d`

```python
# General approach for AMASS and MotionCLIP
def joints_to_rot6d(joints):
    # Use SMPL for inverse kinematics.
    rotations = smpl_model.inverse_kinematics(joints)  # axis-angle
    rot_mat = axis_angle_to_matrix(rotations)  # [T, 22, 3, 3]
    rot6d = matrix_to_rotation_6d(rot_mat)  # [T, 22, 6]
    return rot6d
```

### 2. Joint coordinates → `hml_vec`

```python
# HumanML3D and KIT approach used by MotionGPT, MDM and T2M
def joints_to_hml_vec(joints, njoints=22):
    # Extract features using process_file.
    features, _, _, _ = process_file(
        joints,
        feet_thre=0.002,
        n_raw_offsets=t2m_raw_offsets,
        kinematic_chain=t2m_kinematic_chain,
        face_joint_indx=face_joint_indx,
        fid_r=fid_r,
        fid_l=fid_l
    )
    # Output features have shape [T-1, 263] or [T-1, 251].
    return features
```

### 3. `rot6d` → joint coordinates

```python
# General approach
def rot6d_to_joints(rot6d, translation=None):
    rot_mat = rotation_6d_to_matrix(rot6d)  # [T, 22, 3, 3]
    joints = smpl_model(
        body_pose=rot_mat[:, 1:],
        global_orient=rot_mat[:, 0]
    )['joints']  # [T, 22, 3]
    if translation is not None:
        joints = joints + translation[:, None, :]
    return joints
```

### 4. `hml_vec` → joint coordinates

```python
# HumanML3D and KIT approach
def hml_vec_to_joints(features, joints_num=22):
    # Use recover_from_ric to reconstruct joint coordinates.
    joints = recover_from_ric(features, joints_num)
    # Output joints have shape [B, T, joints_num, 3].
    return joints
```

---

## Implementation notes

### 1. Sequence length

- **`hml_vec` features** have shape `[T-1, 263]`. Computing velocities from consecutive frames leaves the final frame without a feature vector.
- **Joint coordinates** retain the full sequence of shape `[T, 22, 3]`.
- **Temporal alignment** requires padding the features to `[T, 263]` in practice.

### 2. Normalization

- **Feature vectors** use z-score normalization with the dataset mean and standard deviation.
- **Joint coordinates** are raw 3D positions in meters. They may need normalization to match the model’s input space.

### 3. Skeleton definitions

- **HumanML3D** uses 22 joints and 263 features.
- **KIT** uses 21 joints and 251 features.
- **AMASS** uses the standard 22-joint SMPL skeleton described here.

### 4. Coordinate systems

- **AMASS** uses global (world) coordinates.
- **HumanML3D** uses local coordinates centered on the root and facing +Z.
- **Conversion** must account for the change of coordinate frame.

---

## Summary

### Datasets by model

- **MotionCLIP** uses AMASS (SMPL parameters).
- **MotionGPT, MotionGPT3 and T2M** use HumanML3D and KIT (joint coordinates).
- **MDM** uses HumanML3D, KIT and AMASS in several formats.

### Input formats

- **MotionCLIP** takes `rot6d` with shape `[B, 22, 6, T]`.
- **MotionGPT, MotionGPT3 and T2M** take `hml_vec` with shape `[B, T, 263/251]`.
- **MDM** supports `hml_vec`, `rot6d` or `xyz`.

### Output format

All projects ultimately produce joint coordinates of shape `[B, T, 22/21, 3]`.

### Conversion steps

1. **Raw joints → preprocessed joints.** Align the skeletons, normalize positions and adjust orientation.
2. **Preprocessed joints → features.** Extract `rot6d` or `hml_vec` features.
3. **Features → model input.** Normalize and pad the features.
4. **Model output → features.** Undo normalization.
5. **Features → joint coordinates.** Apply the inverse conversion.
