# FBM joint conversion to the AMASS skeleton for NeuroAction.

"""Convert FBM joint positions to the AMASS format used by SkeletonDiffusion.

Remove L3, reorder the remaining 22 joints and convert Z-up coordinates to Y-up.
"""

from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import scipy.io as sio

# Map FBM indices after removing L3 to AMASS indices.
FBM_TO_AMASS_INDEX_MAPPING = {
    # Root
    0: 0,   # Pelvis -> GlobalRoot
    
    # Spine
    1: 3,   # L5 -> Spine1
    2: 6,   # T12 -> Spine3
    3: 9,   # T8 -> Neck
    4: 12,  # Neck -> BMN
    
    # Head
    5: 15,  # Head -> Head
    
    # Right arm
    6: 14,  # RightShoulder -> RSI
    7: 17,  # RightUpperArm -> RShoulder
    8: 19,  # RightForeArm -> RElbow
    9: 21,  # RightHand -> RWrist
    
    # Left arm
    10: 13, # LeftShoulder -> LSI
    11: 16, # LeftUpperArm -> LShoulder
    12: 18, # LeftForeArm -> LElbow
    13: 20, # LeftHand -> LWrist
    
    # Right leg
    14: 2,  # RightUpperLeg -> RHip
    15: 5,  # RightLowerLeg -> RKnee
    16: 8,  # RightFoot -> RHeel
    17: 11, # RightToe -> RFoot
    
    # Left leg
    18: 1,  # LeftUpperLeg -> LHip
    19: 4,  # LeftLowerLeg -> LKnee
    20: 7,  # LeftFoot -> LHeel
    21: 10, # LeftToe -> LFoot
}

# Original FBM joint order, including L3 (23 joints).
FBM_ORIGINAL_JOINT_NAMES = [
    'Pelvis', 'L5', 'L3', 'T12', 'T8', 'Neck', 'Head',
    'RightShoulder', 'RightUpperArm', 'RightForeArm', 'RightHand',
    'LeftShoulder', 'LeftUpperArm', 'LeftForeArm', 'LeftHand',
    'RightUpperLeg', 'RightLowerLeg', 'RightFoot', 'RightToe',
    'LeftUpperLeg', 'LeftLowerLeg', 'LeftFoot', 'LeftToe'
]

# FBM joint order after removing L3 (22 joints).
FBM_JOINT_NAMES_WITHOUT_L3 = [
    'Pelvis', 'L5', 'T12', 'T8', 'Neck', 'Head',
    'RightShoulder', 'RightUpperArm', 'RightForeArm', 'RightHand',
    'LeftShoulder', 'LeftUpperArm', 'LeftForeArm', 'LeftHand',
    'RightUpperLeg', 'RightLowerLeg', 'RightFoot', 'RightToe',
    'LeftUpperLeg', 'LeftLowerLeg', 'LeftFoot', 'LeftToe'
]

# AMASS joint order (22 joints).
AMASS_JOINT_NAMES = [
    'GlobalRoot', 'LHip', 'RHip', 'Spine1', 'LKnee', 'RKnee',
    'Spine3', 'LHeel', 'RHeel', 'Neck', 'LFoot', 'RFoot',
    'BMN', 'LSI', 'RSI', 'Head', 'LShoulder', 'RShoulder',
    'LElbow', 'RElbow', 'LWrist', 'RWrist'
]


def convert_coordinate_system_fbm_to_amass(data: np.ndarray) -> np.ndarray:
    """Convert FBM positions from the Xsens MVN frame to the AMASS frame.

    FBM uses forward, left and up for X, Y and Z. In a sample relative to the
    pelvis, the head had Z = 0.673 and the foot had Z = -0.878, confirming Z-up.
    AMASS uses right, up and forward, so the output axes are (-Y, Z, X).
    Keep that order for SkeletonDiffusion, which plots height on the vertical axis.
    """
    amass_data = np.zeros_like(data)
    
    # Keep the AMASS coordinate order (X, Y, Z) with Y pointing up.
    amass_data[..., 0] = -data[..., 1]  # X_AMASS = -Y_FBM (left to right)
    amass_data[..., 1] = data[..., 2]   # Y_AMASS = Z_FBM (up)
    amass_data[..., 2] = data[..., 0]   # Z_AMASS = X_FBM (forward)
    
    return amass_data


def remove_l3_joint(fbm_data: np.ndarray) -> np.ndarray:
    """Remove L3 at index 2 from [T, 23, 3] FBM data and return [T, 22, 3]."""
    if fbm_data.shape[1] != 23:
        raise ValueError(f"FBM数据应该有23个关节，但得到{fbm_data.shape[1]}个")
    
    # Drop L3 at index 2.
    # Keep indices 0, 1 and 3 through 22.
    indices_without_l3 = [0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]
    fbm_without_l3 = fbm_data[:, indices_without_l3, :]
    
    return fbm_without_l3


def reorder_to_amass_format(fbm_data: np.ndarray) -> np.ndarray:
    """Reorder [T, 22, 3] FBM positions without L3 into AMASS joint order."""
    T = fbm_data.shape[0]
    
    if fbm_data.shape[1] != 22:
        raise ValueError(f"FBM数据应该有22个关节（去掉L3后），但得到{fbm_data.shape[1]}个")
    
    # Allocate the output array in AMASS order.
    amass_data = np.zeros((T, 22, 3))
    
    # Place each joint at its mapped index.
    for fbm_idx, amass_idx in FBM_TO_AMASS_INDEX_MAPPING.items():
        amass_data[:, amass_idx, :] = fbm_data[:, fbm_idx, :]
    
    return amass_data


def convert_fbm_to_amass_format(fbm_data: np.ndarray, 
                                 convert_coords: bool = True) -> np.ndarray:
    """Convert [T, 23, 3] FBM data, including the pelvis and L3, to [T, 22, 3].

    Remove L3 and reorder the joints. By default, convert_coords also changes
    the coordinate system from FBM Z-up to AMASS Y-up.
    """
    # 1. Remove L3.
    fbm_without_l3 = remove_l3_joint(fbm_data)  # [T, 22, 3]
    
    # 2. Reorder joints to match AMASS.
    amass_data = reorder_to_amass_format(fbm_without_l3)  # [T, 22, 3]
    
    # 3. Convert coordinates if requested.
    if convert_coords:
        amass_data = convert_coordinate_system_fbm_to_amass(amass_data)  # [T, 22, 3]
    
    return amass_data


def convert_fbm_kin_file_to_amass(kin_file: Union[str, Path],
                                  output_file: Optional[Union[str, Path]] = None,
                                  convert_coords: bool = True) -> Tuple[np.ndarray, dict]:
    """Load an FBM KIN file and convert its joint positions to AMASS format.

    kin_file supplies the input path. When output_file is given, save the
    converted data as an NPZ archive. convert_coords enables the Y-up
    coordinate transform by default.

    Return [T, 22, 3] joint positions and metadata such as the sampling rate.
    """
    # Load the FBM recording.
    print(f"📂 加载FBM文件: {kin_file}")
    mat = sio.loadmat(str(kin_file), struct_as_record=False, squeeze_me=True)
    
    if 'kin' not in mat:
        raise ValueError("FBM数据必须包含'kin'字段")
    
    kin = mat['kin']
    
    # Read the sampling rate.
    if hasattr(kin, 'srate'):
        fps = float(kin.srate)
    elif hasattr(kin, 'fs'):
        fps = float(kin.fs)
    else:
        fps = 30.0
        print(f"   ⚠️  警告: 未找到采样率，使用默认值30Hz")
    
    # Extract joint positions.
    if not hasattr(kin, 'data') or not hasattr(kin.data, 'position'):
        raise ValueError("FBM数据必须包含data.position字段")
    
    position_data = kin.data.position
    
    # Enumerate joint names in file order.
    if hasattr(position_data, '_fieldnames'):
        joint_names = list(position_data._fieldnames)
    elif hasattr(position_data, 'dtype') and position_data.dtype.names:
        joint_names = list(position_data.dtype.names)
    else:
        raise ValueError("无法从position数据中提取关节名称")
    
    print(f"   找到 {len(joint_names)} 个关节")
    
    # Check the number of joints.
    if len(joint_names) != 23:
        raise ValueError(f"FBM数据应该有23个关节，但找到{len(joint_names)}个")
    
    # Collect positions for each joint.
    joint_positions_list = []
    for joint_name in joint_names:
        joint_pos = getattr(position_data, joint_name)  # [T, 3]
        joint_positions_list.append(joint_pos)
    
    # Stack into [T, 23, 3].
    fbm_data = np.stack(joint_positions_list, axis=1)  # [T, 23, 3]
    
    print(f"   原始数据形状: {fbm_data.shape}")
    print(f"   采样率: {fps:.2f} Hz")
    
    # Convert to AMASS format.
    amass_data = convert_fbm_to_amass_format(fbm_data, convert_coords=convert_coords)
    
    print(f"   ✅ 转换完成: {amass_data.shape} (AMASS格式，{amass_data.shape[1]}个关节)")
    
    # Record sampling rate, joint order and coordinate system.
    metadata = {
        'fps': fps,
        'num_joints': 22,
        'joint_names': AMASS_JOINT_NAMES,
        'original_fbm_joints': len(joint_names),
        'coordinate_system': 'AMASS (Y-up)' if convert_coords else 'FBM (Z-up)'
    }
    
    # Save the archive if an output path was supplied.
    if output_file is not None:
        output_file = Path(output_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        np.savez_compressed(
            str(output_file),
            data=amass_data,
            fps=fps,
            joint_names=AMASS_JOINT_NAMES
        )
        print(f"\n💾 保存到: {output_file}")
    
    return amass_data, metadata


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='将FBM kin数据转换为AMASS格式')
    parser.add_argument('--kin_file', type=str, required=True,
                       help='FBM kin文件路径（例如: AB_UH_01-T01-kin.mat）')
    parser.add_argument('--output_file', type=str, default=None,
                       help='输出文件路径（.npz格式，可选）')
    parser.add_argument('--no_coord_convert', action='store_true',
                       help='不进行坐标系转换（默认进行转换）')
    
    args = parser.parse_args()
    
    # Convert the recording.
    amass_data, metadata = convert_fbm_kin_file_to_amass(
        args.kin_file,
        output_file=args.output_file,
        convert_coords=not args.no_coord_convert
    )
    
    print(f"\n✅ 转换完成！")
    print(f"   数据形状: {amass_data.shape}")
    print(f"   采样率: {metadata['fps']:.2f} Hz")
    print(f"   坐标系: {metadata['coordinate_system']}")

