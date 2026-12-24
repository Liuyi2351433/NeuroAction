"""Render NPY joint positions as an animated GIF using SkeletonDiffusion.

Use every frame without recentering and retain GlobalRoot with if_consider_hip=True.
"""

import sys
import numpy as np
from matplotlib import animation
from pathlib import Path
import argparse

# Locate SkeletonDiffusion relative to the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'SkeletonDiffusion-main'))

# Import SkeletonDiffusion's drawing and skeleton helpers.
from src.utils.plot_parallel import create_plot_canvas, get_drawing_funct
from src.data import create_skeleton

# AMASS joint names (22 joints).
AMASS_JOINT_NAMES = [
    'GlobalRoot', 'LHip', 'RHip', 'Spine1', 'LKnee', 'RKnee',
    'Spine3', 'LHeel', 'RHeel', 'Neck', 'LFoot', 'RFoot',
    'BMN', 'LSI', 'RSI', 'Head', 'LShoulder', 'RShoulder',
    'LElbow', 'RElbow', 'LWrist', 'RWrist'
]

# AMASS bone connections, including GlobalRoot.
AMASS_LIMBSEQ = [
    # Torso
    [0, 3],   # GlobalRoot -> Spine1
    [3, 6],   # Spine1 -> Spine3
    [6, 9],   # Spine3 -> Neck
    [9, 12],  # Neck -> BMN
    [12, 15], # BMN -> Head
    
    # Right arm
    [9, 14],  # Neck -> RSI
    [14, 17], # RSI -> RShoulder
    [17, 19], # RShoulder -> RElbow
    [19, 21], # RElbow -> RWrist
    
    # Left arm
    [9, 13],  # Neck -> LSI
    [13, 16], # LSI -> LShoulder
    [16, 18], # LShoulder -> LElbow
    [18, 20], # LElbow -> LWrist
    
    # Right leg
    [0, 2],   # GlobalRoot -> RHip
    [2, 5],   # RHip -> RKnee
    [5, 8],   # RKnee -> RHeel
    [8, 11],  # RHeel -> RFoot
    
    # Left leg
    [0, 1],   # GlobalRoot -> LHip
    [1, 4],   # LHip -> LKnee
    [4, 7],   # LKnee -> LHeel
    [7, 10]   # LHeel -> LFoot
]


def create_skeleton_for_visualization():
    """Build a SkeletonDiffusion skeleton with if_consider_hip=True to retain GlobalRoot."""
    # Use the AMASS skeleton with the root joint.
    config = {
        'if_consider_hip': True,  # Retain GlobalRoot.
        'num_joints': 22,
        'dataset_name': 'amass',
        'motion_repr_type': 'SkeletonCenterPose'  # Use the SkeletonCenterPose representation.
    }
    
    try:
        skeleton = create_skeleton(**config)
        return skeleton
    except Exception as e:
        print(f"   [WARNING] 创建skeleton对象失败: {e}")
        import traceback
        traceback.print_exc()
        # Let the renderer fall back to a simple skeleton.
        return None


def visualize_npy_joints(npy_file, output_dir='visualizations', fps=30.0):
    """Render a [T, 22, 3] NPY sequence with SkeletonDiffusion.

    npy_file specifies the input path, output_dir holds the GIF and fps sets
    the playback rate (30 frames per second by default).
    """
    print("=" * 80)
    print("NPY格式关节数据可视化（SkeletonDiffusion标准方法）")
    print("=" * 80)
    
    # Load the joint sequence.
    print(f"\n[INFO] 加载NPY文件: {npy_file}")
    joint_positions = np.load(npy_file)  # [T, 22, 3]
    
    print(f"   数据形状: {joint_positions.shape}")
    print(f"   关节数: {joint_positions.shape[1]}")
    print(f"   总帧数: {joint_positions.shape[0]}")
    
    # Validate the time, joint and coordinate dimensions.
    if len(joint_positions.shape) != 3 or joint_positions.shape[1] != 22 or joint_positions.shape[2] != 3:
        raise ValueError(f"数据格式错误！期望形状 [T, 22, 3]，实际形状 {joint_positions.shape}")
    
    # Keep all frames in their original coordinate system.
    print(f"\n[OK] 使用完整数据（不中心化，不跳过帧）...")
    print(f"   位置范围: X=[{joint_positions[:, :, 0].min():.3f}, {joint_positions[:, :, 0].max():.3f}], "
          f"Y=[{joint_positions[:, :, 1].min():.3f}, {joint_positions[:, :, 1].max():.3f}], "
          f"Z=[{joint_positions[:, :, 2].min():.3f}, {joint_positions[:, :, 2].max():.3f}]")
    
    # Print the first frame's joint coordinates in descending order of height.
    first_frame = joint_positions[0]  # [22, 3]
    joint_coords = [(i, AMASS_JOINT_NAMES[i], first_frame[i]) for i in range(len(AMASS_JOINT_NAMES))]
    joint_coords_sorted = sorted(joint_coords, key=lambda x: x[2][1], reverse=True)  # Sort by descending Y.
    
    print(f"\n[INFO] 第一帧关节坐标（按Y降序）：")
    print(f"   {'索引':<6} {'关节名称':<20} {'X':>10} {'Y':>10} {'Z':>10}")
    print(f"   {'-'*6} {'-'*20} {'-'*10} {'-'*10} {'-'*10}")
    for idx, name, coords in joint_coords_sorted:
        print(f"   {idx:<6} {name:<20} {coords[0]:>10.3f} {coords[1]:>10.3f} {coords[2]:>10.3f}")
    
    # Keep all 22 joints, including GlobalRoot.
    centered_data = joint_positions  # [T, 22, 3]
    joint_names = AMASS_JOINT_NAMES
    limbseq = AMASS_LIMBSEQ
    
    print(f"\n[OK] 保留GlobalRoot（if_consider_hip=True）...")
    print(f"   关节数: {len(joint_names)}")
    print(f"   连接数: {len(limbseq)}")
    
    # Build the skeleton used for drawing.
    print(f"\n[SETUP] 创建skeleton对象...")
    skeleton = create_skeleton_for_visualization()
    if skeleton is None:
        print("   [WARNING] 无法创建skeleton对象，将使用默认配置")
        # Use a minimal skeleton if the full model is unavailable.
        class SimpleSkeleton:
            def __init__(self):
                self.if_consider_hip = True
                self.node_dict = {i: name for i, name in enumerate(joint_names)}
                self.joint_dict_orig = {i: name for i, name in enumerate(joint_names)}
            
            def get_limbseq(self):
                return limbseq
            
            def left_right_limb(self):
                # Infer the side of each limb from its joint names.
                # Return one flag per connection in limbseq.
                # Follow the AMASS convention of False for left and True for right.
                left_right = []
                for i, j in limbseq:
                    # Inspect both endpoint names for a left-side marker.
                    name_i = joint_names[i] if i < len(joint_names) else ''
                    name_j = joint_names[j] if j < len(joint_names) else ''
                    # Match "Left" or an initial L followed by an uppercase letter.
                    is_left = ('Left' in name_i or (name_i and name_i[0] == 'L' and len(name_i) > 1 and name_i[1].isupper())) or \
                              ('Left' in name_j or (name_j and name_j[0] == 'L' and len(name_j) > 1 and name_j[1].isupper()))
                    left_right.append(not is_left)  # False for left, True for right.
                return left_right
        skeleton = SimpleSkeleton()
    
    # Render with SkeletonDiffusion.
    print(f"\n[VISUALIZE] 使用SkeletonDiffusion标准可视化方法...")
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    npy_basename = Path(npy_file).stem
    output_filename = f"{npy_basename}_full.gif"
    output_path = Path(output_dir) / output_filename
    
    # Package the series in the format required by SkeletonDiffusion.
    centered_data = centered_data[..., [0, 2, 1]]
    kpts3d_obs = centered_data  # [T, 22, 3] observed positions, including GlobalRoot.
    kpts3d_gt = None  # No separate ground truth.
    kpts3d_all = [centered_data]  # Wrap the single sequence in a list.
    
    # Set the plot title.
    plot_titles = ['NPY Joint Data']
    
    # Create the SkeletonDiffusion canvas.
    fig, axes, plots = create_plot_canvas(kpts3d_obs, plot_titles=plot_titles, figsize=12, skeleton=skeleton)
    
    # Start the height axis at zero.
    # AMASS uses Y for height. SkeletonDiffusion maps these coordinates
    # onto the Matplotlib canvas in the following order.
    #   X -> horizontal x-axis
    #   Y -> vertical z-axis
    #   Z -> horizontal y-axis
    # Use coordinate index 1 to determine the maximum height.
    all_y_coords = centered_data[:, :, 1].flatten()  # All joint heights.
    y_min = 0.0  # Ground level.
    y_max = all_y_coords.max() if len(all_y_coords) > 0 else 1.0
    
    # Measure both horizontal spans to preserve scale.
    all_x_coords = centered_data[:, :, 0].flatten()  # Horizontal X.
    all_z_coords = centered_data[:, :, 2].flatten()  # Horizontal Z.
    x_range = all_x_coords.max() - all_x_coords.min()
    z_range = all_z_coords.max() - all_z_coords.min()
    y_range = y_max - y_min
    
    # Use the largest extent for equal scale across axes.
    max_range = max(x_range, z_range, y_range) / 2.0
    
    # Compute the center of each range.
    x_center = (all_x_coords.max() + all_x_coords.min()) / 2.0
    z_center = (all_z_coords.max() + all_z_coords.min()) / 2.0
    y_center = (y_max + y_min) / 2.0
    
    # Apply identical bounds to every subplot.
    def iterate_over_2daxes(axes):
        for axarr in axes: 
            for ax in axarr:
                yield ax
    
    for ax in iterate_over_2daxes(axes):
        # Center the horizontal x-axis on the X midpoint.
        ax.set_xlim3d([x_center - max_range, x_center + max_range])
        # Center the horizontal y-axis on the Z midpoint.
        ax.set_ylim3d([z_center - max_range, z_center + max_range])
        # Start the vertical z-axis at ground level.
        ax.set_zlim3d([y_min, y_min + max_range * 2])
    
    print(f"   设置坐标轴范围: X=[{x_center - max_range:.3f}, {x_center + max_range:.3f}], "
          f"Y(水平Z)=[{z_center - max_range:.3f}, {z_center + max_range:.3f}], "
          f"Z(垂直Y)=[{y_min:.3f}, {y_min + max_range * 2:.3f}]")
    
    # Create the SkeletonDiffusion animation callback.
    base_anim_func = get_drawing_funct(kpts3d_obs, kpts3d_gt, kpts3d_all, plots, axes, skeleton)
    
    # Enforce the ground plane after every frame update.
    def anim_func_with_y_from_zero(n):
        # Draw the frame first.
        result = base_anim_func(n)
        
        # Check the vertical limits of each subplot.
        for ax in iterate_over_2daxes(axes):
            zlim = ax.get_zlim3d()
            # Clamp negative lower bounds to zero.
            if zlim[0] < 0:
                z_range = zlim[1] - zlim[0]
                ax.set_zlim3d([0, z_range])
        
        return result
    
    # Create the animation.
    total_frames = len(kpts3d_obs)
    anim = animation.FuncAnimation(
        fig, anim_func_with_y_from_zero, frames=total_frames, interval=30, blit=False, repeat=True
    )
    
    # Write the GIF.
    print(f"[SAVE] 保存GIF到: {output_path}")
    anim.save(str(output_path), writer='pillow', fps=min(fps, 30))
    print(f"[OK] GIF保存完成")
    
    print(f"\n[OK] 可视化完成！")
    print(f"   输出文件: {output_path}")
    print(f"   总帧数: {total_frames}")
    print(f"   帧率: {fps} Hz")
    
    return centered_data, output_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='可视化NPY格式的关节数据（使用SkeletonDiffusion标准可视化方法）')
    parser.add_argument('--npy_file', type=str, 
                       default=r'F:\eeg_top\eeg_lab\HumanML3D\HumanML3D\new_joints\000263.npy',
                       help='NPY文件路径')
    parser.add_argument('--output_dir', type=str, default='visualizations',
                       help='输出目录（默认: visualizations）')
    parser.add_argument('--fps', type=float, default=30.0,
                       help='帧率（默认30.0）')
    
    args = parser.parse_args()
    
    # Render the specified file.
    visualize_npy_joints(
        args.npy_file,
        output_dir=args.output_dir,
        fps=args.fps
    )

