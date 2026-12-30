# Center each pose on the hips and restore the root trajectory for evaluation.

import torch

from .utils import center_kpts_around_hip
from .base import Skeleton

class SkeletonCenterPose(Skeleton):
    """Center joints on the root and keep its trajectory for pose reconstruction."""
    def tranform_to_input_space_pose_only(self, data):
        #center kpts
        centered, hips = center_kpts_around_hip(data, hip_idx=0)

        kpts = torch.cat([hips, centered[...,len(self.node_hip):,:]], dim=-2)
        return kpts
    
    def _merge_hip_and_poseinmetricspace(self, hip_coords, kpts):
        kpts += hip_coords
        return super()._merge_hip_and_poseinmetricspace(hip_coords, kpts)
    