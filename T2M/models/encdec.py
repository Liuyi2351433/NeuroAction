# Encode and decode temporal motion sequences with the VQ-VAE convolutional blocks.
# Source: T2M-GPT by Jianrong Zhang et al. (CVPR 2023).
# https://github.com/Mael-zys/T2M-GPT/blob/main/models/encdec.py
# T2M-GPT is licensed under Apache-2.0. See the repository root LICENSE.
# NeuroAction also includes DecoderInterpolate for explicit target lengths.

import torch.nn as nn
import torch.nn.functional as F

from T2M.models.resnet import Resnet1D


class Encoder(nn.Module):
    def __init__(self,
                 input_emb_width = 3,
                 output_emb_width = 512,
                 down_t = 3,
                 stride_t = 2,
                 width = 512,
                 depth = 3,
                 dilation_growth_rate = 3,
                 activation='relu',
                 norm=None):
        super().__init__()
        
        blocks = []
        filter_t, pad_t = stride_t * 2, stride_t // 2
        blocks.append(nn.Conv1d(input_emb_width, width, 3, 1, 1))
        blocks.append(nn.ReLU())
        
        for i in range(down_t):
            input_dim = width
            block = nn.Sequential(
                nn.Conv1d(input_dim, width, filter_t, stride_t, pad_t),
                Resnet1D(width, depth, dilation_growth_rate, activation=activation, norm=norm),
            )
            blocks.append(block)
        blocks.append(nn.Conv1d(width, output_emb_width, 3, 1, 1))
        self.model = nn.Sequential(*blocks)

    def forward(self, x):
        return self.model(x)

class Decoder(nn.Module):
    def __init__(self,
                 input_emb_width = 3,
                 output_emb_width = 512,
                 down_t = 3,
                 stride_t = 2,
                 width = 512,
                 depth = 3,
                 dilation_growth_rate = 3, 
                 activation='relu',
                 norm=None):
        super().__init__()
        blocks = []
        
        filter_t, pad_t = stride_t * 2, stride_t // 2
        blocks.append(nn.Conv1d(output_emb_width, width, 3, 1, 1))
        blocks.append(nn.ReLU())
        for i in range(down_t):
            out_dim = width
            block = nn.Sequential(
                Resnet1D(width, depth, dilation_growth_rate, reverse_dilation=True, activation=activation, norm=norm),
                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.Conv1d(width, out_dim, 3, 1, 1)
            )
            blocks.append(block)
        blocks.append(nn.Conv1d(width, width, 3, 1, 1))
        blocks.append(nn.ReLU())
        blocks.append(nn.Conv1d(width, input_emb_width, 3, 1, 1))
        self.model = nn.Sequential(*blocks)

    def forward(self, x):
        return self.model(x)
    

class DecoderInterpolate(nn.Module):
    def __init__(
        self,
        input_emb_width=3,
        output_emb_width=512,
        down_t=3,
        stride_t=2,   # Retained for API compatibility and unused in this version.
        width=512,
        depth=3,
        dilation_growth_rate=3,
        activation='relu',
        norm=None,
        target_lengths=None,   # For example, [2, 5, 10, 20].
        interp_mode='nearest',
    ):
        super().__init__()

        self.down_t = down_t
        self.width = width
        self.target_lengths = target_lengths
        self.interp_mode = interp_mode

        self.conv_in = nn.Conv1d(output_emb_width, width, 3, 1, 1)
        self.act_in = nn.ReLU()

        self.res_blocks = nn.ModuleList()
        self.conv_blocks = nn.ModuleList()

        for _ in range(down_t):
            self.res_blocks.append(
                Resnet1D(
                    width,
                    depth,
                    dilation_growth_rate,
                    reverse_dilation=True,
                    activation=activation,
                    norm=norm,
                )
            )
            self.conv_blocks.append(nn.Conv1d(width, width, 3, 1, 1))

        self.conv_mid = nn.Conv1d(width, width, 3, 1, 1)
        self.act_mid = nn.ReLU()
        self.conv_out = nn.Conv1d(width, input_emb_width, 3, 1, 1)

        if self.target_lengths is not None:
            assert len(self.target_lengths) == self.down_t, \
                f"len(target_lengths)={len(self.target_lengths)} must equal down_t={self.down_t}"

    def forward(self, x):
        """
        x: [B, output_emb_width, T_latent]
        return: [B, input_emb_width, T_out]
        """
        x = self.conv_in(x)
        x = self.act_in(x)

        for i in range(self.down_t):
            x = self.res_blocks[i](x)

            if self.target_lengths is not None:
                # Specify the exact length after each interpolation step.
                x = F.interpolate(x, size=self.target_lengths[i], mode=self.interp_mode)
            else:
                raise NotImplementedError("target_lengths is not supported")

            x = self.conv_blocks[i](x)

        x = self.conv_mid(x)
        x = self.act_mid(x)
        x = self.conv_out(x)
        return x