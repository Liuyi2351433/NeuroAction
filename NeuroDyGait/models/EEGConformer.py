# EEG Conformer backbone for the NeuroAction baseline. The local implementation
# replaces the Braindecode wrapper used in NeuroDyGait by Xi Fu et al. (https://arxiv.org/abs/2506.22488).
# https://github.com/FuXi1999/NeuroDyGait/blob/main/models/EEGConformer.py
# EEG Conformer method reference (https://github.com/eeyhsong/EEG-Conformer)

"""
EEG Conformer (Fixed / Runnable)

- Input:  EEG  [B, 59, T]
- Output: Features [B, N, emb_size]   (N = time_patches by default)
Optionally you can add a classification head outside this module.

Key fixes vs your version:
1) PatchEmbedding: channel-conv uses kernel=(n_chans, 1) so height becomes 1 (no invalid up-pooling).
2) Token count is controlled by time_patches (NOT num_patches//n_chans).
3) MultiHeadAttention: fixed masked_fill typo, einsum strings, and scaling uses sqrt(head_dim).
4) Added learnable positional embedding (common for Transformers).
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from einops import rearrange
from einops.layers.torch import Rearrange


class PatchEmbedding(nn.Module):
    """
    CNN -> Tokens

    Input:  [B, 59, T]
    Output: [B, time_patches, emb_size]

    Pipeline:
    - Conv over time (kernel=(1, 10))
    - Conv over channels to fuse all channels (kernel=(59, 1)) -> height becomes 1
    - AdaptiveAvgPool2d to force exactly time_patches tokens along time axis
    - 1x1 conv to emb_size and flatten to token sequence
    """
    def __init__(
        self,
        emb_size: int = 40,
        time_patches: int = 100,
        n_chans: int = 59,
        temporal_kernel: int = 10,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.emb_size = emb_size
        self.time_patches = time_patches
        self.n_chans = n_chans

        self.shallownet = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=40, kernel_size=(1, temporal_kernel), stride=(1, 1)),
            # Fuse all channels -> height becomes 1
            nn.Conv2d(in_channels=40, out_channels=40, kernel_size=(n_chans, 1), stride=(1, 1)),
            nn.BatchNorm2d(40),
            nn.ELU(inplace=True),
        )

        # Force output spatial size = (1, time_patches)
        self.pool = nn.AdaptiveAvgPool2d((1, time_patches))
        self.drop = nn.Dropout(dropout)

        self.proj = nn.Sequential(
            nn.Conv2d(in_channels=40, out_channels=emb_size, kernel_size=(1, 1), stride=(1, 1)),
            Rearrange("b e 1 w -> b w e"),  # tokens along time: w = time_patches
        )

        # Learnable positional embedding: [1, time_patches, emb_size]
        self.pos = nn.Parameter(torch.zeros(1, time_patches, emb_size))
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, x: Tensor) -> Tensor:
        """
        x: [B, 59, T]
        return: [B, time_patches, emb_size]
        """
        if x.dim() != 3:
            raise ValueError(f"Expected input [B, C, T], got {list(x.shape)}")
        if x.size(1) != self.n_chans:
            raise ValueError(f"Expected {self.n_chans} channels, got {x.size(1)}")

        x = x.unsqueeze(1)            # [B, 1, 59, T]
        x = self.shallownet(x)        # [B, 40, 1, T']
        x = self.pool(x)              # [B, 40, 1, time_patches]
        x = self.drop(x)
        x = self.proj(x)              # [B, time_patches, emb_size]
        x = x + self.pos              # add position info
        return x


class MultiHeadAttention(nn.Module):
    """
    Standard multi-head self-attention (no causal mask by default).
    x: [B, N, C]
    """
    def __init__(self, emb_size: int, num_heads: int, dropout: float):
        super().__init__()
        if emb_size % num_heads != 0:
            raise ValueError(f"emb_size ({emb_size}) must be divisible by num_heads ({num_heads})")

        self.emb_size = emb_size
        self.num_heads = num_heads
        self.head_dim = emb_size // num_heads

        self.q = nn.Linear(emb_size, emb_size)
        self.k = nn.Linear(emb_size, emb_size)
        self.v = nn.Linear(emb_size, emb_size)

        self.att_drop = nn.Dropout(dropout)
        self.out = nn.Linear(emb_size, emb_size)

    def forward(self, x: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """
        x:    [B, N, C]
        mask: optional boolean mask broadcastable to [B, 1, N, N]
              True means keep, False means mask out.
        """
        B, N, C = x.shape

        q = rearrange(self.q(x), "b n (h d) -> b h n d", h=self.num_heads)
        k = rearrange(self.k(x), "b n (h d) -> b h n d", h=self.num_heads)
        v = rearrange(self.v(x), "b n (h d) -> b h n d", h=self.num_heads)

        att_logits = torch.einsum("bhqd,bhkd->bhqk", q, k) / math.sqrt(self.head_dim)

        if mask is not None:
            # mask should be bool, where False = masked
            fill = torch.finfo(att_logits.dtype).min
            att_logits = att_logits.masked_fill(~mask, fill)

        att = F.softmax(att_logits, dim=-1)
        att = self.att_drop(att)

        out = torch.einsum("bhqk,bhkd->bhqd", att, v)
        out = rearrange(out, "b h n d -> b n (h d)")
        out = self.out(out)
        return out


class ResidualAdd(nn.Module):
    def __init__(self, fn: nn.Module):
        super().__init__()
        self.fn = fn

    def forward(self, x: Tensor, **kwargs) -> Tensor:
        return x + self.fn(x, **kwargs)


class FeedForwardBlock(nn.Module):
    def __init__(self, emb_size: int, expansion: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_size, expansion * emb_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(expansion * emb_size, emb_size),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class TransformerEncoderBlock(nn.Module):
    def __init__(
        self,
        emb_size: int,
        num_heads: int,
        attn_drop: float,
        ff_expansion: int,
        ff_drop: float,
        drop_path: float = 0.0,  # optional; kept for extension
    ):
        super().__init__()
        self.ln1 = nn.LayerNorm(emb_size)
        self.attn = MultiHeadAttention(emb_size, num_heads, attn_drop)
        self.attn_drop = nn.Dropout(attn_drop)

        self.ln2 = nn.LayerNorm(emb_size)
        self.ff = FeedForwardBlock(emb_size, ff_expansion, ff_drop)
        self.ff_drop = nn.Dropout(ff_drop)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn_drop(self.attn(self.ln1(x)))
        x = x + self.ff_drop(self.ff(self.ln2(x)))
        return x


class TransformerEncoder(nn.Module):
    def __init__(
        self,
        depth: int,
        emb_size: int,
        num_heads: int,
        attn_drop: float,
        ff_expansion: int,
        ff_drop: float,
    ):
        super().__init__()
        self.blocks = nn.ModuleList([
            TransformerEncoderBlock(
                emb_size=emb_size,
                num_heads=num_heads,
                attn_drop=attn_drop,
                ff_expansion=ff_expansion,
                ff_drop=ff_drop,
            )
            for _ in range(depth)
        ])

    def forward(self, x: Tensor) -> Tensor:
        for blk in self.blocks:
            x = blk(x)
        return x


class Conformer(nn.Module):
    """
    EEG Conformer backbone

    Input:  [B, 59, T]
    Output: [B, time_patches, emb_size]
    """
    def __init__(
        self,
        emb_size: int = 40,
        depth: int = 6,
        time_patches: int = 100,
        n_chans: int = 59,
        num_heads: int = 8,
        attn_drop: float = 0.1,
        ff_expansion: int = 4,
        ff_drop: float = 0.1,
        patch_drop: float = 0.5,
        temporal_kernel: int = 10,
    ):
        super().__init__()
        self.patch_embedding = PatchEmbedding(
            emb_size=emb_size,
            time_patches=time_patches,
            n_chans=n_chans,
            temporal_kernel=temporal_kernel,
            dropout=patch_drop,
        )
        self.transformer = TransformerEncoder(
            depth=depth,
            emb_size=emb_size,
            num_heads=num_heads,
            attn_drop=attn_drop,
            ff_expansion=ff_expansion,
            ff_drop=ff_drop,
        )

    def forward(self, eeg: Tensor) -> Tensor:
        x = self.patch_embedding(eeg)  # [B, N, emb]
        x = self.transformer(x)        # [B, N, emb]
        return x


# Alias for compatibility
MyEEGConformer = Conformer


if __name__ == "__main__":
    # Quick sanity test
    B, C, T = 2, 59, 1000
    model = Conformer(emb_size=40, depth=2, time_patches=100, num_heads=8)
    x = torch.randn(B, C, T)
    y = model(x)
    print("Output:", y.shape)  # expected: [2, 100, 40]
