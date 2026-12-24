# Predict motion tokens from EEG using parallel or autoregressive decoding.
# Adapted for NeuroAction from T2M-GPT by Jianrong Zhang et al. (CVPR 2023).
# https://github.com/Mael-zys/T2M-GPT/blob/main/models/t2m_trans.py
# T2M-GPT is licensed under Apache-2.0. See the repository root LICENSE.
# NeuroAction replaces text conditioning with an EEG token prefix and adds
# parallel motion decoding with subject-specific position embeddings.

import math

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.distributions import Categorical

from T2M.models import pos_encoding

class EEG2Motion_Transformer(nn.Module):

    def __init__(self, 
                num_vq=1024, 
                embed_dim=512, 
                clip_dim=512, 
                block_size=20, 
                num_layers=2, 
                n_head=8, 
                drop_out_rate=0.1, 
                fc_rate=4,
                eeg_token_num=10,
                max_subjects=30):
        super().__init__()
        # block_size limits the number of target motion tokens, excluding the EEG prefix.
        # The complete sequence has room for eeg_token_num + block_size tokens.
        total_seq_len = eeg_token_num + block_size
        self.trans_base = CrossCondTransBase(num_vq, embed_dim, clip_dim, total_seq_len, num_layers, n_head, 
                                            drop_out_rate, fc_rate, eeg_token_num, max_subjects)
        self.trans_head = CrossCondTransHead(num_vq, embed_dim, total_seq_len, num_layers, n_head, drop_out_rate, fc_rate)
        self.block_size = block_size  # Number of target motion tokens.
        self.num_vq = num_vq
        self.eeg_token_num = eeg_token_num

    def get_block_size(self):
        """Return the maximum number of target motion tokens."""
        return self.block_size

    def forward(self, idxs, clip_feature):
        """Predict motion logits conditioned on the EEG prefix.

        idxs contains the motion targets with the last token removed
        ([B, T] after slicing). clip_feature holds the EEG prefix of shape
        [B, eeg_token_num, token_dim]. The final EEG token predicts target[0]
        and target[-2] predicts target[-1]. Slicing from eeg_token_num - 1
        keeps one logit vector per target, with shape [B, T + 1, num_vq].
        """
        feat = self.trans_base(idxs, clip_feature)
        logits = self.trans_head(feat)
        # The final EEG token predicts the first motion token.
        return logits[:, self.eeg_token_num-1:, :]

    def parallel_decode_hidden(self, clip_feature, target_num=None, subject_ids=None):
        """Decode all target hidden states in parallel without the VQ classification head.

        clip_feature has shape [B, eeg_token_num, token_dim]. Use positional
        embeddings as placeholders for target_num motion tokens, defaulting to
        self.block_size. subject_ids has shape [B] and selects the positional
        embeddings for each subject. Return hidden states of shape
        [B, target_num, embed_dim].
        """
        if target_num is None:
            target_num = self.block_size
        feat = self.trans_base.forward_with_pos_embed(clip_feature, target_num, subject_ids)
        hidden = self.trans_head.forward_hidden(feat)
        return hidden[:, self.eeg_token_num:, :]


    def parallel_decode(self, clip_feature, target_num=None, subject_ids=None):
        """Predict all motion tokens in parallel using positional embeddings.

        clip_feature contains [B, eeg_token_num, token_dim] EEG tokens.
        target_num defaults to self.block_size. The [B] integer subject_ids
        select per-subject positional embeddings. Return logits of shape
        [B, target_num, num_vq].
        """
        if target_num is None:
            target_num = self.block_size  # Default to the maximum target length.
        
        # Feed positional embeddings into the base model as motion placeholders.
        feat = self.trans_base.forward_with_pos_embed(clip_feature, target_num, subject_ids)
        logits = self.trans_head(feat)
        
        # Keep the target positions after the EEG prefix.
        return logits[:, self.eeg_token_num:, :]

    def sample(self, clip_feature, if_categorial=False, max_len=None):
        """Sample motion tokens autoregressively starting at the final EEG token.

        clip_feature contains EEG tokens of shape [B, eeg_token_num, token_dim].
        if_categorial selects categorical sampling when true and greedy decoding
        otherwise. max_len defaults to self.block_size. The generated token
        sequence has shape [B, max_len].
        """
        seq_len = max_len if max_len is not None else self.block_size  # Number of target tokens.
        for k in range(seq_len):
            if k == 0:
                x = []
            else:
                x = xs
            # forward includes the EEG prefix and returns logits from the last EEG position.
            logits = self.forward(x, clip_feature)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            if if_categorial:
                dist = Categorical(probs)
                idx = dist.sample()
                idx = idx.unsqueeze(-1)
            else:
                _, idx = torch.topk(probs, k=1, dim=-1)
            # append to the sequence and continue
            if k == 0:
                xs = idx
            else:
                xs = torch.cat((xs, idx), dim=1)
        return xs

class CausalCrossConditionalSelfAttention(nn.Module):

    def __init__(self, embed_dim=512, block_size=16, n_head=8, drop_out_rate=0.1):
        super().__init__()
        assert embed_dim % 8 == 0
        # key, query, value projections for all heads
        self.key = nn.Linear(embed_dim, embed_dim)
        self.query = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)

        self.attn_drop = nn.Dropout(drop_out_rate)
        self.resid_drop = nn.Dropout(drop_out_rate)

        self.proj = nn.Linear(embed_dim, embed_dim)
        # causal mask to ensure that attention is only applied to the left in the input sequence
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size))
        self.n_head = n_head

    def forward(self, x):
        B, T, C = x.size() 

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        k = self.key(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = self.query(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = self.value(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        # self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        # Mask future positions before computing attention weights.
        att = att.masked_fill(self.mask[:,:,:T,:T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)
        y = att @ v # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side

        # output projection
        y = self.resid_drop(self.proj(y))
        return y

class Block(nn.Module):

    def __init__(self, embed_dim=512, block_size=16, n_head=8, drop_out_rate=0.1, fc_rate=4):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.ln2 = nn.LayerNorm(embed_dim)
        self.attn = CausalCrossConditionalSelfAttention(embed_dim, block_size, n_head, drop_out_rate)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, fc_rate * embed_dim),
            nn.GELU(),
            nn.Linear(fc_rate * embed_dim, embed_dim),
            nn.Dropout(drop_out_rate),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

class CrossCondTransBase(nn.Module):

    def __init__(self, 
                num_vq=1024, 
                embed_dim=512, 
                clip_dim=512, 
                total_seq_len=26, 
                num_layers=2, 
                n_head=8, 
                drop_out_rate=0.1, 
                fc_rate=4,
                eeg_token_num=10,
                max_subjects=30):
        super().__init__()
        # total_seq_len = eeg_token_num + target_num, including the EEG prefix.
        
        # Initialize the token embeddings randomly.
        self.tok_emb = nn.Embedding(num_vq, embed_dim)
        
        self.cond_emb = nn.Linear(clip_dim, embed_dim)
        # Give each subject a separate range of position embeddings.
        # Allocate max_subjects * total_seq_len positions.
        self.pos_embedding = nn.Embedding(max_subjects * total_seq_len, embed_dim)
        self.drop = nn.Dropout(drop_out_rate)
        # transformer block
        self.blocks = nn.Sequential(*[Block(embed_dim, total_seq_len, n_head, drop_out_rate, fc_rate) for _ in range(num_layers)])
        self.pos_embed = pos_encoding.PositionEmbedding(total_seq_len, embed_dim, 0.0, False)

        self.total_seq_len = total_seq_len  # Total number of EEG and target tokens.
        self.eeg_token_num = eeg_token_num
        self.max_subjects = max_subjects  # Maximum number of subjects.

        self.apply(self._init_weights)

    def get_total_seq_len(self):
        """Return the combined sequence length (eeg_token_num + target_num)."""
        return self.total_seq_len

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def forward(self, idx, clip_feature):
        """Encode the EEG prefix and any available motion tokens.

        idx contains [B, T] motion targets or an empty list at the first
        autoregressive step. clip_feature contains [B, eeg_token_num, token_dim]
        EEG tokens. Return features of shape [B, eeg_token_num + T, embed_dim].
        """
        # Project the EEG tokens linearly to embed_dim.
        # clip_feature: [B, eeg_token_num, token_dim] -> [B, eeg_token_num, embed_dim]
        eeg_embeddings = self.cond_emb(clip_feature)  # [B, eeg_token_num, embed_dim]
        
        if len(idx) == 0:
            # Begin autoregressive decoding with the EEG prefix alone.
            token_embeddings = eeg_embeddings
        else:
            # Include motion tokens during teacher forcing and subsequent decoding steps.
            b, t = idx.size()
            assert t + self.eeg_token_num <= self.total_seq_len, f"Cannot forward, sequence too long: {t} + {self.eeg_token_num} > {self.total_seq_len}"
            # motion tokens embedding
            motion_embeddings = self.tok_emb(idx)  # [B, T, embed_dim]
            # Concatenate EEG tokens followed by motion tokens.
            token_embeddings = torch.cat([eeg_embeddings, motion_embeddings], dim=1)
            
        x = self.pos_embed(token_embeddings)
        x = self.blocks(x)

        return x
    
    def forward_with_pos_embed(self, clip_feature, target_num, subject_ids=None):
        """Use subject-specific position embeddings as motion placeholders.

        clip_feature has shape [B, eeg_token_num, token_dim]. target_num is
        the requested number of motion tokens. subject_ids selects the
        position embeddings for each sample and has shape [B]. Return
        features of shape [B, eeg_token_num + target_num, embed_dim].
        """
        # Project EEG tokens linearly to embed_dim.
        eeg_embeddings = self.cond_emb(clip_feature)  # [B, eeg_token_num, embed_dim]
        
        b = eeg_embeddings.size(0)
        assert target_num + self.eeg_token_num <= self.total_seq_len, f"Cannot forward, sequence too long: {target_num} + {self.eeg_token_num} > {self.total_seq_len}"
        
        # Parallel decoding requires subject IDs.
        if subject_ids is None:
            raise ValueError("subject_ids is required for parallel decoding")
        else:
            # Restrict subject IDs to the available embedding table.
            subject_ids = torch.clamp(subject_ids, 0, self.max_subjects - 1)
        """
        # Temporarily fix parallel decoding to subj05, matching extract_subject_id('subj05') == 5.
        subject_ids = torch.full(
            (b,), 5, dtype=torch.long, device=eeg_embeddings.device
        )
        subject_ids = torch.clamp(subject_ids, 0, self.max_subjects - 1)
        """
        # Build the position indices for each subject.
        # Subject i occupies [i * total_seq_len, (i + 1) * total_seq_len).
        # Target positions within that range span [eeg_token_num, eeg_token_num + target_num).
        # Absolute position = subject_id * total_seq_len + relative position.
        
        # Generate [eeg_token_num, ..., eeg_token_num + target_num - 1].
        relative_pos_indices = torch.arange(self.eeg_token_num, self.eeg_token_num + target_num, 
                                           dtype=torch.long, device=eeg_embeddings.device)  # [target_num]
        relative_pos_indices = relative_pos_indices.unsqueeze(0).expand(b, -1)  # [B, target_num]
        
        # Add subject_id * total_seq_len to each relative position.
        subject_offset = subject_ids.unsqueeze(1) * self.total_seq_len  # [B, 1]
        absolute_pos_indices = subject_offset + relative_pos_indices  # [B, target_num]
        
        # Look up the learned per-subject position embeddings.
        pos_embeddings = self.pos_embedding(absolute_pos_indices)  # [B, target_num, embed_dim]
        
        # Concatenate EEG tokens followed by position embeddings.
        token_embeddings = torch.cat([eeg_embeddings, pos_embeddings], dim=1)
            
        x = self.pos_embed(token_embeddings)
        x = self.blocks(x)

        return x


class CrossCondTransHead(nn.Module):

    def __init__(self, 
                num_vq=1024, 
                embed_dim=512, 
                total_seq_len=26, 
                num_layers=2, 
                n_head=8, 
                drop_out_rate=0.1, 
                fc_rate=4):
        super().__init__()
        # total_seq_len = eeg_token_num + target_num, including the EEG prefix.
        self.blocks = nn.Sequential(*[Block(embed_dim, total_seq_len, n_head, drop_out_rate, fc_rate) for _ in range(num_layers)])
        self.ln_f = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_vq, bias=False)
        self.total_seq_len = total_seq_len

        self.apply(self._init_weights)

    def get_total_seq_len(self):
        """Return the combined sequence length (eeg_token_num + target_num)."""
        return self.total_seq_len

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def forward_hidden(self, x):
        """Return the final hidden states before the classification layer.

        In the parallel flow pipeline, the final E2M hidden states provide
        the conditioning vector z for the rectified-flow velocity MLP.
        """
        x = self.blocks(x)
        x = self.ln_f(x)
        return x

    def forward(self, x):
        x = self.forward_hidden(x)
        logits = self.head(x)
        return logits