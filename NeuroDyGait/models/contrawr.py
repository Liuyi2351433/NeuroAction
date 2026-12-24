# Predict motion sequences from EEG spectrograms using the ContraWR convolutional network.
# NeuroAction baseline adapted from NeuroDyGait by Xi Fu et al. (https://arxiv.org/abs/2506.22488).
# https://github.com/FuXi1999/NeuroDyGait/blob/main/models/contrawr.py
# The residual block shares code with PyHealth (MIT, see the repository root LICENSE).
# https://github.com/sunlabuiuc/PyHealth/blob/master/pyhealth/models/contrawr.py
# ContraWR by Chaoqi Yang et al. (https://arxiv.org/abs/2110.15278)

import inspect

import torch
import torch.nn as nn

from NeuroDyGait.utils.utils import get_metrics

class ResBlock(nn.Module):
    """Convolutional Residual Block 2D
    This block stacks two convolutional layers with batch normalization,
    max pooling, dropout, and residual connection.
    Args:
        in_channels: number of input channels.
        out_channels: number of output channels.
        stride: stride of the convolutional layers.
        downsample: whether to use a downsampling residual connection.
        pooling: whether to use max pooling.
    Example:
        >>> import torch
        >>> from pyhealth.models import ResBlock2D
        >>>
        >>> model = ResBlock2D(6, 16, 1, True, True)
        >>> input_ = torch.randn((16, 6, 28, 150))  # (batch, channel, height, width)
        >>> output = model(input_)
        >>> output.shape
        torch.Size([16, 16, 14, 75])
    """

    def __init__(
        self, in_channels, out_channels, stride=1, downsample=False, pooling=False
    ):
        super(ResBlock, self).__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.maxpool = nn.MaxPool2d(3, stride=stride, padding=1)
        self.downsample = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels, kernel_size=3, stride=stride, padding=1
            ),
            nn.BatchNorm2d(out_channels),
        )
        self.downsampleOrNot = downsample
        self.pooling = pooling
        self.dropout = nn.Dropout(0.5)

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        # start with all of the candidate parameters
        param_dict = {pn: p for pn, p in self.named_parameters()}
        # filter out those that do not require grad
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
        # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
        print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
        # Create AdamW optimizer and use the fused version if it is available
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == 'cuda'
        extra_args = dict(fused=True) if use_fused else dict()
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
        print(f"using fused AdamW: {use_fused}")

        return optimizer


    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        # Define the residual even when downsampleOrNot is False.
        residual = self.downsample(x) if self.downsampleOrNot else x
        out += residual
        if self.pooling:
            out = self.maxpool(out)
        out = self.dropout(out)
        return out


class ContraWR(nn.Module):
    """The encoder model of ContraWR (a supervised model, STFT + 2D CNN layers)
    Yang, Chaoqi, Danica Xiao, M. Brandon Westover, and Jimeng Sun.
    "Self-supervised eeg representation learning for automatic sleep staging."
    arXiv preprint arXiv:2110.15278 (2021).

    @article{yang2021self,
        title={Self-supervised eeg representation learning for automatic sleep staging},
        author={Yang, Chaoqi and Xiao, Danica and Westover, M Brandon and Sun, Jimeng},
        journal={arXiv preprint arXiv:2110.15278},
        year={2021}
    }
    """

    def __init__(self, in_channels=59, fft=200, steps=20, loss_name='mse', timesteps=80, motor_dim=263, dropout=0.1):
        super(ContraWR, self).__init__()
        self.fft = fft
        self.steps = steps
        self.motor_dim = motor_dim
        self.timesteps = timesteps
        self.conv1 = ResBlock(in_channels, 32, 2, True, True)
        self.conv2 = ResBlock(32, 64, 2, True, True)
        self.conv3 = ResBlock(64, 128, 2, True, True)
        self.conv4 = ResBlock(128, 256, 2, True, True)

        # Appendix B.4 uses an MLP for FBM and a single projection for TM and FR.
        output_dim = timesteps * motor_dim
        if motor_dim == 263:
            self.classifier = nn.Sequential(
                nn.ELU(),
                nn.Linear(256, 2048),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(2048, output_dim),
            )
        else:
            self.classifier = nn.Sequential(nn.ELU(), nn.Linear(256, output_dim))
        self.loss_name = loss_name
        if self.loss_name == 'mse':
            self.loss_fn = nn.MSELoss()

    def torch_stft(self, x):
        signal = []
        # Calculate hop_length, ensure it's at least 1
        calculated_hop = self.fft // self.steps
        hop_length = max(1, calculated_hop)
        
        # Debug: print if there's an issue
        if calculated_hop == 0:
            print(f"ERROR: hop_length would be 0! fft={self.fft}, steps={self.steps}")
            print(f"Adjusting hop_length to {hop_length}")
        elif calculated_hop != hop_length:
            print(f"Warning: hop_length adjusted from {calculated_hop} to {hop_length} (fft={self.fft}, steps={self.steps})")
        
        # Double check before using
        assert hop_length > 0, f"hop_length must be > 0, got {hop_length} (fft={self.fft}, steps={self.steps})"
        
        for s in range(x.shape[1]):
            spectral = torch.stft(
                x[:, s, :],
                n_fft=self.fft,
                hop_length=hop_length,
                win_length=self.fft,
                normalized=True,
                center=True,
                onesided=True,
                return_complex=True,
            )
            signal.append(spectral)
        stacked = torch.stack(signal).permute(1, 0, 2, 3)
        return torch.abs(stacked)

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        # start with all of the candidate parameters
        param_dict = {pn: p for pn, p in self.named_parameters()}
        # filter out those that do not require grad
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
        # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
        print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
        # Create AdamW optimizer and use the fused version if it is available
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == 'cuda'
        extra_args = dict(fused=True) if use_fused else dict()
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
        print(f"using fused AdamW: {use_fused}")

        return optimizer

    def forward(self, batch, metrics=None):
        x = batch['EEG']
        Y = batch['Y']
        
        x = self.torch_stft(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x).squeeze(-1).squeeze(-1)  # [b, 256]
        x = self.classifier(x)  # [b, timesteps * motor_dim]
        x = x.view(x.size(0), self.timesteps, self.motor_dim)  # [b, timesteps, motor_dim]

        # Check that Y matches x in [b, timesteps, motor_dim] order.
        if Y.dim() != 3 or Y.shape[1] != self.timesteps or Y.shape[2] != self.motor_dim:
            raise ValueError(f"Y shape mismatch: expected [b, {self.timesteps}, {self.motor_dim}], got {Y.shape}")
        
        loss = self.loss_fn(x, Y)
        if not self.training:
            return loss.item(), x.to(torch.float32)
        
        results = {}
        if metrics is not None:
            with torch.amp.autocast('cuda', enabled=False):
                if 'r2' in metrics:
                    # get_metrics expects a two-dimensional array of shape [N, features].
                    # Flatten [b, timesteps, motor_dim] to [b * timesteps, motor_dim].
                    x_2d = x.to(torch.float32).detach().cpu().numpy().reshape(-1, self.motor_dim)  # [b * timesteps, motor_dim]
                    Y_2d = Y.cpu().numpy().reshape(-1, self.motor_dim)  # [b * timesteps, motor_dim]
                    results = get_metrics(x_2d, Y_2d, metrics, is_binary=False)
        
        log = {}
        split="train" if self.training else "val"
        log[f'{split}/total_loss'] = loss.item()
        for key, value in results.items():
            log[f'{split}/{key}'] = value

        return loss, log
