# Use DeepConvNet to map multichannel EEG windows to motion sequences.
# NeuroAction baseline adapted from NeuroDyGait by Xi Fu et al. (https://arxiv.org/abs/2506.22488).
# https://github.com/FuXi1999/NeuroDyGait/blob/main/models/deepConvNet.py
# Network implementation reference — https://github.com/ravikiran-mane/FBCNet/blob/master/codes/centralRepo/networks.py

import inspect

import torch
import torch.nn as nn


# refer to https://github.com/ravikiran-mane/FBCNet/blob/master/codes/centralRepo/networks.py
class deepConvNet(nn.Module):
    def convBlock(self, inF, outF, dropoutP, kernalSize, poolSize, *args, **kwargs):
        return nn.Sequential(
            nn.Dropout(p=dropoutP),
            Conv2dWithConstraint(
                inF, outF, kernalSize, bias=False, max_norm=2, *args, **kwargs
            ),
            nn.BatchNorm2d(outF),
            nn.ELU(),
            nn.MaxPool2d(poolSize, stride=poolSize),
        )

    def firstBlock(self, outF, dropoutP, kernalSize, nChan, poolSize, *args, **kwargs):
        return nn.Sequential(
            Conv2dWithConstraint(
                1, outF, kernalSize, padding=0, max_norm=2, *args, **kwargs
            ),
            Conv2dWithConstraint(25, 25, (nChan, 1), padding=0, bias=False, max_norm=2),
            nn.BatchNorm2d(outF),
            nn.ELU(),
            nn.MaxPool2d(poolSize, stride=poolSize),
        )

    def lastBlock(self, inF, outF, kernalSize, *args, **kwargs):
        """Map inF input channels to outF motion embedding features.

        The returned Sequential block uses a convolution with kernel size kernalSize.
        """
        return nn.Sequential(
            Conv2dWithConstraint(inF, outF, kernalSize, max_norm=0.5, *args, **kwargs),
            # The embedding layer does not apply LogSoftmax.
        )

    def calculateOutSize(self, model, nChan, nTime):
        """
        Calculate the output based on input size.
        model is from nn.Module and inputSize is a array.
        """
        data = torch.rand(1, 1, nChan, nTime)
        model.eval()
        out = model(data).shape
        return out[2:]

    def __init__(self, nChan, nTime, poolSize, localKernalSize, motor_time_steps=40, motor_dim=263, dropout=0.5):
        """Decode a sequence of motion features from EEG with DeepConvNet.

        nChan and nTime specify the EEG channel and time dimensions. The poolSize
        and localKernalSize dictionaries specify pooling and convolution sizes.
        The defaults are 40 motion frames, 263 features per frame and 0.5 dropout.
        """
        super().__init__()

        dropoutP = dropout  # Use the requested dropout rate.
        nFilt_FirstLayer = 25
        nFiltLaterLayer = [25, 50, 100, 160]

        firstLayer = self.firstBlock(
            nFilt_FirstLayer,
            dropoutP,
            localKernalSize["LocalLayers"][0],
            nChan,
            poolSize["LocalLayers"][0],
        )
        middleLayers = nn.Sequential(
            *[
                self.convBlock(inF, outF, dropoutP, kernalS, poolS)
                for inF, outF, kernalS, poolS in zip(
                    nFiltLaterLayer[:-1],
                    nFiltLaterLayer[1:-1],
                    localKernalSize["LocalLayers"][1:],
                    poolSize["LocalLayers"][1:],
                )
            ]
        )
        firstGlobalLayer = self.convBlock(
            nFiltLaterLayer[-2],
            nFiltLaterLayer[-1],
            dropoutP,
            localKernalSize["GlobalLayers"],
            poolSize["GlobalLayers"],
        )

        self.allButLastLayers = nn.Sequential(
            firstLayer, middleLayers, firstGlobalLayer
        )

        self.fSize = self.calculateOutSize(self.allButLastLayers, nChan, nTime)
        
        self.motor_time_steps = motor_time_steps
        self.motor_dim = motor_dim
        output_dim = motor_time_steps * motor_dim
        if motor_dim == 263:
            # Project each time step to 256 features for the FBM readout in Appendix B.4.
            self.lastLayer = self.lastBlock(nFiltLaterLayer[-1], 256, (1, 1))
            self.fbm_head = nn.Sequential(
                nn.Linear(256, 2048),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(2048, output_dim),
            )
        else:
            # TM and FR use a single projection across the full temporal extent.
            self.lastLayer = self.lastBlock(nFiltLaterLayer[-1], output_dim, (1, self.fSize[1]))
            self.fbm_head = None

        self.weight_keys = [
            [
                "allButLastLayers.0.0.weight",
                "allButLastLayers.0.0.bias",
                "allButLastLayers.0.1.weight",
            ],
            ["allButLastLayers.1.0.1.weight"],
            ["allButLastLayers.1.1.1.weight"],
            ["allButLastLayers.2.1.weight"],
            ["lastLayer.0.weight", "lastLayer.0.bias"],
        ]
        if self.fbm_head is not None:
            self.weight_keys.extend([
                ["fbm_head.0.weight", "fbm_head.0.bias"],
                ["fbm_head.3.weight", "fbm_head.3.bias"],
            ])

    def forward(self, batch, metrics=None):
        """Predict a motion sequence from batch['EEG'] and score it against batch['Y'].

        The optional metrics list selects training metrics. Training returns
        (loss, log), and evaluation returns (loss_value, prediction).
        """
        x = batch['EEG']  # (B, 1, C, T)
        Y = batch['Y']    # (B, motor_time_steps, motor_dim)
        
        x = self.allButLastLayers(x)  # (B, 160, 1, T')
        x = self.lastLayer(x)
        if self.fbm_head is not None:
            # Average the temporal features within each window, keeping the batch axis.
            x = self.fbm_head(x.mean(dim=(2, 3)))
        x = x.view(x.size(0), self.motor_time_steps, self.motor_dim)
        
        # Compute the loss.
        loss = torch.nn.functional.mse_loss(x, Y)
        
        if not self.training:
            return loss.item(), x.to(torch.float32)
        
        # Compute training metrics.
        from NeuroDyGait.utils.utils import get_metrics

        with torch.amp.autocast('cuda', enabled=False):
            if metrics and 'r2' in metrics:
                # Flatten the motion sequence from [B, T, D] to [B, T * D].
                x_flat = x.reshape(x.size(0), -1)  # [B, motor_time_steps * motor_dim]
                Y_flat = Y.reshape(Y.size(0), -1)  # [B, motor_time_steps * motor_dim]
                results = get_metrics(x_flat.to(torch.float32).detach().cpu().numpy(), 
                                    Y_flat.cpu().numpy(), metrics, is_binary=False)
            else:
                results = {}
        
        log = {'train/loss_total': loss.item()}
        for key, value in results.items():
            log[f'train/{key}'] = value
        
        return loss, log
    
    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        """Configure the optimizer for the baseline training interface."""
        param_dict = {pn: p for pn, p in self.named_parameters() if p.requires_grad}
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == 'cuda'
        extra_args = dict(fused=True) if use_fused else dict()
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
        return optimizer


class Conv2dWithConstraint(nn.Conv2d):
    def __init__(self, *args, doWeightNorm=True, max_norm=1, **kwargs):
        self.max_norm = max_norm
        self.doWeightNorm = doWeightNorm
        super().__init__(*args, **kwargs)

    def forward(self, x):
        if self.doWeightNorm:
            self.weight.data = torch.renorm(
                self.weight.data, p=2, dim=0, maxnorm=self.max_norm
            )
        return super().forward(x)
