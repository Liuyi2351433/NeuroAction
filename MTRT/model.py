# Decode a sequence of motion features from an EEG window with the MTRT Transformer.
# NeuroAction adaptation of the MTRT implementation maintained by @ziyzhao (HAILab, UTS).
# Upstream implementation: https://github.com/Jacoo-Zhao/MTR
# MTRT by Pengpai Wang et al., IEEE TNSRE (2023), https://doi.org/10.1109/TNSRE.2023.3275172

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

class MTRT(nn.Module):
    def __init__(self, 
                 eeg_channels=50, 
                 eeg_time_steps=1000, 
                 motor_time_steps=60, 
                 motor_dim=18,
                 model_dim=256,
                 n_heads=8,
                 num_encoder_layers=6,
                 num_decoder_layers=6):
        """MTRT for EEG-to-motion decoding.

        The input defaults to 50 EEG channels and 1,000 time steps. The output
        defaults to 60 frames with 18 features each. For FBM, set eeg_channels to
        59, eeg_time_steps to 200, motor_time_steps to 40 and motor_dim to 263.
        The default model_dim is 256 with 8 attention heads and six layers each
        in the encoder and decoder.
        """
        super().__init__()
        self.motor_time_steps = motor_time_steps
        self.model_dim = model_dim
        
        self.encoder = EEGEncoder(
            input_dim=eeg_channels, 
            model_dim=model_dim, 
            n_heads=n_heads, 
            num_layers=num_encoder_layers
        )
        self.decoder = TrajectoryDecoder(
            model_dim=model_dim, 
            n_heads=n_heads, 
            num_layers=num_decoder_layers, 
            output_dim=motor_dim
        )

    def forward(self, data):
        """Decode data['EEG'] in [B, T, C] or [B, C, T] order.

        Training also requires data['Y'] of shape [B, motor_time_steps, motor_dim]
        and returns the scalar loss and a log dictionary. Evaluation returns zero
        and the predicted motion sequence with the same shape as the target.
        """
        eeg = data['EEG']
        
        # Detect the input layout and convert it if needed.
        if eeg.dim() == 3:
            # Transpose [B, C, T] to [B, T, C] when channels come first.
            if eeg.size(2) != self.encoder.input_dim and eeg.size(1) == self.encoder.input_dim:
                eeg = eeg.permute(0, 2, 1)  # [B, C, T] -> [B, T, C]
        
        memory = self.encoder(eeg)  # [B, T1, model_dim]
        tgt = torch.zeros(eeg.size(0), self.motor_time_steps, self.model_dim).to(eeg.device)  # Initialize the query sequence.
        motion_pred = self.decoder(memory, tgt)  # [B, motor_time_steps, motor_dim]
        
        if self.training and 'Y' in data:
            # Compute the training loss.
            motion_gt = data['Y']  # [B, motor_time_steps, motor_dim]
            loss = F.mse_loss(motion_pred, motion_gt)
            log = {'train/mse_loss': loss.item()}
            return loss, log
        else:
            # Return predictions during evaluation.
            return 0, motion_pred
    
    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        """Configure the optimizer for the baseline training interface."""
        # Collect all trainable parameters.
        param_dict = {pn: p for pn, p in self.named_parameters() if p.requires_grad}
        
        # Separate parameters that receive weight decay.
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas)
        return optimizer
    
class TrajectoryDecoder(nn.Module):
    def __init__(self, model_dim=256, n_heads=8, num_layers=6, output_dim=18):
        super().__init__()
        self.pos_encoding = PositionalEncoding(model_dim)
        decoder_layer = nn.TransformerDecoderLayer(d_model=model_dim, nhead=n_heads)
        self.transformer = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.output_layer = nn.Linear(model_dim, output_dim)
        self.lstm = nn.LSTM(input_size=model_dim, hidden_size=model_dim, num_layers=1, batch_first=True)

    def forward(self, memory, tgt):  # memory: [B, T1, D], tgt: [B, T2, D]
        tgt = self.pos_encoding(tgt)
        tgt, _ = self.lstm(tgt)
        tgt = tgt.permute(1, 0, 2)
        memory = memory.permute(1, 0, 2)
        out = self.transformer(tgt, memory).permute(1, 0, 2)
        return self.output_layer(out)  # [B, T2, output_dim]

    # Autoregressive variant retained for reference only. It is not runnable.
    # def forward_autoregressive(self, memory, tgt, max_len=60):
    #     B, _, D = memory.size()
    #     outputs = []
    #     tgt_step = torch.zeros(B, 1, D).to(memory.device)
    #     for t in range(max_len):
    #         tgt_step = self.pos_encoding(tgt_step)
    #         out = self.transformer(tgt_step, memory)
    #         pred = self.output_layer(out[:, -1:, :])
    #         outputs.append(pred)
    #         tgt_step = torch.cat([tgt_step, pred], dim=1)
    #     return torch.cat(outputs, dim=1)  # [B, max_len, output_dim]
    
class EEGEncoder(nn.Module):
    def __init__(self, input_dim=50, model_dim=256, n_heads=8, num_layers=6):
        super().__init__()
        self.input_dim = input_dim  # Keep the input dimension for shape checks.
        self.input_proj = nn.Linear(input_dim, model_dim)
        self.pos_encoding = PositionalEncoding(model_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=model_dim, nhead=n_heads, batch_first=False)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x):  # x: [B, T, C]
        """Encode EEG of shape [B, T, C] into [B, T, model_dim].

        The channel count C must equal input_dim.
        """
        x = self.input_proj(x)  # [B, T, model_dim]
        x = self.pos_encoding(x)
        x = x.permute(1, 0, 2)  # for transformer: [T, B, model_dim]
        return self.transformer(x).permute(1, 0, 2)  # [B, T, model_dim]
    

class PositionalEncoding(nn.Module):
    def __init__(self, model_dim, max_len=5000):
        super().__init__()
        self.encoding = torch.zeros(max_len, model_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, model_dim, 2).float() * (-math.log(10000.0) / model_dim))
        self.encoding[:, 0::2] = torch.sin(position * div_term)
        self.encoding[:, 1::2] = torch.cos(position * div_term)
        self.encoding = self.encoding.unsqueeze(0)  # Add batch dimension

    def forward(self, x):
        seq_len = x.size(1)
        return x + self.encoding[:, :seq_len, :].to(x.device)