"""CNN + Transformer Encoder + Query Decoder (改进模型 v2).

在 v1 基础上:
- 用 QueryDecoderHead 替代单 token + MLP, 获得序列性输出
- 多尺度 CNN 仍负责局部特征提取
- 整体结构: MultiScaleConv -> TransformerEncoder -> QueryDecoderHead
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .transformer import PositionalEncoding
from .common import QueryDecoderHead


class MultiScaleConv1d(nn.Module):
    def __init__(self, n_features: int, d_model: int, kernels: tuple[int, ...] = (3, 7), dropout: float = 0.2):
        super().__init__()
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(n_features, d_model // len(kernels), kernel_size=k, padding=k // 2),
                    nn.GELU(),
                    nn.BatchNorm1d(d_model // len(kernels)),
                )
                for k in kernels
            ]
        )
        self.channel_mix = nn.Conv1d(n_features, d_model, kernel_size=1)
        self.fuse = nn.Sequential(
            nn.Conv1d(d_model + d_model, d_model, kernel_size=1),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_t = x.transpose(1, 2)
        branch_outs = [b(x_t) for b in self.branches]
        conv = torch.cat(branch_outs, dim=1)
        mixed = self.channel_mix(x_t)
        fused = torch.cat([conv, mixed], dim=1)
        out = self.fuse(fused)
        return out.transpose(1, 2)


class CNNTransformerForecaster(nn.Module):
    def __init__(
        self,
        n_features: int,
        t_out: int,
        d_model: int = 128,
        n_heads: int = 4,
        num_layers: int = 3,
        dec_layers: int = 2,
        ffn_mult: int = 4,
        kernels: tuple[int, ...] = (3, 7),
        dropout: float = 0.2,
    ):
        super().__init__()
        self.cnn = MultiScaleConv1d(n_features, d_model, kernels=kernels, dropout=dropout)
        self.pos_enc = PositionalEncoding(d_model, max_len=2048)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * ffn_mult,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.memory_norm = nn.LayerNorm(d_model)
        self.decoder = QueryDecoderHead(
            d_model=d_model,
            t_out=t_out,
            n_heads=n_heads,
            num_layers=dec_layers,
            ffn_mult=ffn_mult,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.cnn(x)
        h = self.pos_enc(h)
        h = self.encoder(h)
        h = self.memory_norm(h)
        return self.decoder(h)
