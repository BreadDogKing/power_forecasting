"""Transformer Encoder + Query Decoder Head.

相比上一版 (取最后 token -> MLP) 的改进:
- 用 QueryDecoderHead 替代单 token + MLP
- 输出序列的每一步独立 query, 通过 cross-attention 从 encoder 取信息
- 输出步之间 self-attention, 序列更平滑
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2048):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class TransformerForecaster(nn.Module):
    def __init__(
        self,
        n_features: int,
        t_out: int,
        d_model: int = 128,
        n_heads: int = 4,
        num_layers: int = 3,
        dec_layers: int = 2,
        ffn_mult: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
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
        # 延迟导入避免循环
        from .common import QueryDecoderHead
        self.decoder = QueryDecoderHead(
            d_model=d_model,
            t_out=t_out,
            n_heads=n_heads,
            num_layers=dec_layers,
            ffn_mult=ffn_mult,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        h = self.pos_enc(h)
        h = self.encoder(h)
        h = self.memory_norm(h)
        return self.decoder(h)
