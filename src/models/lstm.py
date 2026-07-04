"""LSTM Encoder + Query Decoder Head.

相比上一版 (取最后 hidden -> MLP) 的改进:
- LSTM 输出整条序列 (B, T, H), 投影到 d_model
- QueryDecoderHead 通过 cross-attention 从 LSTM 序列中按需提取信息
- 输出步之间有 self-attention, 序列更平滑
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .common import QueryDecoderHead


class LSTMForecaster(nn.Module):
    def __init__(
        self,
        n_features: int,
        t_out: int,
        d_model: int = 128,
        hidden_size: int = 128,
        num_layers: int = 2,
        dec_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.proj = nn.Linear(hidden_size, d_model)
        self.memory_norm = nn.LayerNorm(d_model)
        self.decoder = QueryDecoderHead(
            d_model=d_model,
            t_out=t_out,
            n_heads=n_heads,
            num_layers=dec_layers,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)  # (B, T, H)
        memory = self.memory_norm(self.proj(out))  # (B, T, d)
        return self.decoder(memory)  # (B, T_out)
