"""通用 Query Decoder Head.

设计思想 (Perceiver-like / TFT-like):
- 用一段可学习的 "查询位置嵌入" (learnable query embedding) 长度为 T_out
- 这组 query 通过 cross-attention 从 encoder 输出 (memory) 获取信息
- query 之间也有 self-attention, 输出具有序列性 (相比直接 MLP 回归 T_out 维向量)
- 训练时一次性输出 T_out 步, 不需要 autoregressive, 速度快

这种结构相比"取最后 token + Linear(d→T_out)"的优势:
- 输出步之间通过 decoder self-attention 互相约束, 序列更平滑
- 每个输出步可独立 attend 到 input 的不同时间步, 减少 bottleneck
- 比 autoregressive 训练快, 没有 inference 时的 error accumulation
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .transformer import PositionalEncoding


class QueryDecoderHead(nn.Module):
    def __init__(
        self,
        d_model: int,
        t_out: int,
        n_heads: int = 4,
        num_layers: int = 2,
        ffn_mult: int = 4,
        dropout: float = 0.1,
        use_pos_enc: bool = True,
    ):
        super().__init__()
        self.query_embed = nn.Parameter(torch.randn(t_out, d_model) * 0.02)
        self.use_pos_enc = use_pos_enc
        if use_pos_enc:
            self.pos_enc = PositionalEncoding(d_model, max_len=max(1024, t_out * 2))
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * ffn_mult,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, memory: torch.Tensor) -> torch.Tensor:
        # memory: (B, T_in, d_model)
        B = memory.size(0)
        q = self.query_embed.unsqueeze(0).expand(B, -1, -1)  # (B, T_out, d)
        if self.use_pos_enc:
            q = self.pos_enc(q)
        dec = self.decoder(q, memory)  # (B, T_out, d)
        dec = self.norm(dec)
        out = self.head(dec).squeeze(-1)  # (B, T_out)
        return out
