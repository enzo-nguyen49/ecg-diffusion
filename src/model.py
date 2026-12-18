"""U-Net 1D conditionnel qui prédit le bruit : eps_theta(x_t, t, y).

C'est la version 1D du U-Net utilisé par Ho et al. (2020) pour les images :
    - des blocs résiduels avec GroupNorm + SiLU ;
    - l'instant t encodé en sinusoïdes (comme les positions d'un Transformer), puis passé dans un MLP ;
    - la classe y apprise par un embedding ; l'indice `num_classes` est réservé au « token nul »
      (pas de condition), nécessaire au guidage classifier-free (Ho & Salimans, 2022) ;
    - t et y modulent chaque bloc (scale/shift, à la FiLM) ;
    - une self-attention à la résolution la plus basse, pour relier des parties éloignées du battement
      (ex. complexe QRS et onde T).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _groups(ch: int) -> int:
    for g in (8, 4, 2, 1):
        if ch % g == 0:
            return g
    return 1


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / (half - 1))
        args = t.float()[:, None] * freqs[None]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, emb_dim: int, dropout: float):
        super().__init__()
        self.norm1 = nn.GroupNorm(_groups(in_ch), in_ch)
        self.conv1 = nn.Conv1d(in_ch, out_ch, 3, padding=1)
        self.emb = nn.Linear(emb_dim, 2 * out_ch)  # scale et shift
        self.norm2 = nn.GroupNorm(_groups(out_ch), out_ch)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_ch, out_ch, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)  # le bloc démarre proche de l'identité
        nn.init.zeros_(self.conv2.bias)
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.emb(F.silu(emb))[:, :, None].chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift
        h = self.conv2(self.drop(F.silu(h)))
        return h + self.skip(x)


class SelfAttention1D(nn.Module):
    def __init__(self, ch: int, heads: int = 4):
        super().__init__()
        self.norm = nn.GroupNorm(_groups(ch), ch)
        self.attn = nn.MultiheadAttention(ch, heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x).transpose(1, 2)  # (B, L, C)
        h, _ = self.attn(h, h, h, need_weights=False)
        return x + h.transpose(1, 2)


class UNet1D(nn.Module):
    def __init__(self, in_channels: int = 1, base_channels: int = 64, channel_mults=(1, 2, 4),
                 num_res_blocks: int = 2, num_classes: int = 5, attention: bool = True,
                 dropout: float = 0.1):
        super().__init__()
        self.num_classes = num_classes
        emb_dim = base_channels * 4
        self.time_emb = nn.Sequential(
            SinusoidalTimeEmbedding(base_channels),
            nn.Linear(base_channels, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim),
        )
        self.class_emb = nn.Embedding(num_classes + 1, emb_dim)  # +1 : token « pas de classe »
        self.in_conv = nn.Conv1d(in_channels, base_channels, 3, padding=1)

        chs = [base_channels * m for m in channel_mults]
        self.down = nn.ModuleList()
        self.downsample = nn.ModuleList()
        skip_chs = []
        ch = base_channels
        for i, out_ch in enumerate(chs):
            blocks = nn.ModuleList()
            for _ in range(num_res_blocks):
                blocks.append(ResBlock(ch, out_ch, emb_dim, dropout))
                ch = out_ch
            self.down.append(blocks)
            skip_chs.append(ch)
            last = i == len(chs) - 1
            self.downsample.append(nn.Identity() if last else nn.Conv1d(ch, ch, 4, stride=2, padding=1))

        self.mid1 = ResBlock(ch, ch, emb_dim, dropout)
        self.mid_attn = SelfAttention1D(ch) if attention else nn.Identity()
        self.mid2 = ResBlock(ch, ch, emb_dim, dropout)

        self.up = nn.ModuleList()
        self.upsample = nn.ModuleList()
        for i, out_ch in reversed(list(enumerate(chs))):
            blocks = nn.ModuleList()
            for j in range(num_res_blocks):
                in_ch = ch + skip_chs[i] if j == 0 else ch
                blocks.append(ResBlock(in_ch, out_ch, emb_dim, dropout))
                ch = out_ch
            self.up.append(blocks)
            first = i == 0
            self.upsample.append(nn.Identity() if first else nn.ConvTranspose1d(ch, ch, 4, stride=2, padding=1))

        self.out = nn.Sequential(nn.GroupNorm(_groups(ch), ch), nn.SiLU(), nn.Conv1d(ch, in_channels, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        emb = self.time_emb(t) + self.class_emb(y)
        h = self.in_conv(x)
        skips = []
        for blocks, down in zip(self.down, self.downsample):
            for blk in blocks:
                h = blk(h, emb)
            skips.append(h)
            h = down(h)
        h = self.mid2(self.mid_attn(self.mid1(h, emb)), emb)
        for blocks, up in zip(self.up, self.upsample):
            h = torch.cat([h, skips.pop()], dim=1)
            for blk in blocks:
                h = blk(h, emb)
            h = up(h)
        return self.out(h)


def build_model(cfg: dict, num_classes: int) -> UNet1D:
    m = cfg["model"]
    return UNet1D(
        in_channels=1,
        base_channels=m["base_channels"],
        channel_mults=tuple(m["channel_mults"]),
        num_res_blocks=m["num_res_blocks"],
        num_classes=num_classes,
        attention=m.get("attention", True),
        dropout=m.get("dropout", 0.1),
    )
