"""Transolver: Transformer with physics attention (Wu et al., ICML 2024, arXiv 2402.02366).

Clean-room implementation from the paper; plain PyTorch.
"""

import torch
from torch import nn


class PhysicsAttention(nn.Module):
    """Attention among learned slice tokens, de-sliced back to the points."""

    def __init__(self, dim: int, heads: int = 8, dim_head: int = 64, slice_num: int = 32):
        super().__init__()
        inner = heads * dim_head
        self.heads, self.dim_head, self.slice_num = heads, dim_head, slice_num
        self.temperature = nn.Parameter(torch.full((1, heads, 1, 1), 0.5))
        self.in_x = nn.Linear(dim, inner)  # slice-weight branch
        self.in_f = nn.Linear(dim, inner)  # feature branch
        self.to_slice = nn.Linear(dim_head, slice_num)
        self.qkv = nn.Linear(dim_head, 3 * dim_head, bias=False)
        self.out = nn.Linear(inner, dim)

    def _split(self, t: torch.Tensor) -> torch.Tensor:
        b, n, _ = t.shape
        return t.view(b, n, self.heads, self.dim_head).transpose(1, 2)  # (B,H,N,C)

    def slice_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Soft assignment of points to slices, (B,H,N,G); sums to 1 over G."""
        logits = self.to_slice(self._split(self.in_x(x)))
        return torch.softmax(logits / self.temperature.clamp_min(1e-2), dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        w = self.slice_weights(x)  # (B,H,N,G)
        f = self._split(self.in_f(x))  # (B,H,N,C)
        norm = w.sum(dim=2).unsqueeze(-1) + 1e-5  # (B,H,G,1)
        tokens = torch.einsum("bhng,bhnc->bhgc", w, f) / norm
        q, k, v = self.qkv(tokens).chunk(3, dim=-1)
        tokens = nn.functional.scaled_dot_product_attention(q, k, v)
        y = torch.einsum("bhgc,bhng->bhnc", tokens, w)  # de-slice
        return self.out(y.transpose(1, 2).reshape(b, n, -1))


class TransolverBlock(nn.Module):
    def __init__(self, dim: int, heads: int, slice_num: int, mlp_ratio: float = 1.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = PhysicsAttention(dim, heads, dim // heads, slice_num)
        self.ln2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class Transolver(nn.Module):
    def __init__(
        self,
        in_dim: int = 7,
        out_dim: int = 4,
        n_layers: int = 8,
        n_hidden: int = 256,
        n_heads: int = 8,
        slice_num: int = 32,
        mlp_ratio: float = 1.0,
    ):
        super().__init__()
        self.pre = nn.Sequential(
            nn.Linear(in_dim, 2 * n_hidden), nn.GELU(), nn.Linear(2 * n_hidden, n_hidden)
        )
        self.blocks = nn.ModuleList(
            TransolverBlock(n_hidden, n_heads, slice_num, mlp_ratio) for _ in range(n_layers)
        )
        self.ln = nn.LayerNorm(n_hidden)
        self.head = nn.Linear(n_hidden, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pre(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.ln(h))


def param_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
