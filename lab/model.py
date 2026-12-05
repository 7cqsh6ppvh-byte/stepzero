"""Milestone 1: Modern dense Transformer decoder from scratch in PyTorch.

Architecture:
  - Pre-norm residual stream with RMSNorm
  - Rotary Positional Embeddings (RoPE)
  - Grouped-Query Attention (GQA) with optional QK-Norm & Flash SDPA
  - SwiGLU feed-forward network
  - Explicit KV cache supporting prefill + autoregressive decode
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 50304  # GPT-2 50257 padded to multiple of 64 for tensor cores
    seq_len: int = 1024
    n_layers: int = 12
    d_model: int = 768
    n_heads: int = 12
    n_kv_heads: int = 4  # GQA 3:1 ratio (set equal to n_heads for MHA)
    d_ff: int = 2048  # ~8/3 * d_model rounded to multiple of 64 for SwiGLU
    rope_theta: float = 10_000.0
    norm_eps: float = 1e-6
    qk_norm: bool = True
    tie_embeddings: bool = True

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads

    def __post_init__(self) -> None:
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"
        assert self.n_heads % self.n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"
        assert self.head_dim % 2 == 0, "head_dim must be even for RoPE"


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Upcast to fp32 for variance stability, then cast back
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


def precompute_rope(
    seq_len: int,
    head_dim: int,
    theta: float = 10_000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cos, sin caches of shape (seq_len, head_dim // 2) in fp32."""
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    pos = torch.arange(seq_len, device=device).float()
    angles = torch.outer(pos, freqs)  # (T, D/2)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embeddings to x of shape (B, H, T, D)."""
    x1, x2 = x[..., 0::2], x[..., 1::2]  # (B, H, T, D/2)
    cos = cos[None, None, :, :].to(x.dtype)  # (1, 1, T, D/2)
    sin = sin[None, None, :, :].to(x.dtype)
    out_even = x1 * cos - x2 * sin
    out_odd = x1 * sin + x2 * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class KVCache:
    """Pre-allocated static KV cache per layer: (B, n_kv_heads, max_seq_len, head_dim)."""

    def __init__(
        self,
        n_layers: int,
        batch_size: int,
        n_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        shape = (n_layers, batch_size, n_kv_heads, max_seq_len, head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.pos = 0
        self.max_seq_len = max_seq_len

    def update(
        self,
        layer_idx: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t = k_new.size(2)
        end = self.pos + t
        assert end <= self.max_seq_len, f"KV cache overflow: {end} > {self.max_seq_len}"
        self.k[layer_idx, :, :, self.pos : end, :] = k_new
        self.v[layer_idx, :, :, self.pos : end, :] = v_new
        return self.k[layer_idx, :, :, :end, :], self.v[layer_idx, :, :, :end, :]

    def advance(self, n_tokens: int) -> None:
        self.pos += n_tokens


class GroupedQueryAttention(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.n_heads // cfg.n_kv_heads

        self.wq = nn.Linear(cfg.d_model, cfg.n_heads * cfg.head_dim, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.d_model, bias=False)

        self.q_norm = RMSNorm(cfg.head_dim, cfg.norm_eps) if cfg.qk_norm else None
        self.k_norm = RMSNorm(cfg.head_dim, cfg.norm_eps) if cfg.qk_norm else None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        b, t, _ = x.shape

        q = self.wq(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, T, D)
        k = self.wk(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)  # (B, Hkv, T, D)
        v = self.wv(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if kv_cache is not None:
            k, v = kv_cache.update(self.layer_idx, k, v)

        # Flash SDPA with native GQA (enable_gqa avoids materializing repeated KV copies)
        is_causal = kv_cache is None or (t > 1 and kv_cache.pos == 0)
        if kv_cache is not None and t > 1 and kv_cache.pos > 0:
            total_k = k.size(2)
            q_pos = torch.arange(kv_cache.pos, kv_cache.pos + t, device=x.device)[:, None]
            k_pos = torch.arange(total_k, device=x.device)[None, :]
            attn_mask = k_pos <= q_pos
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, enable_gqa=(self.n_rep > 1)
            )
        else:
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=is_causal, enable_gqa=(self.n_rep > 1)
            )

        y = y.transpose(1, 2).contiguous().view(b, t, self.n_heads * self.head_dim)
        return self.wo(y)


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = GroupedQueryAttention(cfg, layer_idx)
        self.norm2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mlp = SwiGLU(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin, kv_cache)
        x = x + self.mlp(self.norm2(x))
        return x


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(cfg, i) for i in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope(cfg.seq_len, cfg.head_dim, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # Scale residual projections by 1/sqrt(2*n_layers) for clean initial variance
        resid_std = 0.02 / math.sqrt(2 * cfg.n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.wo.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.mlp.w_down.weight, mean=0.0, std=resid_std)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding: bool = False) -> int:
        # Deduplicate tied weights via data_ptr
        seen: set[int] = set()
        total = 0
        for name, p in self.named_parameters():
            if non_embedding and "tok_emb" in name:
                continue
            ptr = p.data_ptr()
            if ptr not in seen:
                seen.add(ptr)
                total += p.numel()
        return total

    def flops_per_token(self, seq_len: int | None = None) -> float:
        """Exact training FLOPs/token: 6 * N_non_emb + 12 * L * H * D * T (PaLM/Chinchilla)."""
        t = seq_len or self.cfg.seq_len
        n = self.num_params(non_embedding=True)
        return 6.0 * n + 12.0 * self.cfg.n_layers * self.cfg.n_heads * self.cfg.head_dim * t

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, t = idx.shape
        pos_offset = kv_cache.pos if kv_cache is not None else 0
        assert pos_offset + t <= self.cfg.seq_len, (
            f"Sequence length {pos_offset + t} exceeds model max {self.cfg.seq_len}"
        )

        cos = self.rope_cos[pos_offset : pos_offset + t]
        sin = self.rope_sin[pos_offset : pos_offset + t]

        x = self.tok_emb(idx)  # (B, T, D)
        for block in self.blocks:
            x = block(x, cos, sin, kv_cache)

        if kv_cache is not None:
            kv_cache.advance(t)

        x = self.norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,
            )
        return logits, loss

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 0.8,
        top_p: float = 0.9,
    ) -> torch.Tensor:
        """Autoregressive decoding using our pre-allocated static KVCache."""
        self.eval()
        b, t = prompt_ids.shape
        max_len = min(self.cfg.seq_len, t + max_new_tokens)
        cache = KVCache(
            n_layers=self.cfg.n_layers,
            batch_size=b,
            n_kv_heads=self.cfg.n_kv_heads,
            max_seq_len=max_len,
            head_dim=self.cfg.head_dim,
            device=prompt_ids.device,
            dtype=self.tok_emb.weight.dtype,
        )

        logits, _ = self(prompt_ids, kv_cache=cache)
        out = [prompt_ids]

        for _ in range(max_len - t):
            next_logits = logits[:, -1, :].float()
            if temperature <= 0.0:
                next_id = next_logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(next_logits / temperature, dim=-1)
                if 0.0 < top_p < 1.0:
                    sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                    cum_probs = torch.cumsum(sorted_probs, dim=-1)
                    mask = (cum_probs - sorted_probs) > top_p
                    sorted_probs = sorted_probs.masked_fill(mask, 0.0)
                    sorted_probs /= sorted_probs.sum(dim=-1, keepdim=True)
                    sampled = torch.multinomial(sorted_probs, num_samples=1)
                    next_id = sorted_idx.gather(-1, sampled)
                else:
                    next_id = torch.multinomial(probs, num_samples=1)
            out.append(next_id)
            if cache.pos >= max_len:
                break
            logits, _ = self(next_id, kv_cache=cache)

        return torch.cat(out, dim=1)
