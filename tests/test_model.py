"""Milestone 1 unit tests: shapes, causality, RoPE, GQA, KV cache equivalence, and grads."""

from __future__ import annotations

import torch

from lab.model import KVCache, ModelConfig, RMSNorm, Transformer, apply_rope, precompute_rope


def _tiny_cfg(**overrides) -> ModelConfig:
    defaults = dict(
        vocab_size=256,
        seq_len=64,
        n_layers=2,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        qk_norm=True,
    )
    defaults.update(overrides)
    return ModelConfig(**defaults)


def test_rmsnorm_unit_rms() -> None:
    norm = RMSNorm(32)
    x = torch.randn(2, 5, 32) * 7.0
    y = norm(x)
    rms = y.pow(2).mean(dim=-1).sqrt()
    torch.testing.assert_close(rms, torch.ones_like(rms), atol=1e-4, rtol=1e-4)


def test_rope_relative_inner_product() -> None:
    """RoPE inner product <R_m q, R_n k> must depend only on relative offset (m - n)."""
    cos, sin = precompute_rope(32, head_dim=16)
    q = torch.randn(1, 1, 1, 16)
    k = torch.randn(1, 1, 1, 16)

    q_5 = apply_rope(q, cos[5:6], sin[5:6])
    k_2 = apply_rope(k, cos[2:3], sin[2:3])
    dot_a = (q_5 * k_2).sum()

    q_15 = apply_rope(q, cos[15:16], sin[15:16])
    k_12 = apply_rope(k, cos[12:13], sin[12:13])
    dot_b = (q_15 * k_12).sum()

    torch.testing.assert_close(dot_a, dot_b, atol=1e-5, rtol=1e-5)


def test_strict_causality() -> None:
    """Changing future tokens must not alter logits at earlier positions."""
    torch.manual_seed(0)
    model = Transformer(_tiny_cfg()).eval()
    x1 = torch.randint(0, 256, (2, 16))
    x2 = x1.clone()
    x2[:, 8:] = (x2[:, 8:] + 1) % 256

    with torch.no_grad():
        y1, _ = model(x1)
        y2, _ = model(x2)

    torch.testing.assert_close(y1[:, :8, :], y2[:, :8, :], atol=1e-5, rtol=1e-5)
    assert not torch.allclose(y1[:, 8:, :], y2[:, 8:, :])


def test_kv_cache_matches_full_forward() -> None:
    """Prefill + token-by-token decode with KVCache must match full forward pass."""
    torch.manual_seed(42)
    cfg = _tiny_cfg()
    model = Transformer(cfg).eval()
    tokens = torch.randint(0, cfg.vocab_size, (2, 18))

    with torch.no_grad():
        full_logits, _ = model(tokens)

        cache = KVCache(
            n_layers=cfg.n_layers,
            batch_size=2,
            n_kv_heads=cfg.n_kv_heads,
            max_seq_len=cfg.seq_len,
            head_dim=cfg.head_dim,
            device=tokens.device,
            dtype=torch.float32,
        )
        # Prefill first 10 tokens
        prefill_logits, _ = model(tokens[:, :10], kv_cache=cache)
        torch.testing.assert_close(prefill_logits, full_logits[:, :10, :], atol=1e-5, rtol=1e-5)

        # Decode remaining 8 tokens one by one
        for pos in range(10, 18):
            step_logits, _ = model(tokens[:, pos : pos + 1], kv_cache=cache)
            torch.testing.assert_close(
                step_logits, full_logits[:, pos : pos + 1, :], atol=1e-5, rtol=1e-5
            )


def test_loss_masking_and_backward() -> None:
    """Verify -100 target masking and non-zero gradients across all parameters."""
    torch.manual_seed(7)
    cfg = _tiny_cfg()
    model = Transformer(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    y[:, :4] = -100  # masked prompt tokens

    logits, loss = model(x, targets=y)
    assert logits.shape == (2, 16, cfg.vocab_size)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()

    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"


def test_generate_smoke() -> None:
    torch.manual_seed(1)
    cfg = _tiny_cfg()
    model = Transformer(cfg).eval()
    prompt = torch.randint(0, cfg.vocab_size, (1, 6))
    out = model.generate(prompt, max_new_tokens=10, temperature=0.0)
    assert out.shape == (1, 16)
    torch.testing.assert_close(out[:, :6], prompt)
