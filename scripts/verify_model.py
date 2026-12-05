"""Quick hardware and architecture sanity check for StepZero Lesson 01."""

from __future__ import annotations

import argparse
import math

import torch

from lab.model import ModelConfig, Transformer
from scripts.train_m1 import PRESETS, pick_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify ModelConfig parameter count and step-0 loss")
    parser.add_argument("--preset", type=str, default="small", choices=list(PRESETS.keys()))
    args = parser.parse_args()

    p = PRESETS[args.preset]
    cfg = ModelConfig(
        seq_len=p["seq_len"],
        n_layers=p["n_layers"],
        d_model=p["d_model"],
        n_heads=p["n_heads"],
        n_kv_heads=p["n_kv_heads"],
        d_ff=p["d_ff"],
    )
    device = pick_device()
    torch.manual_seed(42)
    model = Transformer(cfg).to(device)

    emb_params = model.tok_emb.weight.numel() * (1 if cfg.tie_embeddings else 2)
    attn_params = sum(
        param.numel() for b in model.blocks for param in b.attn.parameters()
    )
    mlp_params = sum(
        param.numel() for b in model.blocks for param in b.mlp.parameters()
    )
    total = model.num_params()

    x = torch.randint(0, cfg.vocab_size, (2, 128), device=device)
    y = torch.randint(0, cfg.vocab_size, (2, 128), device=device)
    with torch.no_grad():
        logits, loss = model(x, targets=y)

    device_label = (
        torch.cuda.get_device_name(0)
        if device.type == "cuda"
        else ("Apple Silicon (MPS)" if device.type == "mps" else "CPU")
    )
    expected = math.log(cfg.vocab_size)
    print(f"Device:   {device_label} ({device.type})")
    print(f"Preset:   {args.preset} ({cfg.n_layers}L, d_model={cfg.d_model}, {cfg.n_heads}Q/{cfg.n_kv_heads}KV, d_ff={cfg.d_ff})")
    print(
        f"Params:   {total / 1e6:.2f}M total "
        f"(emb {emb_params / 1e6:.2f}M · attn {attn_params / 1e6:.2f}M · mlp {mlp_params / 1e6:.2f}M)"
    )
    print(f"Logits:   {tuple(logits.shape)}")
    print(f"Step-0:   expected ln({cfg.vocab_size}) = {expected:.3f} | actual = {loss.item():.3f}")


if __name__ == "__main__":
    main()
