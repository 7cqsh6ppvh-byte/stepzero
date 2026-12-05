# StepZero Lab Notebook

Log every experiment in 5 lines: **hypothesis → config delta → curves / MFU / VRAM → what surprised you**.

## Hardware Baseline
Run `python scripts/bench_gpu.py` and record your machine here so every MFU number has an accurate denominator:

- **GPU:** *(run `python scripts/bench_gpu.py` to fill in — e.g. RTX 5090 32 GB, RTX 4090 24 GB, Apple M3 Max)*
- **Peak Compiled BF16 GEMM:** *(e.g. `230.9 TFLOPS` on RTX 5090)*

## Milestone 1 — Scratch Modern Dense LLM
- [ ] **Baseline (`m1-adamw`):** RMSNorm + QK-Norm + RoPE + SwiGLU + GQA + AdamW + WSD on FineWeb-Edu
- [ ] **Ablation 1 (`AdamW → Muon`):** `--optim muon`, same steps and seed — compare val loss and convergence speed
- [ ] **Ablation 2 (`QK-Norm off`):** `--no-qk-norm --lr 2e-3` — intentionally observe grad-norm / loss spikes
- [ ] **Ablation 3 (`MHA vs GQA`):** `--n-kv-heads` equal to `n_heads` vs `4` — compare VRAM & throughput
- [ ] **Ablation 4 (Longer run):** 1,500–3,000 steps — watch coherent English emerge in **Rollouts**
