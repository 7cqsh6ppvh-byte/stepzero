"""Measure your local GPU's real BF16/FP16 GEMM peak TFLOPS for accurate MFU math."""

from __future__ import annotations

import time
import torch


def main() -> None:
    print(f"PyTorch: {torch.__version__}")
    if torch.cuda.is_available():
        device = torch.device("cuda")
        use_bf16 = torch.cuda.is_bf16_supported()
        dtype = torch.bfloat16 if use_bf16 else torch.float16
        dtype_name = "BF16" if use_bf16 else "FP16"
        name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"Device:  {name} | CUDA {torch.version.cuda} | Cap {cap} | VRAM {vram_gb:.1f} GB")
        n = 8192 if vram_gb >= 12 else 4096
        a = torch.randn(n, n, device=device, dtype=dtype)
        b = torch.randn(n, n, device=device, dtype=dtype)
        fn = torch.compile(lambda x, y: x @ y)
        for _ in range(5):
            fn(a, b)
        torch.cuda.synchronize()
        iters = 50
        t0 = time.perf_counter()
        for _ in range(iters):
            fn(a, b)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / iters
        tflops = (2 * n**3) / dt / 1e12
        preset = "medium" if vram_gb >= 40 else ("small" if vram_gb >= 20 else "tiny")
        print(f"Peak compiled {dtype_name} GEMM ({n}x{n}): {tflops:.1f} TFLOPS")
        print(f"Recommended flags: --preset {preset} --peak-tflops {tflops:.1f}")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        dtype = torch.float16
        n = 4096
        a = torch.randn(n, n, device=device, dtype=dtype)
        b = torch.randn(n, n, device=device, dtype=dtype)
        for _ in range(5):
            _ = a @ b
        torch.mps.synchronize()
        iters = 30
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = a @ b
        torch.mps.synchronize()
        dt = (time.perf_counter() - t0) / iters
        tflops = (2 * n**3) / dt / 1e12
        print("Device:  Apple Silicon (MPS)")
        print(f"Peak FP16 GEMM ({n}x{n}): {tflops:.1f} TFLOPS")
        print(f"Recommended flags: --preset tiny --peak-tflops {tflops:.1f}")
    else:
        print("Device:  CPU only (no CUDA or Apple MPS detected)")
        print("Recommended flags: --preset tiny --steps 50 --no-compile")


if __name__ == "__main__":
    main()
