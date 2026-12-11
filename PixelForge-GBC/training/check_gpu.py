"""Check that the training stack works on this GPU: ROCm torch, bf16, bitsandbytes 4-bit, LoRA backward.

    python training/check_gpu.py            # everything
    python training/check_gpu.py --bnb-only # just the 4-bit test (used by setup_rocm.sh)
"""
from __future__ import annotations

import sys


def main() -> int:
    import torch

    bnb_only = "--bnb-only" in sys.argv
    if not torch.cuda.is_available():
        print("FAIL torch cannot see a GPU (torch", torch.__version__, "HIP", getattr(torch.version, "hip", None), ")")
        return 1
    dev = torch.device("cuda:0")
    ok = True
    if not bnb_only:
        props = torch.cuda.get_device_properties(0)
        print(f"GPU   {props.name}  {props.total_memory / 2**30:.1f} GiB  arch {getattr(props, 'gcnArchName', '?')}")
        print(f"torch {torch.__version__}  HIP {torch.version.hip}")
        bf16 = torch.cuda.is_bf16_supported()
        print(f"bf16  {'supported' if bf16 else 'not reported; training will use fp16'}")
        a = torch.randn(1024, 1024, device=dev, dtype=torch.bfloat16 if bf16 else torch.float16)
        torch.cuda.synchronize()
        print("matmul", "OK" if torch.isfinite(a @ a).all() else "FAIL")
    try:
        import bitsandbytes as bnb
        layer = bnb.nn.Linear4bit(256, 256, bias=False, compute_dtype=torch.float16, quant_type="nf4").to(dev)
        x = torch.randn(4, 256, device=dev, dtype=torch.float16, requires_grad=True)
        y = layer(x)
        y.float().sum().backward()
        torch.cuda.synchronize()
        good = bool(torch.isfinite(y).all() and x.grad is not None and torch.isfinite(x.grad).all())
        print(f"bitsandbytes {bnb.__version__} 4-bit NF4 forward/backward:", "OK" if good else "FAIL (non-finite)")
        ok &= good
    except Exception as e:  # a missing kernel for this arch shows up here
        print("bitsandbytes 4-bit: FAIL", type(e).__name__, str(e)[:500])
        ok = False
    if not bnb_only:
        try:
            import peft, transformers
            from transformers import Qwen3_5ForCausalLM  # noqa: F401  (import check only)
            print(f"transformers {transformers.__version__} (Qwen3.5 OK), peft {peft.__version__}")
        except Exception as e:
            print("transformers/peft: FAIL", e)
            ok = False
        try:
            import fla  # noqa: F401
            print("flash-linear-attention: installed (fast Gated DeltaNet kernels)")
        except Exception:
            print("flash-linear-attention: not installed (fine: transformers uses its slower PyTorch path)")
    print("ALL OK" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
