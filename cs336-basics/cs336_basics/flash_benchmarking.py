import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
import triton
import triton.language as tl
import triton.testing as testing
from cs336_basics.flash_attention_2forward import FlashAttenion2,FlashAttenion2_triton, flash_fwd_kernel

import torch
torch.set_default_device('cpu')
# 测试函数
def bench_matmul():
    device = "cpu"
    dtype = torch.float32
    Q = torch.randn((4,128,64), device=device, dtype=torch.float32)
    K = torch.randn((4,128,64), device=device, dtype=torch.float32)
    V = torch.randn((4,128,64), device=device, dtype=torch.float32)
    is_causal = True

    def _fwd_torch():
        FlashAttenion2().apply(Q,K,V,False)
    ms = testing.do_bench(_fwd_torch, rep=200, return_mode="median")
    # def _fwd_triton():
    #     FlashAttenion2_triton.apply(Q,K,V,False)
    print(f"fwd torch: {ms:.3f} ms, {tflops:.2f} TFLOP/s")

if __name__ == "__main__":
    bench_matmul()