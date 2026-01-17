import os
os.environ["TRITON_INTERPRET"] = "1"
import triton
import triton.language as tl
import numpy as np
import torch
from einops import rearrange

@triton.jit
def weight_sum_fwd(
    x_ptr, weight_ptr,
    output_ptr,
    x_ptr_stride_x, x_ptr_stride_y,
    weight_stride_dim,
    output_stride_dim,
    n_rows:tl.constexpr,
    n_cols:tl.constexpr,
    row_tile_size:tl.constexpr,
    d_tile_size:tl.constexpr,
):
    x_ptr_init = tl.program_id(0)
    x_ptr = tl.make_block_ptr(
        x_ptr,
        shape=(n_rows,n_cols),
        strides=(x_ptr_stride_x,x_ptr_stride_y),
        offsets=(x_ptr_init*row_tile_size,0),
        block_shape=(row_tile_size,d_tile_size),
        order=(1,0)
    )
    weight_ptr = tl.make_block_ptr(
        weight_ptr,
        shape=(n_cols,),
        strides=(weight_stride_dim,),
        offsets=(0),
        block_shape=(d_tile_size),
        order=(0,)
    )
    output_ptr = tl.make_block_ptr(
        output_ptr,
        shape=(n_rows,),
        strides=(output_stride_dim,),
        offsets=(x_ptr_init*row_tile_size,),
        block_shape=(row_tile_size),
        order=(0,)
    )
    output = tl.zeros((row_tile_size,),dtype=tl.float32)
    for _ in range(triton.cdiv(n_cols,d_tile_size)):
        x_block = tl.load(x_ptr,boundary_check=(0,1),padding_option="zero")
        weight_block = tl.load(weight_ptr,boundary_check=(0,),padding_option="zero")
        output += tl.sum(x_block*weight_block[None,:],axis=1)
        x_ptr= x_ptr.advance((0,d_tile_size))
        weight_ptr = weight_ptr.advance((d_tile_size,))
    tl.store(output_ptr,output,boundary_check=(0,))


@triton.jit
def weighted_sum_bwd(
    x_ptr,weight_ptr,
    grad_output_ptr,
    grad_x_ptr,grad_weight_ptr,
    x_ptr_stride_x,x_ptr_stride_y,
    weight_ptr_stride,
    grad_output_ptr_stride,
    grad_x_ptr_stride_x,grad_x_ptr_stride_y,
    grad_weight_ptr_stride_x,grad_weight_ptr_stride_y,
    n_rows:tl.constexpr,
    n_cols:tl.constexpr,
    row_tile_size:tl.constexpr,
    d_tile_size:tl.constexpr
):
    row_tile_idx = tl.program_id(0)
    n_row_tiles = tl.num_programs(0)
    grad_output_block_ptr = tl.make_block_ptr(
        grad_output_ptr,
        shape=(n_rows,),
        strides=((grad_output_ptr_stride,)),
        offsets=((row_tile_idx*row_tile_size,)),
        block_shape=((row_tile_size,)),
        order=(0,)
    )
    x_block_ptr = tl.make_block_ptr(
        x_ptr,
        shape=(n_rows,n_cols),
        strides=(x_ptr_stride_x,x_ptr_stride_y),
        offsets=(row_tile_idx*row_tile_size,0),
        block_shape=(row_tile_size,d_tile_size),
        order=(1,0)
    )
    weight_block_ptr = tl.make_block_ptr(
        weight_ptr,
        shape=(n_cols,),
        strides=(weight_ptr_stride,),
        offsets=(0),
        block_shape=(d_tile_size),
        order=(0,)
    )
    grad_x_block_ptr = tl.make_block_ptr(
        grad_x_ptr,
        shape=((n_rows,n_cols)),
        strides=((grad_x_ptr_stride_x,grad_x_ptr_stride_y)),
        offsets=((row_tile_idx*row_tile_size,0)),
        block_shape=((row_tile_size,d_tile_size)),
        order=(1,0)
    )
    grad_weight_block_ptr = tl.make_block_ptr(
        grad_weight_ptr,
        shape=((n_row_tiles,n_cols)),
        strides=((grad_weight_ptr_stride_x,grad_weight_ptr_stride_y)),
        offsets=((row_tile_idx,0)),
        block_shape=((1,d_tile_size,)),
        order=(1,0)
    )

    for _ in range(triton.cdiv(n_cols,d_tile_size,)):
        # row_tile_size
        grad_output = tl.load(grad_output_block_ptr,boundary_check=(0,),padding_option="zero")
        # d_tile_size
        weight = tl.load(weight_block_ptr,boundary_check=(0,),padding_option="zero")
        # row_tile_size,d_tile_size
        grad_x_row = grad_output[:,None]*weight[None,:]
        tl.store(grad_x_block_ptr,grad_x_row,boundary_check=(0,1))
        # row_tile_size,d_tile_size
        row = tl.load(x_block_ptr,boundary_check=(0,1),padding_option="zero")
        # row_tile_size,d_tile_size * row_tile_size, 1 -> 1,d_tile_size
        grad_weight_row = tl.sum(row*grad_output[:,None],axis=0,keep_dims=True)
        tl.store(grad_weight_block_ptr,grad_weight_row,boundary_check=(1,))
        
        x_block_ptr = x_block_ptr.advance((0,d_tile_size))
        weight_block_ptr = weight_block_ptr.advance((d_tile_size,))
        grad_weight_block_ptr = grad_weight_block_ptr.advance((0,d_tile_size))
        grad_x_block_ptr = grad_x_block_ptr.advance((0,d_tile_size))



class WeightedSumFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,weight):
        output_dim,output_dims = x.shape[-1],x.shape[:-1]
        input_shape = x.shape
        x = rearrange(x,"... d -> (...) d")
        ctx.save_for_backward(x,weight)
        assert len(weight.shape) == 1 and weight.shape[0] == output_dim, "Dimension mismatch"
        # 最后一个维度分成16块，每个块大小d_tile_size
        ctx.d_tile_size = triton.next_power_of_2(output_dim) // 16
        # 之前的所有维度分成4块
        ctx.row_tile_size = 4
        ctx.input_shape = input_shape
        y = torch.zeros(output_dims,dtype=torch.float32)
        # 之前的所有维度
        n_rows = y.numel()
        weight_sum_fwd[(triton.cdiv(n_rows,ctx.row_tile_size),)](
            x_ptr=x,weight_ptr=weight,
            output_ptr=y,
            x_ptr_stride_x=x.stride(0),x_ptr_stride_y=x.stride(1),
            weight_stride_dim=weight.stride(0),output_stride_dim=y.stride(0),
            n_rows=n_rows,n_cols=output_dim,
            row_tile_size=ctx.row_tile_size,d_tile_size=ctx.d_tile_size,
        )
        return y.view(input_shape[:-1])
    
    @staticmethod
    def backward(ctx,grad_out):
        x,weight = ctx.saved_tensors
        row_tile_size,d_tile_size = ctx.row_tile_size,ctx.d_tile_size
        n_rows,n_cols = ctx.input_shape
        grad_weight = torch.empty((triton.cdiv(n_rows,row_tile_size),n_cols),device=x.device,dtype=x.dtype)
        grad_x = torch.empty_like(x)
        weighted_sum_bwd[(triton.cdiv(n_rows,row_tile_size),)](
            x_ptr=x,weight_ptr=weight,
            grad_output_ptr=grad_out,
            grad_x_ptr=grad_x,grad_weight_ptr=grad_weight,
            x_ptr_stride_x=x.stride(0),x_ptr_stride_y=x.stride(1),
            weight_ptr_stride=weight.stride(0),
            grad_output_ptr_stride=grad_out.stride(0),
            grad_x_ptr_stride_x=grad_x.stride(0), grad_x_ptr_stride_y=grad_x.stride(1),
            grad_weight_ptr_stride_x=grad_weight.stride(0),grad_weight_ptr_stride_y=grad_weight.stride(1),
            n_rows=n_rows,n_cols=n_cols,
            row_tile_size=row_tile_size,d_tile_size=d_tile_size
        )
        grad_weight = grad_weight.sum(axis=0)
        return grad_x,grad_weight

f_weightsum = WeightedSumFunc.apply
x = torch.randn((16,64),requires_grad=True)
weight = torch.randn((64,),requires_grad=True)
torch_result = x @ weight
torch_result = torch_result.mean(dim=-1)
grad_out = torch.randn_like(torch_result)
torch_result.backward(grad_out)
x_t = x.grad.clone()
weight_t = weight.grad.clone()
x.grad.zero_()
weight.grad.zero_()

custom_result = f_weightsum(x,weight)
custom_result = custom_result.mean(dim=-1)
custom_result.backward(grad_out)
print(torch.allclose(custom_result,torch_result))
# gradcheck 会自动进行微小的扰动来计算数值梯度
# assert torch.autograd.gradcheck(WeightedSumFunc.apply, (x,weight), eps=1e-6, atol=1e-4)
# grad_output = torch.randn_like(out_torch)
# grad = torch.randn_like(torch_result)
# out_torch.backward(grad)
print(torch.allclose(x.grad,x_t))
print(torch.allclose(weight.grad,weight_t))

def test_weighted_sum():
    # --- 参数设置 ---
    M, K = 8, 32  # 保持较小的尺寸方便解释模式运行
    device = 'cpu' # 解释模式下使用 cpu tensor
    dtype = torch.float32

    # --- 准备输入 ---
    # 使用 requires_grad=True 来测试 backward
    x = torch.randn((M, K), device=device, dtype=dtype, requires_grad=True)
    weight = torch.randn((K,), device=device, dtype=dtype, requires_grad=True)

    # --- 1. PyTorch 原生计算 (基准) ---
    # y = sum(x * weight) along last dim
    expected_out = (x * weight).sum(dim=-1)
    
    # 模拟反向传播：假设 loss 是输出的和
    grad_output = torch.randn_like(expected_out)
    expected_out.backward(grad_output)
    
    expected_grad_x = x.grad.clone()
    expected_grad_weight = weight.grad.clone()
    
    # 清除梯度以便下次测试
    x.grad.zero_()
    weight.grad.zero_()

    # --- 2. Triton 计算 ---
    # 调用你封装的 WeightedSumFunc
    actual_out = WeightedSumFunc.apply(x, weight)
    actual_out.backward(grad_output)
    
    actual_grad_x = x.grad
    actual_grad_weight = weight.grad

    # --- 3. 结果对比 ---
    print(f"--- 验证结果 (M={M}, K={K}) ---")
    
    # 前向对比
    fwd_passed = torch.allclose(actual_out, expected_out, atol=1e-5)
    print(f"Forward Passed: {fwd_passed}")
    if not fwd_passed:
        print(f"Max Diff Fwd: {(actual_out - expected_out).abs().max()}")

    # 反向对比 Grad_X
    grad_x_passed = torch.allclose(actual_grad_x, expected_grad_x, atol=1e-5)
    print(f"Backward Grad_X Passed: {grad_x_passed}")
    if not grad_x_passed:
        print(f"Max Diff Grad_X: {(actual_grad_x - expected_grad_x).abs().max()}")

    # 反向对比 Grad_Weight
    grad_w_passed = torch.allclose(actual_grad_weight, expected_grad_weight, atol=1e-5)
    print(f"Backward Grad_Weight Passed: {grad_w_passed}")
    if not grad_w_passed:
        print(f"Max Diff Grad_Weight: {(actual_grad_weight - expected_grad_weight).abs().max()}")

    # --- 4. 严谨的 Gradcheck (可选) ---
    # 注意：gradcheck 在解释模式下会非常慢，因为它要反复运行多次
    print("\nRunning torch.autograd.gradcheck...")
    # 转换成 float64 提高数值稳定性
    test_inputs = (x.to(torch.float64).detach().requires_grad_(True), 
                   weight.to(torch.float64).detach().requires_grad_(True))
    
    try:
        is_valid = torch.autograd.gradcheck(WeightedSumFunc.apply, test_inputs, eps=1e-4, atol=1e-3)
        print(f"Gradcheck Passed: {is_valid}")
    except Exception as e:
        print(f"Gradcheck Failed: {e}")

# if __name__ == "__main__":
#     test_weighted_sum()