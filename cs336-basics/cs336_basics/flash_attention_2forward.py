import os
os.environ["TRITON_INTERPRET"] = "1"
import triton
import triton.language as tl
import numpy as np
import torch
import math
from einops import rearrange

@triton.jit
def flash_fwd_kernel(
    Q_ptr,K_ptr,V_ptr,O_ptr,L_ptr,
    stride_qb,stride_qq,stride_qd,
    stride_kb,stride_kq,stride_kd,
    stride_vb,stride_vq,stride_vd,
    stride_ob,stride_oq,stride_od,
    stride_lb,stride_lq,
    N_QUERIES,N_KEYS,
    scale,
    D:tl.constexpr,
    Q_TILE_SIZE:tl.constexpr,
    K_TILE_SIZE:tl.constexpr,
):
    # T_q, batch_size
    query_tile_index = tl.program_id(0)
    batch_index = tl.program_id(1)
    query = tl.make_block_ptr(
        # 定位到Batch
        Q_ptr + batch_index * stride_qb,
        # 每个Batch所有维度的stride
        strides=(stride_qq,stride_qd),
        # 定位到batch T_q维度
        offsets=(query_tile_index*Q_TILE_SIZE,0),
        # 总大小是N_q D
        shape=(N_QUERIES,D),
        # 块大小是N_q//T_q, D
        block_shape=(Q_TILE_SIZE,D),
        # 不移动，所以order无所谓
        order=(1,0)
    )
    key = tl.make_block_ptr(
        # 定位到Batch
        K_ptr + batch_index * stride_kb,
        # 每个Batch所有维度的stride，已经转置过
        strides=(stride_kd,stride_kq),
        # 与的每个维度都计算，所以从0开始
        offsets=(0,0),
        # 总大小是D N_k
        shape=(D,N_KEYS),
        # 大小为D，K_TILE_SIZE
        block_shape=(D,K_TILE_SIZE),
        # 先访问第一维，再访问第0维
        order=(1,0),
    )
    value = tl.make_block_ptr(
        # 定位到Batch
        V_ptr + batch_index * stride_kb,
        # 每个Batch所有维度的stride，未转置
        strides=(stride_vq,stride_vd),
        # 与的每个维度都计算，所以从0开始
        offsets=(0,0),
        # 总大小事N_k D
        shape=(N_KEYS,D),
        # 大小为K_TILE_SIZE D
        block_shape=(K_TILE_SIZE,D),
        #先方位第0维度，再访问第1维
        order=(0,1),
    )
    output = tl.make_block_ptr(
        # 定位到Batch
        O_ptr + batch_index * stride_qb,
        # 每个Batch所有维度的stride
        strides=(stride_oq,stride_od),
        # 总大小为N_q D
        shape=(N_QUERIES,D),
        # 定位到batch T_q维度
        offsets=(query_tile_index*Q_TILE_SIZE,0),
        # 大小为Q_TILE_SIZE D
        block_shape=(Q_TILE_SIZE,D),
        # 从第0维开始访问
        order=(0,1),
    )
    l = tl.make_block_ptr(
        # 定位到Batch
        L_ptr + batch_index * stride_lb,
        # 每个Batch所有维度的stride
        strides=(stride_lq,),
        # 总大小为N_q 
        shape=(N_QUERIES,),
        # 定位到Batch T_q维度
        offsets=(query_tile_index*Q_TILE_SIZE,),
        # 大小为Q_TILE_SIZE
        block_shape=(Q_TILE_SIZE,),
        # 只有这一个维度
        order=(0,)
    )

    # Q_TILE_SIZE,D
    Q_i = tl.load(query,boundary_check=(0,1),padding_option="zero")
    O_i = tl.zeros((Q_TILE_SIZE,D),dtype=tl.float32)

    l_i = tl.load(l,boundary_check=(0,),padding_option="zero")
    m_i = tl.full((Q_TILE_SIZE,),-float("inf"),dtype=tl.float32)

    for j in range(triton.cdiv(N_KEYS,K_TILE_SIZE)):
        # D, K_TILE_SIZE
        K_j = tl.load(key,boundary_check=(0,1),padding_option="zero")
        # K_TILE_SIZE, D
        V_j = tl.load(value,boundary_check=(0,1),padding_option="zero")
        # Q_TILE_SIZE, K_TILE_SIZE
        S_i_j = tl.dot(Q_i, K_j) / scale
        # Q_TILE_SIZE
        S_i_max = tl.max(S_i_j,axis=-1)
        # Q_TILE_SIZE
        m_i_new = tl.maximum(m_i,S_i_max)
        #  Q_TILE_SIZE, K_TILE_SIZE
        P_i_j = tl.exp(S_i_j - m_i_new[:,None])
        # Q_TILE_SIZE
        exp_m = tl.exp(m_i-m_i_new)
        # Q_TILE_SIZE
        l_i = exp_m * l_i + tl.sum(P_i_j,axis=-1)
        # Q_TILE_SIZE, D + Q_TILE_SIZE, D
        O_i = exp_m[:,None] * O_i + tl.dot(P_i_j, V_j)
        m_i = m_i_new
        key = key.advance((0,K_TILE_SIZE))
        value = value.advance((K_TILE_SIZE,0))
    # Q_TIlE_SIZE, D
    O_i = O_i / l_i[:,None]
    # K_TILE_SIZE
    l_i = m_i + tl.log(l_i)
    tl.store(l,l_i,boundary_check=(0,))
    print(tl.load(output,boundary_check=(0,1),padding_option="zero").shape,O_i.shape)
    tl.store(output,O_i,boundary_check=(0,1))

class FlashAttenion2_triton(torch.autograd.Function):
    @staticmethod
    def forward(ctx,Q,K,V,is_causal=False):
        # Q \in R^{N_q * d}, K,V \in R^{N_k * d}
        Q_shape = Q.shape
        K_shape = K.shape
        V_shape = V.shape
        batch_size = Q.shape[0]
        d = Q.shape[-1]

        B_q,B_k = 8, 8

        Q_flat = rearrange(Q,"B ... N_q d -> (B ...) N_q d")
        K_flat = rearrange(K,"B ... N_k d -> (B ...) N_k d")
        K_flat = K_flat.transpose(-2,-1)
        V_flat = rearrange(V,"B ... N_k d -> (B ...) N_k d")
        N_q,N_k = Q_flat.shape[-2],K_flat.shape[-1]
        batch_head_size = Q_flat.shape[0]
        
        O = torch.zeros_like(Q_flat,dtype=torch.float32,device=Q.device)
        L = torch.zeros(Q_flat.shape[:-1],dtype=torch.float32,device=Q.device)

        flash_fwd_kernel[(batch_head_size,triton.cdiv(N_q,B_q),)](
            Q_ptr=Q_flat,K_ptr=K_flat,V_ptr=V_flat,O_ptr=O,L_ptr=L,
            stride_qb=Q_flat.stride(0),stride_qq=Q_flat.stride(1),stride_qd=Q_flat.stride(2),
            stride_kb=K_flat.stride(0),stride_kq=K_flat.stride(1),stride_kd=K_flat.stride(2),
            stride_vb=V_flat.stride(0),stride_vq=V_flat.stride(1),stride_vd=V_flat.stride(2),
            stride_ob=O.stride(0),stride_oq=O.stride(1),stride_od=O.stride(2),
            stride_lb=L.stride(0),stride_lq=L.stride(1),
            N_QUERIES=N_q,N_KEYS=N_k,
            scale=math.sqrt(d),
            D=d,
            Q_TILE_SIZE=N_q//B_q,
            K_TILE_SIZE=N_k//B_k,
            
        )

        ctx.save_for_backward(Q_flat,K_flat,V_flat,O,L)
        return O
    
    @staticmethod
    def backward(ctx,grad_out):
        Q,K,V,is_causal,B_q,B_k = ctx.saved_tensors
        return None

class FlashAttenion2(torch.autograd.Function):
    @staticmethod
    def forward(ctx,Q,K,V,is_causal=False):

        # Q \in R^{N_q * d}, K,V \in R^{N_k * d}
        d = Q.shape[-1]
        Q_shape = Q.shape

        Q_flat = Q
        K_flat = K
        V_flat = V
        N_q,N_k = Q_flat.shape[-2],K_flat.shape[-2]
        B_q,B_k = 16, 16

        O = torch.zeros_like(Q_flat,dtype=torch.float32,device=Q.device)
        L = torch.zeros(Q_flat.shape[:-1],dtype=torch.float32,device=Q.device)
        
        for i in range(0,N_q,B_q):
            Q_i = Q_flat[...,i:i+B_q,:]

            actual_shape = tuple([i for i in Q_i.shape[:-1]])
            O_i = torch.zeros_like(Q_i,device=Q.device,dtype=torch.float32)
            l_i = torch.zeros(actual_shape,device=Q.device,dtype=torch.float32)
            m_i = torch.full(actual_shape,-float("inf"),device=Q.device,dtype=torch.float32)
            for j in range(0,N_k,B_k):
                # ...,B_k, d
                K_j,V_j = K_flat[...,j:j+B_k,:], V_flat[...,j:j+B_k,:]

                # ..., B_q,B_k
                S_i_j = (Q_i @ K_j.transpose(-2,-1)) / math.sqrt(d)
                # ..., B_q
                m_i_new = torch.max(m_i,torch.max(S_i_j,dim=-1)[0])
                # ..., B_q, B_k
                P_i_j = torch.exp(S_i_j-m_i_new[...,None])
                # ..., B_q
                exp_m = torch.exp(m_i-m_i_new)
                # ..., B_q * ..., B_q + ..., B_q
                l_i =  exp_m * l_i + torch.sum(P_i_j,dim=-1)
                # ..., B_q, 1 * ..., ..., B_q, d + ..., B_q, B_k @ ..., B_k, d
                O_i = exp_m[...,None] * O_i + P_i_j @ V_j
                m_i = m_i_new
            # B_q @ B_q, d
            # print(l_i.shape,O_i.shape,torch.linalg.inv(torch.diag(l_i)).shape)
            O_i = O_i / l_i[...,None]
            l_i = m_i + torch.log(l_i)
            O[...,i:i+B_q,:] = O_i
            L[...,i:i+B_q] = l_i
        L = L.view(Q_shape[:-1])
        O = O.view(Q_shape)
        ctx.save_for_backward(Q_flat,K_flat,V_flat,O,L)
        return O
    
    @staticmethod
    def backward(ctx,grad_out):
        raise NotImplemented


# Q,K,V = torch.randn((32,16,8)),torch.randn((32,16,8)),torch.randn((32,16,8))
# O,L = FlashAttenion2.apply(Q,K,V,False)
# # print("forward",torch.allclose(custom_result,torch_result))
# print(O)
