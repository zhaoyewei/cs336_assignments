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
    is_causal:tl.constexpr,
):
    batch_index = tl.program_id(0)
    # T_q, batch_size
    query_tile_index = tl.program_id(1)
    # print("query_tile_index",query_tile_index,"batch_index",batch_index)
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
        order=(0,1),
    )
    value = tl.make_block_ptr(
        # 定位到Batch
        V_ptr + batch_index * stride_vb,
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

    l_i = tl.zeros((Q_TILE_SIZE,),dtype=tl.float32)
    m_i = tl.full((Q_TILE_SIZE,),-float("inf"),dtype=tl.float32)

    row_index = query_tile_index * Q_TILE_SIZE + tl.arange(0,Q_TILE_SIZE)

    for j in range(triton.cdiv(N_KEYS,K_TILE_SIZE)):
        # D, K_TILE_SIZE
        K_j = tl.load(key,boundary_check=(0,1),padding_option="zero")
        # K_TILE_SIZE, D
        V_j = tl.load(value,boundary_check=(0,1),padding_option="zero")
        # Q_TILE_SIZE, K_TILE_SIZE
        S_i_j = tl.dot(Q_i, K_j) / scale
        if is_causal:
            col_index = j * K_TILE_SIZE + tl.arange(0,K_TILE_SIZE)
            mask = row_index[:,None] >= col_index[None,:]
            S_i_j = tl.where(mask,S_i_j,-1e6)
        # Q_TILE_SIZE
        S_i_max = tl.max(S_i_j,axis=-1)
        # Q_TILE_SIZE
        m_i_new = tl.maximum(m_i,S_i_max)
        #  Q_TILE_SIZE, K_TILE_SIZE
        P_i_j = tl.exp(S_i_j - m_i_new[:,None])
        P_i_j = P_i_j.to(V_j.dtype)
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
    O_i = O_i.to(O_ptr.type.element_ty)
    # K_TILE_SIZE
    l_i = m_i + tl.log(l_i)
    tl.store(l,l_i,boundary_check=(0,))
    tl.store(output,O_i,boundary_check=(0,1))


@triton.jit
def flash_bwd_kernel(
    Q_ptr,O_ptr,dO_ptr,
    K_ptr,V_ptr,L_ptr,
    dQ_ptr,dK_ptr,dV_ptr,
    stride_qb,stride_qq,stride_qd,
    stride_ob,stride_oq,stride_od,
    stride_dob,stride_doq,stride_dod,
    stride_kb,stride_kq,stride_kd,
    stride_vb,stride_vq,stride_vd,
    stride_lb,stride_lq,
    stride_dqb,stride_dqq,stride_dqd,
    stride_dkb,stride_dkq,stride_dkd,
    stride_dvb,stride_dvq,stride_dvd,
    N_QUERIES,N_KEYS,
    scale,
    D:tl.constexpr,
    Q_TILE_SIZE:tl.constexpr,
    K_TILE_SIZE:tl.constexpr,
    is_causal:tl.constexpr,
):
    batch_index = tl.program_id(0)
    key_tile_index = tl.program_id(1)

    key = tl.make_block_ptr(
        K_ptr + batch_index * stride_kb,
        strides=(stride_kd,stride_kq),
        offsets=(0,key_tile_index*K_TILE_SIZE),
        shape=(D,N_KEYS),
        block_shape=(D,K_TILE_SIZE),
        order=(0,1),
    )

    value = tl.make_block_ptr(
        V_ptr + batch_index * stride_vb,
        strides=(stride_vq,stride_vd),
        offsets=(key_tile_index*K_TILE_SIZE,0),
        shape=(N_KEYS,D),
        block_shape=(K_TILE_SIZE,D),
        order=(1,0)
    )
    
    K_j = tl.load(key,boundary_check=(1,),padding_option="zero")
    V_j = tl.load(value,boundary_check=(0,),padding_option="zero")
    dK_j = tl.zeros((D,K_TILE_SIZE),dtype=tl.float32)
    dV_j = tl.zeros((K_TILE_SIZE,D),dtype=tl.float32)

    offs_q = tl.arange(0,Q_TILE_SIZE)

    query_ptr_base = Q_ptr + batch_index * stride_qb
    dO_ptr_base = dO_ptr + batch_index * stride_dob
    O_ptr_base = O_ptr + batch_index * stride_ob
    L_ptr_base = L_ptr + batch_index * stride_lb
    dQ_ptr_base = dQ_ptr + batch_index * stride_dqb

    col_index = key_tile_index * K_TILE_SIZE + tl.arange(0,K_TILE_SIZE) 

    for start_q in range(0,N_QUERIES,Q_TILE_SIZE):
        if is_causal and (start_q+Q_TILE_SIZE <= key_tile_index * K_TILE_SIZE):
            continue 

        query = tl.make_block_ptr(
            # 定位到Batch
            query_ptr_base,
            strides=(stride_qq,stride_qd),
            offsets=(start_q,0),
            shape=(N_QUERIES,D),
            block_shape=(Q_TILE_SIZE,D),
            order=(1,0)
        )
        d_output = tl.make_block_ptr(
            dO_ptr_base,
            strides=(stride_doq,stride_dod),
            offsets=(start_q,0),
            shape=(N_QUERIES,D),
            block_shape=(Q_TILE_SIZE,D),
            order=(1,0),
        )
        output = tl.make_block_ptr(
            O_ptr_base,
            strides=(stride_oq,stride_od),
            offsets=(start_q,0),
            shape=(N_QUERIES,D),
            block_shape=(Q_TILE_SIZE,D),
            order=(1,0),
        )

        l_ptrs = L_ptr_base + (start_q + offs_q) * stride_lq

        Q_i = tl.load(query,boundary_check=(0,),padding_option="zero")
        O_i = tl.load(output,boundary_check=(0,),padding_option="zero")
        dO_i = tl.load(d_output,boundary_check=(0,),padding_option="zero")
        l_i = tl.load(l_ptrs,mask=(start_q+offs_q<N_QUERIES))
        S_i_j = tl.dot(Q_i, K_j) / scale

        current_mask = (col_index < N_KEYS)[None,:]
        if is_causal:
            mask = (start_q+offs_q)[:,None]>=col_index[None,:]
            current_mask = mask & current_mask

        S_i_j = tl.where(current_mask,S_i_j,-1e6)
        P_i_j = tl.exp(S_i_j-l_i[:,None])
        P_i_j = P_i_j.to(K_j.dtype)
        dV_j += tl.dot(tl.trans(P_i_j),dO_i)

        D_i = tl.sum(dO_i * O_i,axis=-1)
        dP_i_j = tl.dot(dO_i,tl.trans(V_j))
        dS_i_j = P_i_j * (dP_i_j-D_i[:,None]) / scale
        
        # 梯度填0？
        dS_i_j = tl.where(current_mask,dS_i_j,0.0)

        current_dQ = tl.dot(dS_i_j,tl.trans(K_j))
        dK_j += tl.dot(tl.trans(Q_i),dS_i_j)

        offs_d = tl.arange(0,D)
        dq_offs = (start_q+offs_q[:,None]) * stride_dqq + offs_d[None,:] * stride_dqd
        dq_ptrs = dQ_ptr_base + dq_offs
        mask_q = (start_q + offs_q[:,None]<N_QUERIES)
        tl.atomic_add(dq_ptrs,current_dQ,mask_q)


    d_key = tl.make_block_ptr(
        dK_ptr + batch_index * stride_dkb,
        strides=(stride_dkd,stride_dkq),
        offsets=(0,key_tile_index*K_TILE_SIZE),
        shape=(D,N_KEYS),
        block_shape=(D,K_TILE_SIZE),
        order=(0,1),
    )
    d_value = tl.make_block_ptr(
        dV_ptr + batch_index * stride_dvb,
        strides=(stride_dvq,stride_dvd),
        offsets=(key_tile_index*K_TILE_SIZE,0),
        shape=(N_KEYS,D),
        block_shape=(K_TILE_SIZE,D),
        order=(1,0)
    )
    tl.store(d_key,dK_j,boundary_check=(1,))
    tl.store(d_value,dV_j,boundary_check=(0,))

class FlashAttenion2_triton(torch.autograd.Function):
    @staticmethod
    def forward(ctx,Q,K,V,is_causal=False):
        # Q \in R^{N_q * d}, K,V \in R^{N_k * d}
        Q_shape = Q.shape
        K_shape = K.shape
        V_shape = V.shape
        batch_size = Q.shape[0]
        d = Q.shape[-1]

        B_q,B_k = 16, 16

        Q_flat = rearrange(Q,"B ... N_q d -> (B ...) N_q d")
        K_flat = rearrange(K,"B ... N_k d -> (B ...) N_k d")
        V_flat = rearrange(V,"B ... N_k d -> (B ...) N_k d")
        N_q,N_k = Q_flat.shape[-2],K_flat.shape[-2]
        batch_head_size = Q_flat.shape[0]
        
        O = torch.zeros_like(Q_flat,dtype=torch.float32,device=Q.device)
        L = torch.zeros(Q_flat.shape[:-1],dtype=torch.float32,device=Q.device)

        # print(Q_flat.shape,Q_flat.stride(0),Q_flat.stride(1),Q_flat.stride(2),K_flat.shape,K_flat.stride(0),K_flat.stride(1),K_flat.stride(2),V_flat.shape,V_flat.stride(0),V_flat.stride(1),V_flat.stride(2))
        flash_fwd_kernel[(batch_head_size,triton.cdiv(N_k,B_k),)](
            Q_ptr=Q_flat,K_ptr=K_flat,V_ptr=V_flat,O_ptr=O,L_ptr=L,
            stride_qb=Q_flat.stride(0),stride_qq=Q_flat.stride(1),stride_qd=Q_flat.stride(2),
            # stride_kq 和 stride_kd是关键
            stride_kb=K_flat.stride(0),stride_kq=K_flat.stride(1),stride_kd=K_flat.stride(2),
            stride_vb=V_flat.stride(0),stride_vq=V_flat.stride(1),stride_vd=V_flat.stride(2),
            stride_ob=O.stride(0),stride_oq=O.stride(1),stride_od=O.stride(2),
            stride_lb=L.stride(0),stride_lq=L.stride(1),
            N_QUERIES=N_q,N_KEYS=N_k,
            scale=math.sqrt(d),
            D=d,
            Q_TILE_SIZE=B_q,
            K_TILE_SIZE=B_k,
            is_causal=is_causal
        )
        Q = Q_flat.reshape(Q.shape)
        K = K_flat.reshape(K.shape)
        V = V_flat.reshape(V.shape)
        O = O.reshape(Q.shape)
        ctx.save_for_backward(Q,K,V,O,L)
        ctx.is_causal = is_causal
        ctx.B_k = B_k
        ctx.B_q = B_q
        return O
    
    @staticmethod
    def backward(ctx,grad_out):
        Q,K,V,O,L = ctx.saved_tensors
        is_causal = ctx.is_causal
        B_k = ctx.B_k
        B_q = ctx.B_q
        Q_flat = rearrange(Q,"B ... N_q d -> (B ...) N_q d")
        K_flat = rearrange(K,"B ... N_k d -> (B ...) N_k d")
        V_flat = rearrange(V,"B ... N_k d -> (B ...) N_k d")
        O_flat = rearrange(O,"B ... N_q d -> (B ...) N_q d")
        grad_out_flat = rearrange(grad_out,"B ... N_q d -> (B ...) N_q d")
        N_q,N_k = Q_flat.shape[-2],K_flat.shape[-2]
        batch_head_size = Q_flat.shape[0]
        d = Q_flat.shape[-1]

        dQ_flat = torch.zeros_like(Q_flat,dtype=Q_flat.dtype)
        dK_flat = torch.zeros_like(K_flat,dtype=Q_flat.dtype)
        dV_flat = torch.zeros_like(V_flat,dtype=Q_flat.dtype)

        flash_bwd_kernel[(batch_head_size,triton.cdiv(N_k,B_k),)](
            Q_ptr=Q_flat,O_ptr=O,dO_ptr=grad_out_flat,
            K_ptr=K_flat,V_ptr=V_flat,L_ptr=L,
            dQ_ptr=dQ_flat,dK_ptr=dK_flat,dV_ptr=dV_flat,
            stride_qb=Q_flat.stride(0),stride_qq=Q_flat.stride(1),stride_qd=Q_flat.stride(2),
            stride_ob=O_flat.stride(0),stride_oq=O_flat.stride(1),stride_od=O_flat.stride(2),
            stride_dob=grad_out_flat.stride(0),stride_doq=grad_out_flat.stride(1),stride_dod=grad_out_flat.stride(2),
            stride_kb=K_flat.stride(0),stride_kq=K_flat.stride(1),stride_kd=K_flat.stride(2),
            stride_vb=V_flat.stride(0),stride_vq=V_flat.stride(1),stride_vd=V_flat.stride(2),
            stride_lb=L.stride(0),stride_lq=L.stride(1),
            stride_dqb=dQ_flat.stride(0),stride_dqq=dQ_flat.stride(1),stride_dqd=dQ_flat.stride(2),
            stride_dkb=dK_flat.stride(0),stride_dkq=dK_flat.stride(1),stride_dkd=dK_flat.stride(2),
            stride_dvb=dV_flat.stride(0),stride_dvq=dV_flat.stride(1),stride_dvd=dV_flat.stride(2),
            N_QUERIES=N_q,N_KEYS=N_k,
            scale=math.sqrt(d),
            D=d,
            Q_TILE_SIZE=B_q,
            K_TILE_SIZE=B_k,
            is_causal=is_causal,
        )
        dQ = dQ_flat.reshape(Q.shape)
        dK = dK_flat.reshape(K.shape)
        dV = dV_flat.reshape(V.shape)

        return dQ,dK,dV,None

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
        ctx.is_causal = is_causal
        return O
    
    @staticmethod
    def backward(ctx,grad_out):
        Q_flat,K_flat,V_flat,O,L = ctx.saved_tensors
        D = torch.sum(O * grad_out,dim=-1)
        S = Q_flat @ K_flat.transpose(-2,-1) / math.sqrt(K_flat.shape[-1])
        P = torch.exp(S-L[...,None])
        dV = P.transpose(-2,-1) @ grad_out
        dP = grad_out @ V_flat.transpose(-2,-1)
        dS = P * (dP-D[...,None])
        dQ = dS @ K_flat / math.sqrt(K_flat.shape[-1])
        dK = dS.transpose(-2,-1) @ Q_flat / math.sqrt(K_flat.shape[-1])
        return dQ,dK,dV,None