import torch
import argparse
import numpy as np
import pandas as pd
import timeit
import itertools
import torch.cuda.nvtx as nvtx 

import cs336_basics
from cs336_basics.model import BasicsTransformerLM, annotated_scaled_dot_product_attention, scaled_dot_product_attention
from cs336_basics.data import get_batch
from cs336_basics.nn_utils import cross_entropy
cs336_basics.model.scaled_dot_product_attention = annotated_scaled_dot_product_attention
# ====================== 1. 定义命令行参数解析器 ======================
def parse_args():
    # 创建解析器对象
    parser = argparse.ArgumentParser(
        description='神经网络训练参数配置（argparse demo）',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter  # 显示默认值
    )

    parser.add_argument('--compile', type=bool, default=False,
                        help='Warmup 步数')
    # -------------------- 基础训练参数 --------------------
    parser.add_argument('--warmup_steps', type=int, default=10,
                        help='Warmup 步数')
    parser.add_argument('--total_steps', type=int, default=10,
                        help='总步数')
    parser.add_argument('--batch_size', type=int, default=4,
                        help='每个批次的样本数量（batch size）')
    parser.add_argument('--lr', '--learning_rate', type=float, default=0.001,
                        dest='learning_rate',  # 统一参数名
                        help='优化器的学习率')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子（保证实验可复现）')

    parser.add_argument('--dtype', type=str, default="torch.float32")
    parser.add_argument('--vocab_size', type=int, default=10000)
    parser.add_argument('--context_length', type=int, default=64)
    parser.add_argument('--d_model', type=int, default=32)
    parser.add_argument('--num_layers', type=int, default=1,)
    parser.add_argument('--num_heads', type=int, default=8,)
    parser.add_argument('--d_ff', type=int, default=128,)
    parser.add_argument('--rope_theta', type=int, default=10000,)


    # -------------------- 硬件/环境参数 --------------------
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        choices=['cpu', 'cuda', 'mps'],  # 适配不同硬件
                        help='训练使用的设备')

    # 解析参数并返回
    args = parser.parse_args()
    return args

def benchmarking_attention(args):
    batch_size = 8
    seq_lens = [256, 1024, 4096, 8192, 16384][:1]
    d_models = [16, 32, 64, 128]
    for seq_len,d_model in itertools.product(seq_lens,d_models):
        Q,K,V = [torch.randn((batch_size,seq_len,d_model),requires_grad=True) for i in range(3)] 
        for _ in range(10):
            scaled_dot_product_attention(Q,K,V,mask=None)
        print(f"forward:batch_size={batch_size},seq_len={seq_len},d_model={d_model}")
        with nvtx.range(f"forward:batch_size={batch_size},seq_len={seq_len},d_model={d_model}"):
            for _ in range(100):
                if args.device == "cuda":
                    torch.cuda.synchronize()
                attention = scaled_dot_product_attention(Q,K,V,mask=None)
                if args.device == "cuda":
                    torch.cuda.synchronize()
        print(f"backward:batch_size={batch_size},seq_len={seq_len},d_model={d_model}")
        with nvtx.range(f"backward:batch_size={batch_size},seq_len={seq_len},d_model={d_model}"):
            for _ in range(100):
                attention = scaled_dot_product_attention(Q,K,V,mask=None)
                attention = torch.sum(attention)
                if args.device == "cuda":
                    torch.cuda.synchronize()
                attention.backward()
                if args.device == "cuda":
                    torch.cuda.synchronize()

        # info_df = pd.DataFrame().from_dict({"Forward":forward_time,"Backward":backward_time})
        # info_df.loc["mean"] = info_df.mean(0)
        # return info_df
def benchmarking(args):
    with torch.autocast(device_type=args.device,dtype=eval(args.dtype)):
        model = BasicsTransformerLM(
            vocab_size=args.vocab_size,
            context_length=args.context_length,
            d_model = args.d_model,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            d_ff=args.d_ff,
            rope_theta=args.rope_theta
        )
        if args.compile:
            model = torch.compile(model)

        model.to(args.device)
        model.train()
        data = np.random.randint(0,args.vocab_size,args.context_length*5)
        print("starting warming up...")
        for _ in range(args.warmup_steps):
            x,y = get_batch(data,batch_size=args.batch_size,context_length=args.context_length,device=args.device)
            pred = model(x)
            loss = cross_entropy(pred,y)
            model.zero_grad()
            if args.device == "cuda":
                torch.cuda.synchronize()

        forward_time,backward_time=[],[]
        for _ in range(args.total_steps):
            x,y = get_batch(data,batch_size=args.batch_size,context_length=args.context_length,device=args.device)
            if args.device == "cuda":
                torch.cuda.synchronize()
            forward_start_time = timeit.default_timer()
            pred = model(x)
            if args.device == "cuda":
                torch.cuda.synchronize()
            forward_end_time = timeit.default_timer()
            forward_time.append(forward_end_time-forward_start_time)
            loss = cross_entropy(pred,y)
            if args.device == "cuda":
                torch.cuda.synchronize()
            backward_start_time = timeit.default_timer()
            loss.backward()
            if args.device == "cuda":
                torch.cuda.synchronize()
            backward_end_time = timeit.default_timer()
            backward_time.append(backward_end_time - backward_start_time)
            model.zero_grad()
        info_df = pd.DataFrame().from_dict({"Forward":forward_time,"Backward":backward_time})
        info_df.loc["mean"] = info_df.mean(0)
        return info_df


if __name__ == "__main__": 
    args = parse_args()
    benchmarking_attention(args)
    # benchmark_info_df = benchmarking(args)
    # print(benchmark_info_df.to_markdown(floatfmt=".8f"))
    # torch.cuda.memory._record_memory_history(max_entries=1000000)
    # torch.cuda.memory._dump_snapshot("memory_snapshot.pickle")
    # torch.cuda.memory._record_memory_history(enabled=None)