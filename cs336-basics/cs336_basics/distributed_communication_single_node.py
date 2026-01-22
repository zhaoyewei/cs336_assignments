import os
import torch
import time
import torch.distributed as dist
import torch.multiprocessing as mp


def setup(rank,world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"
    dist.init_process_group('gloo',rank=rank,world_size=world_size)

def distributed_demo(rank,world_size,size):
    setup(rank,world_size)
    data = torch.randn((size,),dtype=torch.float32)
    print(f"rank {rank} data (before all reduced):{data}")
    start_time = time.time()
    dist.all_reduce(data,async_op=False)
    end_time = time.time()
    print(f"rank {rank} data (after all reduced):{data} cost:{end_time-start_time:.2f}s")

if __name__ == "__main__":
    size = 1024*1024
    world_size = 4
    mp.spawn(fn=distributed_demo,args=(world_size,size,),nprocs=world_size,join=True)
    