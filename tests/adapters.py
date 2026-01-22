from __future__ import annotations

from typing import Type

import torch
from torch import optim
from torch.nn.parallel import DistributedDataParallel
import torch.distributed as dist
from typing import List
import copy



def get_flashattention_autograd_function_pytorch() -> Type:
    """
    Returns a torch.autograd.Function subclass that implements FlashAttention2.
    The expectation is that this class will implement FlashAttention2
    using only standard PyTorch operations (no Triton!).

    Returns:
        A class object (not an instance of the class)
    """
    # For example: return MyFlashAttnAutogradFunctionClass
    from cs336_basics.flash_attention_2 import FlashAttenion2
    return FlashAttenion2

def get_flashattention_autograd_function_triton() -> Type:
    """
    Returns a torch.autograd.Function subclass that implements FlashAttention2
    using Triton kernels.
    The expectation is that this class will implement the same operations
    as the class you return in get_flashattention_autograd_function_pytorch(),
    but it should do so by invoking custom Triton kernels in the forward
    and backward passes.

    Returns:
        A class object (not an instance of the class)
    """
    # For example: return MyTritonFlashAttentionAutogradFunctionClass
    from cs336_basics.flash_attention_2 import FlashAttenion2_triton
    return FlashAttenion2_triton

class DDPManual(torch.nn.Module):
    def __init__(self,module:torch.nn.Module):
        super(DDPManual,self).__init__()
        self.module = module
        self.parameters_to_syn = [p for p in module.parameters() if p.requires_grad]
        self.handles:List[dist.Work] = []
        self._broadcast_module_weights()
    
    def _broadcast_module_weights(self):
        for p in self.parameters_to_syn:
            dist.broadcast(p,src=0)
    
    def _get_grad_hook(self,param):
        def grad_hook(grad):
            handle = dist.all_reduce(grad,op=dist.ReduceOp.SUM,async_op=True)
            self.handles.append(handle)
            return grad
        return grad_hook
    
    def forward(self,*args,**kwargs):
        self.handles.clear()
        for param in self.parameters_to_syn:
            if param.grad is not None:
                param.grad.zero_()
            param.register_hook(self._get_grad_hook(param))
        
        return self.module(*args,**kwargs)
    
    def synchorize(self):
        for handle in self.handles:
            handle.wait()
        world_size = dist.get_world_size()
        if world_size>1:
            with torch.no_grad():
                for param in self.parameters_to_syn:
                    if param.grad is not None:
                        param.grad.data.div_(world_size)

class DDPIndividualParameters(torch.nn.Module):
    def __init__(self,module:nn.Module):
        super(DDPIndividualParameters,self).__init__()
        self.module = module
        self.world_size = dist.get_world_size()

        self.handles = []
        # 先同步
        for p in self.module.parameters():
            dist.broadcast(p.data,src=0)
            if p.requires_grad:
                p.register_hook(self._register_all_reduce_hook(p))
    
    def _register_all_reduce_hook(self,param):
        def hook(grad):
            handle = dist.all_reduce(grad.data,op=dist.ReduceOp.SUM,async_op=True)
            self.handles.append((handle,param,grad))
            return grad
        return hook

    def forward(self,*args,**kwargs):
        return self.module(*args,**kwargs)

    def finish_gradient_synchronization(self,):
        if self.world_size<=1:
            return

        for handle,param,grad in self.handles:
            handle.wait()
            grad.div_(self.world_size)
            param.grad.copy_(grad)

        self.handles.clear()

class DDPIndividualParametersAcc(torch.nn.Module):
    def __init__(self,module:nn.Module):
        super(DDPIndividualParametersAcc,self).__init__()
        self.module = module
        self.world_size = dist.get_world_size()

        self.handles = []
        # 先同步
        for p in self.module.parameters():
            dist.broadcast(p.data,src=0)
            if p.requires_grad:
                p.register_post_accumulate_grad_hook(self._make_allreduce_hook)
    
    def _make_allreduce_hook(self,param):
        with torch.no_grad():
            param.grad.data /= self.world_size
        self.handles.append(dist.all_reduce(param.grad.data,op=dist.ReduceOp.SUM,async_op=True))
            
    def forward(self,*args,**kwargs):
        return self.module(*args,**kwargs)

    def finish_gradient_synchronization(self,):
        if self.world_size<=1:
            return

        for handle in self.handles:
            handle.wait()

        self.handles.clear()

class BucketDDP(torch.nn.Module):
    def __init__(self,module:nn.Module,bucket_size=1):
        super(BucketDDP,self).__init__()
        self.module = module
        self.world_size = dist.get_world_size()

        for p in self.module.parameters():
            dist.broadcast(p,src=0)

        dtype = next(module.parameters()).dtype
        nbytes = dtype.itemsize
        self.bucket_size = int(bucket_size * 1024 * 1024 // nbytes)
        self.handles = []
        self.buckets = {}
        self.param2bucket = {}

        current_bucket_id = 0
        bucket = {
            "params":[],
            "bucket_size":0,
            "bucket_id":current_bucket_id,
            "finished":0,
        }
        for p in reversed(list(self.module.parameters())):
            if not p.requires_grad:
                continue
            if bucket["bucket_size"] + p.numel() > self.bucket_size:
                self.buckets[current_bucket_id] = bucket
                current_bucket_id += 1
                bucket = {"params":[],"bucket_size":0,"bucket_id":current_bucket_id,"finished":0}

            bucket["params"].append(p)
            bucket["bucket_size"] += p.numel()
            self.param2bucket[p] = current_bucket_id
            p.register_post_accumulate_grad_hook(self._register_all_reduce_hook)

        if bucket["bucket_size"] > 0:
            self.buckets[current_bucket_id] = bucket

        
    def _register_all_reduce_hook(self,param):
        bucket_id = self.param2bucket[param]
        self.buckets[bucket_id]["finished"] += param.numel()
        if self.buckets[bucket_id]["finished"] == self.buckets[bucket_id]["bucket_size"]:
            ori_grads = [p.grad for p in self.buckets[bucket_id]["params"]]
            grads = torch._utils._flatten_dense_tensors(ori_grads)
            handle = dist.all_reduce(grads,op=dist.ReduceOp.SUM,async_op=True)
            self.buckets[bucket_id]["finished"] = 0
            self.handles.append((handle,grads,bucket_id))

    def forward(self,*args,**kwargs):
        return self.module(*args,**kwargs)

    def finish_gradient_synchronization(self,):
        if self.world_size<=1:
            return

        for handle,grads,bucket_id in self.handles:
            handle.wait()
            grads.div_(self.world_size)
            params = self.buckets[bucket_id]["params"]
            ori_grads = torch._utils._unflatten_dense_tensors(grads,params)
            for param,grad in zip(params,ori_grads):
                param.grad.copy_(grad)

        self.handles.clear()

class BucketDDPv2(torch.nn.Module):
    def __init__(self,module:nn.Module,bucket_size=1):
        super(BucketDDPv2,self).__init__()
        self.module = module
        self.world_size = dist.get_world_size()

        for p in self.module.parameters():
            dist.broadcast(p,src=0)

        dtype = next(module.parameters()).dtype
        nbytes = dtype.itemsize
        self.bucket_size = int(bucket_size * 1024 * 1024 // nbytes)
        self.handles = []
        self.buckets = {}
        self.param2bucket = {}

        current_bucket_id = 0
        bucket = {
            "params":[],
            "bucket_size":0,
            "bucket_id":current_bucket_id,
            "finished":[],
            "finished_size":0,
        }
        for p in reversed(list(self.module.parameters())):
            if not p.requires_grad:
                continue
            if bucket["bucket_size"] + p.numel() > self.bucket_size:
                self.buckets[current_bucket_id] = bucket
                current_bucket_id += 1
                bucket = {"params":[],"bucket_size":0,"bucket_id":current_bucket_id,"finished":[],"finished_size":0}

            bucket["params"].append(p)
            bucket["bucket_size"] += p.numel()
            self.param2bucket[p] = current_bucket_id
            p.register_hook(self._register_all_reduce_hook(p))

        if bucket["bucket_size"] > 0:
            self.buckets[current_bucket_id] = bucket

    def _register_all_reduce_hook(self,param):
        def hook(grad):
            bucket_id = self.param2bucket[param]
            self.buckets[bucket_id]["finished_size"] += param.numel()
            self.buckets[bucket_id]["finished"] += (param,grad)
            if self.buckets[bucket_id]["finished_size"] == self.buckets[bucket_id]["bucket_size"]:
                finished = self.buckets[bucket_id]["finished"]
                ori_params = finished[::2]
                ori_grads = finished[1::2]
                grads = torch._utils._flatten_dense_tensors(ori_grads)
                handle = dist.all_reduce(grads,op=dist.ReduceOp.SUM,async_op=True)
                self.buckets[bucket_id]["finished_size"] = 0
                self.buckets[bucket_id]["finished"] = []
                self.handles.append((handle,grads,ori_params,bucket_id))
            return grad
        return hook

    def forward(self,*args,**kwargs):
        return self.module(*args,**kwargs)

    def finish_gradient_synchronization(self,):
        if self.world_size<=1:
            return

        for handle,grads,params,bucket_id in self.handles:
            handle.wait()
            grads.div_(self.world_size)
            ori_grads = torch._utils._unflatten_dense_tensors(grads,params)
            params = self.buckets[bucket_id]["params"]
            for param,grad in zip(params,ori_grads):
                param.grad.copy_(grad)

        self.handles.clear()

class StateSharingOptimizer(optim.Optimizer):
    def __init__(self, params, optimizer_cls, **kwargs):
        self.world_size = dist.get_world_size()
        self.rank = dist.get_rank()
        if isinstance(params,(list,dict,)):
            param_groups = list(params)
        else:
            param_groups = [{"params":list(params)}]
        
        self.all_param = []
        for param in param_groups:
            self.all_param.extend(param["params"])
        self.param2rank = {p:rank%self.world_size for rank,p in enumerate(self.all_param)}
        local_param = [param for param in self.all_param if self.param2rank[param]==self.rank]
        self.local_optimizer = optimizer_cls(local_param,**kwargs)
        super().__init__(param_groups,kwargs)

    def step(self,closure=None,**kwargs):
        loss = None
        if closure is not None:
            loss = closure()
        self.local_optimizer.step()
        for param in self.all_param:
            dist.broadcast(param.data,src=self.param2rank[param])
        return loss
    
    def add_param_group(self, param_group:dict[str,Any]):
        params = param_group["params"]
        if isinstance(params,torch.Tensor):
            params = [params]
        new_local_param = []
        for param in params:
            param_length = len(self.all_param)
            self.all_param.append(param)
            if param not in self.param2rank:
                self.param2rank[param] = param_length % self.world_size
                if self.param2rank[param] == self.rank:
                    new_local_param.append(param)
        
        self.param_groups.append(param_group)
        self.local_optimizer.add_param_group({"params":new_local_param})


def get_ddp_individual_parameters(module: torch.nn.Module) -> torch.nn.Module:
    """
    Returns a torch.nn.Module container that handles
    parameter broadcasting and gradient synchronization for
    distributed data parallel training.

    This container should overlaps communication with backprop computation
    by asynchronously communicating gradients as they are ready
    in the backward pass. The gradient for each parameter tensor
    is individually communicated.

    Args:
        module: torch.nn.Module
            Underlying model to wrap with DDP.
    Returns:
        Instance of a DDP class.
    """
    # For example: return DDPIndividualParameters(module)
    # return NaiveDDP(module)
    # return BucketDDP(module)
    return DDPIndividualParameters(module)


def ddp_individual_parameters_on_after_backward(ddp_model: torch.nn.Module, optimizer: torch.optim.Optimizer):
    """
    Code to run after the backward pass is completed, but before we take
    an optimizer step.

    Args:
        ddp_model: torch.nn.Module
            DDP-wrapped model.
        optimizer: torch.optim.Optimizer
            Optimizer being used with the DDP-wrapped model.
    """
    ddp_model.finish_gradient_synchronization()


def get_ddp_bucketed(module: torch.nn.Module, bucket_size_mb: float) -> torch.nn.Module:
    """
    Returns a torch.nn.Module container that handles
    parameter broadcasting and gradient synchronization for
    distributed data parallel training.

    This container should overlaps communication with backprop computation
    by asynchronously communicating buckets of gradients as they are ready
    in the backward pass.

    Args:
        module: torch.nn.Module
            Underlying model to wrap with DDP.
        bucket_size_mb: The bucket size, in megabytes. If None, use a single
            bucket of unbounded size.
    Returns:
        Instance of a DDP class.
    """
    return BucketDDPv2(module,bucket_size_mb)


def ddp_bucketed_on_after_backward(ddp_model: torch.nn.Module, optimizer: torch.optim.Optimizer):
    """
    Code to run after the backward pass is completed, but before we take
    an optimizer step.

    Args:
        ddp_model: torch.nn.Module
            DDP-wrapped model.
        optimizer: torch.optim.Optimizer
            Optimizer being used with the DDP-wrapped model.
    """
    # For example: ddp_model.finish_gradient_synchronization()
    ddp_model.finish_gradient_synchronization()


def ddp_bucketed_on_train_batch_start(ddp_model: torch.nn.Module, optimizer: torch.optim.Optimizer):
    """
    Code to run at the very start of the training step.

    Args:
        ddp_model: torch.nn.Module
            DDP-wrapped model.
        optimizer: torch.optim.Optimizer
            Optimizer being used with the DDP-wrapped model.
    """
    dist.barrier()


def get_sharded_optimizer(params, optimizer_cls: Type[torch.optim.Optimizer], **kwargs) -> torch.optim.Optimizer:
    """
    Returns a torch.optim.Optimizer that handles optimizer state sharding
    of the given optimizer_cls on the provided parameters.

    Arguments:
        params (``Iterable``): an ``Iterable`` of :class:`torch.Tensor` s
            or :class:`dict` s giving all parameters, which will be sharded
            across ranks.
        optimizer_class (:class:`torch.nn.Optimizer`): the class of the local
            optimizer.
    Keyword arguments:
        kwargs: keyword arguments to be forwarded to the optimizer constructor.
    Returns:
        Instance of sharded optimizer.
    """
    return StateSharingOptimizer(params,optimizer_cls,**kwargs)
