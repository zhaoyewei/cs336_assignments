from __future__ import annotations

from typing import Type

import torch
from torch.nn.parallel import DistributedDataParallel
import torch.distributed as dist
from typing import List



def get_flashattention_autograd_function_pytorch() -> Type:
    """
    Returns a torch.autograd.Function subclass that implements FlashAttention2.
    The expectation is that this class will implement FlashAttention2
    using only standard PyTorch operations (no Triton!).

    Returns:
        A class object (not an instance of the class)
    """
    # For example: return MyFlashAttnAutogradFunctionClass
    from cs336_basics.flash_attention_2forward import FlashAttenion2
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
    from cs336_basics.flash_attention_2forward import FlashAttenion2_triton
    return FlashAttenion2_triton

class DDPManual(torch.nn.Module):
    def __init__(self,module:torch.nn.Module):
        self.module = module
        self.parameters_to_syn = [p for p in module.parameters() if p.requires_grad]
        self.handles:List[dist.Work] = []
        self._broadcast_module_weights()
    
    def _broadcast_module_weights(self):
        for p in self.parameters_to_syn:
            dist.broadcast(p,src=0)
    
    def _get_grad_hook(self,param):
        def grad_hook(grad):
            handle = dist.all_reduce(grad.data,op=dist.ReduceOp.SUM,async_op=True)
            self.handles.append(handle)
            return grad
        return grad_hook
    
    def forward(self,*args,**kwargs):
        self.handers.clear()
        for param in self.parameters_to_syn:
            if param.grad is None:
                param.grad.zero_()
            param.register_hook(self._get_backward_hooks(param))
        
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
    return DDPManual(module)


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
    # For example: ddp_model.finish_gradient_synchronization()
    world_size = dist.get_world_size()
    for group in optimizer.param_groups():
        for p in group["params"]:
            if p.grad is None:
                continue
            dist.all_reduce(p.grad.data,op=dist.ReduceOp.SUM,async_op=True)
            p.grad.data.div_(world_size)
        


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
    raise NotImplementedError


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
    raise NotImplementedError


def ddp_bucketed_on_train_batch_start(ddp_model: torch.nn.Module, optimizer: torch.optim.Optimizer):
    """
    Code to run at the very start of the training step.

    Args:
        ddp_model: torch.nn.Module
            DDP-wrapped model.
        optimizer: torch.optim.Optimizer
            Optimizer being used with the DDP-wrapped model.
    """
    raise NotImplementedError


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
    raise NotImplementedError
