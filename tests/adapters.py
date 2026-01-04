from __future__ import annotations

import os
from collections.abc import Iterable
from typing import IO, Any, BinaryIO

import math
import numpy as np
import numpy.typing as npt
import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor
import time
import regex as re
from collections import Counter, defaultdict
from multiprocessing import Pool
from os import cpu_count
import heapq
from tqdm import tqdm
import torch
from torch import nn
from einops import einsum, rearrange
from .common import gpt2_bytes_to_unicode
import json
from cs336_basics.pretokenization_example import find_chunk_boundaries
from typing import Optional, Callable
import random

PAT = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

class Node:
    def __init__(self, value, word_freq):
        self.value = value
        self.word_frq = word_freq
        self.prev : Node | None = None
        self.next : Node | None = None

class pq_item:
    def __init__(self, freq, id_pair, byte_pair):
        self.freq = freq
        self.id_pair = id_pair
        self.byte_pair = byte_pair

    def __lt__(self,other):
        if self.freq!=other.freq:
            return self.freq > other.freq
        return self.byte_pair > other.byte_pair


def pre_tokenize_and_count(
        args: tuple[bytes,dict[str,int],re.Pattern]
) -> Counter:
    chunk_bytes, special_token_to_id, delimiter_pattern_compiled = args
    chunk = chunk_bytes.decode("utf-8",errors="ignore")
    special_tokens_set = set(special_token_to_id.keys())
    words_list = []
    if delimiter_pattern_compiled:
        sub_chunks = delimiter_pattern_compiled.split(chunk)
    else:
        sub_chunks = [chunk]
    for sub_chunk in sub_chunks:
        if not sub_chunk:
            continue
        if sub_chunk in special_tokens_set:
            token_id = special_token_to_id[sub_chunk]
            words_list.append((token_id,))
        else:
            for word_str in re.findall(PAT,sub_chunk):
                if word_str:
                    byte_sequence = word_str.encode("utf-8")
                    id_sequence = tuple(byte_sequence)
                    words_list.append(id_sequence)
    return Counter(words_list)

def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    num_chunks: int = 8,
    num_processes: int | None = None,
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    before_pretokenization_time = time.time()
    vocab = {i:bytes([i]) for i in range(256)}
    for token in special_tokens:
        token_bytes = token.encode("utf-8")
        if token_bytes not in vocab.values():
            vocab[len(vocab)] = token_bytes

    byte_to_token_id = {v:k for k,v in vocab.items()}
    special_token_to_id = {
        token:byte_to_token_id[token.encode("utf-8")] for token in special_tokens
    }
    delimiter_pattern_compiled = None
    if special_tokens:
        special_tokens_sorted = sorted(
            [t.encode("utf-8") for t in special_tokens],key=len,reverse=True
        )
        escaped_tokens = [re.escape(t.decode("utf-8")) for t in special_tokens_sorted]
        delimiter_pattern = "|".join(escaped_tokens)
        if delimiter_pattern:
            delimiter_pattern_compiled = re.compile(f"({delimiter_pattern})")
    with open(input_path,"rb") as f:
        boundaries = find_chunk_boundaries(
            f,num_chunks,"<|endoftext|>".encode("utf-8")
        )
        chunk_args = []
        for start,end in zip(boundaries[:-1],boundaries[1:]):
            f.seek(start)
            chunk_bytes = f.read(end-start)
            chunk_args.append(
                (
                    chunk_bytes,
                    special_token_to_id,
                    delimiter_pattern_compiled
                )
            )
    processes_to_use = num_processes
    if processes_to_use is None:
        processes_to_use = min(int(cpu_count()) if os.cpu_count() is not None else 8,8)
    processes_to_use = min(processes_to_use,len(chunk_args))
    before_pretokenization_time = time.time() - before_pretokenization_time
    print(f"Before pretokenization time:{before_pretokenization_time}")

    all_word_freqs = Counter()
    start_time = time.time()
    with Pool(processes=processes_to_use) as pool:
        results_itertor = pool.imap_unordered(pre_tokenize_and_count,chunk_args)
        for chunk_counter in tqdm(results_itertor,total=len(chunk_args)):
            all_word_freqs.update(chunk_counter)
    end_time = time.time()
    print(f"Processing cost time:{end_time-start_time}. all_word_freqs length:{len(all_word_freqs)}")
    pair_to_nodes = defaultdict(set)
    for word_tupe, count in all_word_freqs.items():
        if len(word_tupe)<2:
            continue
        word_freq = {"count":count}
        head = Node(word_tupe[0],word_freq)
        prev_node = head
        for i in range(1,len(word_tupe)):
            current_node = Node(word_tupe[i],word_freq)
            prev_node.next = current_node
            current_node.prev = prev_node
            pair = (prev_node.value,current_node.value)
            pair_to_nodes[pair].add(prev_node)
            prev_node = current_node

    pair_freqs = Counter()
    for pair,nodes in pair_to_nodes.items():
        pair_freqs[pair] = sum([node.word_frq["count"] for node in nodes])

    pq = [
        pq_item(freq,p,(vocab[p[0]],vocab[p[1]]))
        for p,freq in pair_freqs.items()
    ]
    heapq.heapify(pq)
    merges = []
    statr_time = time.time()
    while True:
        if len(vocab) >= vocab_size:
            break
        if not pq:
            break
        best_pair = None
        while pq:
            item = heapq.heappop(pq)
            if item.id_pair not in pair_freqs:
                continue
            if item.freq == pair_freqs[item.id_pair]:
                best_pair = item.id_pair
                break
        if best_pair is None:
            break
        p1,p2 = best_pair
        new_token_id = len(vocab)
        merged_token_bytes = vocab[p1]+vocab[p2]
        merges.append((vocab[p1],vocab[p2]))
        vocab[new_token_id] = merged_token_bytes
        nodes_to_process = list(pair_to_nodes[best_pair])
        for node1 in nodes_to_process:
            node2 = node1.next
            if node2 is None:
                continue
            word_freq = node1.word_frq["count"]
            if node1.prev:
                left_node = node1.prev
                old_left_pair = (left_node.value,node1.value)
                pair_freqs[old_left_pair] -= word_freq
                heapq.heappush(
                    pq,
                    pq_item(pair_freqs[old_left_pair],old_left_pair,
                            (vocab[old_left_pair[0]],vocab[old_left_pair[1]])))
                pair_to_nodes[old_left_pair].discard(left_node)

                new_left_pair = (left_node.value,new_token_id)
                pair_to_nodes[new_left_pair].add(left_node)
                pair_freqs[new_left_pair] += word_freq
                heapq.heappush(
                    pq,
                    pq_item(pair_freqs[new_left_pair],new_left_pair,
                            (vocab[new_left_pair[0]],vocab[new_left_pair[1]])))
            if node2.next:
                right_node = node2.next
                old_right_pair = (node2.value,right_node.value)
                pair_freqs[old_right_pair] -= word_freq
                heapq.heappush(pq,
                               pq_item(pair_freqs[old_right_pair],old_right_pair,
                                       (vocab[old_right_pair[0]],vocab[old_right_pair[1]])))

                new_right_pair = (new_token_id, right_node.value)
                pair_to_nodes[old_right_pair].discard(node2)
                pair_to_nodes[new_right_pair].add(node1)
                pair_freqs[new_right_pair] += word_freq
                heapq.heappush(pq,
                               pq_item(pair_freqs[new_right_pair],new_right_pair,
                                       (vocab[new_right_pair[0]],vocab[new_right_pair[1]])))

            node1.value = new_token_id
            node1.next = node2.next
            if node1.next:
                node2.next.prev = node1
        del pair_freqs[best_pair], pair_to_nodes[best_pair]

    end_time = time.time()
    print(f"Merge Time:{end_time-start_time:.2f}")

    return vocab, merges

class BPETokenizer(object):
    def __init__(self,vocab,merges,special_tokens):
        '''
        vocab: {id:bytes,id:bytes,...}
        merges:[(bytes1,bytes2),(bytes1,bytes2),...]
        special_tokens:[special_token,special_token,...]
        '''
        # decoder：{id:bytes}
        self.decoder = vocab.copy()

        # encoder:{bytes:id}
        self.encoder = {_bytes:bytes_id for bytes_id,_bytes in vocab.items()}

        for i in range(256):
            b = bytes([i])
            if b not in self.encoder:
                new_id = len(self.encoder)
                self.encoder[b] = new_id
                self.decoder[new_id] = b

        if special_tokens:
            self.special_tokens = set(special_tokens)
            for special_token in self.special_tokens:
                st_bytes = special_token.encode('utf-8')
                if st_bytes not in self.encoder:
                    next_id = max(self.encoder.values()) + 1
                    self.encoder[st_bytes] = next_id
                    self.decoder[next_id] = st_bytes
            special_tokens_list = [re.escape(special_token) for special_token in special_tokens]
            special_tokens_list = sorted(special_tokens_list,key=lambda x:len(x))[::-1]
            self.special_tokens_pattern = "("+"|".join(special_tokens_list)+")"
        else:
            self.special_tokens = set()
            self.special_tokens_pattern = None

        # (bytes,bytes)
        self.merge_rules = {}
        self.bpe_ranks = {}
        for idx,(left_bytes,right_bytes) in enumerate(merges):
            left_bytes_id,right_bytes_id = self.encoder.get(left_bytes),self.encoder.get(right_bytes)
            merge_bytes = left_bytes+right_bytes
            merge_id = self.encoder.get(merge_bytes)
            if left_bytes_id is not None and right_bytes_id is not None and merge_id is not None:
                self.merge_rules[(left_bytes_id,right_bytes_id)]= merge_id
                self.bpe_ranks[(left_bytes_id,right_bytes_id)] = idx
    
    def get_pair(self,token_ids):
        pairs = set()
        prev_token_id = token_ids[0]
        for token_id in token_ids[1:]:
            pairs.add((prev_token_id,token_id))
            prev_token_id = token_id
        return pairs

    def encode_word_bytes(self,word_bytes):
        token_ids = [self.encoder.get(bytes([token])) for token in word_bytes]
        if not token_ids:
            return []

        while len(token_ids) > 1:
            pairs = self.get_pair(token_ids)
            if not pairs:
                break
            best_pair = min(pairs,key=lambda p:self.bpe_ranks.get(p,float("inf")))
            if best_pair not in self.bpe_ranks:
                break

            new_ids = []
            idx = 0
            while idx < len(token_ids):
                if idx < len(token_ids) - 1 and token_ids[idx]==best_pair[0] and token_ids[idx+1] == best_pair[1]:
                    new_ids.append(self.merge_rules.get(best_pair))
                    idx += 1
                else:
                    new_ids.append(token_ids[idx])
                idx += 1
            token_ids = new_ids

        return token_ids

    def encode_iterable(self,iterable_text):
        return [token_id for text in iterable_text for token_id in self.encode(text)]

    def encode_file_to_ids(self,input_path,output_path):
        token_ids = []
        with open(input_path,'r',encoding='utf-8') as f_in:
            for line in f_in:
                token_ids.extend(self.encode(line))
        token_ids = np.array(token_ids)
        np.save(output_path,token_ids)


    def encode(self,text):
        encoded = []
        if self.special_tokens_pattern is not None:
            parts = re.split(self.special_tokens_pattern,text)
        else:
            parts = [text]
        for part in parts:
            if not part:
                continue
            if part in self.special_tokens:
                encoded.append(self.encoder.get(part.encode("utf-8")))
            else:
                for word_str in re.findall(PAT,part):
                    if word_str:
                        byte_sequence = word_str.encode("utf-8")
                        token_id = self.encode_word_bytes(byte_sequence)
                        encoded.extend(token_id)
        return encoded

    @staticmethod
    def from_files(vocab_path, merges_path, special_tokens=None):
        gpt2_byte_decoder = {v: k for k, v in gpt2_bytes_to_unicode().items()}
        with open(vocab_path) as vocab_f:
            gpt2_vocab = json.load(vocab_f)
        gpt2_bpe_merges = []
        with open(merges_path) as f:
            for line in f:
                cleaned_line = line.rstrip()
                if cleaned_line and len(cleaned_line.split(" ")) == 2:
                    gpt2_bpe_merges.append(tuple(cleaned_line.split(" ")))
        # The GPT-2 tokenizer uses a remapped unicode encoding for bytes. Let's
        # just return the original bytes, so we don't force students to use
        # any particular encoding scheme.
        vocab = {
            gpt2_vocab_index: bytes([gpt2_byte_decoder[token] for token in gpt2_vocab_item])
            for gpt2_vocab_item, gpt2_vocab_index in gpt2_vocab.items()
        }
        # If any of the special tokens don't exist in the vocab, append them to the vocab.
        if special_tokens:
            for special_token in special_tokens:
                byte_encoded_special_token = special_token.encode("utf-8")
                if byte_encoded_special_token not in set(vocab.values()):
                    vocab[len(vocab)] = byte_encoded_special_token

        merges = [
            (
                bytes([gpt2_byte_decoder[token] for token in merge_token_1]),
                bytes([gpt2_byte_decoder[token] for token in merge_token_2]),
            )
            for merge_token_1, merge_token_2 in gpt2_bpe_merges
        ]
        return get_tokenizer(vocab, merges, special_tokens)

    
    def decode(self,token_ids):
        byte_tokens = [self.decoder.get(token_id,b'') for token_id in token_ids]
        byte_string = b''.join(byte_tokens)
        text = byte_string.decode('utf-8',errors='replace')
        return text

class CustomLinear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        '''
        Construct a linear transformation module. This function should accept the following parameters:

        in_features: int final dimension of the input
        out_features: int final dimension of the output
        device: torch.device | None = None Device to store the parameters on
        dtype: torch.dtype | None = None Data type of the parameters
        '''
        super(CustomLinear,self).__init__()
        self.weights = nn.Parameter(torch.empty(out_features,in_features))
        self.dtype = dtype if dtype is not None else torch.float32
        self.device = device if device is not None else "cpu"
        self.weights = self.weights.to(self.dtype)
        self.weights = self.weights.to(self.device)
        nn.init.trunc_normal_(self.weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor :
        '''
        Apply the linear transformation to the input.
        Make sure to:
            • subclass nn.Module
            • call the superclass constructor
            • construct and store your parameter as W (not W ⊤) for memory ordering reasons, putting it in
            an nn.Parameter
            • of course, don’t use nn.Linear or nn.functional.linear
            For initializations, use the settings from above along with torch.nn.init.trunc_normal_ to
            initialize the weights.
            To test your Linear module, implement the test adapter at [adapters.run_linear]. The adapter
            should load the given weights into your Linear module. You can use Module.load_state_dict for
            this purpose. Then, run uv run pytest -k test_linear.
        
        '''
        return einsum(self.weights,x,"d_out d_in, ... d_in -> ... d_out")

class CustomEmbedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        ''' Construct an embedding module. This function should accept the following parameters:
        
        num_embeddings: int Size of the vocabulary
        embedding_dim: int Dimension of the embedding vectors, i.e., dmodel
        device: torch.device | None = None Device to store the parameters on
        dtype: torch.dtype | None = None Data type of the parameters'''
        super(CustomEmbedding,self).__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(torch.empty(num_embeddings,embedding_dim,))

        self.dtype = dtype if dtype is not None else torch.float32
        self.device = device if device is not None else "cpu"
        self.weight = self.weight.to(self.dtype)
        self.weight = self.weight.to(self.device)
        nn.init.trunc_normal_(self.weight)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor :
        '''Lookup the embedding vectors for the given token IDs.'''
        return self.weight[token_ids]

class CustomRMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        ''' Construct the RMSNorm module. This function should accept the following parameters:

        args:
            d_model: int Hidden dimension of the model
            eps: float = 1e-5 Epsilon value for numerical stability
            device: torch.device | None = None Device to store the parameters on
            dtype: torch.dtype | None = None Data type of the parameters
        '''
        super(CustomRMSNorm,self).__init__()
        self.d_model = d_model
        self.eps = torch.tensor([eps])
        self.device = device if device is not None else "cpu"
        self.dtype = dtype if dtype is not None else torch.float32
        self.eps = self.eps.to(self.device).to(self.dtype)
        self.weight = nn.Parameter(torch.empty(self.d_model))
        nn.init.trunc_normal_(self.weight)
        self.weight = self.weight.to(self.device).to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor :
        ''' Process an input tensor of shape (batch_size, sequence_length, d_model) return a tensor of the same shape'''
        rms_a = torch.sqrt(torch.mean(x**2,dim=-1,keepdim=True)+self.eps)
        return x / rms_a * self.weight


def silu(x):
    return x / (1 + torch.exp(-x))

class CustomSwiglu(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        super(CustomSwiglu,self).__init__()
        self.dtype = dtype if dtype is not None else torch.float32
        self.device = device if device is not None else "cpu"
        self.w1 = nn.Linear(in_features,out_features,bias=False)
        self.w2 = nn.Linear(out_features,in_features,bias=False)
        self.w3 = nn.Linear(in_features,out_features,bias=False)
        self.sigmoid = nn.Sigmoid()
        self.w1 = self.w1.to(self.dtype)
        self.w2 = self.w2.to(self.dtype)
        self.w3 = self.w3.to(self.dtype)
        nn.init.trunc_normal_(self.w1.weight)
        nn.init.trunc_normal_(self.w2.weight)
        nn.init.trunc_normal_(self.w3.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor :
        return self.w2(silu(self.w1(x))*self.w3(x)) 

class CustomRoPE(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device:str=None,dtype:torch.dtype=torch.float32):
        ''' the RoPE module and create buffers if needed.
        args:
            theta: float Θ value for the RoPE
            d_k: int dimension of query and key vectors
            max_seq_len: int Maximum sequence length that will be inputted
            device: torch.device | None = None Device to store the buffer on
        '''
        super(CustomRoPE,self).__init__()
        self.device = device if device is not None else "cpu"
        self.dtype = dtype
        k = torch.arange(0,d_k//2,dtype=self.dtype)
        freqs = theta**(-2*k/d_k)
        pos = torch.arange(max_seq_len,dtype=self.dtype)
        # seq_len, d_k//2
        theta_pos = torch.outer(pos,freqs)
        cos = torch.cos(theta_pos).to(self.device).to(self.dtype)
        sin = torch.sin(theta_pos).to(self.device).to(self.dtype)
        self.register_buffer("cos",cos,persistent=True)
        self.register_buffer("sin",sin,persistent=True)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        ''' Process an input tensor of shape (..., seq_len, d_k) and return a tensor of the same shape.

        Note that you should tolerate x with an arbitrary number of batch dimensions. You should assume that the token positions are a tensor of shape (..., seq_len) specifying the token positions of x along the sequence dimension.

        You should use the token positions to slice your (possibly precomputed) cos and sin tensors along the sequence dimension.
        '''
        # seq_len, d_k//2
        cos = self.cos[token_positions,:x.shape[-1]//2]
        sin = self.sin[token_positions,:x.shape[-1]//2]
        # ..., seq_len, d_k//2
        x_even = x[...,0::2]
        x_odd = x[...,1::2]
        # ..., seq_len, d_k//2
        x_pos = torch.empty_like(x)
        x_pos[...,0::2] = x_even * cos - x_odd * sin
        x_pos[...,1::2] = x_even * sin + x_odd * cos
        return x_pos

def custom_softmax(x:torch.Tensor, dim:int=-1,eps:float=1e-10):
    x_max = torch.max(x,dim=dim,keepdim=True)[0]
    x = x - x_max
    x2 = torch.exp(x)
    x2_sum = torch.sum(x2,dim=-1,keepdim=True) + 1e-10
    x2_softmax = x2 / x2_sum
    return x2_softmax

def custom_scaled_dot_product_attention(
        query:torch.Tensor,
        key:torch.Tensor,
        value:torch.Tensor,
        mask:torch.Tensor|None=None
    ):
    qk = einsum(query,key,"... query d_k, ... key d_k -> ... query key")
    qk = qk / math.sqrt(key.shape[-1])
    if mask is not None:
        qk = qk.masked_fill(mask==False,float("-inf"))
    qk_softmax = custom_softmax(qk,dim=-1)
    attention = einsum(qk_softmax,value,"... query key, ... key d_v -> ... query d_v")
    return attention

class CustomMultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model:int, num_heads:int,use_rope:bool=False,theta:float=10000.,max_seq_len:int=10000, bias:bool=False,device:str="cpu",dtype:torch.dtype=torch.float32):
        '''
        d_model: int Dimensionality of the Transformer block inputs.
        num_heads: int Number of heads to use in multi-head self-attention 
        '''
        super(CustomMultiHeadSelfAttention,self).__init__()   
        assert d_model % num_heads == 0, f"d_model={d_model}, num_heads={num_heads}, d_model con't be devided into num_heads"
        self.d_model = d_model 
        self.num_heads = num_heads
        self.dtype = dtype if dtype is not None else torch.float32
        self.device = device if device is not None else "cpu"
        self.use_rope = use_rope
        self.q_proj = nn.Linear(in_features=d_model,out_features=d_model,bias=bias).to(self.device).to(self.dtype)
        self.k_proj = nn.Linear(in_features=d_model,out_features=d_model,bias=bias).to(self.device).to(self.dtype)
        self.v_proj = nn.Linear(in_features=d_model,out_features=d_model,bias=bias).to(self.device).to(self.dtype)
        self.output_proj = nn.Linear(in_features=d_model,out_features=d_model,bias=bias).to(self.device).to(self.dtype)
        if use_rope:
            self.rope = CustomRoPE(theta=theta,d_k=d_model//num_heads,max_seq_len=max_seq_len).to(self.device).to(self.dtype)

    def forward(self,x:torch.Tensor,token_positions:torch.tensor|None=None,casual:bool=True):
        q_porj = self.q_proj(x)
        k_porj = self.k_proj(x)
        v_porj = self.v_proj(x)
        split_head_func = lambda x: rearrange(x,"batch_size seq_len (num_heads d_k) -> batch_size num_heads seq_len d_k",num_heads=self.num_heads,d_k=self.d_model//self.num_heads)
        q_porj = split_head_func(q_porj)
        k_porj = split_head_func(k_porj)
        v_porj = split_head_func(v_porj)
        if self.use_rope:
            q_porj = self.rope(q_porj,token_positions)
            k_porj = self.rope(k_porj,token_positions)
        casual_mask = torch.ones(q_porj.shape[:-1] + x.shape[-2:-1],dtype=torch.bool)
        if casual:
            casual_mask = torch.tril(casual_mask,diagonal=0)
        attention = custom_scaled_dot_product_attention(query=q_porj,key=k_porj,value=v_porj,mask=casual_mask)
        attention = rearrange(attention,"batch_size num_heads seq_len d_k -> batch_size seq_len (num_heads d_k)")
        output = self.output_proj(attention)
        return output

def run_linear(
    d_in: int,
    d_out: int,
    weights: Float[Tensor, " d_out d_in"],
    in_features: Float[Tensor, " ... d_in"],
) -> Float[Tensor, " ... d_out"]:
    """
    Given the weights of a Linear layer, compute the transformation of a batched input.

    Args:
        in_dim (int): The size of the input dimension
        out_dim (int): The size of the output dimension
        weights (Float[Tensor, "d_out d_in"]): The linear weights to use
        in_features (Float[Tensor, "... d_in"]): The output tensor to apply the function to

    Returns:
        Float[Tensor, "... d_out"]: The transformed output of your linear module.
    """
    linear = CustomLinear(in_features=d_in,out_features=d_out)
    linear.weights = nn.Parameter(weights)
    out_features = linear(in_features)
    return out_features

def run_embedding(
    vocab_size: int,
    d_model: int,
    weights: Float[Tensor, " vocab_size d_model"],
    token_ids: Int[Tensor, " ..."],
) -> Float[Tensor, " ... d_model"]:
    """
    Given the weights of an Embedding layer, get the embeddings for a batch of token ids.

    Args:
        vocab_size (int): The number of embeddings in the vocabulary
        d_model (int): The size of the embedding dimension
        weights (Float[Tensor, "vocab_size d_model"]): The embedding vectors to fetch from
        token_ids (Int[Tensor, "..."]): The set of token ids to fetch from the Embedding layer

    Returns:
        Float[Tensor, "... d_model"]: Batch of embeddings returned by your Embedding layer.
    """
    embedding_layer = CustomEmbedding(num_embeddings=vocab_size,embedding_dim=d_model)
    embedding_layer.weight = nn.Parameter(weights)
    return embedding_layer(token_ids)


def run_swiglu(
    d_model: int,
    d_ff: int,
    w1_weight: Float[Tensor, " d_ff d_model"],
    w2_weight: Float[Tensor, " d_model d_ff"],
    w3_weight: Float[Tensor, " d_ff d_model"],
    in_features: Float[Tensor, " ... d_model"],
) -> Float[Tensor, " ... d_model"]:
    """Given the weights of a SwiGLU network, return
    the output of your implementation with these weights.

    Args:
        d_model (int): Dimensionality of the feedforward input and output.
        d_ff (int): Dimensionality of the up-project happening internally to your swiglu.
        w1_weight (Float[Tensor, "d_ff d_model"]): Stored weights for W1
        w2_weight (Float[Tensor, "d_model d_ff"]): Stored weights for W2
        w3_weight (Float[Tensor, "d_ff d_model"]): Stored weights for W3
        in_features (Float[Tensor, "... d_model"]): Input embeddings to the feed-forward layer.

    Returns:
        Float[Tensor, "... d_model"]: Output embeddings of the same shape as the input embeddings.
    """
    # Example:
    # If your state dict keys match, you can use `load_state_dict()`
    swiglu = CustomSwiglu(in_features=d_model,out_features=d_ff)
    # swiglu.load_state_dict(weights)
    # You can also manually assign the weights
    swiglu.w1.weight.data = w1_weight
    swiglu.w2.weight.data = w2_weight
    swiglu.w3.weight.data = w3_weight
    return swiglu(in_features)


def run_scaled_dot_product_attention(
    Q: Float[Tensor, " ... queries d_k"],
    K: Float[Tensor, " ... keys d_k"],
    V: Float[Tensor, " ... values d_v"],
    mask: Bool[Tensor, " ... queries keys"] | None = None,
) -> Float[Tensor, " ... queries d_v"]:
    """
    Given key (K), query (Q), and value (V) tensors, return
    the output of your scaled dot product attention implementation.

    Args:
        Q (Float[Tensor, " ... queries d_k"]): Query tensor
        K (Float[Tensor, " ... keys d_k"]): Key tensor
        V (Float[Tensor, " ... values d_v"]): Values tensor
        mask (Bool[Tensor, " ... queries keys"] | None): Mask tensor
    Returns:
        Float[Tensor, " ... queries d_v"]: Output of SDPA
    """
    return custom_scaled_dot_product_attention(query=Q,key=K,value=V,mask=mask)    


def run_multihead_self_attention(
    d_model: int,
    num_heads: int,
    q_proj_weight: Float[Tensor, " d_k d_in"],
    k_proj_weight: Float[Tensor, " d_k d_in"],
    v_proj_weight: Float[Tensor, " d_v d_in"],
    o_proj_weight: Float[Tensor, " d_model d_v"],
    in_features: Float[Tensor, " ... sequence_length d_in"],
) -> Float[Tensor, " ... sequence_length d_out"]:
    """
    Given the key, query, and value projection weights of a naive unbatched
    implementation of multi-head attention, return the output of an optimized batched
    implementation. This implementation should handle the key, query, and value projections
    for all heads in a single matrix multiply.
    This function should not use RoPE.
    See section 3.2.2 of Vaswani et al., 2017.

    Args:
        d_model (int): Dimensionality of the feedforward input and output.
        num_heads (int): Number of heads to use in multi-headed attention.
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        q_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the Q projection
        k_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the K projection
        v_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the V projection
        o_proj_weight (Float[Tensor, "d_model d_v"]): Weights for the output projection
        in_features (Float[Tensor, "... sequence_length d_in"]): Tensor to run your implementation on.

    Returns:
        Float[Tensor, " ... sequence_length d_out"]: Tensor with the output of running your optimized, batched multi-headed attention
        implementation with the given QKV projection weights and input features.
    """
    device,dtype = in_features.device, in_features.dtype
    multi_head_self_attention = CustomMultiHeadSelfAttention(d_model=d_model,num_heads=num_heads,use_rope=False,device=device,dtype=dtype)
    multi_head_self_attention.q_proj.weight = nn.Parameter(q_proj_weight)
    multi_head_self_attention.k_proj.weight = nn.Parameter(k_proj_weight)
    multi_head_self_attention.v_proj.weight = nn.Parameter(v_proj_weight)
    multi_head_self_attention.output_proj.weight = nn.Parameter(o_proj_weight)
    output = multi_head_self_attention(in_features)
    return output

def run_multihead_self_attention_with_rope(
    d_model: int,
    num_heads: int,
    max_seq_len: int,
    theta: float,
    q_proj_weight: Float[Tensor, " d_k d_in"],
    k_proj_weight: Float[Tensor, " d_k d_in"],
    v_proj_weight: Float[Tensor, " d_v d_in"],
    o_proj_weight: Float[Tensor, " d_model d_v"],
    in_features: Float[Tensor, " ... sequence_length d_in"],
    token_positions: Int[Tensor, " ... sequence_length"] | None = None,
) -> Float[Tensor, " ... sequence_length d_out"]:
    """
    Given the key, query, and value projection weights of a naive unbatched
    implementation of multi-head attention, return the output of an optimized batched
    implementation. This implementation should handle the key, query, and value projections
    for all heads in a single matrix multiply.
    This version of MHA should include RoPE.
    In this case, the RoPE embedding dimension must be the head embedding dimension (d_model // num_heads).
    See section 3.2.2 of Vaswani et al., 2017.

    Args:
        d_model (int): Dimensionality of the feedforward input and output.
        num_heads (int): Number of heads to use in multi-headed attention.
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        theta (float): RoPE parameter.
        q_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the Q projection
        k_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the K projection
        v_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the V projection
        o_proj_weight (Float[Tensor, "d_model d_v"]): Weights for the output projection
        in_features (Float[Tensor, "... sequence_length d_in"]): Tensor to run your implementation on.
        token_positions (Int[Tensor, " ... sequence_length"] | None): Optional tensor with the positions of the tokens

    Returns:
        Float[Tensor, " ... sequence_length d_out"]: Tensor with the output of running your optimized, batched multi-headed attention
        implementation with the given QKV projection weights and input features.
    """
    device,dtype = in_features.device, in_features.dtype
    multi_head_self_attention = CustomMultiHeadSelfAttention(d_model=d_model,num_heads=num_heads,theta=theta,max_seq_len=max_seq_len,use_rope=True,dtype=dtype,device=device)
    multi_head_self_attention.q_proj.weight = nn.Parameter(q_proj_weight)
    multi_head_self_attention.k_proj.weight = nn.Parameter(k_proj_weight)
    multi_head_self_attention.v_proj.weight = nn.Parameter(v_proj_weight)
    multi_head_self_attention.output_proj.weight = nn.Parameter(o_proj_weight)
    output = multi_head_self_attention(in_features,token_positions)
    return output

class TransformerBlock(nn.Module):
    def __init__(self, d_model:int, num_heads:int,d_ff:int, max_seq_len:int, eps:float=1e-5,theta:float=10000,device:str="cpu",dtype:torch.dtype=torch.float32,use_rope=True):
        '''
            Implement the pre-norm Transformer block as described in §3.5 and illustrated in Figure 2. Your Transformer block should accept (at least) the following parameters.  
            d_model: int Dimensionality of the Transformer block inputs.
            num_heads: int Number of heads to use in multi-head self-attention.
            d_ff: int Dimensionality of the position-wise feed-forward inner layer.
        '''
        super(TransformerBlock,self).__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff

        self.ln1 = CustomRMSNorm(d_model=d_model,eps=eps,device=device,dtype=dtype)
        self.attn = CustomMultiHeadSelfAttention(d_model=d_model,num_heads=num_heads,theta=theta,max_seq_len=max_seq_len,dtype=dtype,device=device,use_rope=use_rope)
        self.ffn = CustomSwiglu(in_features=d_model,out_features=d_ff,device=device,dtype=dtype)
        self.ln2 = CustomRMSNorm(d_model=d_model,eps=eps,dtype=dtype,device=device)
    
    def forward(self,x:torch.Tensor,token_positions:torch.Tensor|None=None,causal:bool=True):
        x = x + self.attn(self.ln1(x),token_positions=token_positions,casual=causal)
        x = x + self.ffn(self.ln2(x))
        return x
    

def run_rope(
    d_k: int,
    theta: float,
    max_seq_len: int,
    in_query_or_key: Float[Tensor, " ... sequence_length d_k"],
    token_positions: Int[Tensor, " ... sequence_length"],
) -> Float[Tensor, " ... sequence_length d_k"]:
    """
    Run RoPE for a given input tensor.

    Args:
        d_k (int): Embedding dimension size for the query or key tensor.
        theta (float): RoPE parameter.
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        in_query_or_key (Float[Tensor, "... sequence_length d_k"]): Input tensor to run RoPE on.
        token_positions (Int[Tensor, "... sequence_length"]): Tensor of shape (batch_size, sequence_length) with the token positions
    Returns:
        Float[Tensor, " ... sequence_length d_k"]: Tensor with RoPEd input.
    """
    rope = CustomRoPE(theta=theta,d_k=d_k,max_seq_len=max_seq_len)
    return rope(in_query_or_key,token_positions)

class TransformerLM(nn.Module):
    def __init__(self,vocab_size:int,context_length:int,num_layers:int, d_model: int, num_heads: int, d_ff: int, theta: float,use_rope:bool=True,dtype:torch.dtype=torch.float32,device:str="cpu",eps:float=1e-5):
        '''
        vocab_size: int The size of the vocabulary, necessary for determining the dimensionality of the token embedding matrix.
        context_length: int The maximum context length, necessary for determining the dimensionality of the position embedding matrix.
        num_layers: int The number of Transformer blocks to use.
        '''
        super(TransformerLM,self).__init__()
        self.device = device
        self.dtype = dtype
        # BPETokenizer(vocab=vocab,merges=merges)
        self.token_embeddings = CustomEmbedding(num_embeddings=vocab_size,embedding_dim=d_model,device=self.device,dtype=self.dtype)
        layers = []
        for num_layer in range(num_layers):
            layers.append(
                TransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    max_seq_len=context_length,
                    theta=theta,
                    dtype=dtype,
                    device=device,
                    use_rope=use_rope,
                )
            )
        self.layers = nn.ModuleList(layers)
        self.ln_final = CustomRMSNorm(d_model=d_model,eps=eps,device=self.device,dtype=self.dtype)
        self.lm_head = nn.Linear(in_features=d_model,out_features=vocab_size,bias=False,device=self.device,dtype=self.dtype)

    def forward(self,x:torch.Tensor,token_positions:torch.Tensor|None=None,causal:bool=True):
        x = self.token_embeddings(x)
        for layer in self.layers:
            x = layer(x,token_positions=token_positions,causal=causal)
        x = self.lm_head(self.ln_final(x))
        return x

def run_transformer_block(
    d_model: int,
    num_heads: int,
    d_ff: int,
    max_seq_len: int,
    theta: float,
    weights: dict[str, Tensor],
    in_features: Float[Tensor, " batch sequence_length d_model"],
) -> Float[Tensor, " batch sequence_length d_model"]:
    """
    Given the weights of a pre-norm Transformer block and input features,
    return the output of running the Transformer block on the input features.

    This function should use RoPE.
    Depending on your implementation, you may simply need to pass the relevant args
    to your TransformerBlock constructor, or you may need to initialize your own RoPE
    class and pass that instead.

    Args:
        d_model (int): The dimensionality of the Transformer block input.
        num_heads (int): Number of heads to use in multi-headed attention. `d_model` must be
            evenly divisible by `num_heads`.
        d_ff (int): Dimensionality of the feed-forward inner layer.
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        theta (float): RoPE parameter.
        weights (dict[str, Tensor]):
            State dict of our reference implementation.
            The keys of this dictionary are:
            - `attn.q_proj.weight`
                The query projections for all `num_heads` attention heads.
                Shape is (d_model, d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.q_proj.weight == torch.cat([q_heads.0.weight, ..., q_heads.N.weight], dim=0)`.
            - `attn.k_proj.weight`
                The key projections for all `num_heads` attention heads.
                Shape is (d_model, d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.k_proj.weight == torch.cat([k_heads.0.weight, ..., k_heads.N.weight], dim=0)`.
            - `attn.v_proj.weight`
                The value projections for all `num_heads` attention heads.
                Shape is (d_model, d_model).
                The rows are ordered by matrices of shape (num_heads, d_v),
                so `attn.v_proj.weight == torch.cat([v_heads.0.weight, ..., v_heads.N.weight], dim=0)`.
            - `attn.output_proj.weight`
                Weight of the multi-head self-attention output projection
                Shape is (d_model, d_model).
            - `ln1.weight`
                Weights of affine transform for the first RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
            - `ffn.w1.weight`
                Weight of the first linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `ffn.w2.weight`
                Weight of the second linear transformation in the FFN.
                Shape is (d_ff, d_model).
            - `ffn.w3.weight`
                Weight of the third linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `ln2.weight`
                Weights of affine transform for the second RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
        in_features (Float[Tensor, "batch sequence_length d_model"]):
            Tensor to run your implementation on.

    Returns:
        Float[Tensor, "batch sequence_length d_model"] Tensor with the output of
        running the Transformer block on the input features while using RoPE.
    """
    device,dtype=in_features.device,in_features.dtype
    transformer_block = TransformerBlock(
        d_model=d_model,
        d_ff=d_ff,
        num_heads=num_heads,
        max_seq_len=max_seq_len,
        theta=theta,
        dtype=dtype,
        device=device,
    )
    transformer_block.load_state_dict(state_dict=weights,strict=False)
    token_positions = torch.arange(in_features.shape[1],dtype=torch.long).expand(in_features.shape[0],-1)
    output = transformer_block(in_features,token_positions=token_positions)
    return output

def run_transformer_lm(
    vocab_size: int,
    context_length: int,
    d_model: int,
    num_layers: int,
    num_heads: int,
    d_ff: int,
    rope_theta: float,
    weights: dict[str, Tensor],
    in_indices: Int[Tensor, " batch_size sequence_length"],
) -> Float[Tensor, " batch_size sequence_length vocab_size"]:
    """Given the weights of a Transformer language model and input indices,
    return the output of running a forward pass on the input indices.

    This function should use RoPE.

    Args:
        vocab_size (int): The number of unique items in the output vocabulary to be predicted.
        context_length (int): The maximum number of tokens to process at once.
        d_model (int): The dimensionality of the model embeddings and sublayer outputs.
        num_layers (int): The number of Transformer layers to use.
        num_heads (int): Number of heads to use in multi-headed attention. `d_model` must be
            evenly divisible by `num_heads`.
        d_ff (int): Dimensionality of the feed-forward inner layer (section 3.3).
        rope_theta (float): The RoPE $\Theta$ parameter.
        weights (dict[str, Tensor]):
            State dict of our reference implementation. {num_layers} refers to an
            integer between `0` and `num_layers - 1` (the layer index).
            The keys of this dictionary are:
            - `token_embeddings.weight`
                Token embedding matrix. Shape is (vocab_size, d_model).
            - `layers.{num_layers}.attn.q_proj.weight`
                The query projections for all `num_heads` attention heads.
                Shape is (num_heads * (d_model / num_heads), d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.q_proj.weight == torch.cat([q_heads.0.weight, ..., q_heads.N.weight], dim=0)`.
            - `layers.{num_layers}.attn.k_proj.weight`
                The key projections for all `num_heads` attention heads.
                Shape is (num_heads * (d_model / num_heads), d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.k_proj.weight == torch.cat([k_heads.0.weight, ..., k_heads.N.weight], dim=0)`.
            - `layers.{num_layers}.attn.v_proj.weight`
                The value projections for all `num_heads` attention heads.
                Shape is (num_heads * (d_model / num_heads), d_model).
                The rows are ordered by matrices of shape (num_heads, d_v),
                so `attn.v_proj.weight == torch.cat([v_heads.0.weight, ..., v_heads.N.weight], dim=0)`.
            - `layers.{num_layers}.attn.output_proj.weight`
                Weight of the multi-head self-attention output projection
                Shape is ((d_model / num_heads) * num_heads, d_model).
            - `layers.{num_layers}.ln1.weight`
                Weights of affine transform for the first RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
            - `layers.{num_layers}.ffn.w1.weight`
                Weight of the first linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `layers.{num_layers}.ffn.w2.weight`
                Weight of the second linear transformation in the FFN.
                Shape is (d_ff, d_model).
            - `layers.{num_layers}.ffn.w3.weight`
                Weight of the third linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `layers.{num_layers}.ln2.weight`
                Weights of affine transform for the second RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
            - `ln_final.weight`
                Weights of affine transform for RMSNorm applied to the output of the final transformer block.
                Shape is (d_model, ).
            - `lm_head.weight`
                Weights of the language model output embedding.
                Shape is (vocab_size, d_model).
        in_indices (Int[Tensor, "batch_size sequence_length"]) Tensor with input indices to run the language model on. Shape is (batch_size, sequence_length), where
            `sequence_length` is at most `context_length`.

    Returns:
        Float[Tensor, "batch_size sequence_length vocab_size"]: Tensor with the predicted unnormalized
        next-word distribution for each token.
    """
    dtype,device = torch.float32, "cpu"
    model = TransformerLM(
        vocab_size=vocab_size,
        context_length=context_length,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        d_ff=d_ff,
        theta=rope_theta,
        use_rope=True,
        eps=1e-5,
        dtype=dtype,
        device=device
    )
    model.load_state_dict(weights,strict=False)
    token_positions = torch.arange(0,in_indices.shape[-1],dtype=torch.long,).expand(in_indices.shape[0],-1)
    return model(in_indices,token_positions)

def run_rmsnorm(
    d_model: int,
    eps: float,
    weights: Float[Tensor, " d_model"],
    in_features: Float[Tensor, " ... d_model"],
) -> Float[Tensor, " ... d_model"]:
    """Given the weights of a RMSNorm affine transform,
    return the output of running RMSNorm on the input features.

    Args:
        d_model (int): The dimensionality of the RMSNorm input.
        eps: (float): A value added to the denominator for numerical stability.
        weights (Float[Tensor, "d_model"]): RMSNorm weights.
        in_features (Float[Tensor, "... d_model"]): Input features to run RMSNorm on. Can have arbitrary leading
            dimensions.

    Returns:
        Float[Tensor,"... d_model"]: Tensor of with the same shape as `in_features` with the output of running
        RMSNorm of the `in_features`.
    """
    rms_layer = CustomRMSNorm(d_model=d_model,eps=eps,)
    rms_layer.weight = nn.Parameter(weights)
    return rms_layer(in_features)


def run_silu(in_features: Float[Tensor, " ..."]) -> Float[Tensor, " ..."]:
    """Given a tensor of inputs, return the output of applying SiLU
    to each element.

    Args:
        in_features(Float[Tensor, "..."]): Input features to run SiLU on. Shape is arbitrary.

    Returns:
        Float[Tensor,"..."]: of with the same shape as `in_features` with the output of applying
        SiLU to each element.
    """
    return silu(in_features)
   

def get_batch(dataset:npt.NDArray,batch_size:int,contenxt_length:int,device:str):
    batch_x,batch_y = [], []
    for batch_id in range(batch_size):
        data_index = random.randint(0,len(dataset)-contenxt_length-1)
        X = dataset[data_index:data_index+contenxt_length]
        Y = dataset[data_index+1:data_index+contenxt_length+1]
        batch_x.append(torch.from_numpy(X).to(torch.long).to(device))
        batch_y.append(torch.from_numpy(Y).to(torch.long).to(device))
    return torch.stack(batch_x,dim=0),torch.stack(batch_y,dim=0)


def run_get_batch(
    dataset: npt.NDArray, batch_size: int, context_length: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Given a dataset (a 1D numpy array of integers) and a desired batch size and
    context length, sample language modeling input sequences and their corresponding
    labels from the dataset.

    Args:
        dataset (np.array): 1D numpy array of integer token IDs in the dataset.
        batch_size (int): Desired batch size to sample.
        context_length (int): Desired context length of each sampled example.
        device (str): PyTorch device string (e.g., 'cpu' or 'cuda:0') indicating the device
            to place the sampled input sequences and labels on.

    Returns:
        Tuple of torch.LongTensors of shape (batch_size, context_length). The first tuple item
        is the sampled input sequences, and the second tuple item is the corresponding
        language modeling labels.
    """
    return get_batch(dataset,batch_size,context_length,device=device)


def run_softmax(in_features: Float[Tensor, " ..."], dim: int) -> Float[Tensor, " ..."]:
    """
    Given a tensor of inputs, return the output of softmaxing the given `dim`
    of the input.

    Args:
        in_features (Float[Tensor, "..."]): Input features to softmax. Shape is arbitrary.
        dim (int): Dimension of the `in_features` to apply softmax to.

    Returns:
        Float[Tensor, "..."]: Tensor of with the same shape as `in_features` with the output of
        softmax normalizing the specified `dim`.
    """
    return custom_softmax(x=in_features,dim=dim)

class CustomCrossEntropy(nn.Module):
    def __init__(self):
        super(CustomCrossEntropy,self).__init__()
    
    def forward(self,inputs:torch.FloatTensor,targets:torch.IntTensor,reduce="mean"):
        m_inputs = inputs - inputs.max(-1)[0].unsqueeze(-1)
        log_sum = torch.sum(torch.exp(m_inputs),dim=-1)
        ce = torch.log(log_sum)-torch.gather(m_inputs,-1,targets.unsqueeze(-1))
        if reduce=="mean":
            ce = ce.mean()
        elif reduce=="sum":
            ce = ce.sum()
        return ce

class CustomSGD(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3):
        defaults = {"lr":lr}
        super().__init__(params, defaults)
    
    def step(self,closure:Optional[Callable]=None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                t = state.get("t",0)
                grad = p.grad.data
                p.data -= lr / math.sqrt(t+1) * grad
                state["t"] = t + 1
        return loss

class CustomAdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3,betas=(0.9,0.999),weight_decay=1.0,eps=1e-8):
        defaults = {"lr":lr,"betas":betas,"weight_decay":weight_decay,"eps":eps}
        super().__init__(params, defaults)
    
    def step(self,closure:Optional[Callable]=None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta1,beta2 = group["betas"]
            weight_decay = group["weight_decay"]
            eps = group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.data
                state = self.state[p]
                t = state.get("t",0) + 1
                m = state.get("m",torch.zeros_like(p,dtype=p.dtype,device=p.device))
                v = state.get("v",torch.zeros_like(p,dtype=p.dtype,device=p.device))
                m = beta1 * m + (1-beta1) * grad
                v = beta2 * v + (1-beta2) * (grad ** 2)
                lr_new = lr * math.sqrt(1-(beta2**t))/(1-(beta1**t))
                p.data = p.data - lr_new * m / (torch.sqrt(v)+eps) 
                p.data = p.data - lr * weight_decay * p.data
                state["t"] = t
                state["m"] = m
                state["v"] = v
        return loss
    
class CustomLRCosineSchedule(nn.Module):
    def __init__(self, warmup_iters:int, cosine_cycle_iters:int,max_learning_rate:float,min_learning_rate:float):
        super(CustomLRCosineSchedule,self).__init__()
        self.warmup_iters = warmup_iters
        self.cosine_cycle_iters = cosine_cycle_iters
        self.max_learning_rate = max_learning_rate
        self.min_learning_rate = min_learning_rate

    def step(self,t):
        if t < self.warmup_iters:
            lr = t / self.warmup_iters * self.max_learning_rate
        elif t < self.cosine_cycle_iters:
            lr = self.min_learning_rate + 0.5 * (1 + math.cos((t-self.warmup_iters)/(self.cosine_cycle_iters-self.warmup_iters)*math.pi))  * (self.max_learning_rate-self.min_learning_rate)
        else:
            lr = self.min_learning_rate
        return lr


def run_cross_entropy(
    inputs: Float[Tensor, " batch_size vocab_size"], targets: Int[Tensor, " batch_size"]
) -> Float[Tensor, ""]:
    """Given a tensor of inputs and targets, compute the average cross-entropy
    loss across examples.

    Args:
        inputs (Float[Tensor, "batch_size vocab_size"]): inputs[i][j] is the
            unnormalized logit of jth class for the ith example.
        targets (Int[Tensor, "batch_size"]): Tensor of shape (batch_size,) with the index of the correct class.
            Each value must be between 0 and `num_classes - 1`.

    Returns:
        Float[Tensor, ""]: The average cross-entropy loss across examples.
    """
    return CustomCrossEntropy()(inputs,targets)

def custom_gradient_clipping(parameters:Iterable[torch.nn.Parameter],max_l2_norm: float,eps:float=1e-6):
    grads = [p.grad for p in parameters if p.grad is not None]
    grad_sum_norm = torch.sqrt(sum(torch.sum(grad**2) for grad in grads))
    clip_coef = max_l2_norm / (grad_sum_norm+eps)
    for g in grads:
        g.mul_(clip_coef)

def run_gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float) -> None:
    """Given a set of parameters, clip their combined gradients to have l2 norm at most max_l2_norm.

    Args:
        parameters (Iterable[torch.nn.Parameter]): collection of trainable parameters.
        max_l2_norm (float): a positive value containing the maximum l2-norm.

    The gradients of the parameters (parameter.grad) should be modified in-place.
    """
    custom_gradient_clipping(parameters=parameters,max_l2_norm=max_l2_norm)


def get_adamw_cls() -> Any:
    """
    Returns a torch.optim.Optimizer that implements AdamW.
    """
    return CustomAdamW


def run_get_lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
):
    """
    Given the parameters of a cosine learning rate decay schedule (with linear
    warmup) and an iteration number, return the learning rate at the given
    iteration under the specified schedule.

    Args:
        it (int): Iteration number to get learning rate for.
        max_learning_rate (float): alpha_max, the maximum learning rate for
            cosine learning rate schedule (with warmup).
        min_learning_rate (float): alpha_min, the minimum / final learning rate for
            the cosine learning rate schedule (with warmup).
        warmup_iters (int): T_w, the number of iterations to linearly warm-up
            the learning rate.
        cosine_cycle_iters (int): T_c, the number of cosine annealing iterations.

    Returns:
        Learning rate at the given iteration under the specified schedule.
    """
    sche = CustomLRCosineSchedule(max_learning_rate=max_learning_rate,min_learning_rate=min_learning_rate,warmup_iters=warmup_iters,cosine_cycle_iters=cosine_cycle_iters)
    return sche.step(it)


def run_save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes],
):
    """
    Given a model, optimizer, and an iteration number, serialize them to disk.

    Args:
        model (torch.nn.Module): Serialize the state of this model.
        optimizer (torch.optim.Optimizer): Serialize the state of this optimizer.
        iteration (int): Serialize this value, which represents the number of training iterations
            we've completed.
        out (str | os.PathLike | BinaryIO | IO[bytes]): Path or file-like object to serialize the model, optimizer, and iteration to.
    """
    torch.save({
        "model":model.state_dict(),
        "optimizer":optimizer.state_dict(),
        "iteration":iteration,
    },out)


def run_load_checkpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> int:
    """
    Given a serialized checkpoint (path or file-like object), restore the
    serialized state to the given model and optimizer.
    Return the number of iterations that we previously serialized in
    the checkpoint.

    Args:
        src (str | os.PathLike | BinaryIO | IO[bytes]): Path or file-like object to serialized checkpoint.
        model (torch.nn.Module): Restore the state of this model.
        optimizer (torch.optim.Optimizer): Restore the state of this optimizer.
    Returns:
        int: the previously-serialized number of iterations.
    """
    state_dict = torch.load(src)
    model.load_state_dict(state_dict["model"])
    optimizer.load_state_dict(state_dict["optimizer"])
    iteration = state_dict["iteration"]
    return iteration


def get_tokenizer(
    vocab: dict[int, bytes],
    merges: list[tuple[bytes, bytes]],
    special_tokens: list[str] | None = None,
) -> Any:
    """Given a vocabulary, a list of merges, and a list of special tokens,
    return a BPE tokenizer that uses the provided vocab, merges, and special tokens.

    Args:
        vocab (dict[int, bytes]): The tokenizer vocabulary, a mapping from int (token ID in the vocabulary)
            to bytes (token bytes)
        merges (list[tuple[bytes, bytes]]): BPE merges. Each list item is a tuple of bytes (<token1>, <token2>),
            representing that <token1> was merged with <token2>.
            Merges are ordered by order of creation.
        special_tokens (list[str] | None): A list of string special tokens for the tokenizer. These strings will never
            be split into multiple tokens, and will always be kept as a single token.

    Returns:
        A BPE tokenizer that uses the provided vocab, merges, and special tokens.
    """
    bpe_toknizer = BPETokenizer(vocab,merges,special_tokens)
    return bpe_toknizer


def run_train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Given the path to an input corpus, run train a BPE tokenizer and
    output its vocabulary and merges.

    Args:
        input_path (str | os.PathLike): Path to BPE tokenizer training data.
        vocab_size (int): Total number of items in the tokenizer's vocabulary (including special tokens).
        special_tokens (list[str]): A list of string special tokens to be added to the tokenizer vocabulary.
            These strings will never be split into multiple tokens, and will always be
            kept as a single token. If these special tokens occur in the `input_path`,
            they are treated as any other string.

    Returns:
        tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
            vocab:
                The trained tokenizer vocabulary, a mapping from int (token ID in the vocabulary)
                to bytes (token bytes)
            merges:
                BPE merges. Each list item is a tuple of bytes (<token1>, <token2>),
                representing that <token1> was merged with <token2>.
                Merges are ordered by order of creation.
    """
    return train_bpe(input_path=input_path,vocab_size=vocab_size,special_tokens=special_tokens,**kwargs)
