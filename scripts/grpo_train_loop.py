# grpo_train_loop
# GRPO 相关超参数
import sys
sys.path.append(".")
import torch
import json
from typing import Literal
from torch.utils.data import Dataset,DataLoader
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from tests.adapters import grpo_microbatch_train_step, tokenize_prompt_and_output, compute_group_normalized_rewards,load_format_prompt_str
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn
from torch.nn.utils.rnn import pad_sequence

n_grpo_steps: int = 200
learning_rate: float = 1e-5
advantage_eps: float = 1e-6

# Rollout（采样）配置
rollout_batch_size: int = 8
group_size: int = 4
sampling_temperature: float = 1.0
sampling_min_tokens: int = 4      # As in Expiter, disallow empty string responses
sampling_max_tokens: int = 1024

# 训练配置（On-policy）
epochs_per_rollout_batch: int = 1   # 每个 rollout batch 只训练 1 轮
train_batch_size: int = 8         # 训练批大小（等于 rollout_batch_size，符合 on-policy）
gradient_accumulation_steps: int = 4  # 微批次累积步数
# => microbatch size = train_batch_size // gradient_accumulation_steps = 2
gpu_memory_utilization: float = 0.85

# 损失函数类型
loss_type: Literal["no_baseline", "reinforce_with_baseline", "grpo_clip"] = "reinforce_with_baseline"

# 是否对优势函数做标准化
device = "cuda"
dtype = torch.bfloat16
use_std_normalization: bool = True

policy = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-Math-1.5B",attn_implementation="eager",device_map=device,torch_dtype=dtype)
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Math-1.5B")
tokenizer.padding_side="left"
format_prompt_str = load_format_prompt_str()

class Dataset(Dataset):
    def __init__(self,):
        with open("data/gsm8k/train.jsonl","r") as f:
            self.data = f.readlines()
    def __len__(self):
        return len(self.data)
    def __getitem__(self, index):
        data=json.loads(self.data[index])
        q,a = data["question"],data["answer"]
        return q,a
def collate_fn(batch):
    prompt_strs,response_strs = [],[]
    for q,a in batch:
        prompt_strs.append(format_prompt_str.format(question=q))
        response_strs.append(a)
    prompt_ids = tokenizer(prompt_strs,padding=True,return_tensors="pt",)["input_ids"].long()
    output_ids = tokenizer(response_strs,padding=True,return_tensors="pt",)["input_ids"].long()
    return {
        "input_ids":prompt_ids,
        "label_ids":output_ids, 
        "input_strs":prompt_strs,
        "label_strs":response_strs
    }

# 优化器
optimizer = torch.optim.AdamW(
    policy.parameters(),
    lr=learning_rate,
    weight_decay=0.0,
    betas=(0.9, 0.95),
)

n_prompts_per_rollout_batch = rollout_batch_size // group_size
micro_train_batch_size = train_batch_size // gradient_accumulation_steps
n_microbatches_per_rollout_batch = rollout_batch_size // micro_train_batch_size

dataset = Dataset()
dataloader = DataLoader(dataset,batch_size=n_prompts_per_rollout_batch,collate_fn=collate_fn)
train_loader = iter(dataloader)

for _grpo_step in range(n_grpo_steps):
    try:
        train_batch = next(train_loader)
    except StopIteration:
        train_loader = iter(dataloader)
        train_batch = next(train_loader)
    input_ids:torch.Tensor = train_batch["input_ids"].to(device)
    label_ids:torch.Tensor = train_batch["label_ids"].to(device)
    input_strs:list[str] = train_batch["input_strs"]
    label_strs:list[str] = train_batch["label_strs"]

    repeated_input_ids = input_ids.repeat_interleave(group_size,dim=0)
    repeated_label_ids = label_ids.repeat_interleave(group_size,dim=0)
    repeated_input_strs = [_input_str for _input_str in input_strs for _ in range(group_size)]
    repeated_label_strs = [_label_str for _label_str in label_strs for _ in range(group_size)]

    with torch.no_grad():
        outputs = policy.generate(
            input_ids=repeated_input_ids,
            max_new_tokens=sampling_max_tokens,
            do_sample=True,
            temperature=sampling_temperature,
            pad_token_id=tokenizer.pad_token_id,
            return_dict_in_generate=True, 
            output_scores=True
        )
    repeated_input_ids = repeated_input_ids.to("cpu")
    repeated_label_ids = repeated_label_ids.to("cpu")
    outputs_token_ids = outputs.sequences[:,input_ids.shape[1]:].to("cpu")

    # sequence_length-input_ids.shape[1], (rollout_batch_size, vocab_size,)
    output_logits = [output_logit.to("cpu") for output_logit in outputs.scores]
    del outputs
    old_log_probs = [F.log_softmax(output_logit,dim=-1) for output_logit in output_logits]
    old_log_probs = torch.stack(old_log_probs,dim=0).transpose(1,0)
    old_log_probs = torch.concat([old_log_prob.gather(-1,token_ids.unsqueeze(1)).transpose(1,0) for old_log_prob,token_ids in zip(old_log_probs,outputs_token_ids)],axis=0)
    old_log_probs = old_log_probs.detach()
    # old_log_probs = old_log_probs.to(device)

    rollout_responses = tokenizer.batch_decode(outputs_token_ids,skip_special_tokens=True)
    ground_truth = repeated_label_strs

    
    advantages_tensor, raw_rewards_tensor, metadata = compute_group_normalized_rewards(reward_fn=r1_zero_reward_fn,
    group_size=group_size,advantage_eps=advantage_eps,normalize_by_std=use_std_normalization,
    rollout_responses=rollout_responses,repeated_ground_truths=ground_truth)
    for _microbatch_step_per_rollout_batch in range(n_microbatches_per_rollout_batch):
        rollout_train_step_advantages_tensor = advantages_tensor[_microbatch_step_per_rollout_batch*micro_train_batch_size:(_microbatch_step_per_rollout_batch+1)*micro_train_batch_size].unsqueeze(-1).to(device)
        rollout_train_step_raw_rewards_tensor = raw_rewards_tensor[_microbatch_step_per_rollout_batch*micro_train_batch_size:(_microbatch_step_per_rollout_batch+1)*micro_train_batch_size].unsqueeze(-1).to(device)
        rollout_train_step_ground_truth = ground_truth[_microbatch_step_per_rollout_batch*micro_train_batch_size:(_microbatch_step_per_rollout_batch+1)*micro_train_batch_size]
        rollout_train_step_old_log_probs = old_log_probs[_microbatch_step_per_rollout_batch*micro_train_batch_size:(_microbatch_step_per_rollout_batch+1)*micro_train_batch_size].to(device)

        rollout_train_step_input_ids = repeated_input_ids[_microbatch_step_per_rollout_batch*micro_train_batch_size:(_microbatch_step_per_rollout_batch+1)*micro_train_batch_size].to(device)
        rollout_trian_step_outputs_token_ids = outputs_token_ids[_microbatch_step_per_rollout_batch*micro_train_batch_size:(_microbatch_step_per_rollout_batch+1)*micro_train_batch_size].to(device)
        rollout_train_step_input_strs = repeated_input_strs[_microbatch_step_per_rollout_batch*micro_train_batch_size:(_microbatch_step_per_rollout_batch+1)*micro_train_batch_size]
        rollout_train_step_responses = rollout_responses[_microbatch_step_per_rollout_batch*micro_train_batch_size:(_microbatch_step_per_rollout_batch+1)*micro_train_batch_size]

        # rollout_train_step_old_log_probs_fill = torch.zeros((micro_train_batch_size,rollout_train_step_input_ids.shape[1])).to(device)
        # rollout_train_step_output_token_ids_fill = torch.zeros((micro_train_batch_size,rollout_train_step_input_ids.shape[1])).long().to(device)
        # rollout_train_step_response_mask_input = torch.zeros((micro_train_batch_size,rollout_train_step_input_ids.shape[1])).long().to(device)
        # rollout_train_step_response_mask_output = torch.ones((micro_train_batch_size,rollout_trian_step_outputs_token_ids.shape[1])).long().to(device)

        # rollout_train_step_old_log_probs = torch.concat([rollout_train_step_old_log_probs_fill,rollout_train_step_old_log_probs],dim=-1)
        # rollout_trian_step_outputs_token_ids_fill = torch.concat([rollout_train_step_output_token_ids_fill,rollout_trian_step_outputs_token_ids,],dim=-1)

        # rollout_train_step_response_mask = torch.concat([rollout_train_step_response_mask_input,rollout_train_step_response_mask_output],dim=-1)
        rollout_train_step_input_response_ids = torch.concat([rollout_train_step_input_ids,rollout_trian_step_outputs_token_ids],dim=-1)

        
        rollout_train_step_output = policy(rollout_train_step_input_response_ids)
        rollout_train_step_logits = rollout_train_step_output.logits
        rollout_train_step_logits = rollout_train_step_logits[:,rollout_train_step_input_ids.shape[1]-1:-1]
        rollout_train_step_log_probs = F.log_softmax(rollout_train_step_logits,dim=-1)
        rollout_train_step_log_probs = torch.gather(rollout_train_step_log_probs,dim=-1,
            index=rollout_trian_step_outputs_token_ids.unsqueeze(-1)).squeeze(-1).to(torch.float32)
        
        rollout_train_step_response_mask = torch.ones_like(rollout_trian_step_outputs_token_ids).long().to(device)
        rollout_train_step_response_mask[rollout_trian_step_outputs_token_ids==tokenizer.pad_token_id] = 0
        
        # print(rollout_train_step_log_probs.shape,rollout_train_step_response_mask.shape,rollout_train_step_raw_rewards_tensor.shape,rollout_train_step_advantages_tensor.shape,rollout_train_step_old_log_probs.shape)
        policy_loss,_= grpo_microbatch_train_step(rollout_train_step_log_probs,rollout_train_step_response_mask,gradient_accumulation_steps,loss_type,
            raw_rewards=rollout_train_step_raw_rewards_tensor,advantages=rollout_train_step_advantages_tensor,
            old_log_probs=rollout_train_step_old_log_probs,cliprange=1.0)

    # === 安全性断言（Sanity Checks）===
    assert train_batch_size % gradient_accumulation_steps == 0, (
        "train_batch_size must be divisible by gradient_accumulation_steps"
    )

    assert rollout_batch_size % group_size == 0, (
        "rollout_batch_size must be divisible by group_size"
    )
    

    assert train_batch_size >= group_size, (
        "train_batch_size must be greater than or equal to group_size"
    )
    # if (_grpo_step * n_microbatches_per_rollout_batch + _microbatch_step_per_rollout_batch) % gradient_accumulation_steps == 0:
    print(policy_loss)
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
    optimizer.step()
    optimizer.zero_grad()
    torch.cuda.empty_cache()