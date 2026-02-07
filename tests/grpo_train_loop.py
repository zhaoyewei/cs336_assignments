# grpo_train_loop
# GRPO 相关超参数
import torch
import json
from typing import Literal
from torch.utils.data import Dataset,DataLoader
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from adapters import grpo_microbatch_train_step, tokenize_prompt_and_output, compute_group_normalized_rewards
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn
from torch.nn.utils.rnn import pad_sequence

n_grpo_steps: int = 200
learning_rate: float = 1e-5
advantage_eps: float = 1e-6

# Rollout（采样）配置
rollout_batch_size: int = 256
group_size: int = 8
sampling_temperature: float = 1.0
sampling_min_tokens: int = 4      # As in Expiter, disallow empty string responses
sampling_max_tokens: int = 1024

# 训练配置（On-policy）
epochs_per_rollout_batch: int = 1   # 每个 rollout batch 只训练 1 轮
train_batch_size: int = 256         # 训练批大小（等于 rollout_batch_size，符合 on-policy）
gradient_accumulation_steps: int = 128  # 微批次累积步数
# => microbatch size = train_batch_size // gradient_accumulation_steps = 2
gpu_memory_utilization: float = 0.85

# 损失函数类型
loss_type: Literal["no_baseline", "reinforce_with_baseline", "grpo_clip"] = "reinforce_with_baseline"

# 是否对优势函数做标准化
device = "cpu"
use_std_normalization: bool = True

policy = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-Math-1.5B",attn_implementation="eager",device_map=device,torch_dtype="auto")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Math-1.5B")
tokenizer.padding_side="left"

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
        prompt_strs.append(f"please answer question:{q}. Please put your final answer in <answer></answer>")
        response_strs.append(a)
    # output = tokenize_prompt_and_output(prompt_strs,response_strs,tokenizer)
    # prompt_ids = []
    # output_ids = []
    # for i,(prompt_str,output_str) in enumerate(zip(prompt_strs,response_strs)):
    #     prompt_id = tokenizer.encode(prompt_str,add_special_tokens=False)
    #     output_id = tokenizer.encode(output_str,add_special_tokens=False)
    #     prompt_ids.append(torch.tensor(prompt_id,dtype=torch.long))
    #     output_ids.append(torch.tensor(output_id,dtype=torch.long))
    # pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    # prompt_ids = pad_sequence(prompt_ids,batch_first=True,padding_value=pad_id,padding_side="left")
    # output_ids = pad_sequence(output_ids,batch_first=True,padding_value=pad_id,padding_side="left")
    prompt_ids = tokenizer(prompt_strs,padding=True,return_tensors="pt",)["input_ids"].long()
    output_ids = tokenizer(response_strs,padding=True,return_tensors="pt",)["input_ids"].long()
    return prompt_ids,output_ids
dataset = Dataset()
train_loader = iter(DataLoader(dataset,batch_size=4,collate_fn=collate_fn))

# 优化器
optimizer = torch.optim.AdamW(
    policy.parameters(),
    lr=learning_rate,
    weight_decay=0.0,
    betas=(0.9, 0.95),
)

micro_train_batch_size = train_batch_size // gradient_accumulation_steps
n_microbatches_per_rollout_batch = rollout_batch_size // micro_train_batch_size
for _grpo_step in range(n_grpo_steps):
    train_batch = next(train_loader)
    input_ids:torch.Tensor = train_batch["input_ids"].to(device)
    labels:torch.Tensor = train_batch["labels"].to(device)
    # response_mask:torch.Tensor = train_batch["response_mask"].to(device)
    repeated_input_ids = input_ids.repeat_interleave(group_size,dim=0)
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
    # 2. 获取 transition_scores
    transition_scores = policy.compute_transition_scores(
        outputs.sequences, outputs.scores, normalize_logits=True
    )
    old_log_probs = transition_scores
    old_log_probs_pos = outputs.sequences
    # output_logits = outputs.scores
    # old_log_probs = [F.log_softmax(output_logit,dim=-1) for output_logit in output_logits]
    # # rollout_batch_size, sequence_length
    # old_log_probs_pos = torch.concat([old_log_prob.max(dim=-1)[1].unsqueeze(1) for old_log_prob in old_log_probs],axis=1)
    # old_log_probs = torch.concat([old_log_prob.max(dim=-1)[0].unsqueeze(1) for old_log_prob in old_log_probs],axis=1)

    output_ids = outputs.sequences[:,repeated_input_ids.shape[1]:]
    rollout_responses = tokenizer.batch_decode(output_ids,skip_special_tokens=True)
    ground_truth = tokenizer.batch_decode(labels)

    # torch.Tensor of shape (rollout_batch_size,): group-normalized rewards for each rollout response.
    # torch.Tensor of shape (rollout_batch_size,): raw rewards for each rollout response.
    advantages_tensor, raw_rewards_tensor, metadata = compute_group_normalized_rewards(reward_fn=r1_zero_reward_fn,group_size=group_size,advantage_eps=advantage_eps,normalize_by_std=use_std_normalization,rollout_responses=rollout_responses,repeated_ground_truths=ground_truth)

    full_input_ids = []
    response_masks = []
    full_old_log_probs = []
    full_old_log_probs_pos = []
    for _rollout_batch_idx in range(len(repeated_input_ids)):
        prompt_ids = repeated_input_ids[_rollout_batch_idx]
        prompt_ids = prompt_ids[prompt_ids != tokenizer.pad_token_id]
        output_ids = outputs.sequences[_rollout_batch_idx,repeated_input_ids.shape[1]:]
        mask = [0] * len(prompt_ids) + [1] * len(output_ids)
        mask = torch.tensor(mask).long()
        input_id = torch.concat([prompt_ids,output_ids])
        input_old_log_prob = torch.cat([torch.zeros((len(prompt_ids)),dtype=torch.float32),old_log_probs[_rollout_batch_idx]])
        input_old_log_prob_pos = torch.cat([prompt_ids,old_log_probs_pos[_rollout_batch_idx]])
        full_input_ids.append(input_id)
        response_masks.append(mask)
        full_old_log_probs.append(input_old_log_prob)
        full_old_log_probs_pos.append(input_old_log_prob_pos)
    full_input_ids = pad_sequence(full_input_ids,batch_first=True,padding_value=tokenizer.pad_token_id,padding_side="right")
    response_masks = pad_sequence(response_masks,batch_first=True,padding_value=tokenizer.pad_token_id,padding_side="right")
    full_old_log_probs = pad_sequence(full_old_log_probs,batch_first=True,padding_value=0,padding_side="right")
    full_old_log_probs_pos = pad_sequence(full_old_log_probs_pos,batch_first=True,padding_value=tokenizer.pad_token_id,padding_side="right")

    grpo_input_ids = full_input_ids[:,:-1]
    grpo_output_ids = full_input_ids[:,1:]
    grpo_response_mask = response_masks[:,1:]
    grpo_old_log_probs = full_old_log_probs[:,1:]
    grpo_old_log_probs_pos = full_old_log_probs_pos[:,1:]

    policy_output = policy(grpo_input_ids)
    logits = policy_output.logits
    log_probs = F.log_softmax(logits,dim=-1)
    log_probs = torch.gather(log_probs,dim=-1,index=grpo_old_log_probs_pos.unsqueeze(-1)).squeeze(-1).to(torch.float32)
    
    # policy_loss has backward here
    policy_loss,_= grpo_microbatch_train_step(log_probs,grpo_response_mask,gradient_accumulation_steps,loss_type,raw_rewards=raw_rewards_tensor,advantages=advantages_tensor,old_log_probs=grpo_old_log_probs,cliprange=1.0)

    # === 安全性断言（Sanity Checks）===
    assert train_batch_size % gradient_accumulation_steps == 0, (
        "train_batch_size must be divisible by gradient_accumulation_steps"
    )

    assert rollout_batch_size % group_size == 0, (
        "rollout_batch_size must be divisible by group_size"
    )
    n_prompts_per_rollout_batch = rollout_batch_size // group_size

    assert train_batch_size >= group_size, (
        "train_batch_size must be greater than or equal to group_size"
    )
    if _grpo_step % 5 == 0:
        print(policy_loss)
        optimizer.step()
        optimizer.zero_grad()
