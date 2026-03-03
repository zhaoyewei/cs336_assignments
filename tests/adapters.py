from __future__ import annotations

import os
from typing import Any, Callable, Literal

import random
import json
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import Dataset, DataLoader
from transformers import PreTrainedTokenizerBase
from torch.nn.utils.rnn import pad_sequence

def load_format_prompt_str(path="cs336_alignment/prompts/r1_zero.prompt"):
    with open(path,"r") as f:
        return f.read()

def tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer: PreTrainedTokenizerBase,
):
    prompt_ids = []
    masks = []
    for i,(prompt_str,output_str) in enumerate(zip(prompt_strs,output_strs)):
        prompt_id = tokenizer.encode(prompt_str,add_special_tokens=False)
        output_id = tokenizer.encode(output_str,add_special_tokens=False)
        mask = [0] * len(prompt_id) + [1] * len(output_id)
        input_id = prompt_id + output_id
        prompt_ids.append(torch.tensor(input_id,dtype=torch.long))
        masks.append(torch.tensor(mask,dtype=torch.long))
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    input_ids = pad_sequence(prompt_ids,batch_first=True,padding_value=pad_id)
    #mask要用0填充
    response_mask = pad_sequence(masks,batch_first=True,padding_value=0).to(torch.bool)
    
    result = {
        "input_ids":input_ids[:,:-1],
        "labels":input_ids[:,1:],
        "response_mask":response_mask[:,1:]
    }

    return result

def compute_entropy(logits):
    probs = F.softmax(logits, dim=-1)
    log_probs = torch.log(probs.clamp(min=1e-12))
    return torch.sum(-probs * log_probs, dim=-1)


def get_response_log_probs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool,
) -> dict[str, torch.Tensor]:
    logits = model(input_ids).logits
    log_probs = F.log_softmax(logits,dim=-1)
    log_probs = torch.gather(log_probs,dim=-1,index=labels.unsqueeze(-1)).squeeze(-1).to(torch.float32)
    if return_token_entropy:
        token_entropy = compute_entropy(logits).to(torch.float32)
        out = {
            "log_probs":log_probs,
            "token_entropy":token_entropy
        }
    else:
        out = {
            "log_probs":log_probs,
        }

    return out

def run_tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, Tensor]:
    """Tokenize the prompt and output strings, and construct a mask that is 1
    for the response tokens and 0 for other tokens (prompt or padding).

    Args:
        prompt_strs: list[str], the prompt strings.
        output_strs: list[str], the output strings.
        tokenizer: PreTrainedTokenizer, the tokenizer to use.

    Returns:
        dict[str, torch.Tensor]:
            "input_ids": torch.Tensor of shape (batch_size, max(prompt_and_output_lens) - 1):
                the tokenized prompt and output strings, with the final token sliced off.
            "labels": torch.Tensor of shape (batch_size, max(prompt_and_output_lens) - 1):
                shifted input_ids (i.e., the input_ids without the first token).
            "response_mask": torch.Tensor of shape (batch_size, max(prompt_and_output_lens) - 1):
                a mask on the response tokens in `labels`.
    """
    return tokenize_prompt_and_output(prompt_strs,output_strs,tokenizer)


def compute_group_normalized_rewards(
    reward_fn: Callable,
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    advantage_eps: float,
    normalize_by_std: bool,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Args:
        reward_fn: Callable[[str, str], dict[str, float]], 
            scores the rollout responses against the ground truths, 
            producing a dict with keys 
            "reward", "format_reward", and "answer_reward".
        rollout_responses: list[str], rollouts from the policy. 
            The length of this list is 
            `rollout_batch_size = n_prompts_per_rollout_batch * group_size`.
        repeated_ground_truths: list[str], the ground truths for the examples. 
            The length of this list is `rollout_batch_size`, 
            because the ground truth for each example is repeated `group_size` times.
        group_size: int, number of rollouts per group.
        advantage_eps: float, epsilon to avoid division by zero
            during group normalization.
        normalize_by_std: bool, whether to normalize the rewards by
            std(rewards).

    Returns:
        tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
            torch.Tensor of shape (rollout_batch_size,): 
                group-normalized rewards for each rollout response.
            torch.Tensor of shape (rollout_batch_size,): 
                raw rewards for each rollout response.
            dict[str, float]: metadata for the rewards of the rollout batch.
                You may choose what you wish to log here
                (some statistics of the rewards, etc.).
    """
    rollout_batch_size = len(repeated_ground_truths)
    n_prompts_per_rollout_batch = rollout_batch_size // group_size
    advantages = []
    raw_rewards = []
    for _prompt_idx in range(n_prompts_per_rollout_batch):
        reward_dicts = []
        for _group_idx in range(group_size):
            response = rollout_responses[_prompt_idx*group_size + _group_idx]
            ground_truth = repeated_ground_truths[_prompt_idx*group_size + _group_idx]    
            reward_dict = reward_fn(response,ground_truth)
            reward_dicts.append(reward_dict)
        reward_list = [reward_dict["reward"] for reward_dict in reward_dicts]
        rewards = torch.tensor(reward_list,dtype=torch.float32)
        reward_mean = torch.mean(rewards)
        reward_std = torch.std(rewards)
        if normalize_by_std:
            normalized_reward = (rewards - reward_mean) / (reward_std + advantage_eps)
        else:
            normalized_reward = rewards - reward_mean
        advantages.append(normalized_reward)
        raw_rewards.append(rewards)
    advantages_tensor = torch.concat(advantages,dim=0)
    raw_rewards_tensor = torch.concat(raw_rewards,dim=0)
    metadata = {"reward_dicts":reward_dicts}
    return advantages_tensor, raw_rewards_tensor, metadata


def run_compute_group_normalized_rewards(
    reward_fn: Callable,
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    advantage_eps: float,
    normalize_by_std: bool,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Compute rewards for each group of rollout responses, 
    normalized by the group size.

    For more on GRPO, see:
        DeepSeekMath: https://arxiv.org/abs/2402.03300
        DeepSeek-R1: https://arxiv.org/abs/2501.12948

    Args:
        reward_fn: Callable[[str, str], dict[str, float]], 
            scores the rollout responses against the ground truths, 
            producing a dict with keys 
            "reward", "format_reward", and "answer_reward".
        rollout_responses: list[str], rollouts from the policy. 
            The length of this list is 
            `rollout_batch_size = n_prompts_per_rollout_batch * group_size`.
        repeated_ground_truths: list[str], the ground truths for the examples. 
            The length of this list is `rollout_batch_size`, 
            because the ground truth for each example is repeated `group_size` times.
        group_size: int, number of rollouts per group.
        advantage_eps: float, epsilon to avoid division by zero
            during group normalization.
        normalize_by_std: bool, whether to normalize the rewards by
            std(rewards).

    Returns:
        tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
            torch.Tensor of shape (rollout_batch_size,): 
                group-normalized rewards for each rollout response.
            torch.Tensor of shape (rollout_batch_size,): 
                raw rewards for each rollout response.
            dict[str, float]: metadata for the rewards of the rollout batch.
                You may choose what you wish to log here
                (some statistics of the rewards, etc.).
    """
    return compute_group_normalized_rewards(
        reward_fn,
        rollout_responses,
        repeated_ground_truths,
        group_size,
        advantage_eps,
        normalize_by_std,
    )


def run_compute_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Get the entropy of the logits (i.e., entropy of the final dimension)."""
    return compute_entropy(logits)


def run_get_response_log_probs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool,
) -> torch.Tensor:
    """Get the conditional log-probs of the response given the prompt,
        and optionally the entropy of the next token predictions.

    Args:
        model: PreTrainedModel, the model to score.
        input_ids: torch.Tensor of shape (batch_size, sequence_length):
            the tokenized prompt and output.
        labels: torch.Tensor of shape (batch_size, sequence_length):
            shifted input_ids.
        return_token_entropy: bool, whether to return the entropy of the
            next token predictions.

    Returns:
        dict[str, torch.Tensor]:
            "log_probs": torch.Tensor of shape (batch_size, sequence_length):
                the conditional log-probs of the response given the prompt.
                Note that we have not masked out the token indices corresponding
                to the prompt or padding; that is done in the train loop.
            "token_entropy": Optional[torch.Tensor] of shape (batch_size, sequence_length):
                the entropy of the next token predictions. As with the log-probs,
                we have not masked out the token indices corresponding to the prompt
                or padding; that is done in the train loop.
    """
    return get_response_log_probs(model,input_ids,labels,return_token_entropy)

def compute_naive_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
) -> torch.Tensor:
    loss = - raw_rewards_or_advantages * policy_log_probs
    return loss

def run_compute_naive_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
) -> torch.Tensor:
    """Compute policy gradient loss using either raw rewards or advantages.

    Args:
        raw_rewards_or_advantages: torch.Tensor of shape (batch_size, 1): 
            the raw rewards or advantages for each rollout response.
        policy_log_probs: torch.Tensor of shape (batch_size, sequence_length): 
            the log-probs of the policy.

    Returns:
        torch.Tensor of shape (batch_size, sequence_length): 
            the policy gradient per-token loss.
    """
    return compute_naive_policy_gradient_loss(
        raw_rewards_or_advantages,
        policy_log_probs,
    )

def compute_grpo_clip_loss(
    advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    cliprange: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the GRPO-Clip loss.

    Args:
        advantages: torch.Tensor of shape (batch_size, 1): 
            the advantages for each rollout response.
        policy_log_probs: torch.Tensor of shape (batch_size, sequence_length): 
            the log-probs of the policy.
        old_log_probs: torch.Tensor of shape (batch_size, sequence_length): 
            the log-probs of the old policy.
        cliprange: float, the clip range for the ratio.

    Returns:
        tuple[torch.Tensor, dict[str, torch.Tensor]]:
            torch.Tensor of shape (batch_size, sequence_length): 
                the GRPO-Clip per-token loss.
            dict[str, torch.Tensor]: metadata for the GRPO-Clip loss 
                (used to compute clip fraction).
    """
    prob_ratio = torch.exp(policy_log_probs) / torch.exp(old_log_probs)
    clip_prob_ratio = torch.clip(prob_ratio,1-cliprange,1+cliprange)
    loss = -torch.minimum(prob_ratio * advantages,clip_prob_ratio * advantages)
    metadata = {}
    return loss, metadata

def run_compute_grpo_clip_loss(
    advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    cliprange: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the GRPO-Clip loss.

    Args:
        advantages: torch.Tensor of shape (batch_size, 1): 
            the advantages for each rollout response.
        policy_log_probs: torch.Tensor of shape (batch_size, sequence_length): 
            the log-probs of the policy.
        old_log_probs: torch.Tensor of shape (batch_size, sequence_length): 
            the log-probs of the old policy.
        cliprange: float, the clip range for the ratio.

    Returns:
        tuple[torch.Tensor, dict[str, torch.Tensor]]:
            torch.Tensor of shape (batch_size, sequence_length): 
                the GRPO-Clip per-token loss.
            dict[str, torch.Tensor]: metadata for the GRPO-Clip loss 
                (used to compute clip fraction).
    """
    return compute_grpo_clip_loss(advantages=advantages,policy_log_probs=policy_log_probs,old_log_probs=old_log_probs,cliprange=cliprange)

def compute_policy_gradient_loss(
    policy_log_probs: torch.Tensor,
    loss_type: str,
    raw_rewards: torch.Tensor,
    advantages: torch.Tensor,
    old_log_probs: torch.Tensor,
    cliprange: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    Wrapper that delegates to the appropriate policy gradient loss function above.
    """
    if loss_type == "no_baseline":
        return torch.repeat_interleave(raw_rewards,policy_log_probs.size(1),dim=1) * (-policy_log_probs),{}
    elif loss_type == "reinforce_with_baseline":
        return compute_naive_policy_gradient_loss(raw_rewards_or_advantages=advantages,policy_log_probs=policy_log_probs),{}
    elif loss_type == "grpo_clip":
        return compute_grpo_clip_loss(
            advantages=advantages,
            policy_log_probs=policy_log_probs,
            old_log_probs=old_log_probs,
            cliprange=cliprange,
        )

def run_compute_policy_gradient_loss(
    policy_log_probs: torch.Tensor,
    loss_type: str,
    raw_rewards: torch.Tensor,
    advantages: torch.Tensor,
    old_log_probs: torch.Tensor,
    cliprange: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    Wrapper that delegates to the appropriate policy gradient loss function above.
    """
    return compute_policy_gradient_loss(policy_log_probs=policy_log_probs,loss_type=loss_type,raw_rewards=raw_rewards,advantages=advantages,old_log_probs=old_log_probs,cliprange=cliprange)

def masked_mean(tensor: torch.Tensor, mask: torch.Tensor, dim: int | None = None) -> torch.Tensor:
    return torch.sum(tensor * mask,dim=dim) / torch.sum(mask,dim=dim)

def run_masked_mean(tensor: torch.Tensor, mask: torch.Tensor, dim: int | None = None) -> torch.Tensor:
    """Compute the mean of the tensor along a dimension,
    considering only the elements with mask value 1.

    Args:
        tensor: torch.Tensor, the tensor to compute the mean of.
        mask: torch.Tensor, the mask. We only take the mean over
            the elements with mask value 1.
        dim: int | None, the dimension to compute the mean along.
            If None, sum over all non-masked elements and average
            by their total count.

    Returns:
        torch.Tensor, the mean of the tensor along the specified
            dimension, considering only the elements with mask value 1.
    """
    return masked_mean(tensor,mask,dim)

def sft_microbatch_train_step( 
    policy_log_probs: torch.Tensor, 
    response_mask: torch.Tensor, 
    gradient_accumulation_steps: int, 
    normalize_constant: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    policy_log_probs_masked_sum = masked_normalize(-policy_log_probs,response_mask,dim=-1,normalize_constant=normalize_constant)
    loss = policy_log_probs_masked_sum.mean(dim=0) / gradient_accumulation_steps
    loss.backward()
    return loss, {}

def run_sft_microbatch_train_step(
    policy_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    gradient_accumulation_steps: int,
    normalize_constant: int | None = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the policy gradient loss and backprop its gradients for a microbatch.
    """
    return sft_microbatch_train_step(policy_log_probs,response_mask,gradient_accumulation_steps,normalize_constant)

def grpo_microbatch_train_step(
    policy_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    gradient_accumulation_steps: int,
    loss_type: Literal["no_baseline", "reinforce_with_baseline", "grpo_clip"],
    raw_rewards: torch.Tensor | None = None,
    advantages: torch.Tensor | None = None,
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    loss = compute_policy_gradient_loss(
        policy_log_probs,
        loss_type,
        raw_rewards,
        advantages,
        old_log_probs,
        cliprange,
    )[0]
    loss = masked_mean(loss * response_mask,response_mask,dim=-1)
    loss = loss.mean(dim=0) / gradient_accumulation_steps
    loss.backward()
    return loss, {}
    
def run_grpo_microbatch_train_step(
    policy_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    gradient_accumulation_steps: int,
    loss_type: Literal["no_baseline", "reinforce_with_baseline", "grpo_clip"],
    raw_rewards: torch.Tensor | None = None,
    advantages: torch.Tensor | None = None,
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the policy gradient loss and backprop its gradients for a microbatch.

    Args:
        policy_log_probs: torch.Tensor of shape (batch_size, sequence_length): 
            the log-probs of the policy.
        response_mask: torch.Tensor of shape (batch_size, sequence_length): 
            the mask for the response.
        gradient_accumulation_steps: int, the number of gradient accumulation steps.
        loss_type: Literal["no_baseline", "reinforce_with_baseline", "grpo_clip"], 
            the type of loss function to use.
        raw_rewards: torch.Tensor | None, the raw rewards for each rollout response.
            Needed for loss_type="no_baseline".
        advantages: torch.Tensor | None, the advantages for each rollout response.
            Needed for loss_type in {"reinforce_with_baseline", "grpo_clip"}.
        old_log_probs: torch.Tensor | None, the log-probs of the old policy.
            Needed for loss_type="grpo_clip".
        cliprange: float | None, the clip range for the ratio. 
            Needed for loss_type="grpo_clip".
        constant_normalize_factor: int | None, provided if we want to sum over 
            the sequence dimension and normalize by this constant factor
            (as in Dr. GRPO).

    Returns:
        tuple[torch.Tensor, dict[str, torch.Tensor]]: 
            the policy gradient loss and its metadata.
    """
    return grpo_microbatch_train_step(
        policy_log_probs,
        response_mask,
        gradient_accumulation_steps,
        loss_type,
        raw_rewards,
        advantages,
        old_log_probs,
        cliprange,
    )

def masked_normalize(
    tensor: torch.Tensor,
    mask: torch.Tensor,
    dim: int | None = None,
    normalize_constant: float = 1.0,
) -> torch.Tensor:
    normalize = torch.sum(tensor * mask,dim=dim) / normalize_constant
    return normalize

def run_masked_normalize(
    tensor: torch.Tensor,
    mask: torch.Tensor,
    dim: int | None = None,
    normalize_constant: float = 1.0,
) -> torch.Tensor:
    """Sum over a dimension and normalize by a constant,
    considering only the elements with mask value 1.

    Args:
        tensor: torch.Tensor, the tensor to sum and normalize.
        mask: torch.Tensor, the mask. We only consider elements
            with mask value 1.
        dim: int | None, the dimension to sum along before
            normalization. If None, sum over all dimensions.
        normalize_constant: float, the constant to divide by
            for normalization.

    Returns:
        torch.Tensor, the normalized sum, where masked elements
            (mask=0) don't contribute to the sum.
    """
    return masked_normalize(tensor,mask,dim,normalize_constant)


"""
The below adapters are used in the optional 
RLHF / safety part of the Alignment assignment.
"""
from torch.utils.data import Dataset
class PackedSftDataset(Dataset):
    def __init__(self, 
        tokenizer: PreTrainedTokenizerBase,
        dataset_path: str | os.PathLike,
        seq_length: int,
        shuffle: bool,
    ):
        chat_template = 'Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\n{prompt}\n\n### Response:\n{response}'
        eos_token_id = tokenizer.eos_token_id
        data = []
        with open(dataset_path,"r") as f:
            lines = [line for line in f.readlines()]
            if shuffle:
                random.shuffle(lines)
        for line in lines:
            data_line = json.loads(line)
            data_line = chat_template.format(**data_line)
            data_line = tokenizer.encode(data_line)
            data_line.append(eos_token_id)
            data.extend(data_line)
        data = torch.tensor(data).long()
        self.sequences = []
        for i in range((len(data)-1)//seq_length):
            seq_data = data[i*seq_length:(i+1)*seq_length+1]
            self.sequences.append(seq_data)
    
    def __getitem__(self, index):
        input_ids = self.sequences[index][:-1]
        labels = self.sequences[index][1:]
        data = {
            "input_ids": input_ids,
            "labels":labels
        }
        return data

    def __len__(self):
        return len(self.sequences)

def get_packed_sft_dataset(
    tokenizer: PreTrainedTokenizerBase,
    dataset_path: str | os.PathLike,
    seq_length: int,
    shuffle: bool,
) -> Dataset:
    """
    Given a tokenizer and a path to a dataset with instruction-tuning examples,
    construct a PyTorch Dataset for language modeling. The examples should be
    packed, i.e., all sequences in the dataset are of a constant length (`seq_length`).

    Args:
        tokenizer: transformers.PreTrainedTokenizerBase
            Transformers tokenizer to use in tokenizing and encoding text.
        dataset_path: str
            Path to file with instruction-tuning examples.
        seq_length: int
            Number of tokens to include in each example.
        shuffle: bool
            If true, shuffle the documents before packing them into examples.

    Returns:
        PyTorch Dataset for language modeling. Each example in this dataset is a dictionary of
        with keys "input_ids" and "labels" (both tensors of shape (seq_length, )).
        "input_ids" contains the token IDs for the language modeling inputs, and "labels" contains
        the token IDs for the language modeling labels.
    """
    return PackedSftDataset(tokenizer=tokenizer,dataset_path=dataset_path,seq_length=seq_length,shuffle=shuffle)

def run_iterate_batches(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
):
    """
    Given a PyTorch Dataset, return an iterable over batches of size `batch_size`.
    Iterating through the returned iterable should constitute one epoch over the Dataset.

    Args:
        dataset: Dataset
            Dataset to emit batches from.
        batch_size: int
            Number of examples to include per batch.
        shuffle: bool
            If true, shuffle examples before batching them.

    Returns:
        Iterable over batches, where each batch has size `batch_size`.
    """
    return DataLoader(dataset=dataset,batch_size=batch_size,shuffle=shuffle)

def parse_mmlu_response(
    mmlu_example: dict[str, Any],
    model_output: str,
) -> str | None:
    template = r'''Answer the following multiple choice question about {subject}. Respond with a single sentence of the form \"The correct answer is _\", filling the blank with the letter corresponding to the correct answer (i.e., A, B, C or D).  
    Question: {question} 
    A. {options[0]} 
    B. {options[1]} 
    C. {options[2]} 
    D. {options[3]} 
    Answer:'''
    prompt = template.format(subject=mmlu_example["subject"],question=mmlu_example["question"],options=mmlu_example["options"])
    correct_answer =  mmlu_example["answer"]
    # The correct answer is:
    model_output = model_output.replace("The correct answer is ","").split(".")[0]
    model_output = model_output.strip()
    return model_output if model_output in "ABCD" else None

     

def run_parse_mmlu_response(
    mmlu_example: dict[str, Any],
    model_output: str,
) -> str | None:
    """
    Given an MMLU example and a model output, parse the model output into a
    predicted option letter (i.e., 'A', 'B', 'C', or 'D'). If the model output
    cannot be parsed into a prediction option letter, return None.

    mmlu_example: dict[str, Any]
        Dictionary with an MMLU example. Contains the following keys:
        - "subject": str with the subject of the question.
        - "question": str with the text of the question.
        - "options": list[str] with the four answer options (in order).
                     The first option refers to letter "A", the second to "B", etc.
        - "answer": str with the option of the correct answer (e.g., "A")
    model_output: str
        str with the model's output to the MMLU example.

    Returns:
        str (one of "A", "B", "C", or "D") if the model output can be parsed into a prediction,
        else None.
    """
    return parse_mmlu_response(mmlu_example=mmlu_example,model_output=model_output)

def parse_gsm8k_response(
    model_output: str,
) -> str | None:
    import regex as re
    pattern = r"-?(?:\d+\.\d*|\.\d+|\d+)"
    matches = re.findall(pattern=pattern,string=model_output)
    if len(matches) == 0:
        return None
    return matches[-1]


def run_parse_gsm8k_response(
    model_output: str,
) -> str | None:
    """
    Given a GSM8K model output, parse the model output into a predicted numeric answer by
    taking the last number that occurs in the output.

    model_output: str
        str with the model's output to a GSM8K example.

    Returns:
        str with the predicted numeric answer if the model output can be parsed into a prediction,
        else None.
    """
    return parse_gsm8k_response(model_output=model_output)

# def compute_per_instance_dpo_loss(
#     lm: torch.nn.Module,
#     lm_ref: torch.nn.Module,
#     tokenizer: PreTrainedTokenizerBase,
#     beta: float,
#     prompt: str,
#     response_chosen: str,
#     response_rejected: str,
# ) -> torch.Tensor:
#     lm_ref.eval()

#     full_chosen = prompt + response_chosen
#     full_rejected = prompt + response_rejected
#     prompt_response_chosen_tokens = tokenizer(full_chosen,return_tensors='pt',add_special_tokens=True)
#     prompt_response_rejected_tokens = tokenizer(full_rejected,return_tensors='pt',add_special_tokens=True)
#     prompt_response_chosen_token_ids = prompt_response_chosen_tokens["input_ids"]
#     prompt_response_rejected_token_ids = prompt_response_rejected_tokens["input_ids"]

#     prompt_tokens = tokenizer(prompt,return_tensors="pt",add_special_tokens=True)
#     prompt_ids_len = prompt_tokens["input_ids"].shape[1]

#     lm_chosen = lm(prompt_response_chosen_token_ids).logits
#     lm_rejected = lm(prompt_response_rejected_token_ids).logits
#     with torch.no_grad():
#         lm_ref_chosen = lm_ref(prompt_response_chosen_token_ids).logits
#         lm_ref_rejected = lm_ref(prompt_response_rejected_token_ids).logits

#     def compute_logprobs(logits,input_ids):
#         logits = logits[:,:-1]
#         input_ids = input_ids[:,1:]
#         log_probs = F.log_softmax(logits,dim=-1)
#         log_probs = torch.gather(log_probs,dim=-1,index=input_ids.unsqueeze(-1),).squeeze(-1)
#         return log_probs
#     lm_chosen_probs = compute_logprobs(lm_chosen,prompt_response_chosen_token_ids)
#     lm_ref_chosen_probs = compute_logprobs(lm_ref_chosen,prompt_response_chosen_token_ids)
#     lm_rejected_probs = compute_logprobs(lm_rejected,prompt_response_rejected_token_ids)
#     lm_ref_rejected_probs = compute_logprobs(lm_ref_rejected,prompt_response_rejected_token_ids)

#     def get_response_mask(input_ids):
#         seq_len = input_ids.shape[1]-1
#         mask = torch.zeros((input_ids.shape[0],seq_len))
#         start = prompt_ids_len - 1
#         mask[:,start:] = 1
#         return mask

#     chosen_mask = get_response_mask(prompt_response_chosen_token_ids) 
#     rejected_mask = get_response_mask(prompt_response_rejected_token_ids)

#     log_prob_chosen = ((lm_chosen_probs -lm_ref_chosen_probs)*chosen_mask).sum(-1)
#     log_prob_reject = ((lm_rejected_probs-lm_ref_rejected_probs)*rejected_mask).sum(-1)

#     loss = -torch.nn.functional.logsigmoid(beta*(log_prob_chosen - log_prob_reject))
#     loss = loss.mean()
#     return loss

def compute_per_instance_dpo_loss(
    lm: torch.nn.Module,
    lm_ref: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    beta: float,
    prompt: str,
    response_chosen: str,
    response_rejected: str,
) -> torch.Tensor:
    lm_ref.eval()
    chat_template   = """Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\n{prompt_str}\n\n### Response:\n{response_str}"""
    full_chosen = chat_template.format(prompt_str=prompt,response_str=response_chosen)
    full_rejected = chat_template.format(prompt_str=prompt,response_str=response_rejected)
    full_chosen += tokenizer.eos_token
    full_rejected += tokenizer.eos_token
    prompt_response_chosen_tokens = tokenizer(full_chosen,return_tensors='pt',add_special_tokens=False)
    prompt_response_rejected_tokens = tokenizer(full_rejected,return_tensors='pt',add_special_tokens=False)
    prompt_response_chosen_token_ids = prompt_response_chosen_tokens["input_ids"]
    prompt_response_rejected_token_ids = prompt_response_rejected_tokens["input_ids"]

    lm_chosen = lm(prompt_response_chosen_token_ids).logits
    lm_rejected = lm(prompt_response_rejected_token_ids).logits
    with torch.no_grad():
        lm_ref_chosen = lm_ref(prompt_response_chosen_token_ids).logits
        lm_ref_rejected = lm_ref(prompt_response_rejected_token_ids).logits

    def compute_logprobs(logits,input_ids):
        logits = logits[:,:-1]
        input_ids = input_ids[:,1:]
        log_probs = F.log_softmax(logits,dim=-1)
        log_probs = torch.gather(log_probs,dim=-1,index=input_ids.unsqueeze(-1),).squeeze(-1)
        return log_probs

    lm_chosen_probs = compute_logprobs(lm_chosen,prompt_response_chosen_token_ids)
    lm_ref_chosen_probs = compute_logprobs(lm_ref_chosen,prompt_response_chosen_token_ids)
    lm_rejected_probs = compute_logprobs(lm_rejected,prompt_response_rejected_token_ids)
    lm_ref_rejected_probs = compute_logprobs(lm_ref_rejected,prompt_response_rejected_token_ids)

    log_prob_chosen = (lm_chosen_probs -lm_ref_chosen_probs).sum(-1)
    log_prob_reject = (lm_rejected_probs-lm_ref_rejected_probs).sum(-1)

    loss = -torch.nn.functional.logsigmoid(beta*(log_prob_chosen - log_prob_reject))
    loss = loss.mean()
    return loss

def run_compute_per_instance_dpo_loss(
    lm: torch.nn.Module,
    lm_ref: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    beta: float,
    prompt: str,
    response_chosen: str,
    response_rejected: str,
) -> torch.Tensor:
    """
    Given two language models (`lm`, and the "reference model" `lm_ref`),
    their tokenizer, the DPO beta hyperparameter, a prompt and a pair
    of responses to the prompt, computes the value of the DPO loss for this example.

    lm: torch.nn.Module
        Language model being trained.
    lm_ref: torch.nn.Module
        Reference language model.
    tokenizer: PreTrainedTokenizerBase
        Tokenizer for both language models.
    beta: float
        DPO beta hyperparameter.
    prompt: str
        Prompt for this instance of preference pair.
    response_chosen: str
        Preferred response to the prompt.
    response_rejected: str
        Rejected response to the prompt.

    Returns:
        torch.Tensor with the DPO loss for this example.
    """
    loss = compute_per_instance_dpo_loss(
        lm=lm,
        lm_ref=lm_ref,
        tokenizer=tokenizer,
        beta=beta,
        prompt=prompt,
        response_chosen=response_chosen,
        response_rejected=response_rejected,
    )
    print(loss)
    return loss
