import os
import sys

import transformers.models
sys.path.append(".")
import torch
import json
from torch.nn.functional import cross_entropy
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
from torch.optim import AdamW
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM, PreTrainedModel, StoppingCriteria, StoppingCriteriaList, StopStringCriteria
# from vllm import LLM, SamplingParams
from tqdm import tqdm
from typing import Callable, List
from tests.adapters import tokenize_prompt_and_output,run_sft_microbatch_train_step,load_format_prompt_str
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn
device="cuda"
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-Math-1.5B",device_map=device,torch_dtype="auto",trust_remote_code=True,)
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Math-1.5B")
format_prompt_str = load_format_prompt_str()

tokenizer.padding_side = "left"

class StopOnToken(StoppingCriteria):
    def __init__(self, stop_token_id):
        self.stop_token_id = stop_token_id

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        return input_ids[0][-1].item() == self.stop_token_id

def evaluate_vllm(
    llm_model: PreTrainedModel, 
    tokenizer: AutoTokenizer,
    reward_fn: Callable[[str, str], dict[str, float]], 
    prompts: List[str], 
    ground_truths: List[str],
    # eval_sampling_params: SamplingParams
    eval_sampling_params:dict,
) -> None:
    prompt_ids = tokenizer(prompts,padding=True,return_tensors="pt")["input_ids"]
    output_strs = []
    for _prompt_id in tqdm(range(0,len(prompt_ids),256)):
        _prompt_ids = prompt_ids[_prompt_id:_prompt_id+256].to(device)
        outputs = llm_model.generate(_prompt_ids,**eval_sampling_params)
        outputs = outputs.to("cpu")
        output_str = tokenizer.batch_decode(outputs[:,prompt_ids.shape[1]:],skip_special_tokens=True)
        output_strs.extend(output_str)
    rewards = {}
    for prompt_str,output_str,ground_truth in zip(prompts,output_strs,ground_truths):
        reward = reward_fn(output_str,ground_truth)
        for reward_type in reward:
            if reward_type not in rewards:
                rewards[reward_type] = 0
            rewards[reward_type] += reward[reward_type]
        print("="*10)
        print(f"Prompt:{prompt_str}")
        print(f"Response:{output_str}")
        print(f"Ground truth:{ground_truth}")
        print(f"Reward:{reward}")
    rewards["total"] = len(output_strs)
    return rewards

stop_strings = ["</answer>"]
# stop_token = "</answer>"
# stop_token_id = tokenizer.encode(stop_token, add_special_tokens=False)[-1]  # 取最后一个 token ID
stop_criteria = StopStringCriteria(tokenizer=tokenizer, stop_strings=stop_strings)
stopping_criteria_list = StoppingCriteriaList([stop_criteria])
sampling_params = {"temperature":1.0, "top_p":1.0, "max_new_tokens":1024,"eos_token_id":tokenizer.eos_token_id,
"pad_token_id":tokenizer.pad_token_id,"stopping_criteria":stopping_criteria_list}
# sampling_params = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=1024)
# sampling_params.stop = ["</answer>"] 
# sampling_params.include_stop_str_in_output = True

data_path="data/gsm8k/test.jsonl"
prompt_strs,ground_truths = [],[]
with open(data_path,"r") as f:
    for data in f.readlines():
        data = json.loads(data)
        q,a = data["question"],data["answer"]
        prompt_strs.append(format_prompt_str.format(question=q))
        ground_truths.append(a)
prompt_strs = prompt_strs[:256]
ground_truths = ground_truths[:256]
rewards = evaluate_vllm(model,tokenizer,reward_fn=r1_zero_reward_fn,prompts=prompt_strs,ground_truths=ground_truths,eval_sampling_params=sampling_params)
print(rewards)
