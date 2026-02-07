import os
import sys
sys.path.append(".")
import torch
import json
from torch.nn.functional import cross_entropy
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModelForCausalLM
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn
from tests.adapters import tokenize_prompt_and_output,run_sft_microbatch_train_step, load_format_prompt_str
from torch.nn.utils.rnn import pad_sequence

device="cpu"
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-Math-1.5B",attn_implementation="eager",device_map="cpu",torch_dtype="auto")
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
    return prompt_ids,output_ids, prompt_strs,response_strs

optimizer = AdamW([{"params":model.parameters(),"lr":1e-4}])
dataset = Dataset()
train_loader = DataLoader(dataset,batch_size=4,collate_fn=collate_fn)

n_ei_steps = 1000
group_size = 7
max_new_tokens = 128 * 8
temperature = 0.7
loader = iter(train_loader)
for iteration in range(n_ei_steps):
    try:
        train_batch = next(loader)
    except StopIteration:
        loader = iter(train_loader)
        train_batch = next(loader)

    # prompt_ids = train_batch["prompt_ids"].to(device)
    # output_ids = train_batch["output_ids"].to(device)
    prompt_ids = train_batch[0].to(device)
    output_ids = train_batch[1].to(device)
    prompt_strs = train_batch[2]
    output_strs = train_batch[3]

    # batch_size * group_size, seq_len
    repeated_prompt_ids = prompt_ids.repeat_interleave(group_size,dim=0)
    repeated_output_ids = output_ids.repeat_interleave(group_size,dim=0)
    repeated_prompt_strs = [prompt_str for prompt_str in prompt_strs for _ in range(group_size)]
    repeated_output_strs = [output_str for output_str in output_strs for _ in range(group_size)]
    
    outputs = model.generate(
        input_ids=repeated_prompt_ids,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        return_dict_in_generate=False,
    )
    output_responses = tokenizer.batch_decode(outputs[:,prompt_ids.shape[1]:],skip_special_tokens=True)
    ground_truths = tokenizer.batch_decode(repeated_output_ids,skip_special_tokens=True)

    rewards = [r1_zero_reward_fn(output_response,ground_truth) for output_response,ground_truth in zip(output_responses,ground_truths)]
    reward_mask = torch.ones(len(repeated_prompt_ids),dtype=torch.bool).to(device)
    # for i in range(len(rewards)):
    #     if rewards[i]["reward"] < 0.5:
    #         reward_mask[i] = False
    # if not any(reward_mask):
    #     print("No positive rewards, skipping SFT step")
    #     continue
    sft_output_responses = [output_responses[i] for i in range(len(output_responses)) if reward_mask[i]]
    sft_repeated_prompt_ids = repeated_prompt_ids[reward_mask]
    for i in range(len(sft_repeated_prompt_ids)):
        print("===="* 20)
        print("Prompt:",tokenizer.decode(sft_repeated_prompt_ids[i],skip_special_tokens=True))
        print("Generated Response:",sft_output_responses[i])
        print("reward:",rewards[i])
    
    # full_ids_list,full_masks = [],[]
    # for i in range(len(sft_repeated_prompt_ids)):
    #     prompt_ids = sft_repeated_prompt_ids[i]
    #     prompt_ids = prompt_ids[prompt_ids != tokenizer.pad_token_id]
    #     gen_ids = tokenizer(sft_output_responses[i],add_special_tokens=False,return_tensors="pt",)["input_ids"].squeeze(0)
    #     full_ids = torch.cat([prompt_ids,gen_ids],dim=0)
    #     mask = [0]*len(prompt_ids)+[1]*gen_ids.shape[0]
    #     full_masks.append(torch.tensor(mask,dtype=torch.bool))
    #     full_ids_list.append(full_ids)
    # sft_repeated_input_ids = torch.nn.utils.rnn.pad_sequence(full_ids_list,batch_first=True,padding_value=tokenizer.pad_token_id,).to(device)
    # sft_repeated_masks = torch.nn.utils.rnn.pad_sequence(full_masks,batch_first=True,padding_value=False).to(device)

    # sft_input_ids = sft_repeated_input_ids[:,:-1]
    # sft_labels = sft_repeated_input_ids[:,1:]
    # sft_response_mask = sft_repeated_masks[:,1:]
    sft_data = tokenize_prompt_and_output(repeated_prompt_strs,output_responses,tokenizer)

    sft_input_ids = sft_data["input_ids"]
    sft_labels = sft_data["labels"]
    sft_response_mask = sft_data["response_mask"]

    logits = model(sft_input_ids).logits
    log_probs = F.log_softmax(logits,dim=-1)
    log_probs = torch.gather(log_probs,dim=-1,index=sft_labels.unsqueeze(-1)).squeeze(-1).to(torch.float32)
    loss,_=run_sft_microbatch_train_step(log_probs,sft_response_mask,5,1)
    if iteration % 5 == 0:
        print(f"iteration:{iteration}, loss:{loss.item()}")
        optimizer.step()
        optimizer.zero_grad()
    if iteration % 1000 == 0:
        model.save_pretrained("./math_sft")
        tokenizer.save_pretrained("./math_sft")
        print(f"iteration:{iteration}, loss:{loss.item()}")
        print(f"model saved to ./math_sft")
