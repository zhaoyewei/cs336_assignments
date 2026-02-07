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
from tqdm import tqdm
from tests.adapters import tokenize_prompt_and_output,run_sft_microbatch_train_step,load_format_prompt_str
device="cpu"
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-Math-1.5B",attn_implementation="eager",device_map="cpu",torch_dtype="auto")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Math-1.5B")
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
        prompt_strs.append(format_prompt_str.format("question",q))
        response_strs.append(a)
    output = tokenize_prompt_and_output(prompt_strs,response_strs,tokenizer)
    return output

optimizer = AdamW([{"params":model.parameters(),"lr":1e-4}])
dataset = Dataset()
train_loader = DataLoader(dataset,batch_size=4,collate_fn=collate_fn)
# model.to(device)
loader = iter(train_loader)
for iteration in tqdm(range(1,101)):
    try:
        train_batch = next(loader)
    except StopIteration:
        loader = iter(train_loader)
        train_batch = next(loader)
    input_ids = train_batch["input_ids"].to(device)
    labels = train_batch["labels"].to(device)
    response_mask = train_batch["response_mask"].to(device)
    logits = model(input_ids).logits
    log_probs = F.log_softmax(logits,dim=-1)
    log_probs = torch.gather(log_probs,dim=-1,index=labels.unsqueeze(-1)).squeeze(-1).to(torch.float32)
    loss,_=run_sft_microbatch_train_step(log_probs,response_mask,5,1)
    print(tokenizer.batch_decode(labels,skip_special_tokens=True))
    if iteration % 5 == 0:
        print(f"iteration:{iteration}, loss:{loss.item()}")
        optimizer.step()
        optimizer.zero_grad()
    if iteration % 100 == 0:
        model.save_pretrained("./math_sft")
        tokenizer.save_pretrained("./math_sft")
        print(f"iteration:{iteration}, loss:{loss.item()}")
        print(f"model saved to ./math_sft")
