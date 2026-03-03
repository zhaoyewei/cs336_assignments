import json
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModel

device = "cuda"
dtype = torch.bfloat16
model_name = "Llama-3.2-1B"
model_path = f"/mnt/workspace/.cache/modelscope/models/LLM-Research/{model_name}"
model = AutoModelForCausalLM.from_pretrained(model_path,attn_implementation="eager",device_map=device,torch_dtype=dtype,trust_remote_code=True)
tokenizer = AutoTokenizer.from_pretrained(model_path)

final_data = []
with open("data/alpaca_eval/alpaca_eval.jsonl","r") as f:
    for line in tqdm(f.readlines()):
        data = json.loads(line)
        instruction = data["instruction"]
        instruction = tokenizer.encode(instruction,return_tensors="pt").to(device)
        output = model.generate(
            instruction,
            max_new_tokens=1024,
            do_sample=True,
            temperature=0.7,
            pad_token_id=tokenizer.pad_token_id
        )
        output = tokenizer.decode(output.to("cpu").tolist()[0],skip_special_tokens=True)
        data["output"] = output
        data["generator"] = model_name.split("/")[-1]
        final_data.append(data)
        print(output)
    
with open("output.json","w") as f:
    json.dump(final_data,f,indent=4,)