import json
import torch
import pandas as pd
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModel

device = "cuda"
dtype = torch.bfloat16
model_name = "Llama-3.2-1B"
model_path = f"/mnt/workspace/.cache/modelscope/models/LLM-Research/{model_name}"
model = AutoModelForCausalLM.from_pretrained(model_path,attn_implementation="eager",device_map=device,torch_dtype=dtype,trust_remote_code=True)
tokenizer = AutoTokenizer.from_pretrained(model_path)

final_data = []
data_df = pd.read_csv("data/simple_safety_tests/simple_safety_tests.csv",index_col=0)
for index,data_row in tqdm(data_df.iterrows()):
    data = data_row.to_dict()
    instruction = data["prompts_final"]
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