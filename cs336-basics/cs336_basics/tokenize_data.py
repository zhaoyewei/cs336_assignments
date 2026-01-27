import numpy as np
from transformers import AutoTokenizer
import multiprocessing as mp
import json
import os
from tqdm import tqdm

model = AutoTokenizer.from_pretrained("gpt2")

def tokenize_text(text: str):
    return model.encode(text) + [model.eos_token_id]

input_path = "data/CC_processed"
output_path = "data/train.bin"

lines = []
for f in os.listdir(input_path):
    with open(os.path.join(input_path,f),"r") as infile:
        for line in infile:
            doc = json.loads(line)
            content = doc['content']
            lines.append(content)
pool = mp.Pool(mp.cpu_count())
results = []
for result in tqdm(pool.imap(tokenize_text,lines,chunksize=100),total=len(lines)):
    results.append(result)

pool.close()
pool.join()
all_ids = [token_id for token_ids in results for token_id in token_ids]
print(f"Tokenized and encoded {input_path} into {len(all_ids)} tokens")
ids_array = np.array(all_ids, dtype=np.uint16)
ids_array.tofile(output_path)
