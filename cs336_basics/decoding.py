import sys
sys.path.append(".")
from tests.adapters import BPETokenizer, TransformerLM, run_train_bpe
import yaml
import torch
with open('cs336_basics/config.yaml', 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

def decoding(
    prompt:str,
    tokenizer:BPETokenizer,
    model:torch.nn.Module,
    end_token="<|endoftext|>",
    max_length:int=50,
    temperature=0.7,
    smapling_method='top_k',
    top_k=10,
):
    response = ""
    with torch.no_grad():
        for i in range(max_length):
            token_ids = tokenizer.encode(prompt+end_token+response)
            token_ids = torch.tensor(token_ids).unsqueeze(0)  # shape: (1, seq_len)
            token_positions = torch.arange(0, token_ids.shape[1], dtype=torch.long).unsqueeze(0)
            prediction = model(token_ids,token_positions)[:,-1,:]
            next_token_logits = prediction/temperature
            if smapling_method=='top_k':
                topk_values,topk_indices = torch.topk(next_token_logits,top_k,dim=-1)
                topk_min_values = torch.min(topk_values,dim=-1).unsqueeze(-1)
                next_token_logits[next_token_logits < topk_min_values] = -float('Inf')
                probs = torch.softmax(probs, dim=-1)
                pred_tokens = torch.multinomial(probs,1,replacement=True)
            else:
                probs = torch.softmax(next_token_logits, dim=-1)
                pred_tokens = probs.argmax(-1)
            next_pred = tokenizer.decode([pred_tokens.item()])
            response += next_pred
            if next_pred == end_token:
                break
    return response.replace(end_token,"")

state_dict = torch.load("checkpoints/checkpoint_epoch_10.pt")
model = TransformerLM(**config["model"])
model.load_state_dict(state_dict["model"])
dataset_name = "tinystories_sample_5M"
vocab, merges = run_train_bpe(input_path=f'tests/fixtures/{dataset_name}.txt',vocab_size=config["model"]["vocab_size"],special_tokens=["<|endoftext|>"])
bpe_tokenizer = BPETokenizer(vocab=vocab, merges=merges,special_tokens=["<|endoftext|>"])
prompt = "Once upon a time there was a friendly little boy called Bob. Bob loved to pick flowers and look for birds. One day he decided to go outside with his friends to pick some more flowers."
response = decoding(prompt,bpe_tokenizer,model,end_token="<|endoftext|>",max_length=100,temperature=0.8,smapling_method='top',top_k=10)
print("Prompt:",prompt)
print("Response:",response)