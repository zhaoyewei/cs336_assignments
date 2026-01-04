import sys
sys.path.append(".")
from tests.adapters import *
import yaml
import numpy as np
with open('cs336_basics/config.yaml', 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

def train_one_epoch(
    config: dict,
    model: TransformerLM,
    dataset: np.ndarray,
    get_batch: Callable,
    epoch: int,
    iterations_per_epoch:int, 
    optimizer: torch.optim.Optimizer,
    # schedular: torch.optim.lr_scheduler._LRScheduler,
    device: torch.device,
    log_interval: int = 100,
) -> None:
    model.train()
    bar = tqdm(range(iterations_per_epoch))
    for batch_idx in bar:
        input_ids,target_ids = get_batch(dataset, 
                                        config['dataloader']['batch_size'], 
                                        config['dataloader']['context_length'],
                                        device=device)
        input_ids = input_ids.to(device)
        token_positions = torch.arange(0, input_ids.size(1), dtype=torch.long, device=device)       
        target_ids = target_ids.to(device)

        optimizer.zero_grad()
        output_logits = model(input_ids,token_positions)
        loss = run_cross_entropy(
            output_logits.view(-1, output_logits.size(-1)),
            target_ids.view(-1),
        )
        loss.backward()
        optimizer.step()
        # schedular.step()

        if batch_idx % log_interval == 0:
            print( f"Train Epoch: [{epoch}] ({batch_idx / iterations_per_epoch:.0f}%)]\tLoss: {loss.item():.6f}"
            )

def run_evaluate_transformer_lm(
    model:torch.nn.Module,
    config:dict,
    iterations_per_epoch:int,
    dataset: np.ndarray,
    device: str,
):
    model.eval()
    with torch.no_grad():
        losses = []
        for batch_idx in range(iterations_per_epoch):
            input_ids,target_ids = get_batch(dataset, 
                                         config['dataloader']['batch_size'], 
                                         config['dataloader']['context_length'],
                                         device=device)
            input_ids = input_ids.to(device)
            token_positions = torch.arange(0, input_ids.size(1), dtype=torch.long, device=device)       
            target_ids = target_ids.to(device)

            optimizer.zero_grad()
            output_logits = model(input_ids,token_positions)
            loss = run_cross_entropy(
                output_logits.view(-1, output_logits.size(-1)),
                target_ids.view(-1),
            )
            losses.append(loss)
        loss = sum(losses)/len(losses)

        print(
            f"Val Loss: {loss.item():.6f}"
        )

dataset_name = "tinystories_sample_5M"
vocab, merges = run_train_bpe(input_path=f'tests/fixtures/{dataset_name}.txt',vocab_size=config["model"]["vocab_size"],special_tokens=["<|endoftext|>"])
bpe_tokenizer = BPETokenizer(vocab=vocab, merges=merges,special_tokens=["<|endoftext|>"])
bpe_tokenizer.encode_file_to_ids(f'tests/fixtures/{dataset_name}.txt',f'tests/fixtures/{dataset_name}.npy')
dateset = np.memmap(f'tests/fixtures/{dataset_name}.npy',dtype=np.uint8,mode='r')
train_dataset = dateset[:int(0.9*len(dateset))]
val_dateset = dateset[int(0.9*len(dateset)):]
device = torch.device(config['device'])
dtype = getattr(torch, config['dtype'])
train_dateset = np.random.randint(0, config["model"]["vocab_size"], size=(100000,))
val_dateset = np.random.randint(0, config["model"]["vocab_size"], size=(100000,))
model = TransformerLM(**config["model"])
optimizer = CustomAdamW(model.parameters(), **config["optimizer"])
# schedular = CustomLRCosineSchedule(**config["schedular"], optimizer=optimizer)

epochs = config["epochs"]
for epoch in range(1+epochs):
    train_one_epoch(
        config=config,
        model=model,
        dataset=train_dateset,
        get_batch=get_batch,
        epoch=epoch,
        optimizer=optimizer,
        iterations_per_epoch=config["iterations_per_epoch"],
        device=device,
        log_interval=100,
    )
    run_save_checkpoint(model,optimizer,epoch,f'checkpoints/checkpoint_epoch_{epoch}.pt')
    val_loss = run_evaluate_transformer_lm(
        model=model,
        config=config,
        iterations_per_epoch=config["iterations_per_epoch"],
        dataset=val_dateset,
        device=device,
    )
    