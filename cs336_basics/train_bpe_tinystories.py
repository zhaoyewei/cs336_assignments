import json
import time

from tests.adapters import run_train_bpe
from tests.common import FIXTURES_PATH, gpt2_bytes_to_unicode

input_path = FIXTURES_PATH / "tinystories_sample_5M.txt"
vocab, merges = run_train_bpe(
    input_path=input_path,
    vocab_size=10000,
    special_tokens=["<|endoftext|>"],
)
print(f"vocab length:{len(vocab)}. Merges length:{len(merges)}")