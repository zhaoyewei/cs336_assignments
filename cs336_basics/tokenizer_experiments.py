from cs336_basics.pretokenization_example import find_chunk_boundaries
from tests.adapters import BPETokenizer,  run_train_bpe
from tests.common import FIXTURES_PATH
import regex as re
from tqdm import tqdm

def test_compression_ratio(
    input_path = FIXTURES_PATH / "tinystories_sample_5M.txt",
    vocab_size= 1000,
    num_chunks = 8,
    special_tokens=["<|endoftext|>"],
    ):
    vocab, merges = run_train_bpe(
        input_path=input_path,
        vocab_size=vocab_size,
        special_tokens=special_tokens
    )
    bpe_tokenizer = BPETokenizer(vocab=vocab,merges=merges,special_tokens=special_tokens)
    byte_to_token_id = {v:k for k,v in vocab.items()}
    special_token_to_id = {token:byte_to_token_id[token.encode("utf-8")] for token in special_tokens}
    special_tokens_sorted = sorted([t.encode("utf-8") for t in special_tokens],key=len,reverse=True)
    escaped_tokens = [re.escape(t.decode("utf-8")) for t in special_tokens_sorted]
    delimiter_pattern = "|".join(escaped_tokens)
    if delimiter_pattern:
        delimiter_pattern_compiled = re.compile(f"({delimiter_pattern})")
    with open(input_path,"rb") as f:
        boundaries = find_chunk_boundaries(
            f,num_chunks,"<|endoftext|>".encode("utf-8")
        )
        chunk_args = []
        for start,end in zip(boundaries[:-1],boundaries[1:]):
            f.seek(start)
            chunk_bytes = f.read(end-start)
            chunk_args.append(
                (
                    chunk_bytes,
                    special_token_to_id,
                    delimiter_pattern_compiled
                )
            )

    token_ids = []
    chunks_bytes = []
    for i in tqdm(range(min(len(chunk_args),10))):
        chunk_bytes = chunk_args[i][0]
        token_ids.extend(bpe_tokenizer.encode(chunk_bytes.decode("utf-8")))
        chunks_bytes.extend(chunk_bytes)
    compression_ratio = len(chunks_bytes)/len(token_ids)
    print(f"compression ratio:{compression_ratio}")
    return compression_ratio