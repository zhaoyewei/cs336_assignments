from __future__ import annotations

import os
from typing import Any
import resiliparse
from fastwarc.warc import ArchiveIterator, WarcRecordType
import fasttext
import resiliparse.extract
import resiliparse.extract.html2text
import resiliparse.parse
from resiliparse.extract.html2text import extract_plain_text
import re
import nltk
from nltk import ngrams as nltk_ngrams
from collections import defaultdict
from pathlib import Path
import random
import hashlib
import json
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

def mask_str(text:str,pattern:str,mask:str) -> tuple[str, int]:
    matches = re.findall(pattern, text)
    masked_text = re.sub(pattern,mask, text)
    return masked_text, len(matches)

def run_extract_text_from_html_bytes(html_bytes: bytes) -> str | None:
    encoding = resiliparse.parse.encoding.detect_encoding(html_bytes)
    html = html_bytes.decode(encoding or "utf-8", errors="replace")
    text = extract_plain_text(html,)
    return text


def run_identify_language(text: str) -> tuple[Any, float]:
    model = fasttext.load_model("data/lid.176.bin")
    text = text.replace("\n", " ")
    all_languages,all_scores =  model.predict(text)
    return all_languages[0].replace("__label__",""), all_scores[0]  


def run_mask_emails(text: str) -> tuple[str, int]:
    email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
    return mask_str(text,email_pattern,"|||EMAIL_ADDRESS|||")


def run_mask_phone_numbers(text: str) -> tuple[str, int]:
    pattern = r"(?:\(\d{3}\)|\d{3})[- ]*\d{3}[- ]*\d{4}"
    return mask_str(text,pattern,"|||PHONE_NUMBER|||")


def run_mask_ips(text: str) -> tuple[str, int]:
    ipv4_pattern = r'(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)'
    return mask_str(text,ipv4_pattern,"|||IP_ADDRESS|||")

def run_classify_nsfw(text: str) -> tuple[Any, float]:
    model = fasttext.load_model("/home/zhao/code/cs336/assignment4-data-main/data/jigsaw_fasttext_bigrams_nsfw_final.bin")
    clean_text = text.replace("\n", " ").strip()
    labels,scores = model.predict(clean_text,k=1)
    return labels[0].replace("__label__",""), scores[0]


def run_classify_toxic_speech(text: str) -> tuple[Any, float]:
    model = fasttext.load_model("/home/zhao/code/cs336/assignment4-data-main/data/jigsaw_fasttext_bigrams_hatespeech_final.bin")
    clean_text = text.replace("\n", " ").strip()
    labels,scores = model.predict(clean_text,k=1)
    return labels[0].replace("__label__",""), scores[0]


def run_classify_quality(text: str) -> tuple[Any, float]:
    if not os.path.exists("data/quality_fasttext_model.bin"):
        with open("tests/fixtures/high_quality_wiki_reference.txt","r") as f:
            high_quality_data = [line.strip() for line in f.readlines()]
        high_quality_data = [f"__label__wiki {line}" for line in high_quality_data if line.strip()]
        with open("tests/fixtures/low_quality_cc.txt","r") as f:
            low_quality_data = [line.strip() for line in f.readlines()]
        low_quality_data = [f"__label__cc {line}" for line in low_quality_data if line.strip()]
        with open("data/quality_training_data.txt","w") as f:
            for line in high_quality_data + low_quality_data:
                f.write(line + "\n")
        model = fasttext.train_supervised(input="data/quality_training_data.txt", epoch=25, lr=1.0, wordNgrams=2, verbose=2, minCount=1)
        model.save_model("data/quality_fasttext_model.bin")
    model = fasttext.load_model("data/quality_fasttext_model.bin")
    clean_text = text.replace("\n", " ").strip()
    labels,scores = model.predict(clean_text,k=1)
    return labels[0].replace("__label__",""), scores[0]

def run_gopher_quality_filter(text: str) -> bool:
    if text.strip() == "":
        return False
    words = nltk.word_tokenize(text,language='english')
    words = [w for w in words if any(c.isalnum() for c in w)]
    word_count = len(words)
    if word_count < 50 or word_count > 100000:
        return False
    mean_word_length = sum(len(w) for w in words) / len(words)
    if mean_word_length < 3 or mean_word_length > 10:
        return False
    lines = text.split('\n')
    total_lines = len([l for l in lines if l.strip()])
    if total_lines == 0:
        return False
    dot_lines = sum(1 for line in text.split('\n') if line.strip().endswith('...') or line.strip().endswith('…'))
    if dot_lines / total_lines > 0.3:
        return False
    alpha_words = sum(1 for word in words if any(c.isalpha() for c in word))
    if alpha_words / len(words) < 0.8:
        return False
        
    return True


def run_exact_line_deduplication(
    input_files: list[os.PathLike], output_directory: os.PathLike
):
    hash_table = defaultdict(int)
    for input_path in input_files:
        with open(input_path, 'r') as f:
            for line in f.readlines():
                line = line.strip()
                if line:
                    hash_table[hash(line)] += 1
    for input_path in input_files:
        file_name = input_path.name
        output_path = output_directory / file_name
        with open(input_path, 'r') as f:
            with open(f"{output_path}","w") as wf:
                for line in f.readlines():
                    line = line.strip()
                    if hash_table[hash(line)] == 1:
                        wf.write(line+"\n")
                        hash_table[hash(line)] = 0
    
def jaccard_similarity(set1, set2):
    """计算两个集合的真实 Jaccard 相似度"""
    if not set1 or not set2: return 0.0
    return len(set1 & set2) / len(set1 | set2)

def run_minhash_deduplication(
    input_files: list[os.PathLike],
    num_hashes: int,
    num_bands: int,
    ngrams: int,
    jaccard_threshold: float,
    output_directory: os.PathLike,
):
    row_per_band = num_hashes // num_bands
    lsh_table = defaultdict(list)
    signatures = {}
    # 先ngram，再将每个ngram转化成hash
    # 用k个不同hash函数对原始hash进行hash，获得minihash签名
    # minihash签名分桶，桶名为 band 编号和该 band 的内容的 hash，值为文档名。这样通过每个文档的签名就能找到候选对
    # 如果2个文档在同一个桶里出现了，他们就是候选对
    # 通过计算候选对的真实jaccard相似度，判断是否保留
    for input_file in input_files:
        doc_name = input_file.name
        with open(input_file, 'r') as f:
            full_text = ["\n".join(f.readlines())]
            for text in full_text:
                text = text.lower()
                ngrams_list = ["".join(ng) for ng in nltk_ngrams(text.split(), ngrams)]
                ngrams_hash = [int(hashlib.md5(ng.encode("utf-8")).hexdigest(),16) for ng in ngrams_list]
                sig = []
                for i in range(num_hashes):
                    # min_val = min([hash(h^i) for h in ngrams_hash]) if ngrams_hash else 0
                    min_val = min([int(hashlib.md5((str(h ^ i)).encode('utf-8')).hexdigest(), 16) for h in ngrams_hash]) if ngrams_hash else 0
                    sig.append(min_val)
                signatures[doc_name] = sig
                for band in range(num_bands):
                    start,end = band*row_per_band, (band+1)*row_per_band
                    band_content = tuple(sig[start:end])
                    bucket_key = hash((band, band_content))
                    lsh_table[bucket_key].append(doc_name)

    # 4. 评估 LSH 发现的候选对
    candidates = set()
    for doc_names in lsh_table.values():
        if len(doc_names) > 1:
            for i in range(len(doc_names)):
                for j in range(i + 1, len(doc_names)):
                    candidates.add(tuple(sorted((doc_names[i], doc_names[j])))) 

    to_write = {doc_name: True for doc_name in signatures.keys()}
    for doc1, doc2 in candidates:
        set1 = signatures[doc1]
        set2 = signatures[doc2]
        sim = jaccard_similarity(set(set1), set(set2))
        if sim >= jaccard_threshold:
            to_write[doc2] = False
    for input_file in input_files:
        doc_name = input_file.name
        if to_write[doc_name] == False:
            continue
        output_path = output_directory / doc_name
        with open(input_file, 'r') as f, open(f"{output_path}","w") as wf:
            for line in f.readlines():
                wf.write(line)

def run_jsonl_minhash_deduplication(
    input_files: list[os.PathLike],
    num_hashes: int,
    num_bands: int,
    ngrams: int,
    jaccard_threshold: float,
    output_directory: os.PathLike,
):
    row_per_band = num_hashes // num_bands
    lsh_table = defaultdict(list)
    signatures = {}
    # 先ngram，再将每个ngram转化成hash
    # 用k个不同hash函数对原始hash进行hash，获得minihash签名
    # minihash签名分桶，桶名为 band 编号和该 band 的内容的 hash，值为文档名。这样通过每个文档的签名就能找到候选对
    # 如果2个文档在同一个桶里出现了，他们就是候选对
    # 通过计算候选对的真实jaccard相似度，判断是否保留
    for input_file in input_files:
        with open(input_file, 'r') as f:
            for line in f:
                if line.strip() == "":
                    continue
                doc = json.loads(line)
                doc_name = doc['url']
                text = doc['content'].lower()
                ngrams_list = ["".join(ng) for ng in nltk_ngrams(text.split(), ngrams)]
                ngrams_hash = [int(hashlib.md5(ng.encode("utf-8")).hexdigest(),16) for ng in ngrams_list]
                sig = []
                for i in range(num_hashes):
                    # min_val = min([hash(h^i) for h in ngrams_hash]) if ngrams_hash else 0
                    min_val = min([int(hashlib.md5((str(h ^ i)).encode('utf-8')).hexdigest(), 16) for h in ngrams_hash]) if ngrams_hash else 0
                    sig.append(min_val)
                signatures[doc_name] = sig
                for band in range(num_bands):
                    start,end = band*row_per_band, (band+1)*row_per_band
                    band_content = tuple(sig[start:end])
                    bucket_key = hash((band, band_content))
                    lsh_table[bucket_key].append(doc_name)

    # 4. 评估 LSH 发现的候选对
    candidates = set()
    for doc_names in lsh_table.values():
        if len(doc_names) > 1:
            for i in range(len(doc_names)):
                for j in range(i + 1, len(doc_names)):
                    candidates.add(tuple(sorted((doc_names[i], doc_names[j])))) 

    to_write = {doc_name: True for doc_name in signatures.keys()}
    for doc1, doc2 in candidates:
        set1 = signatures[doc1]
        set2 = signatures[doc2]
        sim = jaccard_similarity(set(set1), set(set2))
        if sim > jaccard_threshold:
            to_write[doc2] = False
    for input_file in input_files:
        output_path = os.path.join(output_directory,Path(input_file).name)
        with open(input_file, 'r') as f,open(f"{output_path}","w",encoding="utf-8") as wf:
            for line in f:
                doc = json.loads(line)
                doc_name = doc['url']
                text = doc['content']
                if to_write[doc_name] == False:
                    continue
                print(text)
                wf.write(json.dumps(doc,ensure_ascii=False)+"\n")