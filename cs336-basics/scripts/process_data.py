import concurrent.futures 
import os  
from tqdm import tqdm  
import json
import pathlib
from fastwarc.warc import ArchiveIterator, WarcRecordType 
from tldextract import TLDExtract
from collections import Counter
import multiprocessing as mp
from tqdm import tqdm
from tests.adapters import (
    run_identify_language,
    run_mask_emails,
    run_mask_phone_numbers,
    run_mask_ips,
    run_classify_nsfw,
    run_exact_line_deduplication,
    run_gopher_quality_filter,
    run_classify_toxic_speech,
    run_classify_quality,
    run_minhash_deduplication,
    run_jsonl_minhash_deduplication
)
def process_single_wet_file(input_path: str, output_path: str):  
    # TODO: read input path, process the input, and write the output to output_path return output_path  
    stats = Counter()
    input_path = pathlib.Path(input_path)
    input_file = input_path.name
    temp_out_file = f"/tmp/{input_file.replace('.warc.wet.gz','.jsonl')}"

    with open(input_path, 'rb') as stream, open(temp_out_file, "w") as outfile:
        iterator = ArchiveIterator(
            stream,
            record_types=WarcRecordType.conversion,
            parse_http=False
        )
        for record in tqdm(iterator):
            uri = record.headers.get('WARC-Target-URI')
            content = record.reader.read().decode('utf-8', errors='ignore')
            # content = content.lower().strip()
            if not content.strip():
                stats['empty_content'] += 1
                continue
            # 剔除email，phone，ips
            content, _ = run_mask_emails(content)
            content, _ = run_mask_phone_numbers(content)
            content, _ = run_mask_ips(content)
            language, language_score = run_identify_language(content)
            if language != 'en' or language_score < 0.8:
                stats['non_english'] += 1
                continue
            nsfw_label, nsfw_score = run_classify_nsfw(content)
            if nsfw_label == 'nsfw' and nsfw_score > 0.7:
                stats['nsfw'] += 1
                continue
            toxic_label, toxic_score = run_classify_toxic_speech(content)
            if toxic_label == 'toxic' and toxic_score > 0.7:
                stats['toxic'] += 1
                continue
            if not run_gopher_quality_filter(content):
                stats['low_quality_gopher'] += 1
                continue
            # quality_label, quality_score = run_classify_quality(content)
            # if quality_label == 'cc' and quality_score > 0.7:   
            #     continue
            # with open(temp_out_file,"a+") as outfile:
            #     outfile.write(content)
            doc = {
                "url": uri,
                "content": content
            }
            outfile.write(json.dumps(doc,ensure_ascii=False) + "\n")
        return temp_out_file, stats
        

if __name__ == "__main__":
    # Set up the executor  
    input_dir = "data/CC/"
    output_dir = "data/CC_processed/"  
    num_cpus = len(os.sched_getaffinity(0)) 
    executor = concurrent.futures.ProcessPoolExecutor(max_workers=num_cpus,mp_context=mp.get_context("spawn")) 
    
    wet_filepaths =[f for f in os.listdir(input_dir) if f.endswith("wet.gz")][:2]
    output_directory_path = output_dir
    futures = [] 
    output_files = []
    global_stats = Counter()
    # for wet_filename in wet_filepaths:  
    #     # For each warc.wet.gz filepath, submit a job to the executor and get a future back 
    #     # wet_filename = str(pathlib.Path(wet_filepath).name) 
    #     wet_filepath = os.path.join(input_dir,wet_filename)
    #     output_filepath = os.path.join(output_directory_path, wet_filename)
    #     # future = executor.submit(process_single_wet_file, wet_filepath, output_filepath)
    #     # futures.append(future)
    #     output_file,stats = process_single_wet_file(wet_filepath, output_filepath)
    # # for future in tqdm(concurrent.futures.as_completed(futures), total=len(wet_filepaths), ): 
    # #     output_file,stats = future.result() 
    #     global_stats.update(stats)
    #     output_files.append(output_file)
    #     print(f"Output file written: {output_file}")
    output_files = [
        "/tmp/CC-MAIN-20251107142324-20251107172324-00100.jsonl",
        "/tmp/CC-MAIN-20251106231041-20251107021041-00700.jsonl"
    ]
    print("Global stats:", global_stats)
    run_jsonl_minhash_deduplication(output_files,num_hashes=128,num_bands=8,ngrams=4,jaccard_threshold=0.98,output_directory=output_directory_path)