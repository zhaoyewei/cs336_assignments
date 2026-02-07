import os
import sys
from vllm import LLM, SamplingParams
prompts = [
    "Hello, my name is",
    "The president of the United States is", 
    "The capital of France is", 
    "The future of AI is",
]
sampling_params = SamplingParams(temperature=0.7, top_p=1.0, max_tokens=32,stop=["\n"])

llm = LLM(model="Qwen/Qwen2.5-Math-1.5B", tokenizer="Qwen/Qwen2.5-Math-1.5B", enforce_eager=True)
outputs = llm.generate(prompts, sampling_params=sampling_params)


for output in outputs:
    print("Prompt:", output.prompt)
    print("Generated Text:", output.text)
    print()