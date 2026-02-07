#%%
from typing import Callable,List
from vllm import SamplingParams, LLM
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn
def evaluate_vllm(
    vllm_model:LLM,
    reward_fn:Callable[[str,str],dict[str,float]],
    prompts:List[str],
    eval_sampling_prams:SamplingParams,
):
    outs = vllm_model.generate(prompts=prompts,sampling_params=eval_sampling_prams,)
    rewards = reward_fn(outs)
    return rewards

if __name__ == "__main__":
    llm = LLM(model="Qwen/Qwen2.5-Math-1.5B", tokenizer="Qwen/Qwen2.5-Math-1.5B", device="cpu")
    sample_params = SamplingParams(n=1,temperature=1.0,top_p=1.0,)
    prompts = [
    ]
    evaluate_vllm(llm,reward_fn=r1_zero_reward_fn,prompts=prompts,eval_sampling_prams=sample_params)
# %%
