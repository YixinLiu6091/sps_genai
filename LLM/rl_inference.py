"""Inference for the final Assignment 5 RL V3 checkpoint."""
import os
import re
import threading
from functools import lru_cache
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from LLM.reward import reward_details
from LLM.reward_v3 import INSTRUCTION_COPY, repeated_ngram_rate
from LLM.train_rl_v2 import prompt_ids
from LLM.train_gpt2 import choose_device

DEFAULT_RL_CHECKPOINT = Path(__file__).resolve().parent / "checkpoints" / "gpt2_rl_v3"
_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def load_rl_model():
    path = Path(os.environ.get("LLM_RL_CHECKPOINT", str(DEFAULT_RL_CHECKPOINT)))
    if not (path/"config.json").is_file():
        raise FileNotFoundError(f"RL checkpoint not found: {path}. Run LLM.train_rl_v3 first.")
    device=choose_device("auto")
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
    tokenizer.pad_token=tokenizer.eos_token
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True).to(device).eval()
    return model,tokenizer,device,path.name


@torch.inference_mode()
def generate_rl_answer(question, length=96, mode="greedy"):
    with _LOCK:
        model,tokenizer,device,checkpoint=load_rl_model()
        context=prompt_ids(question,tokenizer,device)
        kwargs={"do_sample":mode=="sampled"}
        if mode=="sampled":
            # Match the stochastic policy evaluated on the independent test set.
            kwargs.update(temperature=1.0,top_k=0,top_p=1.0)
        generated=model.generate(
            input_ids=context,attention_mask=torch.ones_like(context),
            max_new_tokens=length,pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,use_cache=True,**kwargs,
        )
        # Return raw generated text, without inserting the prefix or repairing format.
        text=tokenizer.decode(generated[0,context.shape[1]:],skip_special_tokens=True).strip()
        fmt=reward_details(text)
        return {"generated_text":text,"model":checkpoint,"mode":mode,
                "format_ok":fmt["format_ok"],"word_count":fmt["word_count"],
                "repeated_prefix":len(re.findall(r"\bAnswer\s*:",text,re.I))>1,
                "repeated_ngram_rate":round(repeated_ngram_rate(text),4),
                "instruction_copy":bool(INSTRUCTION_COPY.search(text))}
