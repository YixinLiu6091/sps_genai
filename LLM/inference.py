"""Load the Module 9 fine-tuned model once and generate token continuations."""
import os
from functools import lru_cache
from pathlib import Path
import threading

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "checkpoints" / "gpt2_sft"
_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def load_model():
    path = Path(os.environ.get("LLM_CHECKPOINT", str(DEFAULT_CHECKPOINT)))
    if not (path / "config.json").is_file():
        raise FileNotFoundError(f"GPT-2 checkpoint not found: {path}. Run LLM.train_gpt2 first.")
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True).to(device)
    model.eval()
    return model, tokenizer, device


def format_prompt(question):
    return f"Human: {question.strip()}\n\nAssistant: "


@torch.inference_mode()
def generate_answer(question, length):
    with _LOCK:
        model, tokenizer, device = load_model()
        prompt = format_prompt(question)
        # Match the 64-token prompt budget used for SFT.
        ids = tokenizer.encode(prompt, add_special_tokens=False)[-64:]
        input_ids = torch.tensor([ids], device=device)
        output = model.generate(
            input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
            max_new_tokens=length, do_sample=False,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        )
        return tokenizer.decode(output[0, input_ids.shape[1]:], skip_special_tokens=True).strip()
