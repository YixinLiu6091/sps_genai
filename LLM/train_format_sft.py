"""Supervised format warm-up from the Module 9 GPT-2 checkpoint."""
import argparse
import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from LLM.reward import reward_details
from LLM.train_gpt2 import Collator, choose_device, train_epoch, evaluate as evaluate_nll
from LLM.train_rl import write_json
from LLM.train_rl_v2 import prompt_ids, evaluate as evaluate_generation

ROOT = Path(__file__).resolve().parent


def read_records(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class FormatDataset(Dataset):
    def __init__(self, records, tokenizer, max_new=96):
        self.examples = []
        self.records = []
        for row in records:
            text = row["formatted_answer"]
            if not reward_details(text)["format_ok"]:
                continue
            context = prompt_ids(row["question"], tokenizer, torch.device("cpu"))[0].tolist()
            target = tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id]
            # Never truncate a reference mid-sentence or label an artificial end.
            if len(target) > max_new:
                continue
            self.examples.append((context + target, [-100] * len(context) + target))
            self.records.append(row)
        if not self.examples:
            raise ValueError("No valid formatted examples.")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


def select_validation(records, size, seed):
    rng = random.Random(seed)
    buckets = {}
    for record in records:
        buckets.setdefault(record.get("category", "other"), []).append(record)
    for rows in buckets.values():
        rng.shuffle(rows)
    selected = []
    while len(selected) < min(size, len(records)):
        for rows in buckets.values():
            if rows and len(selected) < size:
                selected.append(rows.pop())
    return selected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sft", type=Path, default=ROOT/"checkpoints"/"gpt2_sft")
    p.add_argument("--output", type=Path, default=ROOT/"checkpoints"/"gpt2_format_sft")
    p.add_argument("--data-dir", type=Path, default=ROOT/"data"/"format_qa_balanced")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--eval-size", type=int, default=20)
    p.add_argument("--eval-samples", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["auto","cpu","mps","cuda"],default="auto")
    a = p.parse_args()
    if min(a.epochs,a.batch_size,a.grad_accum,a.eval_size,a.eval_samples)<1 or not 16<=a.max_new_tokens<=256 or a.lr<=0:
        p.error("Invalid training settings.")
    if a.output.resolve()==a.sft.resolve() or (a.output.exists() and any(a.output.iterdir())):
        p.error("Select a new empty output directory; do not overwrite the baseline.")
    if not (a.sft/"config.json").is_file():
        p.error(f"Missing Module 9 checkpoint: {a.sft}")
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    device=choose_device(a.device)
    print(f"Device: {device}\nStarting checkpoint: {a.sft}",flush=True)
    tokenizer=AutoTokenizer.from_pretrained(a.sft,local_files_only=True)
    tokenizer.pad_token=tokenizer.eos_token
    model=AutoModelForCausalLM.from_pretrained(a.sft,local_files_only=True).to(device)
    model.config.pad_token_id=tokenizer.pad_token_id
    model.config.use_cache=False
    train=FormatDataset(read_records(a.data_dir/"train.jsonl"),tokenizer,a.max_new_tokens)
    val=FormatDataset(read_records(a.data_dir/"validation.jsonl"),tokenizer,a.max_new_tokens)
    collate=Collator(tokenizer.pad_token_id)
    train_loader=DataLoader(train,batch_size=a.batch_size,shuffle=True,
                            generator=torch.Generator().manual_seed(a.seed),collate_fn=collate)
    val_loader=DataLoader(val,batch_size=a.batch_size,collate_fn=collate)
    held=select_validation(val.records,a.eval_size,a.seed)
    print(f"Training examples: {len(train)} | Validation examples: {len(val)}",flush=True)
    nll_before=evaluate_nll(model,val_loader,device)
    print("Before warm-up validation NLL:",json.dumps(nll_before),flush=True)
    before,before_rows=evaluate_generation(model,tokenizer,held,device,a.max_new_tokens,a.eval_samples,a.seed+1)
    print("Before warm-up generation:",json.dumps(before),flush=True)
    torch.manual_seed(a.seed+2)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,foreach=False)
    history=[]
    for epoch in range(1,a.epochs+1):
        print(f"Epoch {epoch}/{a.epochs}",flush=True)
        train_loss=train_epoch(model,train_loader,opt,device,a.grad_accum)
        val_nll=evaluate_nll(model,val_loader,device)
        history.append({"epoch":epoch,"train_loss":train_loss,"validation":val_nll})
        print(f"Validation loss={val_nll['loss']:.4f}, perplexity={val_nll['perplexity']:.2f}",flush=True)
    after,after_rows=evaluate_generation(model,tokenizer,held,device,a.max_new_tokens,a.eval_samples,a.seed+1)
    print("After warm-up generation:",json.dumps(after),flush=True)
    a.output.mkdir(parents=True,exist_ok=True)
    model.config.use_cache=True
    model.save_pretrained(a.output)
    tokenizer.save_pretrained(a.output)
    write_json(a.output/"warmup_metrics.json",{
        "algorithm":"Supervised answer-only causal language modeling",
        "starting_checkpoint":str(a.sft),"train_examples":len(train),"validation_examples":len(val),
        "epochs":a.epochs,"learning_rate":a.lr,"max_new_tokens":a.max_new_tokens,
        "seed":a.seed,"validation_nll_before":nll_before,"history":history,
        "generation_before":before,"generation_after":after,
        "test_set_used":False,
    })
    write_json(a.output/"evaluation_examples.json",{"before":before_rows,"after":after_rows})
    print(f"Format warm-up model saved in: {a.output}",flush=True)


if __name__=="__main__":
    main()
