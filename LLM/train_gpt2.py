"""Module 9 Activity: supervised fine-tuning of GPT-2 on Nectar."""
import argparse
import json
import math
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
BASE_MODEL = "openai-community/gpt2"


def choose_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class NectarDataset(Dataset):
    def __init__(self, path, tokenizer, max_length, limit=None):
        with path.open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        self.examples = []
        for row in rows[:limit]:
            prompt = tokenizer.encode(row["prompt"], add_special_tokens=False)
            answer = tokenizer.encode(row["answer"], add_special_tokens=False)
            if not prompt or not answer:
                continue
            # Keep the end of a long prompt, including the Assistant: marker.
            prompt = prompt[-min(max_length // 3, len(prompt)):]
            available = max_length - len(prompt)
            target = answer[:available]
            if len(answer) < available:
                target.append(tokenizer.eos_token_id)
            self.examples.append((prompt + target, [-100] * len(prompt) + target))
        if not self.examples:
            raise ValueError(f"No usable samples in {path}")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        return self.examples[i]


class Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, examples):
        width = max(len(ids) for ids, _ in examples)
        inputs, masks, labels = [], [], []
        for ids, target in examples:
            n = width - len(ids)
            inputs.append(ids + [self.pad_id] * n)
            masks.append([1] * len(ids) + [0] * n)
            labels.append(target + [-100] * n)
        return {"input_ids": torch.tensor(inputs), "attention_mask": torch.tensor(masks),
                "labels": torch.tensor(labels)}


def to_device(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss = total_tokens = 0
    for batch in loader:
        batch = to_device(batch, device)
        count = int((batch["labels"][:, 1:] != -100).sum().item())
        total_loss += float(model(**batch).loss.item()) * count
        total_tokens += count
    loss = total_loss / total_tokens
    return {"loss": loss, "perplexity": math.exp(min(loss, 700)), "answer_tokens": total_tokens}


def train_epoch(model, loader, optimizer, device, accumulation):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = total_tokens = group_tokens = 0
    for i, batch in enumerate(loader, 1):
        batch = to_device(batch, device)
        count = int((batch["labels"][:, 1:] != -100).sum().item())
        loss = model(**batch).loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss at batch {i}")
        # Accumulate token-summed gradients, then normalize by total answer tokens.
        (loss * count).backward()
        total_loss += loss.detach().item() * count
        total_tokens += count
        group_tokens += count
        if i % accumulation == 0 or i == len(loader):
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.div_(group_tokens)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            group_tokens = 0
        if i % 20 == 0 or i == len(loader):
            print(f"  Batch {i}/{len(loader)} | loss={total_loss / total_tokens:.4f}", flush=True)
    return total_loss / total_tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "checkpoints" / "gpt2_sft")
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--train-size", type=int)
    parser.add_argument("--test-size", type=int)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.grad_accum) < 1 or not 16 <= args.max_length <= 1024:
        parser.error("Positive epochs/batch/accumulation and max-length between 16 and 1024 required.")
    if any(n is not None and n < 1 for n in (args.train_size, args.test_size)):
        parser.error("Split sizes must be positive.")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error(f"Output already contains files: {args.output}. Choose a different --output.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    print(f"Device: {device}\nLoading {args.base_model}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.base_model).to(device)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    train = NectarDataset(args.data_dir / "train.jsonl", tokenizer, args.max_length, args.train_size)
    test = NectarDataset(args.data_dir / "test.jsonl", tokenizer, args.max_length, args.test_size)
    collator = Collator(tokenizer.pad_token_id)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                             generator=torch.Generator().manual_seed(args.seed), collate_fn=collator)
    test_loader = DataLoader(test, batch_size=args.batch_size, collate_fn=collator)
    print(f"Training examples: {len(train)} | Test examples: {len(test)}", flush=True)
    print("Evaluating pre-trained GPT-2 on test data...", flush=True)
    baseline = evaluate(model, test_loader, device)
    print(f"Before fine-tuning: loss={baseline['loss']:.4f}, perplexity={baseline['perplexity']:.2f}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, foreach=False)
    history = []
    for epoch in range(1, args.epochs + 1):
        print(f"Epoch {epoch}/{args.epochs}", flush=True)
        history.append(train_epoch(model, train_loader, optimizer, device, args.grad_accum))
    final = evaluate(model, test_loader, device)
    print(f"After fine-tuning: loss={final['loss']:.4f}, perplexity={final['perplexity']:.2f}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    model.config.use_cache = True
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    metrics = {"base_model": args.base_model, "train_examples": len(train), "test_examples": len(test),
               "seed": args.seed, "max_length": args.max_length, "learning_rate": args.lr,
               "train_loss_by_epoch": history, "before": baseline, "after": final}
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Model and metrics saved in: {args.output}", flush=True)


if __name__ == "__main__":
    main()
