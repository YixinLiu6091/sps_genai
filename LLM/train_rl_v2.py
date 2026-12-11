"""REINFORCE post-training with relevance-aware rewards and a supervised anchor."""
import argparse
import json
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

from LLM.reward import question_from_nectar
from LLM.reward_v2 import rl_prompt, reward_details_v2
from LLM.train_gpt2 import choose_device, Collator
from LLM.train_rl import (InitialTokenExploration, prefix_tokens, completion_mask,
                          reinforce_loss, write_json)

ROOT = Path(__file__).resolve().parent


def load_pairs(path):
    with path.open(encoding="utf-8") as f:
        return [dict(row, question=question_from_nectar(row["prompt"]))
                for row in map(json.loads, (line for line in f if line.strip()))]


def prompt_ids(question, tokenizer, device, max_prompt=128):
    ids = tokenizer.encode(question, add_special_tokens=False)
    if len(ids) > 64:
        question = tokenizer.decode(ids[:32]) + " ... " + tokenizer.decode(ids[-32:])
    encoded = tokenizer.encode(rl_prompt(question), add_special_tokens=False)[-max_prompt:]
    return torch.tensor([encoded], dtype=torch.long, device=device)


@torch.no_grad()
def rollout(model, tokenizer, question, device, count, max_new, greedy=False, bias=0.0):
    context = prompt_ids(question, tokenizer, device)
    processors = LogitsProcessorList()
    if bias and not greedy:
        processors.append(InitialTokenExploration(context.shape[1], prefix_tokens(tokenizer), bias))
    sequences = model.generate(
        input_ids=context, attention_mask=torch.ones_like(context), do_sample=not greedy,
        num_return_sequences=count, temperature=1.0 if not greedy else None,
        top_k=0 if not greedy else None, top_p=1.0 if not greedy else None,
        max_new_tokens=max_new, logits_processor=processors,
        pad_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id, use_cache=True,
    )
    tokens = sequences[:, context.shape[1]:]
    mask = completion_mask(tokens, tokenizer.eos_token_id)
    texts = [tokenizer.decode(row[keep].tolist(), skip_special_tokens=True).strip()
             for row, keep in zip(tokens, mask)]
    return sequences, mask, texts, context.shape[1]


def anchor_batch(row, tokenizer, device, max_length=192):
    """Original Module 9 QA objective, without adding the target format to the label."""
    prompt = tokenizer.encode(row["prompt"], add_special_tokens=False)[-(max_length // 3):]
    answer = tokenizer.encode(row["answer"], add_special_tokens=False)
    available = max_length - len(prompt)
    target = answer[:available]
    if len(answer) < available:
        target += [tokenizer.eos_token_id]
    sample = (prompt + target, [-100] * len(prompt) + target)
    return {k: v.to(device) for k, v in Collator(tokenizer.eos_token_id)([sample]).items()}


def summary(rows):
    return {
        "mean_reward": sum(r["reward"] for r in rows) / len(rows),
        "mean_relevance": sum(r["relevance"] for r in rows) / len(rows),
        "format_accuracy": sum(r["format_ok"] for r in rows) / len(rows),
        "prefix_accuracy": sum(r["prefix_ok"] for r in rows) / len(rows),
        "relevant_format_accuracy": sum(r["format_ok"] and r["relevance"] >= 0.25
                                        and r["matched_novel_reference_terms"] > 0
                                        and not r["question_copy"] for r in rows) / len(rows),
        "zero_reference_overlap": sum(r["matched_reference_terms"] == 0 for r in rows) / len(rows),
        "distinct_response_rate": len({r["completion"] for r in rows}) / len(rows),
        "count": len(rows),
    }


@torch.no_grad()
def evaluate(model, tokenizer, held_out, device, max_new, samples, seed):
    model.eval()
    torch.manual_seed(seed)
    rows = []
    for item in held_out:
        for mode, count in (("greedy", 1), ("sampled", samples)):
            _, _, texts, _ = rollout(model, tokenizer, item["question"], device,
                                     count, max_new, greedy=(mode == "greedy"))
            for text in texts:
                rows.append({"question": item["question"], "mode": mode,
                             "completion": text, **reward_details_v2(text, item["question"], item["answer"])})
    return {mode: summary([r for r in rows if r["mode"] == mode])
            for mode in ("greedy", "sampled")}, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft", type=Path, default=ROOT / "checkpoints" / "gpt2_sft")
    parser.add_argument("--output", type=Path, default=ROOT / "checkpoints" / "gpt2_rl_v2")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--rollouts", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--eval-size", type=int, default=16)
    parser.add_argument("--eval-samples", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--anchor-weight", type=float, default=0.4)
    parser.add_argument("--exploration-bias", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    args = parser.parse_args()
    if (args.rollouts < 2 or min(args.steps, args.eval_size, args.eval_samples) < 1
            or not 8 <= args.max_new_tokens <= 256 or args.lr <= 0
            or args.anchor_weight < 0 or args.exploration_bias < 0):
        parser.error("Invalid training arguments.")
    if args.output.resolve() == args.sft.resolve() or (args.output.exists() and any(args.output.iterdir())):
        parser.error("Choose a new empty checkpoint output; do not overwrite the baseline.")
    if not (args.sft / "config.json").is_file():
        parser.error(f"Missing SFT source checkpoint: {args.sft}")

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.sft, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.sft, local_files_only=True).to(device)
    model.eval()
    train = load_pairs(args.data_dir / "train.jsonl")
    test = load_pairs(args.data_dir / "test.jsonl")
    held_out = rng.sample(test, min(args.eval_size, len(test)))
    print(f"Device: {device}\nStarting checkpoint: {args.sft}", flush=True)
    print(f"Evaluating SFT model before improved RL ({len(held_out)} questions)...", flush=True)
    before, before_rows = evaluate(model, tokenizer, held_out, device, args.max_new_tokens, args.eval_samples, args.seed + 1)
    print("Before RL v2:", json.dumps(before), flush=True)
    torch.manual_seed(args.seed + 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, foreach=False)
    biased_ids = prefix_tokens(tokenizer)
    order = []
    history = []
    for step in range(1, args.steps + 1):
        if not order:
            order = list(train)
            rng.shuffle(order)
        row = order.pop()
        bias = args.exploration_bias * max(0.0, 1.0 - (step - 1) / max(1, args.steps // 2))
        seq, mask, texts, length = rollout(model, tokenizer, row["question"], device,
                                          args.rollouts, args.max_new_tokens, bias=bias)
        details = [dict(completion=t, **reward_details_v2(t, row["question"], row["answer"])) for t in texts]
        rewards = torch.tensor([d["reward"] for d in details], dtype=torch.float32, device=device)
        optimizer.zero_grad(set_to_none=True)
        # Divide by a fixed maximum rollout length, not an action-dependent length.
        # This keeps the policy-gradient and supervised terms on comparable scales.
        policy_value = 0.0
        updated = rewards.unique().numel() > 1
        if updated:
            policy = reinforce_loss(model, seq, mask, length, rewards, bias, biased_ids) / args.max_new_tokens
            if not torch.isfinite(policy):
                raise RuntimeError(f"Non-finite policy loss at step {step}")
            policy_value = float(policy.detach().item())
            policy.backward()
            del policy
        anchor_value = 0.0
        if args.anchor_weight:
            # Second backward pass avoids keeping both computation graphs in RAM.
            anchor = model(**anchor_batch(row, tokenizer, device), use_cache=False).loss
            if not torch.isfinite(anchor):
                raise RuntimeError(f"Non-finite supervised anchor at step {step}")
            anchor_value = float(anchor.detach().item())
            (args.anchor_weight * anchor).backward()
            del anchor
        if updated or args.anchor_weight:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        stats = summary(details)
        history.append({"step": step, **stats, "policy_loss": policy_value,
                        "anchor_loss": anchor_value, "policy_updated": updated, "exploration_bias": bias})
        if step == 1 or step % 5 == 0 or step == args.steps:
            recent = history[-10:]
            def avg(key):
                return sum(x[key] for x in recent) / len(recent)
            print(f"Step {step:3d}/{args.steps} | reward={avg('mean_reward'):.3f} | "
                  f"format={avg('format_accuracy'):.1%} | relevance={avg('mean_relevance'):.3f} | "
                  f"relevant+formatted={avg('relevant_format_accuracy'):.1%} | "
                  f"anchor loss={anchor_value:.3f}", flush=True)

    print("Evaluating improved RL on the same held-out questions...", flush=True)
    after, after_rows = evaluate(model, tokenizer, held_out, device, args.max_new_tokens, args.eval_samples, args.seed + 1)
    print("After RL v2:", json.dumps(after), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    model.config.use_cache = True
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    write_json(args.output / "rl_metrics.json", {
        "algorithm": "REINFORCE with leave-one-out baseline and supervised QA anchor",
        "starting_checkpoint": str(args.sft), "steps": args.steps,
        "rollouts_per_step": args.rollouts, "max_new_tokens": args.max_new_tokens,
        "seed": args.seed, "learning_rate": args.lr, "anchor_weight": args.anchor_weight,
        "policy_updates": sum(x["policy_updated"] for x in history),
        "before": before, "after": after, "training_history": history,
    })
    write_json(args.output / "evaluation_examples.json", {"before": before_rows, "after": after_rows})
    print(f"Improved RL checkpoint and evaluation saved in: {args.output}", flush=True)


if __name__ == "__main__":
    main()
