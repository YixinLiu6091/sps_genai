"""Module 11: on-policy REINFORCE post-training of the Module 9 GPT-2."""
import argparse
import json
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

from LLM.reward import question_from_nectar, reward_details, rl_prompt
from LLM.train_gpt2 import choose_device

ROOT = Path(__file__).resolve().parent


def load_questions(path):
    with path.open(encoding="utf-8") as f:
        return [question_from_nectar(json.loads(line)["prompt"]) for line in f if line.strip()]


def prompt_ids(question, tokenizer, device, max_prompt=128):
    # Preserve the formatting instruction/example, even if a Nectar question is long.
    qids = tokenizer.encode(question, add_special_tokens=False)
    if len(qids) > 48:
        question = tokenizer.decode(qids[:24]) + " ... " + tokenizer.decode(qids[-24:])
    prompt = tokenizer.encode(rl_prompt(question), add_special_tokens=False)[-max_prompt:]
    return torch.tensor([prompt], dtype=torch.long, device=device)


def completion_mask(tokens, eos_id):
    """Mask everything after the first EOS, but keep that EOS as a policy action."""
    eos = (tokens == eos_id).long()
    return (eos.cumsum(dim=1) - eos == 0)


class InitialTokenExploration(LogitsProcessor):
    """Soft exploration bonus for the prefix's initial token; never forces it."""
    def __init__(self, prompt_len, token_ids, bias):
        self.prompt_len, self.token_ids, self.bias = prompt_len, token_ids, bias

    def __call__(self, input_ids, scores):
        if input_ids.shape[1] == self.prompt_len and self.bias:
            scores = scores.clone()
            scores[:, self.token_ids] += self.bias
        return scores


def prefix_tokens(tokenizer):
    return sorted({tokenizer.encode(text, add_special_tokens=False)[0]
                   for text in ("Answer", " Answer")})


@torch.no_grad()
def rollout(model, tokenizer, question, device, count, max_new, greedy=False, bias=0.0):
    context = prompt_ids(question, tokenizer, device)
    processors = LogitsProcessorList()
    if bias and not greedy:
        processors.append(InitialTokenExploration(context.shape[1], prefix_tokens(tokenizer), bias))
    sequences = model.generate(
        input_ids=context, attention_mask=torch.ones_like(context),
        do_sample=not greedy, num_return_sequences=count,
        temperature=1.0 if not greedy else None,
        top_k=0 if not greedy else None, top_p=1.0 if not greedy else None,
        logits_processor=processors, max_new_tokens=max_new, pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id, use_cache=True,
    )
    tokens = sequences[:, context.shape[1]:]
    mask = completion_mask(tokens, tokenizer.eos_token_id)
    texts = [
        tokenizer.decode(row[keep].tolist(), skip_special_tokens=True).strip()
        for row, keep in zip(tokens, mask)
    ]
    return sequences, mask, texts, context.shape[1]


def reinforce_loss(model, sequences, mask, prompt_len, rewards, bias=0.0, biased_ids=()):
    """-E[(R - baseline) sum log π(a|s)]; leave-one-out baseline."""
    full_mask = torch.cat(
        [torch.ones_like(sequences[:, :prompt_len]), mask.long()], dim=1
    )
    logits = model(input_ids=sequences, attention_mask=full_mask, use_cache=False).logits
    action_logits = logits[:, prompt_len - 1:-1, :].float()
    if bias:
        # Match the sampling policy exactly when the exploration bonus is enabled.
        action_logits = action_logits.clone()
        action_logits[:, 0, list(biased_ids)] += bias
    actions = sequences[:, prompt_len:]
    logp = torch.log_softmax(action_logits, dim=-1).gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    trajectory_logp = (logp * mask).sum(dim=1)
    baseline = (rewards.sum() - rewards) / (len(rewards) - 1)
    advantages = (rewards - baseline).detach()
    return -(advantages * trajectory_logp).mean()


@torch.no_grad()
def evaluate(model, tokenizer, questions, device, max_new, samples, seed):
    # Greedy is the deployment behavior; sampled results report the stochastic policy.
    model.eval()
    torch.manual_seed(seed)
    rows = []
    for question in questions:
        for mode, count in [("greedy", 1), ("sampled", samples)]:
            _, _, texts, _ = rollout(model, tokenizer, question, device, count, max_new, mode == "greedy")
            for text in texts:
                rows.append({"question": question, "mode": mode, "completion": text, **reward_details(text)})
    metrics = {}
    for mode in ("greedy", "sampled"):
        subset = [r for r in rows if r["mode"] == mode]
        metrics[mode] = {
            "mean_reward": sum(r["reward"] for r in subset) / len(subset),
            "format_accuracy": sum(r["format_ok"] for r in subset) / len(subset),
            "prefix_accuracy": sum(r["prefix_ok"] for r in subset) / len(subset),
            "count": len(subset),
        }
    return metrics, rows


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft", type=Path, default=ROOT / "checkpoints" / "gpt2_sft")
    parser.add_argument("--output", type=Path, default=ROOT / "checkpoints" / "gpt2_rl")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--rollouts", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--eval-size", type=int, default=16)
    parser.add_argument("--eval-samples", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--exploration-bias", type=float, default=8.0,
                        help="Initial soft bonus for exploring Answer prefix; annealed to zero.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    args = parser.parse_args()
    if args.rollouts < 2 or min(args.steps, args.eval_size, args.eval_samples) < 1 or not 8 <= args.max_new_tokens <= 256 or args.lr <= 0 or args.exploration_bias < 0:
        parser.error("Use >=2 rollouts, positive steps/evaluation sizes/LR, and 8–256 new tokens.")
    if args.output.resolve() == args.sft.resolve() or (args.output.exists() and any(args.output.iterdir())):
        parser.error("Choose an empty output directory different from the SFT checkpoint.")
    if not (args.sft / "config.json").is_file():
        parser.error(f"Missing Module 9 SFT checkpoint: {args.sft}")

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    print(f"Device: {device} | Starting checkpoint: {args.sft}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.sft, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.sft, local_files_only=True).to(device)
    # eval mode disables dropout for consistent rollout and gradient likelihoods.
    model.eval()
    train_questions = load_questions(args.data_dir / "train.jsonl")
    test_questions = load_questions(args.data_dir / "test.jsonl")
    held_out = rng.sample(test_questions, min(args.eval_size, len(test_questions)))
    print(f"Evaluating before RL ({len(held_out)} held-out questions)...", flush=True)
    before, before_rows = evaluate(model, tokenizer, held_out, device, args.max_new_tokens, args.eval_samples, args.seed + 1)
    print("Before RL:", json.dumps(before), flush=True)
    torch.manual_seed(args.seed + 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, foreach=False)
    history = []
    biased_ids = prefix_tokens(tokenizer)
    order = []
    for step in range(1, args.steps + 1):
        if not order:
            order = list(train_questions)
            rng.shuffle(order)
        question = order.pop()
        # Early exploration improves discovery of a rare prefix; final half is unbiased.
        bias = args.exploration_bias * max(0.0, 1.0 - (step - 1) / max(1, args.steps // 2))
        sequences, mask, texts, prompt_len = rollout(
            model, tokenizer, question, device, args.rollouts, args.max_new_tokens, bias=bias
        )
        details = [reward_details(t) for t in texts]
        rewards = torch.tensor([d["reward"] for d in details], device=device, dtype=torch.float32)
        optimizer.zero_grad(set_to_none=True)
        updated = bool(rewards.unique().numel() > 1)
        if updated:
            loss = reinforce_loss(model, sequences, mask, prompt_len, rewards, bias, biased_ids)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite policy loss at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            loss_value = float(loss.detach().item())
        else:
            loss_value = 0.0
        record = {"step": step, "mean_reward": float(rewards.mean().item()),
                  "format_accuracy": sum(d["format_ok"] for d in details) / len(details),
                  "prefix_accuracy": sum(d["prefix_ok"] for d in details) / len(details),
                  "policy_loss": loss_value, "updated": updated, "exploration_bias": bias}
        history.append(record)
        if step == 1 or step % 5 == 0 or step == args.steps:
            recent = history[-10:]
            print(f"Step {step:3d}/{args.steps} | mean reward (last {len(recent)})="
                  f"{sum(x['mean_reward'] for x in recent)/len(recent):.3f} | "
                  f"format accuracy={sum(x['format_accuracy'] for x in recent)/len(recent):.1%} | "
                  f"prefix accuracy={sum(x['prefix_accuracy'] for x in recent)/len(recent):.1%} | "
                  f"policy loss={loss_value:.4f}", flush=True)
    print("Evaluating after RL on the same held-out questions...", flush=True)
    after, after_rows = evaluate(model, tokenizer, held_out, device, args.max_new_tokens, args.eval_samples, args.seed + 1)
    print("After RL:", json.dumps(after), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    model.config.use_cache = True
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    write_json(args.output / "rl_metrics.json", {"algorithm":"REINFORCE with leave-one-out baseline",
        "steps": args.steps, "rollouts_per_step": args.rollouts, "seed": args.seed,
        "learning_rate": args.lr, "max_new_tokens": args.max_new_tokens,
        "initial_exploration_bias": args.exploration_bias,
        "updates": sum(x["updated"] for x in history), "before": before, "after": after,
        "training_history": history})
    write_json(args.output / "evaluation_examples.json", {"before": before_rows, "after": after_rows})
    print(f"RL checkpoint and evaluation saved in: {args.output}", flush=True)


if __name__ == "__main__":
    main()
