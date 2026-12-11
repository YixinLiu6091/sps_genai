"""Prepare a deterministic subset of Nectar for the Module 9 activity."""

import argparse
import json
import random
from pathlib import Path

DATASET = "berkeley-nest/Nectar"
DATA_DIR = Path(__file__).resolve().parent / "data"


def select_pairs(rows, count):
    """Use one top-ranked answer per unique, benign, single-turn prompt."""
    pairs, seen = [], set()
    for row in rows:
        if row.get("turns") != 1 or row.get("good_natured") is not True:
            continue
        prompt = row["prompt"].strip()
        if not prompt.startswith("Human:") or not prompt.endswith("Assistant:"):
            continue
        key = " ".join(prompt.lower().split())
        if key in seen:
            continue
        ranked = [
            a for a in row["answers"]
            if isinstance(a.get("rank"), (int, float))
            and isinstance(a.get("answer"), str)
            and a["answer"].strip()
        ]
        if not ranked:
            continue
        best = min(ranked, key=lambda a: a["rank"])
        pairs.append({"prompt": prompt + " ", "answer": best["answer"].strip()})
        seen.add(key)
        if len(pairs) == count:
            return pairs
    raise RuntimeError(f"Only found {len(pairs)} suitable examples; requested {count}.")


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-size", type=int, default=512)
    parser.add_argument("--test-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    if min(args.train_size, args.test_size) < 1:
        parser.error("Both split sizes must be positive.")
    from datasets import load_dataset

    print(f"Loading {DATASET} (streaming mode)...", flush=True)
    rows = load_dataset(DATASET, split="train", streaming=True)
    pairs = select_pairs(rows, args.train_size + args.test_size)
    random.Random(args.seed).shuffle(pairs)
    train, test = pairs[:args.train_size], pairs[args.train_size:]
    args.output.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output / "train.jsonl", train)
    write_jsonl(args.output / "test.jsonl", test)
    (args.output / "metadata.json").write_text(json.dumps({
        "dataset": DATASET, "train_size": len(train), "test_size": len(test),
        "seed": args.seed, "selection": "unique benign single-turn prompts, best-ranked response",
    }, indent=2) + "\n")
    print(f"Training examples: {len(train)}")
    print(f"Test examples: {len(test)}")
    print(f"Saved in: {args.output}")


if __name__ == "__main__":
    main()
