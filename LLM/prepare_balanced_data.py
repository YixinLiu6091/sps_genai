"""Stratified Nectar sampling to avoid the source's alphabetical ordering bias."""
import argparse
import json
import random
from pathlib import Path

from LLM.prepare_data import DATASET, write_jsonl
from LLM.prepare_format_data import direct_question, concise_reference, normalized_question, prior_questions
from LLM.reward import PREFIX

ROOT = Path(__file__).resolve().parent
QUOTAS = {"what": 128, "how": 128, "why": 64, "fact": 96, "yes_no": 96}


def category(question):
    first = question.split()[0].lower()
    if first in ("what", "how", "why"):
        return first
    if first in ("who", "where", "when", "which"):
        return "fact"
    return "yes_no"


def select_balanced(rows, excluded, quotas=QUOTAS):
    buckets = {key: [] for key in quotas}
    seen = set(excluded)
    for scanned, row in enumerate(rows, 1):
        if row.get("turns") == 1 and row.get("good_natured") is True:
            q = direct_question(row.get("prompt", ""))
            if q:
                group = category(q)
                key = normalized_question(q)
                if group in buckets and len(buckets[group]) < quotas[group] and key not in seen:
                    ranked = [a for a in row.get("answers", [])
                              if isinstance(a.get("rank"), (int, float))
                              and isinstance(a.get("answer"), str)]
                    if ranked:
                        answer = concise_reference(min(ranked, key=lambda a: a["rank"])["answer"])
                        if answer:
                            seen.add(key)
                            buckets[group].append({"question": q, "prompt": f"Human: {q}\n\nAssistant: ",
                                                   "answer": answer, "formatted_answer": PREFIX + answer,
                                                   "category": group})
        if scanned % 5000 == 0:
            print(f"Scanned {scanned:,} rows | " + " ".join(f"{k}={len(v)}/{quotas[k]}" for k,v in buckets.items()), flush=True)
        if all(len(v) == quotas[k] for k,v in buckets.items()):
            return buckets, scanned
    raise RuntimeError("Insufficient suitable examples: " + str({k: len(v) for k,v in buckets.items()}))


def stratified_split(buckets, seed):
    rng = random.Random(seed)
    splits = {"train": [], "validation": [], "test": []}
    for group, rows in buckets.items():
        rows = list(rows)
        rng.shuffle(rows)
        n = len(rows)
        if n % 8:
            raise ValueError(f"Bucket size must be divisible by 8: {group}")
        splits["train"].extend(rows[:6*n//8])
        splits["validation"].extend(rows[6*n//8:7*n//8])
        splits["test"].extend(rows[7*n//8:])
    for records in splits.values():
        rng.shuffle(records)
    return splits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=73)
    p.add_argument("--output", type=Path, default=ROOT/"data"/"format_qa_balanced")
    a = p.parse_args()
    if a.output.exists() and any(a.output.iterdir()):
        p.error(f"Output already contains files: {a.output}")
    from datasets import load_dataset
    excluded = prior_questions(ROOT/"data")
    print(f"Scanning Nectar with category quotas; excluding {len(excluded)} prior questions.", flush=True)
    # Streaming avoids storing the whole 183k-row corpus; small buffer avoids excess RAM.
    stream = load_dataset(DATASET, split="train", streaming=True).shuffle(seed=a.seed, buffer_size=2048)
    buckets, scanned = select_balanced(stream, excluded)
    splits = stratified_split(buckets, a.seed)
    a.output.mkdir(parents=True, exist_ok=True)
    category_counts = {}
    for name, records in splits.items():
        write_jsonl(a.output/f"{name}.jsonl", records)
        category_counts[name] = {k: sum(r["category"] == k for r in records) for k in QUOTAS}
        print(f"{name.capitalize()} examples: {len(records)} | {category_counts[name]}", flush=True)
    (a.output/"metadata.json").write_text(json.dumps({
        "dataset": DATASET, "seed": a.seed, "source_rows_scanned": scanned,
        "excluded_previous_questions": len(excluded), "category_quotas": QUOTAS,
        "category_counts": category_counts,
        "splits": {k: len(v) for k,v in splits.items()},
    }, indent=2)+"\n", encoding="utf-8")
    print(f"Saved in: {a.output}", flush=True)


if __name__ == "__main__":
    main()
