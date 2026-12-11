"""Build a concise Nectar QA subset for format warm-up and RL without data leakage."""
import argparse
import json
import random
import re
from pathlib import Path

from LLM.reward import PREFIX, WORD, question_from_nectar, reward_details
from LLM.prepare_data import DATASET, write_jsonl

ROOT = Path(__file__).resolve().parent
QUESTION_START = re.compile(r"^(what|why|how|when|where|who|which|can|could|is|are|do|does|did|will|would|should|has|have)\b", re.I)
PREFACE = re.compile(r"^(?:sure|certainly|of course|absolutely)[!.,:]\s*", re.I)
LIST_LINE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")


def normalized_question(question):
    return " ".join(WORD.findall(question.lower()))


def direct_question(prompt):
    try:
        q = question_from_nectar(prompt)
    except ValueError:
        return None
    if "\n" in q or not q.endswith("?") or not QUESTION_START.match(q):
        return None
    if not 3 <= len(WORD.findall(q)) <= 40 or "http" in q.lower():
        return None
    # Prefer English-like text, while retaining ordinary punctuation and numbers.
    letters = [c for c in q if c.isalpha()]
    if not letters or sum(c.isascii() for c in letters) / len(letters) < 0.95:
        return None
    if "?" in q[:-1]:
        return None
    return q.strip()


def concise_reference(answer):
    """Retain complete natural-language sentences from Nectar's top answer."""
    answer = PREFACE.sub("", answer.strip())
    paragraphs = re.split(r"\r?\n\s*\r?\n", answer)
    # Use introductory prose, not numbered lists or code; avoid dangling list intros.
    first = paragraphs[0].strip()
    if not first or LIST_LINE.match(first) or "```" in first:
        return None
    first = " ".join(first.split())
    first = PREFACE.sub("", first)
    first = re.sub(r"^Answer:\s*", "", first, flags=re.I)
    if re.search(r"\b(?:Human|Assistant|Answer):", first, re.I) or "http" in first.lower():
        return None
    sentences = re.split(r"(?<=[.!?])\s+", first)
    selected = []
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence or sentence[-1] not in ".?!":
            break
        # Avoid generic boilerplate alone.
        if not selected and re.fullmatch(r"(?:I'd be happy to help|I can help|Here is the answer)[.!]", sentence, re.I):
            continue
        candidate = " ".join(selected + [sentence])
        if len(WORD.findall(candidate)) > 60:
            break
        selected.append(sentence)
        if len(selected) == 3:
            break
    text = " ".join(selected)
    if not reward_details(PREFIX + text)["format_ok"]:
        return None
    letters = [c for c in text if c.isalpha()]
    if not letters or sum(c.isascii() for c in letters) / len(letters) < 0.95:
        return None
    return text


def prior_questions(path):
    keys = set()
    for name in ("train.jsonl", "test.jsonl"):
        file = path / name
        if file.is_file():
            for line in file.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                keys.add(normalized_question(question_from_nectar(row["prompt"])))
    return keys


def select_rows(rows, count, excluded):
    selected = []
    seen = set(excluded)
    for scanned, row in enumerate(rows, 1):
        if row.get("turns") == 1 and row.get("good_natured") is True:
            q = direct_question(row.get("prompt", ""))
            if q is not None and normalized_question(q) not in seen:
                ranked = [a for a in row.get("answers", [])
                          if isinstance(a.get("rank"), (int, float))
                          and isinstance(a.get("answer"), str)]
                if ranked:
                    best = min(ranked, key=lambda a: a["rank"])
                    answer = concise_reference(best["answer"])
                    if answer:
                        key = normalized_question(q)
                        seen.add(key)
                        selected.append({"question": q, "prompt": f"Human: {q}\n\nAssistant: ",
                                         "answer": answer, "formatted_answer": PREFIX + answer})
        if scanned % 2000 == 0:
            print(f"Scanned {scanned:,} source rows; selected {len(selected)}/{count}", flush=True)
        if len(selected) == count:
            return selected, scanned
    raise RuntimeError(f"Only {len(selected)} suitable QA examples found; requested {count}.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-size", type=int, default=384)
    p.add_argument("--validation-size", type=int, default=64)
    p.add_argument("--test-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=73)
    p.add_argument("--shuffle-buffer", type=int, default=2048)
    p.add_argument("--output", type=Path, default=ROOT / "data" / "format_qa")
    a = p.parse_args()
    total = a.train_size + a.validation_size + a.test_size
    if min(a.train_size, a.validation_size, a.test_size, a.shuffle_buffer) < 1:
        p.error("Split and shuffle sizes must be positive.")
    if a.output.exists() and any(a.output.iterdir()):
        p.error(f"Output already contains files: {a.output}")
    from datasets import load_dataset

    excluded = prior_questions(ROOT / "data")
    print(f"Loading {DATASET}; excluding {len(excluded)} previous unique questions.", flush=True)
    stream = load_dataset(DATASET, split="train", streaming=True).shuffle(seed=a.seed, buffer_size=a.shuffle_buffer)
    rows, scanned = select_rows(stream, total, excluded)
    random.Random(a.seed).shuffle(rows)
    splits = {"train": rows[:a.train_size],
              "validation": rows[a.train_size:a.train_size+a.validation_size],
              "test": rows[a.train_size+a.validation_size:]}
    a.output.mkdir(parents=True, exist_ok=True)
    for name, records in splits.items():
        write_jsonl(a.output / f"{name}.jsonl", records)
        print(f"{name.capitalize()} examples: {len(records)}", flush=True)
    (a.output / "metadata.json").write_text(json.dumps({
        "dataset": DATASET, "seed": a.seed, "source_rows_scanned": scanned,
        "excluded_previous_questions": len(excluded),
        "splits": {k: len(v) for k, v in splits.items()},
        "selection": "unique benign single-turn direct questions, concise complete top-ranked answer",
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Saved in: {a.output}", flush=True)


if __name__ == "__main__":
    main()
