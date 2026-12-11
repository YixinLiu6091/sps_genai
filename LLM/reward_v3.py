"""Relevance-aware reward with explicit repetition and instruction-copy penalties."""
import re

from LLM.reward import WORD, PREFIX
from LLM.reward_v2 import reward_details_v2

INSTRUCTION_COPY = re.compile(
    r"respond in exactly one paragraph|begin with ['\"]?answer|"
    r"5\s+to\s+60\s+words|after the prefix|period, question mark, or exclamation mark",
    re.I,
)


def repeated_ngram_rate(text, n=3):
    words = [w.lower() for w in WORD.findall(text)]
    grams = list(zip(*(words[i:] for i in range(n)))) if len(words) >= n else []
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def reward_details_v3(completion, question, reference):
    base = reward_details_v2(completion, question, reference)
    text = completion.strip()
    repeated_prefix = max(0, len(re.findall(r"\bAnswer\s*:", text, re.I)) - 1)
    gram_rate = repeated_ngram_rate(text)
    instruction_copy = bool(INSTRUCTION_COPY.search(text))
    # Retain v2 reference/content reward. Strengthen the joint format + relevance signal.
    relevant = (base["relevance"] >= 0.25 and base["matched_novel_reference_terms"] > 0
                and not base["question_copy"])
    quality_format = bool(base["format_ok"] and relevant and not repeated_prefix
                          and not instruction_copy and gram_rate <= 0.15)
    reward = base["reward"] + (1.5 if quality_format else 0.0)
    if not base["format_ok"]:
        reward -= 0.75
    if repeated_prefix:
        reward -= min(4.0, 1.5 * repeated_prefix)
    if gram_rate > 0.10:
        reward -= min(3.0, 5.0 * (gram_rate - 0.10))
    if instruction_copy:
        reward -= 3.0
    return {**base, "v2_reward": base["reward"], "reward": round(float(reward), 6),
            "repeated_prefix_count": repeated_prefix, "repeated_ngram_rate": gram_rate,
            "instruction_copy": instruction_copy, "quality_format_ok": quality_format}


if __name__ == "__main__":
    q = "What is machine learning?"
    ref = "Machine learning enables computers to learn patterns from data and make predictions."
    for t in [
        "Answer: Machine learning enables computers to learn patterns from data and make predictions.",
        "Answer: Grass is usually green because it absorbs other colors of light.",
        "Answer: Machine learning. Machine learning. Machine learning. Machine learning.",
        "Answer: Answer: Answer: Answer: Answer:",
        "Answer: Use 5 to 60 words after the prefix, and end with a period.",
    ]:
        d = reward_details_v3(t,q,ref)
        print(f"Reward={d['reward']:.3f} | Quality format={d['quality_format_ok']} | {t}")
