"""Assignment 5 improved reward: answer relevance, format, and anti-copy penalties."""
import re
from collections import Counter
from spacy.lang.en.stop_words import STOP_WORDS
from LLM.reward import PREFIX, FORMAT_INSTRUCTION, WORD, reward_details

# No fixed example answer in the instruction, to avoid example memorization.
def rl_prompt(question):
    return f"Human: {question.strip()}\n{FORMAT_INSTRUCTION}\n\nAssistant: "


def answer_body(text):
    text = text.strip()
    return text[len(PREFIX):].strip() if text.startswith(PREFIX) else text


def content_tokens(text):
    """Lightweight normalized content words; numbers and meaningful names remain."""
    result = []
    for word in WORD.findall(text.lower()):
        if word in STOP_WORDS or word in {"answer", "assistant", "human"}:
            continue
        # Basic plural normalization only; keep short words and numbers intact.
        if len(word) > 4 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
            word = word[:-1]
        result.append(word)
    return result


def relevance_details(completion, question, reference):
    """A reference-based lexical signal, not a guarantee of factual correctness."""
    body = answer_body(completion)
    answer_set = set(content_tokens(body))
    ref_set = set(content_tokens(reference))
    q_set = set(content_tokens(question))
    hits = answer_set & ref_set
    precision = len(hits) / max(1, len(answer_set))
    # Saturate after a few relevant words so a concise reply can score highly.
    coverage = min(1.0, len(hits) / max(1, min(6, len(ref_set))))
    reference_score = 0.7 * precision + 0.3 * coverage
    question_coverage = len(answer_set & q_set) / max(1, len(q_set))
    exact_copy = bool(answer_set) and answer_set <= q_set and len(q_set) > 0
    return {"relevance": reference_score, "reference_precision": precision,
            "reference_coverage": coverage, "question_coverage": question_coverage,
            "matched_reference_terms": len(hits),
            "novel_reference_terms": len(ref_set - q_set),
            "matched_novel_reference_terms": len(hits - q_set),
            "question_copy": exact_copy}


def reward_details_v2(completion, question, reference):
    fmt = reward_details(completion)
    rel = relevance_details(completion, question, reference)
    body = answer_body(completion)
    if not body:
        return {**fmt, **rel, "format_reward": fmt["reward"], "reward": -3.0}
    # Format earns credit only when there is evidence of topic relevance.
    relevance = rel["relevance"]
    gate = min(1.0, relevance / 0.40)
    lacks_new_information = rel["novel_reference_terms"] > 0 and rel["matched_novel_reference_terms"] == 0
    if lacks_new_information:
        gate *= 0.15
    reward = 3.0 * relevance + gate * max(0.0, fmt["reward"])
    if lacks_new_information:
        reward -= 1.5
    if rel["matched_reference_terms"] == 0:
        reward -= 2.0
    elif relevance < 0.15:
        reward -= 1.0
    if rel["question_copy"]:
        reward = min(reward - 3.0, -0.5)
    words = content_tokens(body)
    if len(words) >= 4:
        max_frequency = max(Counter(words).values())
        if max_frequency / len(words) > 0.40:
            reward -= 1.0
    return {**fmt, **rel, "format_reward": fmt["reward"], "reward": round(float(reward), 6)}


if __name__ == "__main__":
    question = "What is machine learning?"
    reference = ("Machine learning is a field of artificial intelligence that enables computers "
                 "to learn patterns from data and make predictions.")
    examples = [
        ("Relevant and formatted", "Answer: Machine learning enables computers to learn patterns from data and make predictions."),
        ("Relevant but unformatted", "Machine learning enables computers to learn patterns from data and make predictions."),
        ("Unrelated but formatted", "Answer: Grass is usually green because it absorbs other colors of light."),
        ("Repeated question", "Answer: What is machine learning? What is machine learning?"),
        ("Empty", ""),
    ]
    for label, completion in examples:
        d = reward_details_v2(completion, question, reference)
        print(f"{label:25s} | format={d['format_ok']} | relevance={d['relevance']:.3f} | reward={d['reward']:.3f}")
