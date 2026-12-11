"""Assignment 5: verifiable format reward for GPT-2 completions."""
import re
from collections import Counter

PREFIX = "Answer: "
FORMAT_INSTRUCTION = (
    "Respond in exactly one paragraph. Begin with 'Answer: ', use 5 to 60 words "
    "after the prefix, and end with a period, question mark, or exclamation mark."
)
WORD = re.compile(r"\b[\w]+(?:['’\-][\w]+)*\b", re.UNICODE)
ROLE = re.compile(r"\b(?:Human|Assistant):", re.IGNORECASE)


def rl_prompt(question):
    """Apply the same prompt instruction during training, evaluation and inference."""
    return (f"{FORMAT_INSTRUCTION}\n\n"
            "Human: Why is grass usually green?\n\n"
            "Assistant: Answer: Grass appears green because chlorophyll absorbs other colors of light.\n\n"
            f"Human: {question.strip()}\n\nAssistant: ")


def question_from_nectar(prompt):
    text = prompt.strip()
    if not text.startswith("Human:") or not text.endswith("Assistant:"):
        raise ValueError("Expected a single-turn Nectar prompt.")
    return text[len("Human:"):-len("Assistant:")].strip()


def reward_details(completion):
    """Reward the raw model continuation; do not insert or repair its format."""
    text = completion.strip()
    if not text:
        return {"reward": -2.0, "format_ok": False, "prefix_ok": False,
                "paragraph_ok": False, "length_ok": False, "punctuation_ok": False,
                "word_count": 0}
    prefix_ok = text.startswith(PREFIX)
    # Partial prefix credit makes exact formatting easier to discover.
    prefix_reward = 1.5 if prefix_ok else 0.5 if text.lower().startswith("answer") else 0.0
    body = text[len(PREFIX):] if prefix_ok else text
    paragraph_ok = bool(body.strip()) and not re.search(r"[\r\n]", body) and not ROLE.search(body)
    words = WORD.findall(body)
    length_ok = 5 <= len(words) <= 60
    punctuation_ok = bool(body) and body[-1] in ".?!"
    format_ok = prefix_ok and paragraph_ok and length_ok and punctuation_ok
    # Discourage degenerate repetitions; format alone does not measure factual accuracy.
    repeated = max(Counter(w.lower() for w in words).values(), default=0)
    penalty = 0.75 if len(words) >= 5 and repeated / len(words) > 0.40 else 0.0
    reward = (prefix_reward + 0.5 * paragraph_ok + 0.5 * length_ok
              + 0.5 * punctuation_ok + 1.0 * format_ok - penalty)
    return {"reward": float(reward), "format_ok": bool(format_ok), "prefix_ok": bool(prefix_ok),
            "paragraph_ok": bool(paragraph_ok), "length_ok": bool(length_ok),
            "punctuation_ok": bool(punctuation_ok), "word_count": len(words)}


def format_reward(completion):
    return reward_details(completion)["reward"]


if __name__ == "__main__":
    examples = [
        "Answer: Machine learning helps computers recognize patterns in data.",
        "Machine learning helps computers recognize patterns in data.",
        "Answer: Machine learning helps computers recognize patterns in data",
        "Answer: Machine learning helps.\n\nIt recognizes patterns.",
        "Answer: yes.",
        "",
    ]
    for text in examples:
        result = reward_details(text)
        print(f"Reward={result['reward']:5.2f} | Format={result['format_ok']} | {text!r}")
