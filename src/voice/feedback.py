import dataclasses
import json
import logging
import re
from collections import defaultdict
from dataclasses import dataclass

from voice.config import LlmConfig
from voice.stages.llm import create_llm

logger = logging.getLogger(__name__)

MAX_TOKENS = 1000
EXAMPLES_PER_TOPIC = 3

FEEDBACK_PROMPT = (
    "You are an English teacher reviewing sentences a learner said out loud. They were "
    "transcribed automatically, so ignore punctuation, capital letters, filler words and "
    "anything that looks like a transcription error. List only real grammar mistakes the "
    "learner made. Reply with JSON only: a list of objects with the keys \"category\" (a short "
    "grammar topic such as \"past tense\", \"plural nouns\", \"articles\", \"prepositions\", "
    "\"subject-verb agreement\" or \"word order\"), \"wrong\" (the learner's words) and "
    "\"right\" (the corrected words). Reply [] if there are no mistakes."
)


class FeedbackError(Exception):
    pass


@dataclass(frozen=True)
class Mistake:
    category: str
    wrong: str
    right: str


def parse_mistakes(text: str) -> list[Mistake]:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end < start:
        raise FeedbackError("The review did not contain a list of mistakes")
    try:
        items = json.loads(text[start : end + 1])
    except json.JSONDecodeError as error:
        raise FeedbackError(f"The review was not valid JSON: {error}") from error

    mistakes = []
    for item in items:
        if not isinstance(item, dict):
            continue
        category, wrong, right = (str(item.get(key, "")).strip() for key in ("category", "wrong", "right"))
        if category and wrong and right and wrong.lower() != right.lower():
            mistakes.append(Mistake(category.lower(), wrong, right))
    return mistakes


def review(llm, sentences: list[str]) -> list[Mistake]:
    numbered = "\n".join(f"{i}. {sentence}" for i, sentence in enumerate(sentences, 1))
    return parse_mistakes("".join(llm.stream([{"role": "user", "content": numbered}])))


def summarize(mistakes: list[Mistake]) -> str:
    if not mistakes:
        return "No grammar mistakes found. Nice work."
    by_topic: dict[str, list[Mistake]] = defaultdict(list)
    for mistake in mistakes:
        by_topic[mistake.category].append(mistake)

    lines = []
    for topic, found in sorted(by_topic.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        lines.append(f"{topic.capitalize()} x{len(found)}")
        seen = set()
        for mistake in found:
            key = (mistake.wrong.lower(), mistake.right.lower())
            if key not in seen and len(seen) < EXAMPLES_PER_TOPIC:
                seen.add(key)
                lines.append(f"  {mistake.wrong} -> {mistake.right}")
    return "\n".join(lines)


def session_report(llm_cfg: LlmConfig, sentences: list[str], create=create_llm) -> str:
    if not sentences:
        return ""
    cfg = dataclasses.replace(llm_cfg, system_prompt=FEEDBACK_PROMPT, max_tokens=MAX_TOKENS, temperature=0.0)
    try:
        return summarize(review(create(cfg), sentences))
    except Exception as error:
        logger.exception("Session review failed")
        return f"Could not review the session: {error}"
