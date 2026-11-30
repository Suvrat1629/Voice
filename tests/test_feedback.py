import pytest

from voice.config import LlmConfig
from voice.feedback import (
    FEEDBACK_PROMPT,
    FeedbackError,
    Mistake,
    parse_mistakes,
    review,
    session_report,
    summarize,
)


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply
        self.seen = []

    def stream(self, messages):
        self.seen.append(messages)
        if isinstance(self.reply, Exception):
            raise self.reply
        half = len(self.reply) // 2
        yield self.reply[:half]
        yield self.reply[half:]


ONE = '[{"category": "Past Tense", "wrong": "I go", "right": "I went"}]'


def test_a_plain_json_list_is_parsed_and_the_topic_is_lower_cased():
    assert parse_mistakes(ONE) == [Mistake("past tense", "I go", "I went")]


def test_a_code_fence_and_chatter_around_the_list_are_ignored():
    text = f"Sure! Here you go:\n```json\n{ONE}\n```\nHope that helps."
    assert parse_mistakes(text) == [Mistake("past tense", "I go", "I went")]


def test_a_thinking_block_is_dropped_before_parsing():
    assert len(parse_mistakes(f"<think>maybe [1, 2]</think>{ONE}")) == 1


def test_an_empty_list_means_no_mistakes():
    assert parse_mistakes("[]") == []


def test_incomplete_items_and_non_corrections_are_skipped():
    text = (
        '[{"category": "articles", "wrong": "a apple"}, "junk", 3,'
        ' {"category": "x", "wrong": "Same", "right": "same"},'
        ' {"category": "articles", "wrong": "a apple", "right": "an apple"}]'
    )
    assert parse_mistakes(text) == [Mistake("articles", "a apple", "an apple")]


@pytest.mark.parametrize("text", ["no list here", "[not json", "] before ["])
def test_a_reply_without_a_valid_list_is_an_error(text):
    with pytest.raises(FeedbackError):
        parse_mistakes(text)


def test_review_sends_the_numbered_sentences_and_returns_the_mistakes():
    llm = FakeLLM(ONE)
    assert review(llm, ["I go yesterday", "Fine"]) == [Mistake("past tense", "I go", "I went")]
    assert llm.seen[0] == [{"role": "user", "content": "1. I go yesterday\n2. Fine"}]


def test_the_summary_groups_by_topic_with_the_most_frequent_first():
    mistakes = [
        Mistake("plural nouns", "two brother", "two brothers"),
        Mistake("past tense", "I go", "I went"),
        Mistake("past tense", "I buy", "I bought"),
        Mistake("past tense", "I go", "I went"),
    ]
    assert summarize(mistakes).splitlines() == [
        "Past tense x3",
        "  I go -> I went",
        "  I buy -> I bought",
        "Plural nouns x1",
        "  two brother -> two brothers",
    ]


def test_the_summary_shows_at_most_three_different_examples_per_topic():
    mistakes = [Mistake("past tense", f"w{i}", f"r{i}") for i in range(6)]
    lines = summarize(mistakes).splitlines()
    assert lines[0] == "Past tense x6"
    assert len(lines) == 4


def test_the_summary_is_friendly_when_there_is_nothing_to_fix():
    assert "No grammar mistakes" in summarize([])


def test_the_report_uses_the_teacher_prompt_and_a_larger_token_limit():
    made = []

    def create(cfg):
        made.append(cfg)
        return FakeLLM("[]")

    text = session_report(LlmConfig(max_tokens=120), ["hello"], create)
    assert "No grammar mistakes" in text
    assert made[0].system_prompt == FEEDBACK_PROMPT
    assert made[0].max_tokens > 120
    assert made[0].temperature == 0.0


def test_no_sentences_means_no_report_and_no_llm_call():
    def create(cfg):
        raise AssertionError("should not be called")

    assert session_report(LlmConfig(), [], create) == ""


def test_a_failing_llm_gives_a_message_and_not_a_crash():
    text = session_report(LlmConfig(), ["hi"], lambda cfg: FakeLLM(RuntimeError("network down")))
    assert text == "Could not review the session: network down"
