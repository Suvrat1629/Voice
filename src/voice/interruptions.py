import logging
import re

logger = logging.getLogger(__name__)

MAX_REACTION_WORDS = 4
REACTION_WORDS = frozenset(
    """
    yeah yes yep yup yea mm mmm hm hmm mhm uh huh um oh ah aha ooh wow okay ok alright right
    sure nice cool great good fine really true exactly indeed interesting awesome wonderful
    lovely cute haha ha hah thanks thank you i see got it of course absolutely totally
    definitely that's
    """.split()
)


def is_reaction(text: str) -> bool:
    words = re.findall(r"[a-z']+", text.lower())
    if not words:
        return True
    return len(words) <= MAX_REACTION_WORDS and all(word in REACTION_WORDS for word in words)


def make_interruption_check(stt, sample_rate: int):
    def is_interruption(audio) -> bool:
        text = stt.transcribe(audio, sample_rate).text
        genuine = not is_reaction(text)
        logger.info("Heard %r while the bot was speaking: %s", text, "interruption" if genuine else "ignored")
        return genuine

    return is_interruption
