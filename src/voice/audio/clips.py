import logging
import random
import threading

logger = logging.getLogger(__name__)


class BackchannelClips:
    def __init__(self, tts, speaker, phrases: list[str], rng: random.Random | None = None) -> None:
        self._tts = tts
        self._speaker = speaker
        self._phrases = list(phrases)
        self._rng = rng or random.Random()
        self._clips: list[tuple[str, object]] = []
        self._last_phrase: str | None = None
        self._bag: list[tuple[str, object]] = []
        self._thread: threading.Thread | None = None

    def load(self) -> None:
        self._clips = []
        self._bag = []
        for phrase in self._phrases:
            speech = self._tts.synthesize(phrase)
            if speech is None:
                logger.warning("No audio for backchannel phrase %r", phrase)
                continue
            self._clips.append((phrase, speech))
        logger.info("Loaded %d backchannel clips", len(self._clips))

    def play(self, cue=None) -> bool:
        if not self._clips:
            return False
        if self._thread is not None and self._thread.is_alive():
            return False
        phrase, speech = self._next_clip()
        self._last_phrase = phrase
        logger.info("Backchannel: %s", phrase)
        self._thread = threading.Thread(target=self._play, args=(speech,), daemon=True)
        self._thread.start()
        return True

    def _next_clip(self) -> tuple[str, object]:
        if not self._bag:
            bag = list(self._clips)
            self._rng.shuffle(bag)
            if len(bag) > 1 and bag[0][0] == self._last_phrase:
                bag[0], bag[-1] = bag[-1], bag[0]
            self._bag = bag
        return self._bag.pop(0)

    def _play(self, speech) -> None:
        try:
            self._speaker.play(speech.samples, speech.sample_rate)
        except Exception:
            logger.exception("Backchannel playback failed")
