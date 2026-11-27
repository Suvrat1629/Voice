import logging
import threading
import time
from dataclasses import dataclass

from voice.errors import ConfigError, InputExhausted
from voice.speaking import speak_stream
from voice.stages.llm import Conversation

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TurnResult:
    user_text: str
    reply_text: str
    turn_wait_ms: float
    turn_decision_s: float
    stt_s: float
    llm_first_token_s: float | None
    llm_total_s: float
    tts_s: float
    sentences: int
    first_audio_s: float | None
    interrupted: bool = False


class VoiceAgent:
    def __init__(
        self, listen, stt, llm, tts, play, sample_rate: int, watch=None, stop_playback=None
    ) -> None:
        self._listen = listen
        self._stt = stt
        self._llm = llm
        self._tts = tts
        self._play = play
        self._sample_rate = sample_rate
        self._watch = watch
        self._stop_playback = stop_playback
        self.conversation = Conversation()

    def run_turn(self) -> TurnResult | None:
        utterance = self._listen()
        heard_at = time.perf_counter()

        transcript = self._stt.transcribe(utterance.audio, self._sample_rate)
        user_text = transcript.text.strip()
        if not user_text:
            logger.info("Empty transcript, ignoring")
            return None

        messages = [*self.conversation.messages, {"role": "user", "content": user_text}]
        reply = self._speak(messages)
        self.conversation.add_user(user_text)
        if reply.interrupted:
            if reply.heard_text:
                self.conversation.add_assistant(reply.heard_text)
        else:
            self.conversation.add_assistant(reply.text)
            if not reply.text:
                logger.info("Empty reply, nothing to say")
                return None

        first_audio_s = None
        if reply.first_audio_at is not None:
            first_audio_s = reply.first_audio_at - heard_at

        result = TurnResult(
            user_text=user_text,
            reply_text=reply.heard_text,
            turn_wait_ms=utterance.silence_ms,
            turn_decision_s=utterance.decision_s,
            stt_s=transcript.elapsed_s,
            llm_first_token_s=reply.first_token_s,
            llm_total_s=reply.llm_total_s,
            tts_s=reply.tts_s,
            sentences=reply.sentences,
            first_audio_s=first_audio_s,
            interrupted=reply.interrupted,
        )
        logger.info(
            "Turn timing: turn end after %.0f ms of silence (decision %.1f ms), stt %.2f s, "
            "llm first token %s, llm total %.2f s, tts %.2f s over %d sentences, "
            "first audio %s after turn end",
            result.turn_wait_ms,
            result.turn_decision_s * 1000,
            result.stt_s,
            "n/a" if result.llm_first_token_s is None else f"{result.llm_first_token_s:.2f} s",
            result.llm_total_s,
            result.tts_s,
            result.sentences,
            "n/a" if result.first_audio_s is None else f"{result.first_audio_s:.2f} s",
        )
        return result

    def _speak(self, messages):
        if self._watch is None:
            return speak_stream(self._llm, self._tts, self._play, messages)

        cancel = threading.Event()
        done = threading.Event()
        outcome: dict = {}

        def speak() -> None:
            try:
                outcome["reply"] = speak_stream(
                    self._llm, self._tts, self._play, messages, cancel, self._stop_playback
                )
            except BaseException as error:
                outcome["error"] = error
            finally:
                done.set()

        speaker = threading.Thread(target=speak, daemon=True)
        speaker.start()
        try:
            if self._watch(done):
                cancel.set()
        except BaseException:
            cancel.set()
            speaker.join()
            raise
        speaker.join()
        if "error" in outcome:
            raise outcome["error"]
        return outcome["reply"]

    def run(self, on_turn=None) -> None:
        try:
            while True:
                try:
                    result = self.run_turn()
                except InputExhausted:
                    logger.info("Input finished")
                    return
                except ConfigError:
                    raise
                except Exception:
                    logger.exception("Turn failed, listening again")
                    continue
                if result is not None and on_turn is not None:
                    on_turn(result)
        except KeyboardInterrupt:
            logger.info("Stopped")
