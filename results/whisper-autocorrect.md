# Whisper auto-correct check

Model: faster-whisper base.en, CPU int8, beam_size 5, condition_on_previous_text off, no initial prompt.

Question: does Whisper silently fix learner grammar mistakes before the LLM sees them?

## Real voice (live from the mic, 2026-11-25 and 2026-11-26)

| Spoken | Transcript | Mistake kept |
|---|---|---|
| Yesterday I go to the market | "yesterday I go to the market." | yes |
| Yesterday I go to the market | "yesterday I go to the market" | yes |
| I buy many vegetable and some fruit | "I buy many vegetable and some fruit." | yes |
| She don't like coffee | "she don't like coffee" | yes |
| Yesterday I go to market (intended) | "I'll go to market." | misheard, not a correction |

## Synthetic voice (Piper reading wrong sentences, end to end through Whisper)

| Spoken | Transcript | Mistake kept |
|---|---|---|
| Yesterday I go to market. | "Yesterday I go to market." | yes |
| I buy many vegetable and some fruit. | "I buy many vegetable and some fruit." | yes |

## Finding

In 6 of 6 clearly recognised sentences the mistake survived the transcript. One live sentence was misheard (likely the quiet microphone), which is a recognition error and not an auto-correction.

Limits: small sample, one speaker, one model, mostly agreement and plural errors. Not a benchmark. Recheck if the model, decoding settings or speaker population change.

## Other observations

- Very short or noisy audio can come back as filler text ("Thank you.", "Uh uh."). The VAD keeps pure silence away from Whisper, but short noises still get through.
- Whisper returns "You" for 2 s of digital silence.
