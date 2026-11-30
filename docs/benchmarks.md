# Benchmarks

Everything here was measured on one machine: a 12-core CPU (the GTX 1650 was not used), faster-whisper `base.en` (int8), Kokoro text-to-speech, and `qwen/qwen3.8-27b` on Groq for the LLM. Latency numbers are medians. Groq's response time varies a lot from run to run, so differences of a few tenths of a second between runs are noise.

The raw data (AMI audio, recordings, per-run JSON) is not in the repository. The commands to regenerate each table are at the end.

## 1. Response latency

Time from the moment you stop talking to the first sound of the bot's reply. 12 recorded clips, 2 runs each (24 turns), replayed in real time through the whole pipeline with a silent speaker.

| Stage | Median | 90th percentile |
|---|---|---|
| Silence wait (turn rule) | 0.70 s | |
| Speech-to-text, time actually waited | 0.09 s | 0.14 s |
| LLM, first token | 0.40 s | 0.92 s |
| Text-to-speech, first sentence | 1.12 s | 1.40 s |
| Turn end to first sound | 1.24 s | 1.65 s |
| **Total, speech end to first sound** | **1.94 s** | 2.35 s |

The target was under 0.8 s, so this is **not met**. The two biggest pieces are the 0.7 s silence wait and the first sentence of speech synthesis.

**Starting transcription early.** Whisper starts on the audio so far after 200 to 300 ms of silence, and its result is reused if the turn really ends. This takes the transcription wait from 0.47 s to about 0.1 s. In an on/off comparison the total went from 2.77 s to 1.81 s; part of that gap is Groq noise.

## 2. Barge-in

Replaying 8 clips into a simulated talking bot:

| Measure | Median | 90th percentile |
|---|---|---|
| You start talking until the bot is silent | 0.38 s | 0.41 s |

The target was under 0.2 s, so this is **not met**. The delay is by design: the bot waits for 400 ms of speech before it reacts, so that coughs and clicks do not stop it. Short reactions such as "yeah" or "mm-hmm" are checked with the transcript and do not cut the bot off. On the 8 clips that check was right 6 times; the two misses were clips where the first 0.4 s of audio was transcribed as noise or a single word.

## 3. When has the speaker finished? (AMI corpus)

The question: if the bot waits for X seconds of silence before it answers, how often does it jump in on someone who was only pausing, and how long does it make people wait?

**Data.** The AMI meeting corpus, headset recordings of each speaker plus the manual annotations. Validation meetings (13) were used to choose settings; test meetings (12) were held out. Nine further meetings had no dialogue-act annotations and were skipped. Pauses of 200 ms or more were found with the same Silero detector the bot uses. A pause inside a single dialogue act is a "mid-thought" pause (the speaker carried on). A "real turn end" is a pause after which another speaker started a real turn (an "mm-hmm" from a listener does not count). Pauses where someone else was already talking are left out. 600 mid-thought pauses and 600 real turn ends were sampled per split.

**Columns.** *Interrupts*: share of mid-thought pauses where the method decided the turn was over. *No reply*: share of real turn ends where the same speaker started again before the method decided. *Wait*: how long into the silence the decision came on real turn ends.

Validation split (used for tuning):

| Method | Interrupts | No reply | Median wait | Mean wait |
|---|---|---|---|---|
| Silence 0.3 s | 76% | 3% | 0.30 s | 0.30 s |
| Silence 0.5 s | 40% | 6% | 0.50 s | 0.50 s |
| **Silence 0.7 s (current default)** | **22%** | 11% | 0.70 s | 0.70 s |
| Silence 1.0 s | 9% | 16% | 1.00 s | 1.00 s |
| Silence 1.5 s | 4% | 25% | 1.50 s | 1.50 s |
| Silence 2.0 s | 1% | 31% | 2.00 s | 2.00 s |
| Smart Turn, threshold 0.5 | 24% | 12% | 0.20 s | 0.61 s |
| Smart Turn, threshold 0.7 | 20% | 14% | 0.20 s | 0.70 s |
| Smart Turn, threshold 0.8 | 18% | 15% | 0.20 s | 0.75 s |
| **Smart Turn, threshold 0.9** | **13%** | 17% | 0.40 s | 0.90 s |
| Smart Turn, threshold 0.95 | 9% | 19% | 0.60 s | 1.05 s |

Test split (held out):

| Method | Interrupts | No reply | Median wait | Mean wait |
|---|---|---|---|---|
| Silence 0.3 s | 78% | 1% | 0.30 s | 0.30 s |
| Silence 0.5 s | 48% | 5% | 0.50 s | 0.50 s |
| **Silence 0.7 s (current default)** | **33%** | 10% | 0.70 s | 0.70 s |
| Silence 1.0 s | 15% | 17% | 1.00 s | 1.00 s |
| Silence 1.5 s | 6% | 26% | 1.50 s | 1.50 s |
| Silence 2.0 s | 2% | 35% | 2.00 s | 2.00 s |
| Smart Turn, threshold 0.5 | 29% | 12% | 0.20 s | 0.57 s |
| Smart Turn, threshold 0.7 | 24% | 14% | 0.20 s | 0.65 s |
| Smart Turn, threshold 0.8 | 20% | 15% | 0.40 s | 0.73 s |
| **Smart Turn, threshold 0.9** | **17%** | 18% | 0.40 s | 0.86 s |
| Smart Turn, threshold 0.95 | 11% | 21% | 0.80 s | 1.05 s |

**Reading it.**
- The 0.7 s silence rule interrupts about a quarter to a third of people who are only thinking. Waiting longer interrupts less, but then real replies in AMI would already have started before the bot answers.
- Smart Turn at threshold 0.9 roughly halves the interruptions of the 0.7 s rule (22% to 13% on validation, 33% to 17% on test) and answers clear endings after a median of 0.4 s. Its mean wait is higher, because when it is unsure it waits for its 2 s fallback.
- Sampling error is about 3 percentage points at this size.

**Smart Turn end to end.** The same 12 recorded clips as in section 1, run through the whole bot:

| | Silence 0.7 s | Smart Turn 0.9 | Smart Turn 0.95, transcription from 100 ms |
|---|---|---|---|
| Clips split in two mid-sentence | 0 of 12 | 3 of 12 | 2 of 12 |
| Wait plus transcription (median) | 0.79 s | 0.75 s | 0.66 s |
| Total response (median) | 1.94 s | 2.68 s | 1.74 s |

Smart Turn gives a small gain here (about 0.1 to 0.2 s) and splits some clips. In 3 of the 12 clips Smart Turn did not reach a decision within the clip's one second of trailing silence, so those turns are missing from its median. These recordings were made by the bot using the 0.7 s rule, so none contains a long pause, which favours the silence rule on splitting. The default stays the silence rule.

The Smart Turn model is `smart-turn-v3.2-cpu` from `pipecat-ai/smart-turn-v3`. Its audio preprocessing was checked against the Hugging Face reference feature extractor (largest difference 7e-6 over 34 inputs).

## 4. When should the bot say "mm-hmm"? (AMI corpus)

**How real listeners behave.** Counts of backchannels (annotated as "bck") by listeners:

| | Validation | Test |
|---|---|---|
| Listener backchannels | 941 | 1,242 |
| Per speaker-minute | 0.67 | 0.85 |
| While the talker is still speaking | 59% | 59% |
| In a pause of the talker | 40% | 40% |
| When one in a pause starts (median) | 0.31 s after the pause begins | 0.31 s after the pause begins |

Only 40% fall in a pause, so a rule that fires only in pauses can catch at most about that share.

**How well the bot's rule matches them.** The Phase 3 rule was replayed over each speaker's audio and its cues were compared with the real backchannels aimed at that speaker. A cue counts as a match if a real one is within 500 ms (or 200 ms). Test split, 1,459 speaker-minutes:

| | Cues per minute | Precision (500 ms) | Recall (500 ms) | Precision (200 ms) | Cues at a turn end |
|---|---|---|---|---|---|
| Current setting (pause 300 to 600 ms, 2.5 s of speech, 8 s gap, energy check) | 1.04 | 8% | 11% | 5% | 70% |
| Tuned on validation (pause 200 to 500 ms, 4 s of speech, 4 s gap, no energy check) | 1.27 | 11% | 19% | 6% | 52% |
| Random times, same count | 1.27 | 2% | 3% | 1% | 0% |

**Reading it.** The rule beats random timing by about four to five times, but the absolute match is low: about one cue in ten lands within half a second of a real listener's "mm-hmm". Real listeners vary a lot, so this is a strict measure. About 70% of the current rule's cues come in the last pause before the speaker's turn ends, so the bot would often say "mm-hmm" and then answer. The energy check ("is the voice fading out?") did not help on this data. The tuned values have not been tried live, and the bot still uses the current setting.

## 5. Does Whisper correct learner mistakes?

No. In 6 of 6 clearly recognised sentences the grammar mistake survived in the transcript (for example "yesterday I go to the market", "she don't like coffee"). One sentence was misheard, which is a recognition error and not a correction. Small sample, one speaker, one model.

## 6. Echo cancellation

With `echo_cancel = true` the bot loads PipeWire's WebRTC echo canceller around the default devices. With the bot speaking through laptop speakers, the bot's own voice was flagged as speech by the voice detector in 77% of microphone chunks without it, and in 0% with it (the leaked level dropped by about 30 dB). Not measured: whether it keeps your own voice intact when you talk over the bot.

## 7. Not measured yet

- A local model (Ollama, `qwen2.5:3b`) against the Groq model, for speed and for how well it corrects mistakes.
- Kokoro on the GPU, or a shorter first chunk of speech, to cut the 1.1 s of synthesis.
- Any real language learners. AMI is native speakers in four-person meetings, and the author's recordings are one speaker with a quiet microphone, so learners who pause more are likely to be interrupted more than these numbers suggest.
- The live feel of the backchannels and of Smart Turn.

## Reproducing

```
uv run voice-bench latency --clips recordings/chat --repeats 2          # section 1
uv run voice-bench barge-in                                             # section 2
uv run voice-ami-pauses                                                 # builds the pause table (section 3)
uv run voice-ami-turn --split validation --samples 600                  # section 3
uv run voice-ami-turn --split test --samples 600
uv run voice-ami-backchannel                                            # section 4
```

The AMI commands need the corpus under `data/ami/`: the annotations (`ami_manual_1.6.1.tar.gz` from OpenSLR, resource 16) in `data/ami/annotations/` and the `ihm` validation and test parquet files from the `edinburghcstr/ami` dataset on Hugging Face in `data/ami/audio/`. The latency commands need your own recordings, for example saved with `uv run voice-chat --save-dir recordings/chat`.
