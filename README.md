# Language Practice Voice Agent

A spoken conversation partner for people learning English. You talk to it, it listens, says "mm-hmm" now and then, works out when you have finished, and answers in a natural way that quietly uses the corrected form of any mistake you made. When you stop, it prints a summary of the mistakes you made.

This is also a study of turn-taking: the end-of-turn rule and the backchannel rule were measured against how people behave in real meeting recordings (the AMI corpus). The results are in [docs/benchmarks.md](docs/benchmarks.md).

## How it works

```
Microphone -> voice activity detection -> speech-to-text -> LLM -> text-to-speech -> speaker
                     |
                     +-> end-of-turn rule (silence wait or Smart Turn)
                     +-> backchannel rule ("mm-hmm" during short pauses)
```

| Stage | What it uses |
|---|---|
| Voice activity | Silero VAD |
| Speech-to-text | faster-whisper `base.en`, started early during the pause after you speak |
| End of turn | A silence wait (default 700 ms), or Smart Turn v3.2 |
| LLM | Groq (`qwen/qwen3.8-27b`) or a local Ollama model |
| Text-to-speech | Kokoro, or Piper |

Each stage sits behind a small interface and is chosen in `config.toml`. The reply is spoken sentence by sentence while the LLM is still writing. You can interrupt it: it stops, and only the part you heard stays in the conversation history. Coughs and short reactions such as "yeah" do not stop it.

## Setup

Tested on Linux with PipeWire. You need Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). Headphones are recommended (see echo cancellation below).

```
git clone https://github.com/Suvrat1629/Voice.git
cd Voice
uv sync
```

**Models.** One command downloads everything the bot needs (about 450 MB: Whisper `base.en`, the Kokoro voice, and the 8 MB Smart Turn model). It skips what you already have, and you can run it again if a download fails:

```
uv run voice-setup
```

Add `--piper` for the alternative Piper voice (60 MB), or `--no-smart-turn` to skip Smart Turn.

**The LLM.** Create a free key at [Groq](https://console.groq.com) and put it in a file called `.env`:

```
GROQ_API_KEY=your-key-here
```

Or run a local model instead: install [Ollama](https://ollama.com), run `ollama pull qwen2.5:3b`, and set `provider = "ollama"` under `[llm]` in `config.toml`.

**Your audio devices.** `config.toml` sets `input_device` and `output_device` to `"pipewire"`. Remove those two lines, or put in a device name or number, if that does not match your system.

## Use it

```
uv run voice-chat
```

Wait for "Ready", then speak. Press Ctrl+C to stop; the bot then prints a grammar summary of your session (`--no-feedback` skips it). While it runs, a status line shows what it is doing, and after each turn it shows how long the turn rule waited and how long the first sound took.

### Other commands

| Command | What it does |
|---|---|
| `voice-setup` | Download the models |
| `voice-hello` | Record from the microphone and play it back, to check your audio |
| `voice-listen` | Print speech start and end events from the microphone |
| `voice-transcribe` | Transcribe WAV files, or speech from the microphone |
| `voice-say` | Speak a piece of text |
| `voice-replay` | Run a recorded WAV through the whole pipeline |
| `voice-bench` | Measure latency and barge-in on recorded clips |
| `voice-ami-pauses`, `voice-ami-turn`, `voice-ami-backchannel` | The AMI experiments behind [docs/benchmarks.md](docs/benchmarks.md) |

### Settings worth knowing

All in `config.toml`:

- `[turn] provider`: `"silence"` (default) or `"smart-turn"`. `end_silence_ms` sets the silence wait.
- `[backchannel] provider`: `"pause"` (default) plays "mm-hmm" in short pauses, `"none"` turns it off.
- `[audio] echo_cancel`: set to `true` to use PipeWire's echo canceller, so the bot does not hear itself through laptop speakers. Without it, use headphones.
- `[llm] provider`: `"openai-compatible"` (Groq by default) or `"ollama"`.

## Results in short

Full tables, method and caveats are in [docs/benchmarks.md](docs/benchmarks.md).

- **Speed:** the bot starts speaking about 1.9 s after you stop (median). The goal was under 0.8 s, so this is not met. The silence wait and the first sentence of speech synthesis are the largest parts.
- **Interruptions:** on real meeting recordings, a 700 ms silence rule jumps in on 22 to 33% of pauses where the speaker was only thinking. Smart Turn at its 0.9 setting cuts that to 13 to 17%, but gains little in the bot overall and splits some utterances, so it is optional.
- **"Mm-hmm" timing:** the rule lines up with real listeners about four to five times better than random, but only about one cue in ten lands within half a second of a real one.
- **Whisper:** it keeps learner mistakes in the transcript (6 of 6 clear sentences), so the LLM sees what you actually said.
- **Echo cancellation:** on laptop speakers, the bot's own voice was mistaken for speech in 77% of audio chunks without it and 0% with it.

## Limits

- The measurements come from native speakers in four-person meetings, not learners talking to a bot. Learners probably pause more, so real interruption rates are likely higher.
- The author's test recordings are one speaker with a quiet microphone.
- Echo cancellation is Linux and PipeWire only, and has not been checked for how it treats your voice when you talk over the bot.
- There is no graphical interface, only the terminal.
- The backchannel rule sometimes plays "mm-hmm" right before an answer. Whether that sounds natural has not been tested with other people.

## Tests

```
uv run pytest
```

The tests use fakes and need no microphone, models or network.

## Data and credits

The AMI recordings, personal recordings and result files are kept out of the repository. Models and data come from:

- [Silero VAD](https://github.com/snakers4/silero-vad) via `pysilero-vad`
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) and the `base.en` model (MIT)
- [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) (Apache 2.0) through [kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx) (MIT)
- [Piper](https://github.com/rhasspy/piper)
- [Smart Turn v3.2](https://huggingface.co/pipecat-ai/smart-turn-v3) by Pipecat (BSD 2-Clause)
- The [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/), used under its own terms
