# Language Practice Voice Agent

A spoken conversation partner for people learning English. You talk to it, it listens, says "hmm" or "yeah" now and then, works out when you have finished, and answers in a natural way that quietly uses the corrected form of any mistake you made. When you stop, it lists the mistakes you made. It runs on your own computer, in a small window or in the terminal.

This is also a study of turn-taking: the end-of-turn rule and the backchannel rule were measured against how people behave in real meeting recordings (the AMI corpus). The results are in [docs/benchmarks.md](docs/benchmarks.md).

## How it works

```
Microphone -> voice activity detection -> speech-to-text -> LLM -> text-to-speech -> speaker
                     |
                     +-> end-of-turn rule (silence wait or Smart Turn)
                     +-> backchannel rule ("hmm" during short pauses)
```

| Stage | What it uses |
|---|---|
| Voice activity | Silero VAD |
| Speech-to-text | faster-whisper `base.en`, started early during the pause after you speak |
| End of turn | A silence wait (default 700 ms), or Smart Turn v3.2 |
| LLM | Groq (`qwen/qwen3.8-27b`), or a local Ollama model |
| Text-to-speech | Kokoro, or Piper |

Each stage sits behind a small interface and is chosen in `config.toml`. The reply is spoken sentence by sentence while the LLM is still writing. You can interrupt it: it stops, and only the part you heard stays in the conversation history. Coughs and short reactions such as "yeah" do not stop it.

## Install without Python

Download the file for your system from the [Installers page](https://github.com/Suvrat1629/Voice/releases/tag/latest) (about 400 MB each) and unpack it: `LanguagePractice-linux.tar.gz`, `LanguagePractice-macos.zip` or `LanguagePractice-windows.zip`. On first launch the app asks you to choose an AI provider (Groq or Google Gemini with a free key, or a local Ollama model), checks the key before saving it, and downloads its models (about 450 MB). The **AI provider** link at the bottom of the window changes the provider or key later. The macOS app is not signed, so right-click it and choose Open the first time; Windows shows a SmartScreen warning, so choose More info, then Run anyway. The files are built by the **Build installers** workflow (Actions tab, Run workflow).

## Setup from source

Developed and tested on Linux with PipeWire. macOS and Windows are meant to work but have not been tried yet. You need Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```
git clone https://github.com/Suvrat1629/Voice.git
cd Voice
uv sync --group app
```

`--group app` adds the window toolkit (on Linux that is Qt, about 170 MB). Leave it out if you only want the terminal version.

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

**Your audio devices.** Nothing to set up: the app uses your system's default microphone and speakers. On Linux it goes through PipeWire, which follows your system default; Linux without PipeWire is not supported yet. To use a specific device, put its name or number in `input_device` and `output_device` under `[audio]` in `config.toml`. A name that matches no device is ignored, with a warning in the log.

## Use it

**The window:**

```
uv run voice-app
```

Press Start (the first start loads the models, which takes a little while) and talk. The status line shows what the bot is doing, and under each turn you see how long it waited for silence and how long the first sound took. The microphone button mutes you, so a cough or a nearby conversation cannot interrupt the bot. Press Stop and the bot lists the mistakes you made, grouped by topic.

**The terminal:**

```
uv run voice-chat
```

Wait for "Ready", then speak. Press Ctrl+C to stop; the bot then prints the same grammar summary (`--no-feedback` skips it).

### Other commands

| Command | What it does |
|---|---|
| `voice-app` | The practice window (same as `voice-chat`, with a screen and a mute button) |
| `voice-setup` | Download the models |
| `voice-hello` | Record from the microphone and play it back, to check your audio |
| `voice-listen` | Print speech start and end events from the microphone |
| `voice-transcribe` | Transcribe WAV files, or speech from the microphone |
| `voice-say` | Speak a piece of text |
| `voice-replay` | Run a recorded WAV through the whole pipeline |
| `voice-bench` | Measure latency and barge-in on recorded clips |
| `voice-ami-pauses`, `voice-ami-turn`, `voice-ami-backchannel` | The AMI experiments behind [docs/benchmarks.md](docs/benchmarks.md) |

### Settings worth knowing

The installed app keeps its `config.toml`, models, logs and API key (in `.env`) in your user data folder: `~/.local/share/LanguagePractice` on Linux, `~/Library/Application Support/LanguagePractice` on macOS and `%APPDATA%\LanguagePractice` on Windows. Edit the file there and restart the app. When running from source it is the `config.toml` in the repository. The provider and key can also be changed in the window.

The settings, all in `config.toml`:

- `[turn] provider`: `"silence"` (default) or `"smart-turn"`. `end_silence_ms` sets the silence wait.
- `[backchannel] provider`: `"pause"` (default) plays a short "hmm" or "yeah" in pauses, `"none"` turns it off.
- `[audio] echo_cancel`: on by default, so the bot does not hear itself through laptop speakers. It runs inside the app (a WebRTC echo canceller, no system setup) and is meant for Linux, macOS and Windows. Set it to `false` if you use headphones and want to skip the processing.
- `[llm] provider`: `"openai-compatible"` (Groq by default) or `"ollama"`.

## Results in short

Full tables, method and caveats are in [docs/benchmarks.md](docs/benchmarks.md).

- **Speed:** the bot starts speaking about 1.9 s after you stop (median). The goal was under 0.8 s, so this is not met. The silence wait and the first sentence of speech synthesis are the largest parts.
- **Interruptions:** on real meeting recordings, a 700 ms silence rule jumps in on 22 to 33% of pauses where the speaker was only thinking. Smart Turn at its 0.9 setting cuts that to 13 to 17%, but gains little in the bot overall and splits some utterances, so it is optional.
- **"Mm-hmm" timing:** the rule lines up with real listeners about four to five times better than random, but only about one cue in ten lands within half a second of a real one.
- **Whisper:** it keeps learner mistakes in the transcript (6 of 6 clear sentences), so the LLM sees what you actually said.
- **Local model:** `qwen2.5:3b` through Ollama answered as fast as the cloud model (first token 0.16 s against 0.40 s) and used the corrected form in 8 of 12 test sentences, against 10 of 12 for the cloud model.
- **Echo cancellation:** on laptop speakers, the bot's own voice was mistaken for speech in 68% of audio chunks without it and 0% with it, and your voice still got through when you talked over it (one recorded phrase).

## Limits

- The measurements come from native speakers in four-person meetings, not learners talking to a bot. Learners probably pause more, so real interruption rates are likely higher.
- The author's test recordings are one speaker with a quiet microphone.
- Echo cancellation was measured on Linux only, on recordings and a synthetic echo. It has not been tried live on macOS or Windows, and its effect on your voice when you talk over the bot was checked on one recorded phrase only.
- The window is basic. macOS and Windows have not been tried, and the microphone and speaker defaults there are untested.
- The backchannel rule sometimes plays "hmm" right before an answer. Whether that sounds natural has not been tested with other people.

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
