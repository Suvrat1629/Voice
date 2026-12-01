import argparse
import urllib.request
from collections.abc import Callable
from pathlib import Path

from voice.config import Config, load_config
from voice.stages.tts import KOKORO_RELEASE_URL

SMART_TURN_REPO = "pipecat-ai/smart-turn-v3"
PIPER_VOICE = "en_US-lessac-medium"
CHUNK_BYTES = 1 << 20


def fetch_url(url: str, target: Path) -> None:
    partial = target.with_name(target.name + ".part")
    with urllib.request.urlopen(url) as response, open(partial, "wb") as out:
        while chunk := response.read(CHUNK_BYTES):
            out.write(chunk)
    partial.replace(target)


def fetch_smart_turn(target: Path) -> None:
    from huggingface_hub import hf_hub_download

    hf_hub_download(SMART_TURN_REPO, target.name, local_dir=target.parent)


def fetch_whisper(model: str) -> None:
    from faster_whisper.utils import download_model

    download_model(model)


def fetch_piper(target: Path) -> None:
    from piper.download_voices import download_voice

    download_voice(PIPER_VOICE, target.parent)


def whisper_cached(model: str) -> bool:
    from faster_whisper.utils import download_model

    try:
        download_model(model, local_files_only=True)
    except Exception:
        return False
    return True


def models_ready(cfg: Config, with_smart_turn: bool = True) -> bool:
    for name, target, _ in plan(cfg, with_smart_turn, False):
        present = whisper_cached(cfg.stt.model) if target is None else target.exists()
        if not present:
            return False
    return True


def plan(cfg: Config, with_smart_turn: bool, with_piper: bool) -> list[tuple[str, Path | None, Callable[[], None]]]:
    kokoro_model, kokoro_voices = Path(cfg.tts.kokoro_model_path), Path(cfg.tts.kokoro_voices_path)
    steps = [
        ("Whisper speech recognition", None, lambda: fetch_whisper(cfg.stt.model)),
        ("Kokoro voice model", kokoro_model, lambda: fetch_url(f"{KOKORO_RELEASE_URL}/{kokoro_model.name}", kokoro_model)),
        ("Kokoro voices", kokoro_voices, lambda: fetch_url(f"{KOKORO_RELEASE_URL}/{kokoro_voices.name}", kokoro_voices)),
    ]
    if with_smart_turn:
        target = Path(cfg.turn.smart_turn_model)
        steps.append(("Smart Turn end-of-turn model", target, lambda: fetch_smart_turn(target)))
    if with_piper:
        target = Path(cfg.tts.piper_voice_path)
        steps.append(("Piper voice", target, lambda: fetch_piper(target)))
    return steps


def run(cfg: Config, with_smart_turn: bool, with_piper: bool, out=print) -> int:
    failed = 0
    for name, target, download in plan(cfg, with_smart_turn, with_piper):
        if target is not None and target.exists():
            out(f"{name}: already there")
            continue
        out(f"{name}: downloading...")
        try:
            if target is not None:
                target.parent.mkdir(parents=True, exist_ok=True)
            download()
        except Exception as error:
            failed += 1
            out(f"{name}: failed ({error})")
        else:
            out(f"{name}: done")
    return failed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Download the models the voice agent needs.")
    parser.add_argument("--config", default=None, help="Path to config.toml")
    parser.add_argument("--no-smart-turn", action="store_true", help="Skip the Smart Turn model (8 MB)")
    parser.add_argument("--piper", action="store_true", help="Also download the Piper voice (60 MB)")
    args = parser.parse_args(argv)

    failed = run(load_config(args.config), not args.no_smart_turn, args.piper)
    if failed:
        raise SystemExit(f"{failed} download(s) failed. Run the command again to retry them.")
    print("All models are ready.")


if __name__ == "__main__":
    main()
