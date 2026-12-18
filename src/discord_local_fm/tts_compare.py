"""Compare two explicitly selected local Irodori v5 GGUF checkpoints."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import wave
from pathlib import Path


def _local_file(value: Path, suffixes: tuple[str, ...]) -> Path:
    path = value.resolve(strict=True)
    if not path.is_file() or path.suffix.lower() not in suffixes:
        raise ValueError(f"Expected local {' / '.join(suffixes)} file")
    if path.stat().st_size == 0:
        raise ValueError("Input file is empty")
    return path


def _audio_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as wav:
        frames = wav.getnframes()
        width = wav.getnchannels() * wav.getsampwidth()
        if frames:
            wav.setpos(frames - 1)
        if not frames or len(wav.readframes(1)) != width:
            raise ValueError("Output WAV has no audio or is truncated")
        return frames / wav.getframerate()


def compare(args: argparse.Namespace) -> Path:
    engine = args.speech_bin.resolve(strict=True)
    if not engine.is_file() or engine.suffix.lower() not in ("", ".exe"):
        raise ValueError("Expected the local speech.cpp executable")
    mf = _local_file(args.mf_gguf, (".gguf",))
    pdd4 = _local_file(args.pdd4_gguf, (".gguf",))
    if mf.samefile(pdd4):
        raise ValueError("MF and PDD4 require different checkpoint files")
    reference = _local_file(args.reference_wav, (".wav", ".wave"))
    text_path = _local_file(args.text_file, (".txt",))
    if text_path.stat().st_size > 8192:
        raise ValueError("Use a short DJ line in a UTF-8 text file")
    text = text_path.read_text(encoding="utf-8-sig").strip()
    if not text or "\x00" in text:
        raise ValueError("Expected a nonempty UTF-8 DJ line")
    if not 0 <= args.seed < 2**53 or not 1 <= args.timeout <= 3600:
        raise ValueError("Invalid seed or timeout")
    # A fresh directory guarantees that no existing recording is overwritten.
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = {
        key: value
        for key, value in os.environ.items()
        if key.upper() not in {"DISCORD_TOKEN", "DLFM_MCP_AUTH_TOKEN", "HF_TOKEN"}
    }
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    metrics = {"seed": args.seed, "device": args.device, "results": {}}
    for label, model in (("mf", mf), ("pdd4", pdd4)):
        temporary = output / f"{label}.pending.wav"
        final = output / f"{label}.wav"
        command = [
            str(engine),
            "tts",
            str(model),
            "--device",
            args.device,
            "--seed",
            str(args.seed),
            "--add-voice",
            f"dj={reference}",
            "--voice",
            "dj",
            "-o",
            str(temporary),
        ]
        if args.style:
            command.extend(("--instructions", args.style))
        if label == "pdd4" and args.pdd4_decoder != "original":
            command.extend(("--codec-decoder", args.pdd4_decoder))
        start = time.perf_counter()
        try:
            subprocess.run(
                command,
                input=(text + "\n").encode(),
                stdout=subprocess.DEVNULL,
                cwd=engine.parent,
                env=env,
                check=True,
                timeout=args.timeout,
            )
            elapsed = time.perf_counter() - start
            seconds = _audio_seconds(temporary)
            temporary.rename(final)
        except (OSError, ValueError, subprocess.SubprocessError, wave.Error, EOFError) as exc:
            raise RuntimeError(f"{label} synthesis failed: {type(exc).__name__}") from exc
        finally:
            temporary.unlink(missing_ok=True)
        metrics["results"][label] = {
            "file": final.name,
            "model": model.name,
            "decoder": args.pdd4_decoder if label == "pdd4" else "original",
            "elapsed_sec": round(elapsed, 4),
            "audio_sec": round(seconds, 4),
            "rtf": round(elapsed / seconds, 4),
        }
    report = output / "comparison.json"
    report.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("speech-bin", "mf-gguf", "pdd4-gguf", "reference-wav", "text-file", "output-dir"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--style", default="")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=int, default=300, help="Seconds per engine invocation")
    parser.add_argument(
        "--pdd4-decoder", choices=("original", "w768-48k", "w384-48k"), default="original"
    )
    args = parser.parse_args(argv)
    try:
        print(compare(args))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"tts-compare: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
