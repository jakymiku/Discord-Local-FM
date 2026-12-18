import argparse
import json
import subprocess
import wave
from pathlib import Path

import pytest

from discord_local_fm import tts_compare


@pytest.fixture
def arguments(tmp_path):
    def make(name, data):
        p = tmp_path / name
        p.write_bytes(data)
        return p

    return argparse.Namespace(
        speech_bin=make("speech.exe", b"mock"),
        mf_gguf=make("mf.gguf", b"GGUF"),
        pdd4_gguf=make("pdd4.gguf", b"GGUF"),
        reference_wav=make("reference.wav", b"mock"),
        text_file=make("script.txt", "-明日のニュース".encode()),
        output_dir=tmp_path / "output",
        style="落ち着いて",
        device="auto",
        seed=42,
        timeout=30,
        pdd4_decoder="w768-48k",
    )


def _make_sample(path):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 8000, 0, "NONE", ""))
        wav.writeframes(bytes(1600))


def test_same_reference_and_stdin_on_both_models(arguments, monkeypatch):
    calls = []

    def render(command, **kwargs):
        calls.append((command, kwargs))
        _make_sample(Path(command[command.index("-o") + 1]))

    monkeypatch.setattr(subprocess, "run", render)
    data = json.loads(tts_compare.compare(arguments).read_text(encoding="utf-8"))
    assert data["results"]["mf"]["audio_sec"] == 0.1
    assert data["results"]["pdd4"]["decoder"] == "w768-48k"
    for (cmd, kwargs), model in zip(calls, (arguments.mf_gguf, arguments.pdd4_gguf), strict=True):
        assert cmd[2] == str(model)
        assert cmd[cmd.index("--add-voice") + 1] == f"dj={arguments.reference_wav}"
        assert kwargs["input"] == "-明日のニュース\n".encode()
        assert kwargs["env"]["HF_HUB_OFFLINE"] == "1"
    assert "--codec-decoder" not in calls[0][0]
    assert "--codec-decoder" in calls[1][0]
    assert sorted(p.name for p in arguments.output_dir.iterdir()) == [
        "comparison.json",
        "mf.wav",
        "pdd4.wav",
    ]


def test_declines_missing_or_same_model(arguments, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *_a, **_kw: pytest.fail("Unexpected call"))
    missing = arguments.pdd4_gguf.with_name("missing.gguf")
    arguments.pdd4_gguf = missing
    with pytest.raises(FileNotFoundError):
        tts_compare.compare(arguments)
    arguments.pdd4_gguf = arguments.mf_gguf
    with pytest.raises(ValueError, match="different"):
        tts_compare.compare(arguments)
    assert not arguments.output_dir.exists()


def test_pdd_failure_keeps_mf_and_cleans_pending(arguments, monkeypatch):
    def render(command, **_kwargs):
        _make_sample(Path(command[command.index("-o") + 1]))
        if command[2] == str(arguments.pdd4_gguf):
            raise subprocess.TimeoutExpired(command, arguments.timeout)

    monkeypatch.setattr(subprocess, "run", render)
    with pytest.raises(RuntimeError, match="pdd4 synthesis failed: TimeoutExpired"):
        tts_compare.compare(arguments)
    assert list(arguments.output_dir.iterdir()) == [arguments.output_dir / "mf.wav"]
    with pytest.raises(FileExistsError):
        tts_compare.compare(arguments)
