"""Exercise argument safety and measure the mix on offline synthetic audio."""

import math
import shutil
import subprocess
import wave
from array import array
from pathlib import Path
from unittest.mock import Mock

import pytest

from discord_local_fm.core.mixer import (
    FRAME_BYTES,
    PCMSource,
    build_ffmpeg_args,
    resolve_audio_path,
)
from discord_local_fm.core.models import ShowSegment

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


def asset(root: Path, name: str) -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"placeholder")
    return path


def test_argv_is_local_only_and_paths_are_not_commands(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = Path("data")
    voice = asset(root, "voices/-n & '海'; $(track).wav")
    bed = asset(root, "tracks/一曲目.mp3")
    item = ShowSegment(kind="news", audio_path=voice, bgm_path=bed.relative_to(root))
    args = build_ffmpeg_args(item)
    assert args.count("-i") == args.count("-protocol_whitelist") == args.count("file") == 2
    for path, fmt in [(voice, "wav"), (bed, "mp3")]:
        i = args.index(str(path.resolve()))
        assert args[i - 5 : i] == ["-protocol_whitelist", "file", "-f", fmt, "-i"]
    assert str(voice) not in args[args.index("-filter_complex") + 1]
    assert args[-9:] == ["-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", "-f", "s16le", "pipe:1"]

    launch = Mock()
    monkeypatch.setattr(subprocess, "Popen", launch)
    source = PCMSource(item)
    launch.assert_called_once()
    assert launch.call_args.args == (args,)
    assert launch.call_args.kwargs["shell"] is False
    source.cleanup()
    source.cleanup()
    launch.return_value.wait.assert_called_once()


@pytest.mark.parametrize(
    "bad",
    [
        "../private.wav",
        "tracks/../voices/music.mp3",
        "https://example.invalid/music.wav",
        "//remote/share/tracks/music.wav",
        r"\\server\share\music.wav",
        "tracks/voice:stream.wav",
        "file:tracks/a.wav",
        "concat:tracks/a.wav",
        "tracks/a.m3u8",
        "refs/secret.wav",
        "tracks/missing.wav",
    ],
)
def test_reject_invalid_audio_sources(tmp_path, bad):
    asset(tmp_path, "refs/secret.wav")
    asset(tmp_path, "tracks/a.m3u8")
    asset(tmp_path, "voices/music.mp3")
    with pytest.raises(ValueError):
        resolve_audio_path(Path(bad), data_dir=tmp_path)


def test_reject_empty_nonfile_and_symlink_escape(tmp_path):
    file = asset(tmp_path, "tracks/empty.wav")
    file.write_bytes(b"")
    directory = file.with_name("directory.wav")
    directory.mkdir()
    private = asset(tmp_path, "refs/private.wav")
    for path in [file, directory, private]:
        with pytest.raises(ValueError):
            resolve_audio_path(path, data_dir=tmp_path)
    link = file.with_name("symlink.wav")
    try:
        link.symlink_to(private)
    except OSError:
        pytest.skip("Symlink permission not available")
    with pytest.raises(ValueError):
        resolve_audio_path(link, data_dir=tmp_path)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -16, -11, 0])
def test_refuse_unexpected_duck_level(tmp_path, bad):
    segment = ShowSegment(
        kind="announcement",
        audio_path=asset(tmp_path, "voices/dj.wav"),
        bgm_path=asset(tmp_path, "tracks/intro.mp3"),
        ducking_db=bad,
    )
    with pytest.raises(ValueError, match="ducking_db"):
        build_ffmpeg_args(segment, data_dir=tmp_path)


TONE_AMPLITUDE = 8_000


def tone(path: Path, *, seconds: float, frequency: int, dj: bool = False):
    rate, channels = (24_000, 1) if dj else (44_100, 2)
    samples = array("h")
    for i in range(round(seconds * rate)):
        active = not dj or 0.2 <= i / rate < 0.65
        value = int(TONE_AMPLITUDE * math.sin(2 * math.pi * frequency * i / rate)) if active else 0
        samples.extend([value] * channels)
    with wave.open(str(path), "wb") as f:
        f.setparams((channels, 2, rate, 0, "NONE", ""))
        f.writeframes(samples.tobytes())


@needs_ffmpeg
def test_real_mix_keeps_bed_ducked_through_pauses_and_loops(tmp_path):
    voice = asset(tmp_path, "voices/dj.wav")
    bed = asset(tmp_path, "tracks/short.wav")
    tone(voice, seconds=1.11, frequency=1600, dj=True)
    tone(bed, seconds=0.2, frequency=340)
    item = ShowSegment(kind="announcement", audio_path=voice, bgm_path=bed, ducking_db=-13)
    result = subprocess.run(
        build_ffmpeg_args(item, data_dir=tmp_path), capture_output=True, check=True, timeout=5
    )
    samples = array("h", result.stdout)[::2]
    assert len(samples) == pytest.approx(48_000 * 1.11, abs=1)

    def amplitude(start_ms: int, frequency: int) -> float:
        # Measure just one tone over 100ms (an integer number of periods).
        start = 48 * start_ms
        chunk = samples[start : start + 4800]
        omega = 2 * math.pi * frequency / 48_000
        x = sum(v * math.cos(i * omega) for i, v in enumerate(chunk))
        y = sum(v * math.sin(i * omega) for i, v in enumerate(chunk))
        return 2 * math.hypot(x, y) / len(chunk)

    assert amplitude(400, 1600) > 5_000
    for start_ms in (50, 400, 950):
        gain_db = 20 * math.log10(amplitude(start_ms, 340) / TONE_AMPLITUDE)
        assert gain_db == pytest.approx(item.ducking_db, abs=0.5)


@needs_ffmpeg
def test_discord_source_pads_last_frame_and_signals_eof(tmp_path):
    path = asset(tmp_path, "tracks/short.wav")
    tone(path, seconds=0.03, frequency=440)
    source = PCMSource(ShowSegment(kind="track", audio_path=path), data_dir=tmp_path)
    try:
        assert not source.is_opus()
        first, second = source.read(), source.read()
        assert len(first) == len(second) == FRAME_BYTES == 3840
        assert any(first) and any(second)
        assert second[FRAME_BYTES // 2 :] == bytes(FRAME_BYTES // 2)
        assert source.read() == source.read() == b""
    finally:
        source.cleanup()


@needs_ffmpeg
def test_renamed_playlist_is_not_followed(tmp_path):
    path = asset(tmp_path, "tracks/pretend.wav")
    path.write_bytes(b"#EXTM3U\nother.wav\n")
    tone(asset(tmp_path, "tracks/other.wav"), seconds=0.1, frequency=440)
    source = PCMSource(ShowSegment(kind="track", audio_path=path), data_dir=tmp_path)
    with pytest.raises(RuntimeError, match="ffmpeg"):
        source.read()
    assert source.read() == b""


def test_pcm_gain_and_live_frames(tmp_path, monkeypatch):
    from struct import pack

    from discord_local_fm.core.mixer import scale_pcm16

    samples = pack("<4h", -22000, 22000, -200, 400)
    assert scale_pcm16(samples, 2) == pack("<4h", -32768, 32767, -400, 800)
    assert scale_pcm16(samples, 1) == samples
    assert scale_pcm16(samples, -1) == bytes(8)
    launch = Mock()
    monkeypatch.setattr(subprocess, "Popen", launch)
    launch.return_value.stdout.read.return_value = samples * (FRAME_BYTES // 8)
    segment = ShowSegment(kind="track", audio_path=asset(tmp_path, "tracks/test.wav"))
    gain = 1.0
    source = PCMSource(segment, data_dir=tmp_path, volume=lambda: gain)
    assert source.read()[:8] == samples
    gain = 0.5
    assert source.read()[:8] == pack("<4h", -11000, 11000, -100, 200)
    gain = 0
    assert source.read() == bytes(FRAME_BYTES)
    source.cleanup()
