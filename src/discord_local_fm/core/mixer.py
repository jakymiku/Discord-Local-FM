"""Local-only ffmpeg mixing. Discord pulls one 20 ms frame from its audio thread."""

from __future__ import annotations

import math
import os
import stat
import subprocess
import sys
from array import array
from collections.abc import Callable, Iterator
from contextlib import suppress
from pathlib import Path, PureWindowsPath

from discord import AudioSource

from discord_local_fm.core.models import ShowSegment

FRAME_BYTES = 48_000 * 2 * 2 // 50  # 16-bit stereo, 50 frames/s
# Force a single-file demuxer, even for a playlist renamed to a supported suffix.
_DEMUXERS = {
    ".wav": "wav",
    ".mp3": "mp3",
    ".flac": "flac",
    ".ogg": "ogg",
    ".opus": "ogg",
    ".aac": "aac",
}
_MEDIA_DIRS = {"tracks", "voices", "jingles"}


def _check_local(path: Path) -> None:
    # Reject UNC/device paths before even looking them up. No URLs, drive-relative
    # paths, alternate data streams or traversal components from a show manifest.
    win = PureWindowsPath(path)
    if (
        win.drive.startswith("\\")
        or (win.drive and not path.is_absolute())
        or any(":" in part for part in win.parts if part != win.anchor)
        or ".." in win.parts
        or "\0" in str(path)
    ):
        raise ValueError("Expected a local audio path")


def _local_stat(path: Path):
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise ValueError("Linked audio paths are not supported")
    return info


def track_candidates(data_dir: Path) -> Iterator[Path]:
    """List local names for LRU selection. Validate selected files before playback."""
    folder = data_dir.absolute() / "tracks"
    _check_local(folder)
    try:
        if stat.S_ISDIR(_local_stat(folder).st_mode):
            for path in folder.iterdir():
                if path.suffix.lower() in _DEMUXERS:
                    yield path
    except (OSError, ValueError):
        return


def resolve_audio_path(path: Path, *, data_dir: Path = Path("data")) -> Path:
    """Validate a data-relative manifest path or a worker's local output path."""
    path, root = Path(path), Path(data_dir).absolute()
    _check_local(path)
    _check_local(root)
    if not path.parts or path.suffix.lower() not in _DEMUXERS:
        raise ValueError("Unsupported audio format")
    candidate = root / path if path.parts[0] in _MEDIA_DIRS else path.absolute()
    parts = candidate.relative_to(root).parts
    if len(parts) < 2 or parts[0] not in _MEDIA_DIRS:
        raise ValueError("Audio must be under tracks, voices or jingles")

    try:
        # Do not follow links (including Windows junctions) to unrelated files.
        current = root
        for part in parts:
            current /= part
            info = _local_stat(current)
        resolved = candidate.resolve(strict=True)
        if not resolved.is_relative_to(root.resolve() / parts[0]):
            raise ValueError("Audio escaped the data directory")
        if not stat.S_ISREG(info.st_mode) or not info.st_size:
            raise ValueError("Expected a nonempty audio file")
        return resolved
    except (OSError, RuntimeError) as exc:
        raise ValueError("Audio file is not available") from exc


def _input(path: Path, data_dir: Path) -> list[str]:
    audio = resolve_audio_path(path, data_dir=data_dir)
    return ["-protocol_whitelist", "file", "-f", _DEMUXERS[audio.suffix.lower()], "-i", str(audio)]


def _duck_filter(db: float) -> str:
    if not math.isfinite(db) or not -15 <= db <= -12:
        raise ValueError("Expected ducking_db between -15 and -12")
    # Keep the looping bed at the same level through breaths and pauses.
    return (
        f"[1:a:0]volume={db:g}dB[bed];"
        "[0:a:0][bed]amix=inputs=2:duration=first:normalize=0:dropout_transition=0,"
        "alimiter=limit=0.97:level=false:latency=true[out]"
    )


def build_ffmpeg_args(
    segment: ShowSegment, *, data_dir: Path = Path("data"), executable: str = "ffmpeg"
) -> list[str]:
    """Build argv, not a shell string. Executable is provided by the host, never a show."""
    args = [executable, "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror"]
    args += _input(segment.audio_path, data_dir)
    if segment.bgm_path is not None:
        args += ["-stream_loop", "-1", *_input(segment.bgm_path, data_dir)]
        args += ["-filter_complex", _duck_filter(segment.ducking_db), "-map", "[out]"]
    else:
        args += ["-map", "0:a:0"]
    args += ["-vn", "-sn", "-dn", "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le"]
    return [*args, "-f", "s16le", "pipe:1"]


def scale_pcm16(frame: bytes, gain: float) -> bytes:
    """Apply saturating gain to signed little-endian 16-bit samples."""
    if gain == 1.0:
        return frame
    if gain <= 0 or not math.isfinite(gain):
        return bytes(len(frame))
    samples = array("h", frame)
    if sys.byteorder != "little":
        samples.byteswap()
    for i, sample in enumerate(samples):
        value = sample * gain
        samples[i] = 32767 if value >= 32767 else -32768 if value <= -32768 else int(value)
    if sys.byteorder != "little":
        samples.byteswap()
    return samples.tobytes()


class PCMSource(AudioSource):
    """Pass to VoiceClient.play(). The discord.py audio thread owns read and cleanup."""

    _process: subprocess.Popen[bytes] | None = None

    def __init__(
        self,
        segment: ShowSegment,
        *,
        data_dir: Path = Path("data"),
        executable: str = "ffmpeg",
        volume: Callable[[], float] | float = 1.0,
        on_pcm: Callable[[bytes], None] | None = None,
    ) -> None:
        self._volume = volume
        self._on_pcm = on_pcm
        self._process = subprocess.Popen(
            build_ffmpeg_args(segment, data_dir=data_dir, executable=executable),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            shell=False,
            env={
                k: v
                for k, v in os.environ.items()
                if k.upper() not in {"DISCORD_TOKEN", "DLFM_MCP_AUTH_TOKEN"}
            },
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    def read(self) -> bytes:
        process = self._process
        if process is None or process.stdout is None:
            return b""
        frame = process.stdout.read(FRAME_BYTES)
        if frame:
            # A partial final block is not a reason to discard the last syllable.
            frame = frame.ljust(FRAME_BYTES, b"\0")
            volume = self._volume
            frame = scale_pcm16(frame, volume() if callable(volume) else volume)
            if self._on_pcm is not None:
                with suppress(Exception):
                    self._on_pcm(frame)
            return frame
        try:
            code = process.wait(timeout=5)
        finally:
            self.cleanup()
        if code:
            raise RuntimeError(f"ffmpeg could not decode audio (exit {code})")
        return b""

    def cleanup(self) -> None:
        process, self._process = self._process, None
        if process is not None:
            if process.poll() is None:
                process.kill()
            process.wait()
            if process.stdout is not None:
                process.stdout.close()
