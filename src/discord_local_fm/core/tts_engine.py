"""Deadline-aware Irodori-TTS v5 synthesis, one foreground process per clip."""

from __future__ import annotations

import math
import os
import re
import struct
import sys
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from typing import Literal

from discord_local_fm.config import AppConfig, check_model_reference
from discord_local_fm.core.gpu_arbiter import GpuArbiter, run_process
from discord_local_fm.core.models import DJPersona, GpuSlot, RadioMode

TtsMode = Literal["full", "turbo"]
_REFERENCE_TEXT = (
    "こんにちは。今日もラジオを聴いてくださってありがとうございます。"
    "これからのひととき、素敵な音楽と一緒に、ゆっくりお過ごしください。"
)


@dataclass(frozen=True)
class TtsJob:
    """The runner writes a single WAV to output_path and releases its model before returning."""

    text: str
    style_caption: str
    checkpoint: str
    output_path: Path
    voice_caption: str | None = None
    ref_wav: Path | None = None
    seconds: int | None = None
    checkpoint_path: Path | None = None

    @property
    def mode(self) -> TtsMode:
        return "turbo" if self.ref_wav else "full"


@dataclass(frozen=True)
class TtsResult:
    audio_path: Path
    mode: TtsMode
    duration_sec: float
    elapsed_sec: float
    rtf: float


async def _run_irodori(job: TtsJob) -> None:
    """Use a trusted, separately installed Irodori checkout and already cached models."""
    script = Path(os.environ.get("IRODORI_INFER_PY", ""))
    python = Path(os.environ.get("IRODORI_PYTHON", sys.executable))
    if not script.is_absolute() or script.name != "infer.py" or not script.is_file():
        raise RuntimeError("Set IRODORI_INFER_PY to the absolute path of Irodori-TTS infer.py")
    if not python.is_absolute() or not python.is_file():
        raise RuntimeError("Set IRODORI_PYTHON to the absolute path of the Irodori Python binary")
    if job.checkpoint_path is not None:
        model_arg = f"--checkpoint={check_model_reference(job.checkpoint_path)}"
    elif re.fullmatch(r"[\w-]+/[\w-][\w.-]*", job.checkpoint, re.ASCII):
        model_arg = f"--hf-checkpoint={job.checkpoint}"
    else:
        raise ValueError("Expected a local checkpoint file or a cached Hugging Face ID")

    # Use --key=value for all external text so leading dashes cannot become CLI flags.
    args = [
        str(python),
        "-E",
        str(script),
        model_arg,
        f"--text={job.text}",
        f"--style-caption={job.style_caption}",
        f"--output-wav={job.output_path.absolute()}",
    ]
    if job.ref_wav:
        args.extend([f"--ref-wav={job.ref_wav.absolute()}", "--num-steps=4"])
    else:
        args.append(f"--voice-caption={job.voice_caption}")
    if job.seconds:
        args.append(f"--seconds={job.seconds}")
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    try:
        await run_process(args, timeout=300, cwd=script.parent, env=env)
    except RuntimeError as exc:
        raise RuntimeError(
            f"Irodori {job.mode} failed. Check IRODORI_PYTHON, offline checkpoints and codec."
        ) from exc


def _wav_duration(path: Path) -> float:
    """Bounded RIFF header check. torchaudio can write float WAVs unsupported by wave."""
    if path.is_symlink() or not path.is_file() or not 44 <= path.stat().st_size <= 128 << 20:
        raise ValueError("Missing or invalid speech WAV")
    with path.open("rb") as stream:
        riff, size, kind = struct.unpack("<4sI4s", stream.read(12))
        end = size + 8
        if riff != b"RIFF" or kind != b"WAVE" or end != path.stat().st_size:
            raise ValueError("Invalid or truncated RIFF/WAVE file")
        fmt = b""
        for _ in range(64):
            if stream.tell() + 8 > end:
                break
            tag, length = struct.unpack("<4sI", stream.read(8))
            start = stream.tell()
            if start + length > end:
                break
            if tag == b"fmt " and 16 <= length <= 64:
                fmt = stream.read(length)
            if tag == b"data" and fmt and length:
                code, channels, rate, speed, block, bits = struct.unpack_from("<HHIIHH", fmt)
                if code == 0xFFFE and len(fmt) == 40:  # WAVE_FORMAT_EXTENSIBLE subtype
                    if fmt[28:] == bytes.fromhex("00001000800000aa00389b71"):
                        code = int.from_bytes(fmt[24:28], "little")
                if (
                    ((code == 1 and bits in (8, 16, 24, 32)) or (code == 3 and bits in (32, 64)))
                    and channels in (1, 2)
                    and 8000 <= rate <= 192000
                    and block == channels * (bits // 8)
                    and speed == rate * block
                    and length % block == 0
                    and length <= speed * 60
                ):
                    return length / speed
                break
            stream.seek(start + length + (length % 2))
    raise ValueError("Expected a nonempty PCM or float speech WAV of up to 60 seconds")


def _validate_text(value: str) -> None:
    if not value.strip() or len(value) > 2000 or "\x00" in value:
        raise ValueError("Expected nonempty TTS text or caption (up to 2000 characters)")


class TtsEngine:
    """Share the controller's arbiter; never call from inside an already held GPU slot."""

    def __init__(
        self,
        config: AppConfig,
        arbiter: GpuArbiter,
        *,
        refs_dir: Path = Path("data/refs"),
        runner: Callable[[TtsJob], Awaitable[None]] = _run_irodori,
        clock: Callable[[], float] = time.monotonic,
        initial_full_rtf: float = 1.0,
    ) -> None:
        if not math.isfinite(initial_full_rtf) or initial_full_rtf <= 0:
            raise ValueError("Initial full RTF must be finite and positive")
        self.config = config
        self.arbiter = arbiter
        self.refs_dir = refs_dir
        self._runner = runner
        self._clock = clock
        self._initial_full_rtf = initial_full_rtf
        self._history: dict[TtsMode, deque[float]] = {
            "full": deque(maxlen=8),
            "turbo": deque(maxlen=8),
        }

    def mean_rtf(self, mode: TtsMode) -> float | None:
        history = self._history[mode]
        return fmean(history) if history else None

    def select_mode(
        self,
        *,
        duration_sec: float,
        remaining_sec: float | None = None,
        music_est_sec: float = 0,
        llm_est_sec: float = 0,
        urgent: bool = False,
        force_full: bool = False,
    ) -> TtsMode:
        if not 0 < duration_sec <= 60:
            raise ValueError("Irodori speech must be between 0 and 60 seconds")
        margin = self.config.gpu.tts_safety_margin_sec
        for value in (remaining_sec, music_est_sec, llm_est_sec, margin):
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError("TTS timing inputs must be finite and nonnegative")
        if force_full or self.arbiter.state.mode == RadioMode.PREBAKING:
            return "full"
        if urgent or not self.config.tts.prefer_full:
            return "turbo"
        if remaining_sec is None:
            return "full"
        budget = remaining_sec - music_est_sec - llm_est_sec - margin
        rtf = self.mean_rtf("full") or self._initial_full_rtf
        return "full" if duration_sec * rtf <= budget else "turbo"

    async def _render(self, job: TtsJob) -> TtsResult:
        """Called only under the arbiter. Publish completed, validated audio atomically."""
        target = job.output_path
        target.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=target.parent, prefix=".tts-") as folder:
            temp = Path(folder) / "speech.wav"
            start = self._clock()
            await self._runner(replace(job, output_path=temp))
            elapsed = self._clock() - start
            duration = _wav_duration(temp)
            temp.replace(target)
        rtf = elapsed / duration
        self._history[job.mode].append(rtf)
        return TtsResult(target, job.mode, duration, elapsed, rtf)

    def _reference_path(self, dj: DJPersona) -> Path:
        if not re.fullmatch(r"[\w-]{1,64}", dj.dj_id):
            raise ValueError("Invalid DJ ID for TTS reference")
        path = dj.ref_wav_path or self.refs_dir / f"ref_{dj.dj_id}.wav"
        if path.resolve().parent != self.refs_dir.resolve() or path.suffix.lower() != ".wav":
            raise ValueError("DJ reference must be a WAV in the reference directory")
        return path

    async def _reference_in_slot(self, dj: DJPersona) -> Path:
        # Recheck inside the shared lock so concurrent requests generate just one reference.
        path = self._reference_path(dj)
        if dj.ref_wav_path or path.exists() or path.is_symlink():
            _wav_duration(path)
        else:
            _validate_text(dj.voice_caption)
            _validate_text(dj.default_style_caption)
            await self._render(
                TtsJob(
                    text=_REFERENCE_TEXT,
                    style_caption=dj.default_style_caption,
                    checkpoint=self.config.tts.full_checkpoint,
                    checkpoint_path=self.config.tts.full_checkpoint_path,
                    output_path=path,
                    voice_caption=dj.voice_caption,
                    seconds=10,
                )
            )
        return path

    async def ensure_reference(self, dj: DJPersona) -> Path:
        """Warm a newly registered DJ before a live deadline; never overwrite custom refs."""
        return await self.arbiter.run(GpuSlot.TTS, lambda: self._reference_in_slot(dj))

    async def synthesize(
        self,
        text: str,
        dj: DJPersona,
        output_path: Path,
        *,
        style_caption: str | None = None,
        remaining_sec: float | None = None,
        duration_sec: float | None = None,
        music_est_sec: float = 0,
        llm_est_sec: float = 0,
        urgent: bool = False,
        force_full: bool = False,
    ) -> TtsResult:
        """Duration is a scheduling estimate only. Let Irodori predict the actual speech length."""
        style = style_caption if style_caption is not None else dj.default_style_caption
        _validate_text(text)
        _validate_text(style)
        if (
            output_path.suffix.lower() != ".wav"
            or output_path.is_symlink()
            or output_path.resolve().is_relative_to(self.refs_dir.resolve())
        ):
            raise ValueError("Output must be a WAV outside the reference cache")
        spoken = re.sub(r"\[[^\]]*\]|<[^>]*>", "", text).strip()
        if not spoken:
            raise ValueError("Expected speech in addition to inline tags")
        if duration_sec is None:
            duration_sec = max(1.0, len(spoken) / 6.0)
        submitted = self._clock()

        async def generate() -> TtsResult:
            # Waiting for another generation consumes airtime, not inference time.
            remaining = remaining_sec
            if remaining is not None and remaining >= 0:
                remaining = max(0.0, remaining - (self._clock() - submitted))
            mode = self.select_mode(
                duration_sec=duration_sec,
                remaining_sec=remaining,
                music_est_sec=music_est_sec,
                llm_est_sec=llm_est_sec,
                urgent=urgent,
                force_full=force_full,
            )
            if mode == "turbo":
                ref = await self._reference_in_slot(dj)
                checkpoint = self.config.tts.turbo_checkpoint
                checkpoint_path = self.config.tts.turbo_checkpoint_path
            else:
                _validate_text(dj.voice_caption)
                ref = None
                checkpoint = self.config.tts.full_checkpoint
                checkpoint_path = self.config.tts.full_checkpoint_path
            result = await self._render(
                TtsJob(
                    text=text,
                    style_caption=style,
                    checkpoint=checkpoint,
                    checkpoint_path=checkpoint_path,
                    output_path=output_path,
                    voice_caption=dj.voice_caption if mode == "full" else None,
                    ref_wav=ref,
                )
            )
            self.arbiter.state.last_tts_mode = result.mode
            self.arbiter.state.last_tts_rtf = result.rtf
            return result

        return await self.arbiter.run(GpuSlot.TTS, generate)
