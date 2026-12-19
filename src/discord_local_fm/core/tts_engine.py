"""Deadline-aware Irodori-TTS v5 synthesis, one foreground process per batch."""

from __future__ import annotations

import json
import math
import os
import re
import struct
import time
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from typing import Literal

from discord_local_fm.config import AppConfig, check_model_reference
from discord_local_fm.core.gpu_arbiter import GpuArbiter, run_process
from discord_local_fm.core.models import DJPersona, GpuSlot, RadioMode
from discord_local_fm.engines import resolve_engines

TtsMode = Literal["full", "turbo"]
_REFERENCE_TEXT = (
    "[warm, friendly]こんばんは。今日も聞いてくれてありがとうございます。"
    "これからのひととき、素敵な音楽と一緒にお過ごしください。"
)


_TAG = re.compile(r"\[[^\]]*\]|<[^>]*>")
_CONTINUATION = re.compile(r"[のがをにはでともやへら]|から|まで|より|って|さん|ちゃん|くん|たち")
_SPOKEN = re.compile(r'[^\s。！？!?」』）)”"、，]')
_DAY_READINGS = {
    "1": "ついたち", "2": "ふつか", "3": "みっか", "4": "よっか", "5": "いつか",
    "6": "むいか", "7": "なのか", "8": "ようか", "9": "ここのか", "10": "とおか",
    "14": "じゅうよっか", "20": "はつか", "24": "にじゅうよっか",
}


def normalize_tts_readings(text: str) -> str:
    """Expand readings only in the spoken spans between annotations."""
    parts = re.split(f"({_TAG.pattern})", text)
    for i in range(0, len(parts), 2):
        spoken = re.sub(r"(\d+(?:\.\d+)?)\s*[%％]", r"\1パーセント", parts[i])
        parts[i] = re.sub(
            r"(?<=月)([0-9]{1,2})日",
            lambda m: _DAY_READINGS.get(m[1].lstrip("0"), m[0]),
            spoken,
        )
    return "".join(parts)


def _split_long_sentence(sentence: str, max_chars: int) -> list[str]:
    # Keep original offsets while measuring only spoken characters.
    spoken = _TAG.sub("", sentence)
    if len(spoken) <= max_chars:
        return [sentence]
    cuts = []
    skipped = 0
    for token in re.finditer(_TAG.pattern + "|[、，]", sentence):
        if token[0] in "、，":
            cuts.append((token.end() - skipped, token.end()))
        else:
            skipped += len(token[0])
    for index, cut in sorted(cuts, key=lambda pair: abs(pair[0] - len(spoken) / 2)):
        if _SPOKEN.search(spoken[:index]) and _SPOKEN.search(spoken[index:]):
            left = _split_long_sentence(sentence[:cut].rstrip(), max_chars)
            right = _split_long_sentence(sentence[cut:].lstrip(), max_chars)
            return left + right
    return [sentence]


def split_tts_sentences(text: str, *, max_chars: int = 80) -> list[str]:
    """Keep annotations intact and carry standalone tags across line breaks."""
    text = re.sub(r"\[(?:soft inhalation|pause)\]", "", text, flags=re.I)
    boundaries = re.compile(_TAG.pattern + r'|[。！？!?]+[」』）)”"]*|\r?\n|\Z')
    sentences = []
    pending = ""
    start = 0
    for match in boundaries.finditer(text):
        if _TAG.fullmatch(match[0]):
            continue
        if match[0] == "。" and _CONTINUATION.match(text, match.end()):
            continue
        part = pending + text[start:match.end()].strip()
        start = match.end()
        if not _SPOKEN.search(_TAG.sub("", part)):
            pending = "".join(_TAG.findall(part))
            continue
        sentences.extend(_split_long_sentence(part, max_chars))
        pending = ""
    return sentences


@dataclass(frozen=True, init=False)
class TtsJob:
    """The runner writes one WAV or numbered candidates and releases its model."""

    text: str
    style_caption: str | None = None
    checkpoint: str
    output_path: Path
    voice_caption: str | None = None
    ref_wav: Path | None = None
    seconds: int | None = None
    checkpoint_path: Path | None = None
    mode: TtsMode = "full"
    num_candidates: int = 1
    cfg_scale_speaker: float | None = None
    sentence_pause_sec: float = 0.35

    def __init__(
        self,
        text: str,
        style_caption: str | None = None,
        checkpoint: str | None = None,
        output_path: Path | None = None,
        voice_caption: str | None = None,
        ref_wav: Path | None = None,
        seconds: int | None = None,
        checkpoint_path: Path | None = None,
        *,
        mode: TtsMode | None = None,
        num_candidates: int = 1,
        cfg_scale_speaker: float | None = None,
        sentence_pause_sec: float = 0.35,
    ) -> None:
        # Keep the original positional arguments and implicit turbo for legacy runners.
        if checkpoint is None or output_path is None:
            raise TypeError("checkpoint and output_path are required")
        if mode is None:
            mode = "turbo" if ref_wav is not None else "full"
        object.__setattr__(self, "text", text)
        object.__setattr__(self, "style_caption", style_caption)
        object.__setattr__(self, "checkpoint", checkpoint)
        object.__setattr__(self, "output_path", output_path)
        object.__setattr__(self, "voice_caption", voice_caption)
        object.__setattr__(self, "ref_wav", ref_wav)
        object.__setattr__(self, "seconds", seconds)
        object.__setattr__(self, "checkpoint_path", checkpoint_path)
        object.__setattr__(self, "mode", mode)
        object.__setattr__(self, "num_candidates", num_candidates)
        object.__setattr__(self, "cfg_scale_speaker", cfg_scale_speaker)
        object.__setattr__(self, "sentence_pause_sec", sentence_pause_sec)


@dataclass(frozen=True)
class TtsResult:
    audio_path: Path
    mode: TtsMode
    duration_sec: float
    elapsed_sec: float
    rtf: float


def _irodori_paths() -> tuple[Path, Path]:
    """Use a trusted, separately installed Irodori checkout and already cached models."""
    engines = resolve_engines(AppConfig())
    try:
        script = Path(engines.require("irodori_infer"))
        python = Path(engines.require("irodori_python"))
    except ValueError as exc:
        raise RuntimeError(
            "Verify IRODORI_INFER_PY and IRODORI_PYTHON with --check-engines"
        ) from exc
    return script, python


def _has_runtime(script: Path) -> bool:
    return (script.parent / "irodori_tts" / "inference_runtime.py").is_file()


async def _run_irodori(
    job: TtsJob, *, clips: Sequence[TtsJob] = (), paths: tuple[Path, Path] | None = None
) -> None:
    script, python = paths or _irodori_paths()
    if job.checkpoint_path is not None:
        checkpoint = str(check_model_reference(job.checkpoint_path))
        model_arg = f"--checkpoint={checkpoint}"
    elif re.fullmatch(r"[\w-]+/[\w-][\w.-]*", job.checkpoint, re.ASCII):
        checkpoint = None
        model_arg = f"--hf-checkpoint={job.checkpoint}"
    else:
        raise ValueError("Expected a local checkpoint file or a cached Hugging Face ID")

    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if clips or (job.num_candidates == 1 and job.seconds is None and _has_runtime(script)):
        outputs = []
        for clip in clips or [job]:
            sentences = split_tts_sentences(normalize_tts_readings(clip.text))
            if not sentences:
                raise ValueError("Expected spoken sentences")
            outputs.append({
                "sentences": sentences, "output_wav": str(clip.output_path.absolute())
            })
        payload = {
            "irodori_dir": str(script.parent.absolute()),
            "checkpoint_path": checkpoint,
            "hf_checkpoint": job.checkpoint if checkpoint is None else None,
            **({"clips": outputs} if clips else outputs[0]),
            "style_caption": job.style_caption,
            "ref_wav": str(job.ref_wav.absolute()) if job.ref_wav else None,
            "voice_caption": job.voice_caption if not job.ref_wav else None,
            "mode": job.mode,
            "num_steps": 4 if job.mode == "turbo" else None,
            "cfg_scale_speaker": job.cfg_scale_speaker,
            "pause_sec": job.sentence_pause_sec,
            "peak_limit": 0.89125,
        }
        path = job.output_path.absolute().parent / "irodori_job.json"
        worker = Path(__file__).with_name("_irodori_batch.py")
        args = [str(python), "-E", str(worker), f"--job={path}"]
        stream = path.open("x", encoding="utf-8")
        try:
            with stream:
                json.dump(payload, stream, ensure_ascii=False)
            await run_process(args, timeout=300 * len(outputs), cwd=script.parent, env=env)
        finally:
            path.unlink(missing_ok=True)
        return

    # Use --key=value for all external text so leading dashes cannot become CLI flags.
    args = [
        str(python),
        "-E",
        str(script),
        model_arg,
        f"--text={job.text}",
        f"--output-wav={job.output_path.absolute()}",
    ]
    if job.style_caption:
        args.append(f"--style-caption={job.style_caption}")
    if job.ref_wav:
        args.append(f"--ref-wav={job.ref_wav.absolute()}")
        if job.mode == "turbo":
            args.append("--num-steps=4")
        elif job.cfg_scale_speaker is not None:
            args.append(f"--cfg-scale-speaker={job.cfg_scale_speaker:g}")
    else:
        args.append(f"--voice-caption={job.voice_caption}")
    if job.num_candidates > 1:
        args.append(f"--num-candidates={job.num_candidates}")
    if job.seconds:
        args.append(f"--seconds={job.seconds}")
    try:
        await run_process(args, timeout=300, cwd=script.parent, env=env)
    except RuntimeError as exc:
        raise RuntimeError(
            f"Irodori {job.mode} failed. Check IRODORI_PYTHON, offline checkpoints and codec."
        ) from exc


@dataclass(frozen=True)
class _WavInfo:
    offset: int
    frames: int
    rate: int
    block: int
    width: int
    floating: bool


def _wav_info(path: Path) -> _WavInfo:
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
                    and length <= speed * 120
                ):
                    return _WavInfo(start, length // block, rate, block, bits // 8, code == 3)
                break
            stream.seek(start + length + (length % 2))
    raise ValueError("Expected a nonempty PCM or float speech WAV of up to 120 seconds")


def _wav_duration(path: Path) -> float:
    info = _wav_info(path)
    return info.frames / info.rate


def _reference_quality(path: Path) -> tuple[int, float]:
    """Rank studio passes first, then balance speech bandwidth, SNR and hiss."""
    info = _wav_info(path)
    n = min(256, info.frames)
    count = min(96, (info.frames + n - 1) // n)
    width = info.width
    channels = info.block // width
    scale = float(1 << (8 * width - 1))
    frames = []
    with path.open("rb") as stream:
        for i in range(count):
            start = i * (info.frames - n) // max(1, count - 1)
            stream.seek(info.offset + start * info.block)
            raw = stream.read(n * info.block)
            if info.floating:
                fmt = "f" if width == 4 else "d"
                samples = struct.unpack(f"<{n * channels}{fmt}", raw)
            elif width == 1:
                samples = [(x - 128) / 128.0 for x in raw]
            else:
                samples = [
                    int.from_bytes(raw[j : j + width], "little", signed=True) / scale
                    for j in range(0, len(raw), width)
                ]
            if channels == 2:
                samples = [
                    (a + b) / 2 for a, b in zip(samples[::2], samples[1::2], strict=True)
                ]
            rms = max(math.sqrt(sum(x * x for x in samples) / n), 1e-9)
            if not math.isfinite(rms):
                return 0, 0.0
            frames.append((rms, samples))

    levels = sorted(rms for rms, _ in frames)
    p10_rms = levels[round(0.1 * (count - 1))]
    p90_rms = levels[round(0.9 * (count - 1))]
    floor_db = 20.0 * math.log10(p10_rms)
    snr_db = 20.0 * math.log10(p90_rms / p10_rms)
    threshold = p90_rms * 10.0 ** (-15.0 / 20.0)
    active = [frame for frame in frames if frame[0] >= threshold] or frames

    window = [0.5 - 0.5 * math.cos(math.tau * i / n) for i in range(n)]
    bins = [
        (2 * math.cos(math.tau * k / n), k * info.rate < 16000 * n)
        for k in range(1, (n + 1) // 2)
        if 8000 * n <= k * info.rate < 24000 * n
    ]
    total = clarity = hiss = 0.0
    for _, samples in active:
        speech = [x * w for x, w in zip(samples, window, strict=True)]
        total += sum(x * x for x in speech)
        # Goertzel power per positive-frequency bin, normalized below via Parseval.
        for coeff, in_clarity_band in bins:
            a = b = 0.0
            for x in speech:
                a, b = x + coeff * a - b, a
            power = a * a + b * b - coeff * a * b
            if in_clarity_band:
                clarity += power
            else:
                hiss += power

    if not total or not math.isfinite(n * total + clarity + hiss):
        return 0, 0.0
    sp_8_16 = 2 * clarity / (n * total)
    sp_16_24 = 2 * hiss / (n * total)
    studio_ok = int(
        info.rate >= 32000
        and sp_8_16 >= 0.002
        and sp_16_24 <= 0.0005
        and snr_db >= 58.0
        and floor_db <= -72.0
    )
    clarity_term = min(sp_8_16, 0.015) / 0.015
    snr_term = max(0.0, min((snr_db - 50.0) / 16.0, 1.0))
    hiss_penalty = min(sp_16_24 / 0.0005, 5.0)
    score = 0.45 * clarity_term + 0.55 * snr_term - 0.35 * hiss_penalty
    return studio_ok, score


def _select_output(temp: Path, count: int) -> tuple[Path, float]:
    if count > 1:
        valid = []
        error = None
        for i in range(1, count + 1):
            path = temp.with_stem(f"{temp.stem}_{i:03d}")
            if not path.exists() and not path.is_symlink():
                continue
            try:
                duration = _wav_duration(path)
            except ValueError as exc:
                error = exc
                continue
            valid.append((path, duration))
        if valid:
            return max(valid, key=lambda candidate: _reference_quality(candidate[0]))
        if error:
            raise error
    return temp, _wav_duration(temp)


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
        if not math.isfinite(duration_sec) or duration_sec <= 0:
            raise ValueError("Expected a positive finite speech duration")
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
            selected, duration = _select_output(temp, job.num_candidates)
            selected.replace(target)
        rtf = elapsed / duration
        self._history[job.mode].append(rtf)
        return TtsResult(target, job.mode, duration, elapsed, rtf)

    async def _render_many(self, jobs: list[TtsJob]) -> list[TtsResult]:
        if len(jobs) == 1 or self._runner is not _run_irodori:
            return [await self._render(job) for job in jobs]
        paths = _irodori_paths()
        if not _has_runtime(paths[0]):
            return [await self._render(job) for job in jobs]

        # Stage beside each destination so every replace stays on the same volume.
        with ExitStack() as stack:
            staged = []
            for job in jobs:
                parent = job.output_path.parent
                parent.mkdir(exist_ok=True, parents=True)
                folder = stack.enter_context(TemporaryDirectory(dir=parent, prefix=".tts-"))
                staged.append(replace(job, output_path=Path(folder) / "speech.wav"))
            start = self._clock()
            await _run_irodori(staged[0], clips=staged, paths=paths)
            elapsed = self._clock() - start
            durations = [_wav_duration(job.output_path) for job in staged]
            for temp, job in zip(staged, jobs, strict=True):
                temp.output_path.replace(job.output_path)

        # Attribute shared runtime cost in proportion to each clip's airtime.
        rtf = elapsed / sum(durations)
        self._history[jobs[0].mode].append(rtf)
        return [
            TtsResult(job.output_path, job.mode, duration, duration * rtf, rtf)
            for job, duration in zip(jobs, durations, strict=True)
        ]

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
            await self._render(
                TtsJob(
                    text=_REFERENCE_TEXT,
                    mode="full",
                    style_caption=None,
                    checkpoint=self.config.tts.full_checkpoint,
                    checkpoint_path=self.config.tts.full_checkpoint_path,
                    output_path=path,
                    voice_caption=dj.voice_caption,
                    seconds=None,
                    num_candidates=self.config.tts.ref_num_candidates,
                    sentence_pause_sec=self.config.tts.sentence_pause_sec,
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
        if duration_sec is not None and not 0 < duration_sec <= 60:
            raise ValueError("Irodori speech must be between 0 and 60 seconds")
        results = await self._synthesize(
            [(text, output_path)], dj, style_caption=style_caption, remaining_sec=remaining_sec,
            duration_sec=duration_sec, music_est_sec=music_est_sec, llm_est_sec=llm_est_sec,
            urgent=urgent, force_full=force_full,
        )
        return results[0]

    async def synthesize_many(
        self, items: Sequence[tuple[str, Path]], dj: DJPersona, *,
        style_caption: str | None = None, remaining_sec: float | None = None,
        urgent: bool = False, force_full: bool = False,
    ) -> list[TtsResult]:
        return await self._synthesize(
            items, dj, style_caption=style_caption, remaining_sec=remaining_sec,
            urgent=urgent, force_full=force_full,
        )

    def _estimate_clip(self, text: str, output_path: Path) -> float:
        _validate_text(text)
        if (
            output_path.suffix.lower() != ".wav"
            or output_path.is_symlink()
            or output_path.resolve().is_relative_to(self.refs_dir.resolve())
        ):
            raise ValueError("Output must be a WAV outside the reference cache")
        spoken = _TAG.sub("", text).strip()
        if not spoken:
            raise ValueError("Expected speech in addition to inline tags")
        return max(1.0, len(spoken) / 6.0)

    async def _synthesize(
        self, items: Sequence[tuple[str, Path]], dj: DJPersona, *,
        style_caption: str | None, remaining_sec: float | None,
        urgent: bool, force_full: bool, duration_sec: float | None = None,
        music_est_sec: float = 0, llm_est_sec: float = 0,
    ) -> list[TtsResult]:
        items = tuple(items)
        if not items:
            return []
        style = style_caption if style_caption is not None else dj.default_style_caption
        _validate_text(style)
        estimate = sum(self._estimate_clip(text, path) for text, path in items)
        if len({path.resolve() for _, path in items}) != len(items):
            raise ValueError("Duplicate TTS output path")
        if duration_sec is None:
            duration_sec = estimate
        submitted = self._clock()

        async def generate() -> list[TtsResult]:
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
            tts = self.config.tts
            ref = None
            if mode == "turbo" or dj.ref_wav_path is not None or tts.use_ref_for_full:
                ref = await self._reference_in_slot(dj)
            else:
                _validate_text(dj.voice_caption)
            if mode == "turbo":
                checkpoint, checkpoint_path = tts.turbo_checkpoint, tts.turbo_checkpoint_path
            else:
                checkpoint, checkpoint_path = tts.full_checkpoint, tts.full_checkpoint_path
            jobs = [
                TtsJob(
                    text=text,
                    style_caption=style,
                    checkpoint=checkpoint,
                    checkpoint_path=checkpoint_path,
                    output_path=output_path,
                    mode=mode,
                    voice_caption=None if ref else dj.voice_caption,
                    cfg_scale_speaker=(
                        tts.full_cfg_scale_speaker if mode == "full" and ref else None
                    ),
                    ref_wav=ref,
                    sentence_pause_sec=tts.sentence_pause_sec,
                )
                for text, output_path in items
            ]
            results = await self._render_many(jobs)
            self.arbiter.state.last_tts_mode = mode
            self.arbiter.state.last_tts_rtf = results[-1].rtf
            return results

        return await self.arbiter.run(GpuSlot.TTS, generate)
