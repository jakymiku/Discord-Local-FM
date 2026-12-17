"""Opt-in local engine check. No Discord, news, MCP, or live radio queue."""

from __future__ import annotations

import os
import re
import wave
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory, mkdtemp
from time import monotonic

from discord_local_fm.config import AppConfig, check_model_reference
from discord_local_fm.core.gpu_arbiter import run_process
from discord_local_fm.core.llm_session import LLMSession, check_llm_model
from discord_local_fm.core.mixer import build_ffmpeg_args
from discord_local_fm.core.models import (
    BatchProfile,
    BatchSettings,
    DJPersona,
    LyricsMode,
    ShowSegment,
    TrackRequest,
)
from discord_local_fm.core.runtime import build_local_runtime
from discord_local_fm.engines import resolve_engines


class SmokeError(RuntimeError):
    """Only static, safe-to-print diagnostics may reach the CLI."""


def _workspace(data_dir: Path) -> Path:
    if PureWindowsPath(data_dir).drive.startswith("\\") or ".." in data_dir.parts:
        raise ValueError
    root = data_dir.absolute()
    for folder in (root, root / "cache", root / "cache" / "smoke"):
        if folder.is_symlink() or folder.is_junction():
            raise ValueError
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    return Path(mkdtemp(prefix="run-", dir=(root / "cache" / "smoke").resolve()))


def _short_japanese_line(text: str) -> str:
    # Bound the utterance without cutting an Irodori delivery tag in half.
    first = re.match(r"\s*(\[[a-z, -]+\])", text)
    leading_tag = first[1] if first else ""
    plain = re.sub(r"\[[^\]]*\]", "", text)
    for sentence in re.split(r"(?<=[。！？!?])", plain):
        line = sentence.strip()[:64]
        if re.search(r"[ぁ-んァ-ヶ一-龯]", line):
            return f"{leading_tag}{line}"
    raise SmokeError("--smoke: LLM が日本語のトークを返しませんでした。")


async def _decode(
    segment: ShowSegment, root: Path, ffmpeg: str, output: Path, expected_sec: float
) -> float:
    """Run the real player filter graph; replace only its raw PCM pipe with a bounded WAV."""
    args = build_ffmpeg_args(segment, data_dir=root, executable=ffmpeg)
    if args[-3:] != ["-f", "s16le", "pipe:1"]:
        raise ValueError
    # ACE's requested duration is a target, not a promise. Cap decoding just past
    # the acceptable upper bound so an overlong file cannot pass by truncation.
    low, high = (10, 32) if segment.kind == "track" else (expected_sec - 0.1, expected_sec + 0.1)
    await run_process(
        [*args[:-3], "-t", str(high + 1), "-n", "-f", "wav", str(output)],
        timeout=60,
    )
    with wave.open(str(output), "rb") as stream:
        if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) != (2, 2, 48000):
            raise ValueError
        count = stream.getnframes()
        duration = count / 48000
        if not count or not low <= duration <= high:
            raise ValueError
        pcm = stream.readframes(count)
        if len(pcm) != count * 4 or not any(pcm):
            raise ValueError
    return round(duration, 3)


async def run_smoke(
    config: AppConfig, djs: dict[str, DJPersona], *, data_dir: Path = Path("data")
) -> dict[str, object]:
    """Exercise one short local pipeline, returning timings and data-relative files only."""
    stage = "モデル参照（gpu.acemusic_models_dir：空でないモデルフォルダ）"
    try:
        config = config.model_copy(deep=True)
        ace, voice = config.gpu.acemusic_models_dir, config.tts.full_checkpoint_path
        if ace is None or not any(
            not p.name.startswith(".") for p in check_model_reference(ace, directory=True).iterdir()
        ):
            raise ValueError
        stage = "モデル参照（tts.full_checkpoint_path：フル版の重み）"
        if voice is None:
            raise ValueError
        check_model_reference(voice)
        external = os.getenv("DLFM_LLM_EXTERNAL_CPU") == "1"
        if not external:
            stage = "モデル参照（llm.model_path：先頭GGUFと分割ファイル）"
            if config.llm.model_path is None:
                raise ValueError
            check_llm_model(config.llm.model_path)

        stage = "エンジン確認（ACE Music・Irodori・FFmpeg・LLM、--check-engines で確認）"
        engines = resolve_engines(config)
        required = ("acemusic", "irodori_infer", "irodori_python", "ffmpeg")
        # Only ACE needs the resolved path on config. The remaining adapters
        # re-check the trusted environment, so never alter it for subsequent runs.
        engines.activate(config, required=required if external else (*required, "llm"), environ={})
        ffmpeg = engines.require("ffmpeg")

        stage = "ローカル設定（DJ・ループバックURL・data/cache/smoke）"
        root = _workspace(data_dir)
        runtime = build_local_runtime(config, djs, data_dir=root)
        dj = djs[runtime.controller.state.active_dj_id]
        request = TrackRequest(
            request_id="smoke",
            mood="深夜のラジオ、温かなピアノと柔らかなドラム",
            lyrics_mode=LyricsMode.INSTRUMENTAL,
            duration_sec=30,
        )
        batch = BatchSettings.from_profile(BatchProfile.RESPONSIVE)
        stage = "LLM（サーバー設定・モデル読み込み・台本生成）"
        session = LLMSession(config.llm, runtime.controller.gpu, client=runtime.llm)
        start = monotonic()
        plan = await session.run(
            lambda client: client.generate_batch(dj, batch, request.mood, requests=[request])
        )
        llm_elapsed = monotonic() - start
        if plan.fallback:
            raise SmokeError("--smoke: LLM の応答が不正または未取得。代替台本では続行しません。")
        talk = plan.announcements[0]
        line = _short_japanese_line(talk.text)

        # Each adapter owns and releases its GPU lease, including process teardown.
        stage = "ACE Music（既存サービスの停止・モデル一式・30秒のインスト生成）"
        start = monotonic()
        music = await runtime.music.generate(request, plan.tracks[0].music_caption_en)
        music_elapsed = monotonic() - start
        with TemporaryDirectory(dir=root) as scratch:
            stage = "FFmpeg（楽曲のデコード・10〜32秒の有音確認）"
            track = ShowSegment(kind="track", audio_path=music)
            music_sec = await _decode(track, root, ffmpeg, Path(scratch) / "music.wav", 30)

            stage = "Irodori（フル版・コーデック・音声合成）"
            voices = root / "voices"
            if voices.is_symlink() or voices.is_junction():
                raise ValueError
            # Keep generated references private to this smoke run.
            runtime.tts.refs_dir = (
                (data_dir / "refs").resolve()
                if dj.ref_wav_path is not None
                else Path(scratch) / "refs"
            )
            speech = await runtime.tts.synthesize(
                line,
                dj,
                voices / "dj.wav",
                style_caption=talk.style_caption,
                force_full=True,
            )
            if speech.mode != "full":
                raise ValueError
            stage = "FFmpeg（DJ音声の有音確認）"
            dry = ShowSegment(kind="announcement", audio_path=speech.audio_path, tts_engine="full")
            speech_sec = await _decode(
                dry, root, ffmpeg, Path(scratch) / "voice.wav", speech.duration_sec
            )
            stage = "FFmpeg（ダッキング・48kHzステレオのミックス）"
            mixed = dry.model_copy(update={"bgm_path": music})
            preview = Path(scratch) / "mix.wav"
            mix_sec = await _decode(mixed, root, ffmpeg, preview, speech.duration_sec)
            preview.rename(root / "mix.wav")

        relative = Path("cache") / "smoke" / root.name
        return {
            "ok": True,
            "llm_mode": "external_cpu" if external else "managed",
            "llm_elapsed_sec": round(llm_elapsed, 3),
            "music_elapsed_sec": round(music_elapsed, 3),
            "tts_elapsed_sec": round(speech.elapsed_sec, 3),
            "tts_mode": speech.mode,
            "tts_rtf": round(speech.rtf, 3),
            "music_duration_sec": music_sec,
            "speech_duration_sec": speech_sec,
            "mix_duration_sec": mix_sec,
            "music": (relative / music.relative_to(root)).as_posix(),
            "speech": (relative / speech.audio_path.relative_to(root)).as_posix(),
            "mix": (relative / "mix.wav").as_posix(),
        }
    except SmokeError:
        raise
    except Exception:
        # Engine errors can contain prompts, environment variables or personal paths.
        raise SmokeError(f"--smoke: {stage} に失敗しました。") from None
