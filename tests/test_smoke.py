"""Exercise --smoke without a server, model weights, Discord or internet access."""

import asyncio
import json
import os
import shutil
import wave
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from discord_local_fm import smoke
from discord_local_fm.config import AppConfig
from discord_local_fm.core.gpu_arbiter import run_process
from discord_local_fm.core.llm_client import Announcement, BatchPlan, LLMClient, TrackPlan
from discord_local_fm.core.llm_session import LLMSession
from discord_local_fm.core.models import BatchProfile, DJPersona, GpuSlot, LyricsMode
from discord_local_fm.core.music_worker import MusicWorker

DJ = DJPersona(
    dj_id="demo",
    name="試験",
    voice_caption="穏やか",
    default_style_caption="静か",
    news_style_caption="明瞭",
    persona_prompt="secret-persona",
)


def _tone(path, seconds, *, silent=False):
    with wave.open(str(path), "wb") as f:
        f.setparams((2, 2, 48000, 0, "NONE", ""))
        cycle = bytes(400) if silent else b"\x00\x10" * 100 + b"\x00\xf0" * 100
        f.writeframes(cycle * int(480 * seconds))


@pytest.fixture
def rig(tmp_path, monkeypatch):
    def local(name):
        path = tmp_path / "private models" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"not a model or an executable")
        path.chmod(0o700)
        return path

    cfg = AppConfig()
    cfg.gpu.acemusic_models_dir = local("ace/demo.bin").parent
    cfg.llm.backend = "llama_server"
    cfg.llm.model_path = local("model.gguf")
    cfg.tts.full_checkpoint_path = local("full.safetensors")
    cfg.tts.prefer_full = False  # The smoke run must still exercise the full checkpoint.
    for key, name in {
        "DLFM_ACEMUSIC_BIN": "acemusic.exe",
        "DLFM_LLM_SERVER_BIN": "llama-server.exe",
        "IRODORI_INFER_PY": "infer.py",
        "IRODORI_PYTHON": "python.exe",
        "DLFM_FFMPEG_BIN": "ffmpeg.exe",
    }.items():
        monkeypatch.setenv(key, str(local(name)))
    for var in ("DLFM_LLM_EXTERNAL_CPU", "DLFM_ENGINES_DIR", "DLFM_POLYSTRATA_BRIDGE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("DISCORD_TOKEN", "secret-token")
    monkeypatch.setattr(httpx.AsyncClient, "send", lambda *_: pytest.fail("unexpected HTTP"))
    state = SimpleNamespace(
        cfg=cfg,
        dj=DJ,
        data=tmp_path / "音声 & data",
        seen=[],
        fallback=False,
        bad=None,
        seconds=30,
        text="[warm, gentle]こんにちは。これは非公開の台本です。",
    )

    async def llm_slot(self, operation):
        self.validate()
        state.gate = self.arbiter
        assert state.gate.owns_slot(GpuSlot.LLM)
        state.seen.append("llm")
        try:
            return await operation(self._client)
        finally:
            await asyncio.sleep(0)
            state.seen.append("unloaded")

    async def generate(self, dj, batch, mood, *, requests):
        assert dj == state.dj and batch.profile == BatchProfile.RESPONSIVE
        assert len(requests) == 1 and requests[0].mood == mood
        assert requests[0].lyrics_mode == LyricsMode.INSTRUMENTAL
        return BatchPlan(
            tracks=[TrackPlan(title_ja="夜", music_caption_en="private piano")],
            announcements=[Announcement(text=state.text, style_caption="やさしく")],
            fallback=state.fallback,
        )

    async def music(self, caption, duration, seed, lyrics):
        assert self.arbiter is state.gate and state.gate.owns_slot(GpuSlot.MUSIC)
        assert duration == 30 and lyrics is None and caption == "private piano, instrumental"
        state.seen.append("music")
        if state.bad == "music":
            raise RuntimeError(f"secret-token: {self.config.acemusic_models_dir}")
        if state.bad == "cancel":
            raise asyncio.CancelledError
        path = self.data_dir / "tracks" / "0001-s1.wav"
        path.parent.mkdir()
        _tone(path, 30)
        return path

    async def speak(job):
        assert state.gate.owns_slot(GpuSlot.TTS) and job.mode == "full"
        if job.ref_wav is None:
            assert job.style_caption is None and job.voice_caption == DJ.voice_caption
            state.seen.append("ref")
        else:
            assert job.text == "[warm, gentle]こんにちは。" and job.style_caption == "やさしく"
            state.ref_wav = job.ref_wav
            state.seen.append("tts")
        assert job.checkpoint_path == cfg.tts.full_checkpoint_path
        _tone(job.output_path, 0.5)

    original = smoke.build_local_runtime

    def build(*args, **kwargs):
        runtime = original(*args, **kwargs)
        runtime.tts._runner = speak
        return runtime

    async def ffmpeg(args, *, timeout):
        assert state.gate.state.active_gpu_slot == GpuSlot.IDLE
        assert args[0] == os.environ["DLFM_FFMPEG_BIN"] and timeout > 0
        dest = Path(args[-1])
        if dest.name == "mix.wav":
            assert "-filter_complex" in args and args.count("-protocol_whitelist") == 2
            state.seen.append("mix")
        duration = state.seconds if dest.name == "music.wav" else 0.5
        _tone(dest, duration, silent=state.bad == dest.name)

    monkeypatch.setattr(LLMSession, "run_in_slot", llm_slot)
    monkeypatch.setattr(LLMClient, "generate_batch", generate)
    monkeypatch.setattr(MusicWorker, "_generate", music)
    monkeypatch.setattr(smoke, "build_local_runtime", build)
    monkeypatch.setattr(smoke, "run_process", ffmpeg)
    state.run = lambda: smoke.run_smoke(cfg, {"demo": state.dj}, data_dir=state.data)
    return state


async def test_smoke_order_isolation_and_private_summary(rig):
    result = await rig.run()
    assert rig.seen == ["llm", "unloaded", "music", "ref", "tts", "mix"]
    assert result["ok"] and result["llm_mode"] == "managed"
    assert result["tts_mode"] == "full" and result["tts_rtf"] >= 0
    assert result["music_duration_sec"] == 30
    assert result["mix_duration_sec"] == result["speech_duration_sec"] == 0.5
    report = json.dumps(result, ensure_ascii=False, allow_nan=False)
    for secret in ("secret", "private", "こんにちは", "非公開", str(rig.data)):
        assert secret not in report
    files = {rig.data / result[key] for key in ("music", "speech", "mix")}
    assert all(path.is_relative_to(rig.data / "cache/smoke") for path in files)
    assert files == {p for p in rig.data.rglob("*") if p.is_file()}
    assert (await rig.run())["mix"] != result["mix"]


async def test_smoke_uses_explicit_reference_in_place_only_inside_refs(rig):
    ref = rig.data / "refs" / "custom.wav"
    ref.parent.mkdir(parents=True)
    _tone(ref, 1)
    original = ref.read_bytes()
    rig.dj = DJ.model_copy(update={"ref_wav_path": ref})
    assert (await rig.run())["ok"]
    assert rig.ref_wav == ref and "ref" not in rig.seen
    assert ref.read_bytes() == original

    outside = ref.rename(rig.data / ref.name)
    rig.dj = DJ.model_copy(update={"ref_wav_path": outside})
    with pytest.raises(smoke.SmokeError, match="Irodori"):
        await rig.run()


def test_cli_reports_actual_shorter_song_and_masks_errors(rig, tmp_path, capsys):
    from discord_local_fm.main import main

    cfg = tmp_path / "station.toml"
    cfg.write_text(
        "[gpu]\nacemusic_models_dir='private models/ace'\n"
        "[llm]\nbackend='llama_server'\nmodel_path='private models/model.gguf'\n"
        "[tts]\nfull_checkpoint_path='private models/full.safetensors'\n",
        encoding="utf-8",
    )
    djs = tmp_path / "djs.toml"
    djs.write_text(
        "[djs.demo]\n"
        + "".join(
            f"{k}='{v}'\n" for k, v in DJ.model_dump(exclude_none=True).items() if k != "dj_id"
        ),
        encoding="utf-8",
    )
    args = ["--smoke", "--data-dir", str(rig.data), "--config", str(cfg), "--djs", str(djs)]
    rig.seconds = 19.25
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["music_duration_sec"] == 19.25
    rig.bad = "music"
    assert main(args) != 0
    error = capsys.readouterr().err
    assert "ACE Music" in error and "secret-token" not in error and "private" not in error


@pytest.mark.parametrize("seconds", [1, 33])
async def test_reject_truncated_or_runaway_track(rig, seconds):
    rig.seconds = seconds
    with pytest.raises(smoke.SmokeError, match="FFmpeg"):
        await rig.run()
    assert "tts" not in rig.seen


async def test_missing_model_or_engine_stops_before_any_generation(rig, monkeypatch):
    rig.cfg.tts.full_checkpoint_path = None
    with pytest.raises(smoke.SmokeError, match="full_checkpoint_path"):
        await rig.run()
    rig.cfg.tts.full_checkpoint_path = rig.cfg.llm.model_path.parent / "full.safetensors"
    monkeypatch.delenv("DLFM_FFMPEG_BIN")
    with pytest.raises(smoke.SmokeError, match="FFmpeg"):
        await rig.run()
    assert not rig.seen and not rig.data.exists()


async def test_smoke_external_cpu_only_when_explicit(rig, monkeypatch):
    monkeypatch.delenv("DLFM_LLM_SERVER_BIN")
    rig.cfg.llm.model_path = None
    with pytest.raises(smoke.SmokeError, match="llm.model_path"):
        await rig.run()
    assert not rig.seen
    monkeypatch.setenv("DLFM_LLM_EXTERNAL_CPU", "1")
    assert (await rig.run())["llm_mode"] == "external_cpu"


@pytest.mark.parametrize("fallback", [True, False])
async def test_stop_on_llm_fallback_or_missing_japanese(rig, fallback):
    rig.fallback = fallback
    if not fallback:
        rig.text = "English only"
    with pytest.raises(smoke.SmokeError, match="LLM"):
        await rig.run()
    assert rig.seen == ["llm", "unloaded"]


@pytest.mark.parametrize("bad", ["music", "music.wav", "voice.wav", "mix.wav"])
async def test_reject_bad_engine_and_silent_audio(rig, bad):
    rig.bad = bad
    with pytest.raises(smoke.SmokeError, match="ACE Music" if bad == "music" else "FFmpeg") as err:
        await rig.run()
    assert "secret-token" not in str(err.value) and "private" not in str(err.value)
    assert not list(rig.data.rglob("mix.wav"))
    assert rig.gate.state.active_gpu_slot == GpuSlot.IDLE


async def test_cancellation_is_not_a_success_or_wrapped_error(rig):
    rig.bad = "cancel"
    with pytest.raises(asyncio.CancelledError):
        await rig.run()
    assert rig.gate.state.active_gpu_slot == GpuSlot.IDLE
    assert "tts" not in rig.seen


async def test_linked_cache_rejected_before_starting_engines(rig, tmp_path):
    rig.data.mkdir()
    try:
        (rig.data / "cache").symlink_to(tmp_path, target_is_directory=True)
    except OSError:
        pytest.skip("Cannot create test symlink")
    with pytest.raises(smoke.SmokeError, match="cache"):
        await rig.run()
    assert not rig.seen and not (tmp_path / "smoke").exists()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
async def test_smoke_real_ffmpeg_on_local_synthetic_audio(rig, monkeypatch):
    monkeypatch.setenv("DLFM_FFMPEG_BIN", str(Path(shutil.which("ffmpeg")).resolve()))
    monkeypatch.setattr(smoke, "run_process", run_process)
    result = await rig.run()
    assert result["music_duration_sec"] == 30 and result["mix_duration_sec"] == 0.5


def test_short_line_preserves_only_safe_leading_tag():
    tag = "[calm, measured narration]"
    assert smoke._short_japanese_line(tag + "Hi!今[pause]夜。次。") == tag + "今夜。"
    assert smoke._short_japanese_line("[soft-spoken]" + "音" * 80) == "[soft-spoken]" + "音" * 64
    assert smoke._short_japanese_line("[BAD=1]音楽です。") == "音楽です。"
