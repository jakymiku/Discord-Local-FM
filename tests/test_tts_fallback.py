"""No Irodori installation, network, model, GPU or real-time sleeps required."""

import asyncio
import struct
import wave
from pathlib import Path

import pytest

from discord_local_fm.config import AppConfig
from discord_local_fm.core import tts_engine
from discord_local_fm.core.gpu_arbiter import GameModeError, GpuArbiter
from discord_local_fm.core.models import DJPersona, GpuSlot, RadioMode, RadioState
from discord_local_fm.core.tts_engine import TtsEngine, TtsJob

TEXT = "[calm]こんばんは。[brief pause]今夜の一曲をどうぞ。"


def write_wav(path: Path, seconds: int = 10) -> None:
    with wave.open(str(path), "wb") as file:
        file.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        file.writeframes(bytes(seconds * 16000))


@pytest.fixture
def dj() -> DJPersona:
    return DJPersona(
        dj_id="dj_1",
        name="テスト",
        voice_caption="低い声",
        default_style_caption="穏やかに",
        news_style_caption="はっきりと",
        persona_prompt="深夜のラジオ",
    )


class FakeRunner:
    def __init__(self, tmp_path: Path):
        self.now = 0.0
        self.full_sec = 4.0
        self.jobs: list[TtsJob] = []
        self.engine = TtsEngine(
            AppConfig(),
            GpuArbiter(RadioState()),
            refs_dir=tmp_path / "refs",
            runner=self.run,
            clock=lambda: self.now,
        )

    async def run(self, job: TtsJob) -> None:
        assert self.engine.arbiter.state.active_gpu_slot == GpuSlot.TTS
        self.jobs.append(job)
        self.now += self.full_sec if job.mode == "full" else 1
        write_wav(job.output_path)


async def test_boundary_and_actual_rtf(tmp_path: Path, dj: DJPersona) -> None:
    runner = FakeRunner(tmp_path)
    engine = runner.engine
    # Exactly 20 s remain after 30 s music, 5 s LLM and 25 s margin; initial RTF=1.
    result = await engine.synthesize(
        TEXT,
        dj,
        tmp_path / "talk.wav",
        style_caption=dj.news_style_caption,
        remaining_sec=80,
        music_est_sec=30,
        llm_est_sec=5,
        duration_sec=20,
    )
    assert result.mode == "full"
    assert result.audio_path.is_file()
    assert result.elapsed_sec == 4 and result.duration_sec == 10
    assert result.rtf == engine.arbiter.state.last_tts_rtf == 0.4
    assert engine.arbiter.state.last_tts_mode == "full"
    assert engine.mean_rtf("turbo") is None
    (job,) = runner.jobs
    assert job.text == TEXT and job.style_caption == dj.news_style_caption
    assert job.voice_caption == dj.voice_caption and job.ref_wav is None
    assert job.checkpoint == engine.config.tts.full_checkpoint
    assert job.seconds is None  # do not stretch a talk to its estimated duration
    assert engine.select_mode(duration_sec=20, remaining_sec=33) == "full"
    assert engine.select_mode(duration_sec=20, remaining_sec=32.99) == "turbo"


async def test_time_pressure_and_urgent_share_one_reference(tmp_path: Path, dj: DJPersona) -> None:
    runner = FakeRunner(tmp_path)
    engine = runner.engine
    first, second = await asyncio.gather(
        engine.synthesize(TEXT, dj, tmp_path / "a.wav", remaining_sec=0),
        engine.synthesize(TEXT, dj, tmp_path / "b.wav", remaining_sec=300, urgent=True),
    )
    assert first.mode == second.mode == "turbo"
    ref = tmp_path / "refs/ref_dj_1.wav"
    assert await engine.ensure_reference(dj) == ref and ref.is_file()
    basis, *talks = runner.jobs
    assert basis.mode == "full" and basis.seconds == 10 and basis.voice_caption == dj.voice_caption
    assert len(talks) == 2
    for talk in talks:
        assert talk.checkpoint == engine.config.tts.turbo_checkpoint
        assert talk.ref_wav == ref and talk.voice_caption is None
        assert talk.style_caption == dj.default_style_caption and talk.text == TEXT
    assert engine.mean_rtf("full") == 0.4
    assert engine.mean_rtf("turbo") == 0.1
    assert engine.arbiter.state.last_tts_mode == "turbo"
    assert engine.arbiter.state.active_gpu_slot == GpuSlot.IDLE
    dj.dj_id = "dj_2"
    assert (await engine.ensure_reference(dj)).name == "ref_dj_2.wav"
    assert len(runner.jobs) == 4


async def test_prebake_beats_urgent_and_preference(tmp_path: Path, dj: DJPersona) -> None:
    runner = FakeRunner(tmp_path)
    engine = runner.engine
    engine.config.tts.prefer_full = False
    assert engine.select_mode(duration_sec=1, remaining_sec=300) == "turbo"
    result = await engine.synthesize(
        TEXT,
        dj,
        tmp_path / "talk.wav",
        remaining_sec=0,
        urgent=True,
        force_full=True,
    )
    assert result.mode == "full" and len(runner.jobs) == 1
    assert not engine.refs_dir.exists()
    engine.arbiter.state.mode = RadioMode.PREBAKING
    assert engine.select_mode(duration_sec=20, remaining_sec=0, urgent=True) == "full"


async def test_rolling_mean_forgets_old_runs(tmp_path: Path, dj: DJPersona) -> None:
    runner = FakeRunner(tmp_path)
    for elapsed in range(1, 10):
        runner.full_sec = elapsed
        await runner.engine.synthesize(TEXT, dj, tmp_path / "talk.wav")
    assert runner.engine.mean_rtf("full") == pytest.approx(0.55)  # 2..9 s / 10 s


async def test_same_script_both_models_and_read_only_reference(
    tmp_path: Path, dj: DJPersona
) -> None:
    runner = FakeRunner(tmp_path)
    engine = runner.engine
    engine.refs_dir.mkdir()
    dj.ref_wav_path = engine.refs_dir / "own.wav"
    write_wav(dj.ref_wav_path, 5)
    original = dj.ref_wav_path.read_bytes()
    full = await engine.synthesize(TEXT, dj, tmp_path / "full.wav", remaining_sec=90)
    turbo = await engine.synthesize(TEXT, dj, tmp_path / "turbo.wav", remaining_sec=5)
    assert [job.text for job in runner.jobs] == [TEXT, TEXT]
    assert runner.jobs[1].ref_wav == dj.ref_wav_path
    assert dj.ref_wav_path.read_bytes() == original
    assert (full.elapsed_sec, full.rtf) == (4, 0.4)
    assert (turbo.elapsed_sec, turbo.rtf) == (1, 0.1)


async def test_queued_time_consumes_budget_not_inference_time(
    tmp_path: Path, dj: DJPersona
) -> None:
    runner = FakeRunner(tmp_path)
    engine = runner.engine
    await engine.ensure_reference(dj)
    started = asyncio.Event()
    release = asyncio.Event()

    async def held_slot() -> None:
        started.set()
        await release.wait()

    busy = asyncio.create_task(engine.arbiter.run(GpuSlot.MUSIC, held_slot))
    await started.wait()
    queued = asyncio.create_task(
        engine.synthesize(TEXT, dj, tmp_path / "talk.wav", remaining_sec=50, duration_sec=10)
    )
    await asyncio.sleep(0)
    runner.now += 30
    release.set()
    await busy
    result = await queued
    assert result.mode == "turbo" and result.rtf == 0.1


async def test_gamemode_cancels_reference_without_leaving_bad_cache(
    tmp_path: Path,
    dj: DJPersona,
) -> None:
    arbiter = GpuArbiter(RadioState())
    started = asyncio.Event()

    async def blocked(job: TtsJob) -> None:
        job.output_path.write_bytes(b"unfinished")
        started.set()
        await asyncio.Event().wait()

    engine = TtsEngine(AppConfig(), arbiter, refs_dir=tmp_path / "refs", runner=blocked)
    task = asyncio.create_task(engine.ensure_reference(dj))
    await started.wait()
    arbiter.set_gamemode(True)
    with pytest.raises(GameModeError):
        await task
    with pytest.raises(GameModeError):
        await engine.synthesize(TEXT, dj, tmp_path / "talk.wav")
    assert not list(engine.refs_dir.iterdir())
    assert engine.mean_rtf("full") is None
    assert arbiter.state.active_gpu_slot == GpuSlot.IDLE


async def test_invalid_wav_never_replaces_valid_file(tmp_path: Path, dj: DJPersona) -> None:
    async def truncated(job: TtsJob) -> None:
        write_wav(job.output_path)
        with job.output_path.open("r+b") as stream:
            stream.truncate(44)

    engine = TtsEngine(AppConfig(), GpuArbiter(RadioState()), runner=truncated)
    target = tmp_path / "existing.wav"
    write_wav(target, 1)
    original = target.read_bytes()
    with pytest.raises(ValueError, match="truncated"):
        await engine.synthesize(TEXT, dj, target)
    assert target.read_bytes() == original and engine.mean_rtf("full") is None
    assert engine.arbiter.state.last_tts_mode == "none"


async def test_invalid_input_never_runs_worker(tmp_path: Path, dj: DJPersona) -> None:
    runner = FakeRunner(tmp_path)
    engine = runner.engine
    for value in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            await engine.synthesize(TEXT, dj, tmp_path / "talk.wav", remaining_sec=value)
    with pytest.raises(ValueError):
        await engine.synthesize(" ", dj, tmp_path / "talk.wav")
    with pytest.raises(ValueError):
        await engine.synthesize("[pause]", dj, tmp_path / "talk.wav")
    with pytest.raises(ValueError):
        await engine.synthesize(TEXT, dj, engine.refs_dir / "ref_dj_1.wav")
    dj.ref_wav_path = tmp_path / "private.wav"
    with pytest.raises(ValueError):
        await engine.ensure_reference(dj)
    dj.ref_wav_path = None
    dj.dj_id = "../escaped"
    with pytest.raises(ValueError):
        await engine.ensure_reference(dj)
    assert not runner.jobs


async def test_no_checkout_does_not_execute_cwd_script(
    tmp_path: Path, dj: DJPersona, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("IRODORI_INFER_PY", raising=False)
    (tmp_path / "infer.py").touch()
    monkeypatch.setattr(tts_engine, "run_process", lambda *a, **kw: pytest.fail("unexpected exec"))
    engine = TtsEngine(AppConfig(), GpuArbiter(RadioState()))
    with pytest.raises(RuntimeError, match="IRODORI_INFER_PY"):
        await engine.synthesize(TEXT, dj, tmp_path / "talk.wav")
    assert not (tmp_path / "talk.wav").exists()


async def test_irodori_argv_and_float_wav(
    tmp_path: Path,
    dj: DJPersona,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []
    script = tmp_path / "Irodori TTS/infer.py"
    script.parent.mkdir()
    script.write_text("# test only", encoding="utf-8")
    python = tmp_path / "python.exe"
    python.write_bytes(b"mock executable")
    python.chmod(0o755)
    monkeypatch.setenv("IRODORI_INFER_PY", str(script))
    monkeypatch.setenv("IRODORI_PYTHON", str(python))

    async def capture(args, *, timeout, cwd, env):
        calls.append(args)
        assert timeout > 0 and cwd == script.parent
        assert env["HF_HUB_OFFLINE"] == env["TRANSFORMERS_OFFLINE"] == "1"
        output = next(a.split("=", 1)[1] for a in args if a.startswith("--output-wav="))
        fmt = struct.pack("<HHIIHH", 3, 1, 8000, 32000, 4, 32)
        data = b"WAVEfmt " + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", 32000)
        data += bytes(32000)
        Path(output).write_bytes(b"RIFF" + struct.pack("<I", len(data)) + data)

    monkeypatch.setattr(tts_engine, "run_process", capture)
    engine = TtsEngine(AppConfig(), GpuArbiter(RadioState()), refs_dir=tmp_path / "refs")
    text = "--output-wav=extra.wav & " + TEXT
    result = await engine.synthesize(text, dj, tmp_path / "talk.wav", urgent=True)
    assert result.duration_sec == 1
    full, turbo = calls
    assert full[:3] == [str(python), "-E", str(script)]
    assert "--seconds=10" in full and f"--voice-caption={dj.voice_caption}" in full
    assert "--num-steps=4" in turbo and f"--text={text}" in turbo
    assert f"--ref-wav={tmp_path / 'refs/ref_dj_1.wav'}" in turbo
    assert not any(a.startswith("--voice-caption") for a in turbo)
    assert sum(a.startswith("--output-wav=") for a in turbo) == 1


async def test_explicit_irodori_file_takes_precedence_over_hub(tmp_path, monkeypatch):
    script = tmp_path / "infer.py"
    script.write_text("# test only", encoding="utf-8")
    monkeypatch.setenv("IRODORI_INFER_PY", str(script))
    weight = tmp_path / "local full model.safetensors"
    weight.write_bytes(b"synthetic weight")
    calls = []

    async def capture(args, **_kwargs):
        calls.append(args)

    monkeypatch.setattr(tts_engine, "run_process", capture)
    from dataclasses import replace

    job = TtsJob(
        TEXT,
        "calm",
        "org/fallback",
        tmp_path / "out.wav",
        voice_caption="warm",
        checkpoint_path=weight,
    )
    await tts_engine._run_irodori(job)
    assert f"--checkpoint={weight}" in calls[0]
    assert not any(a.startswith("--hf-checkpoint") for a in calls[0])
    with pytest.raises(ValueError, match="model file"):
        await tts_engine._run_irodori(replace(job, checkpoint_path=tmp_path / "absent"))
    assert len(calls) == 1
