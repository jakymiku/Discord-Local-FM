"""No Irodori installation, network, model, GPU or real-time sleeps required."""

import asyncio
import json
import math
import struct
import sys
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from discord_local_fm.config import AppConfig
from discord_local_fm.core import _irodori_batch, tts_engine
from discord_local_fm.core.gpu_arbiter import GameModeError, GpuArbiter
from discord_local_fm.core.models import DJPersona, GpuSlot, RadioMode, RadioState
from discord_local_fm.core.tts_engine import (
    TtsEngine,
    TtsJob,
    normalize_tts_readings,
    split_tts_sentences,
)

TEXT = "[calm]こんばんは。[brief pause]今夜の一曲をどうぞ。"


def write_wav(path: Path, seconds: int = 10) -> None:
    with wave.open(str(path), "wb") as file:
        file.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        file.writeframes(bytes(seconds * 16000))


def test_readings_protect_annotations():
    tags = "[warm, gentle][12月20日 50%]<1月1日 2％>"
    assert normalize_tts_readings(tags + "12月20日と1月1日、7.7%増、10 ％") == (
        tags + "12月はつかと1月ついたち、7.7パーセント増、10パーセント"
    )
    assert normalize_tts_readings("20日間、2月21日") == "20日間、2月21日"


def test_proper_noun_period_requires_adjacent_continuation():
    parts = ["モーニング娘。のリーダーが発表しました。", "モー娘。が卒業します。", "次です。"]
    assert split_tts_sentences("".join(parts)) == parts
    assert split_tts_sentences("モー娘。 のちほど。") == ["モー娘。", "のちほど。"]


def test_sentences_keep_quotes_and_tags():
    assert split_tts_sentences(
        "[warm, gentle]\r\n「はい！？」「えっ？」[Pause]\n"
        "[calm, measured narration]『次です。』[soft INHALATION]続き!?"
        '（本当！）(Yes!)“OK?” "Hi!"\n最後[pause]'
    ) == [
        "[warm, gentle]「はい！？」", "「えっ？」", "[calm, measured narration]『次です。』",
        "続き!?", "（本当！）", "(Yes!)", "“OK?”", '"Hi!"', "最後",
    ]
    assert split_tts_sentences("[warm, gentle]\n[pause]\n<voice?>\n話す。\n[end]") == [
        "[warm, gentle]<voice?>話す。"
    ]
    assert split_tts_sentences("[pause]\n[bright, friendly]") == []


def test_recursive_comma_split_counts_only_speech():
    tag = "[warm, gentle]"
    a, b, c = "あ" * 50 + "、", "い" * 45 + "，", "う" * 50 + "。"
    assert split_tts_sentences(tag + a + b + c) == [tag + a, b, c]
    assert split_tts_sentences(tag + a + "い" * 29) == [tag + a + "い" * 29]
    assert split_tts_sentences("あ" * 90) == ["あ" * 90]


def test_news_wave_duration_limit(tmp_path):
    path = tmp_path / "news.wav"
    for seconds in (75, 120):
        write_wav(path, seconds)
        assert tts_engine._wav_duration(path) == seconds
    write_wav(path, 121)
    with pytest.raises(ValueError, match="120 seconds"):
        tts_engine._wav_info(path)


@pytest.mark.parametrize("variant", ["turbo", "full", "failure", "seconds", "candidates"])
async def test_batch_dispatch(tmp_path, monkeypatch, variant):
    script = tmp_path / "infer.py"
    script.write_bytes(b"# test only")
    package = tmp_path / "irodori_tts"
    package.mkdir()
    (package / "inference_runtime.py").touch()
    python = tmp_path / "python.exe"
    python.write_bytes(b"mock")
    python.chmod(0o755)
    monkeypatch.setenv("IRODORI_INFER_PY", str(script))
    monkeypatch.setenv("IRODORI_PYTHON", str(python))
    payload = tmp_path / "irodori_job.json"
    checkpoint = tmp_path / "model.safetensors"
    checkpoint.write_bytes(b"model")
    turbo = variant == "turbo"
    job = TtsJob(
        "[warm, gentle]12月20日。[pause]7.7%増！",
        style_caption="明るく", checkpoint="test/model", output_path=tmp_path / "talk.wav",
        checkpoint_path=checkpoint if turbo else None,
        ref_wav=tmp_path / "ref.wav" if turbo else None,
        voice_caption=None if turbo else "低い声",
        sentence_pause_sec=0.42,
        seconds=5 if variant == "seconds" else None,
        num_candidates=3 if variant == "candidates" else 1,
    )
    calls = []

    async def capture(args, *, timeout, cwd, env):
        calls.append(args)
        assert timeout == 300 and cwd == tmp_path and env["HF_HUB_OFFLINE"] == "1"
        if variant in ("seconds", "candidates"):
            assert args[:3] == [str(python), "-E", str(script)]
            assert f"--text={job.text}" in args and not payload.exists()
            return
        worker = Path(tts_engine.__file__).with_name("_irodori_batch.py")
        assert args == [str(python), "-E", str(worker), f"--job={payload}"]
        assert json.loads(payload.read_text(encoding="utf-8")) == {
            "irodori_dir": str(tmp_path),
            "checkpoint_path": str(checkpoint) if turbo else None,
            "hf_checkpoint": None if turbo else "test/model",
            "sentences": ["[warm, gentle]12月はつか。", "7.7パーセント増！"],
            "output_wav": str(job.output_path), "style_caption": job.style_caption,
            "ref_wav": str(job.ref_wav) if turbo else None, "voice_caption": job.voice_caption,
            "mode": job.mode, "num_steps": 4 if turbo else None, "cfg_scale_speaker": None,
            "pause_sec": 0.42, "peak_limit": 0.89125,
        }
        if variant == "failure":
            raise RuntimeError("failed")

    monkeypatch.setattr(tts_engine, "run_process", capture)
    if variant == "failure":
        with pytest.raises(RuntimeError):
            await tts_engine._run_irodori(job)
    else:
        await tts_engine._run_irodori(job)
    assert len(calls) == 1 and not payload.exists()


class FakeAudio(list):
    shape = (1, 2)

    def new_zeros(self, shape):
        assert shape[0] == 1
        return FakeAudio([0.0] * shape[1])

    def abs(self):
        return FakeAudio(map(abs, self))

    def max(self):
        return SimpleNamespace(item=lambda: max(self))

    def mul_(self, scale):
        self[:] = [x * scale for x in self]


def test_join_pcm_chunks(monkeypatch):
    def cat(parts, dim):
        assert dim == -1
        return FakeAudio(x for part in parts for x in part)

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cat=cat))
    chunks = [FakeAudio([0.5, -2]), FakeAudio([1, -0.5])]
    joined = _irodori_batch.join_pcm_chunks(chunks, 100, 0.35)
    assert joined == pytest.approx([0.89125 / 4, -0.89125] + [0] * 35 + [0.89125 / 2, -0.89125 / 4])
    assert _irodori_batch.join_pcm_chunks([FakeAudio([0.1, -0.2])], 100, 0.35) == [0.1, -0.2]


@pytest.mark.parametrize("fail", [False, True])
def test_worker_reuses_and_unloads_runtime(monkeypatch, fail):
    api = Mock()
    runtime = api.InferenceRuntime.from_key.return_value
    runtime.synthesize.return_value.sample_rate = 48000
    monkeypatch.setitem(sys.modules, "irodori_tts.inference_runtime", api)
    monkeypatch.setattr(_irodori_batch, "join_pcm_chunks", Mock())
    job = dict(checkpoint_path="model", sentences=["一。", "二。"], ref_wav="ref.wav",
               num_steps=4, output_wav="out.wav", pause_sec=0.35, peak_limit=0.89125)
    if fail:
        runtime.synthesize.side_effect = RuntimeError("failed")
        with pytest.raises(RuntimeError):
            _irodori_batch.render(job)
        api.save_wav.assert_not_called()
    else:
        _irodori_batch.render(job)
        assert runtime.synthesize.call_count == 2
        assert [c.kwargs["text"] for c in api.SamplingRequest.call_args_list] == job["sentences"]
        api.save_wav.assert_called_once()
    api.InferenceRuntime.from_key.assert_called_once()
    runtime.unload.assert_called_once()
    if fail:
        return

    api.reset_mock()
    job["clips"] = [
        {"sentences": job.pop("sentences"), "output_wav": job.pop("output_wav")},
        {"sentences": ["三。"], "output_wav": "second.wav"},
    ]
    _irodori_batch.render(job)
    assert runtime.synthesize.call_count == 3
    assert [call.args[0] for call in api.save_wav.call_args_list] == ["out.wav", "second.wav"]
    api.InferenceRuntime.from_key.assert_called_once()
    runtime.unload.assert_called_once()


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
            AppConfig(tts={"prefer_full": True}),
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


@pytest.mark.parametrize("invalid", [False, True])
async def test_many_one_worker_and_validate_before_publish(tmp_path, dj, monkeypatch, invalid):
    package = tmp_path / "irodori_tts"
    package.mkdir()
    (package / "inference_runtime.py").touch()
    paths = (tmp_path / "infer.py", tmp_path / "python.exe")
    monkeypatch.setattr(tts_engine, "_irodori_paths", lambda: paths)
    engine = TtsEngine(AppConfig(), GpuArbiter(RadioState()), refs_dir=tmp_path / "refs")
    engine.refs_dir.mkdir()
    write_wav(engine.refs_dir / "ref_dj_1.wav")
    items = [("一。二。", tmp_path / "1.wav"), ("三。", tmp_path / "2.wav")]
    for _, path in items:
        path.write_bytes(b"old")
    calls = []

    async def capture(args, **kwargs):
        assert engine.arbiter.state.active_gpu_slot == GpuSlot.TTS
        assert Path(args[2]).name == "_irodori_batch.py"
        payload = json.loads(Path(args[-1].split("=", 1)[1]).read_text(encoding="utf-8"))
        calls.append(payload)
        clips = payload["clips"]
        assert [clip["sentences"] for clip in clips] == [["一。", "二。"], ["三。"]]
        for index, clip in enumerate(clips):
            path = Path(clip["output_wav"])
            assert path != items[index][1]
            if invalid and index:
                path.write_bytes(b"bad")
            else:
                write_wav(path, index + 1)

    monkeypatch.setattr(tts_engine, "run_process", capture)
    if invalid:
        with pytest.raises(ValueError):
            await engine.synthesize_many(items, dj)
        assert all(path.read_bytes() == b"old" for _, path in items)
        assert engine.mean_rtf("turbo") is None
    else:
        results = await engine.synthesize_many(items, dj)
        assert [tts_engine._wav_duration(r.audio_path) for r in results] == [1, 2]
        assert engine.arbiter.state.last_tts_mode == "turbo"
        assert engine.arbiter.state.last_tts_rtf == engine.mean_rtf("turbo") == results[0].rtf
    assert len(calls) == 1


async def test_many_custom_runner(tmp_path, dj, monkeypatch):
    runner = FakeRunner(tmp_path)
    engine = runner.engine
    lease = Mock(wraps=engine.arbiter.run)
    monkeypatch.setattr(engine.arbiter, "run", lease)
    items = [("あ" * 380, tmp_path / "a.wav"), ("い" * 380, tmp_path / "b.wav")]
    with pytest.raises(ValueError):
        await engine.synthesize_many([items[0], ("[pause]", items[1][1])], dj)
    assert not runner.jobs
    results = await engine.synthesize_many(items, dj, remaining_sec=110)
    lease.assert_called_once()
    assert [r.mode for r in results] == ["turbo", "turbo"]
    assert [r.audio_path for r in results] == [path for _, path in items]


def test_default_tts_mode():
    engine = TtsEngine(AppConfig(), GpuArbiter(RadioState()))
    assert not engine.config.tts.prefer_full
    assert engine.select_mode(duration_sec=10) == "turbo"
    engine.arbiter.state.mode = RadioMode.PREBAKING
    assert engine.select_mode(duration_sec=10, urgent=True) == "full"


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
    basis, job = runner.jobs
    assert basis.voice_caption == dj.voice_caption and basis.ref_wav is None
    assert job.text == TEXT and job.style_caption == dj.news_style_caption
    assert job.voice_caption is None and job.ref_wav == engine.refs_dir / "ref_dj_1.wav"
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
    assert basis.mode == "full" and basis.seconds is None
    assert basis.voice_caption == dj.voice_caption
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
    assert result.mode == "full" and len(runner.jobs) == 2
    assert runner.jobs[-1].ref_wav.is_file()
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
    engine.config.tts.use_ref_for_full = False
    engine.refs_dir.mkdir()
    dj.ref_wav_path = engine.refs_dir / "own.wav"
    write_wav(dj.ref_wav_path, 5)
    original = dj.ref_wav_path.read_bytes()
    full = await engine.synthesize(TEXT, dj, tmp_path / "full.wav", remaining_sec=90)
    turbo = await engine.synthesize(TEXT, dj, tmp_path / "turbo.wav", remaining_sec=5)
    assert [job.text for job in runner.jobs] == [TEXT, TEXT]
    assert runner.jobs[0].ref_wav == runner.jobs[1].ref_wav == dj.ref_wav_path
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

    engine = TtsEngine(
        AppConfig(tts={"prefer_full": True}), GpuArbiter(RadioState()),
        refs_dir=tmp_path / "refs", runner=truncated,
    )
    engine.config.tts.use_ref_for_full = False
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
    engine.config.tts.prefer_full = True
    text = "--output-wav=extra.wav & " + TEXT
    result = await engine.synthesize(text, dj, tmp_path / "talk.wav", urgent=True)
    assert result.duration_sec == 1
    result = await engine.synthesize(text, dj, tmp_path / "full.wav")
    assert result.mode == "full"
    engine.config.tts.use_ref_for_full = False
    assert (await engine.synthesize(text, dj, tmp_path / "legacy.wav")).mode == "full"
    full, turbo, talk, legacy = calls
    assert f"--ref-wav={tmp_path / 'refs/ref_dj_1.wav'}" in talk
    assert "--cfg-scale-speaker=3" in talk
    assert not any(a.startswith(("--voice-caption", "--num-steps", "--num-candidates"))
                   for a in talk)
    assert not any(a.startswith("--cfg-scale-speaker") for a in turbo)
    assert f"--voice-caption={dj.voice_caption}" in legacy
    assert not any(a.startswith(("--ref-wav", "--cfg-scale-speaker")) for a in legacy)
    assert full[:3] == [str(python), "-E", str(script)]
    assert not any(a.startswith(("--style-caption", "--seconds", "--ref-wav")) for a in full)
    assert "--num-candidates=6" in full and f"--voice-caption={dj.voice_caption}" in full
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


@pytest.mark.parametrize("floating", [False, True])
async def test_reference_selects_clear_band_and_caches(tmp_path, dj, floating):
    expected = []

    async def candidates(job):
        assert job.mode == "full" and job.num_candidates == 3
        assert job.text.startswith("[warm, friendly]")
        assert job.style_caption is job.seconds is None
        assert not expected
        code, width, fmt = (3, 4, "f") if floating else (1, 2, "h")
        header = struct.pack("<HHIIHH", code, 1, 48000, 48000 * width, width, width * 8)
        for i, freq in enumerate((500, 11000, 20000), 1):
            samples = [math.sin(math.tau * freq * t / 48000) for t in range(4800)]
            if not floating:
                samples = [int(10000 * x) for x in samples]
            data = struct.pack(f"<4800{fmt}", *samples)
            body = b"WAVEfmt " + struct.pack("<I", 16) + header
            body += b"data" + struct.pack("<I", len(data)) + data
            wav = b"RIFF" + struct.pack("<I", len(body)) + body
            job.output_path.with_stem(f"speech_{i:03d}").write_bytes(wav)
            if freq == 11000:
                expected.append(wav)

    config = AppConfig()
    config.tts.ref_num_candidates = 3
    engine = TtsEngine(config, GpuArbiter(RadioState()), refs_dir=tmp_path, runner=candidates)
    ref = await engine.ensure_reference(dj)
    assert await engine.ensure_reference(dj) == ref == tmp_path / "ref_dj_1.wav"
    assert ref.read_bytes() == expected[0]
    assert list(tmp_path.iterdir()) == [ref]


def test_reference_prefers_clean_full_band_speech(tmp_path):
    rate = 48000
    target = tmp_path / "speech.wav"

    def candidate(index, high_hz=10000, floor_db=-80, hiss=0.0):
        path = target.with_stem(f"speech_{index:03d}")
        floor = math.sqrt(2) * 10 ** (floor_db / 20)
        samples = []
        # Four 150 ms bursts with 100 ms pauses. Set the pause tone by RMS.
        for i in range(rate // 4):
            phase = math.tau * i / rate
            if i < 7200:
                x = 0.4 * math.sin(1000 * phase) + 0.04 * math.sin(high_hz * phase)
                x += hiss * math.sin(18000 * phase)
            else:
                x = floor * math.sin(12000 * phase)
            samples.append(round(32767 * x))
        with wave.open(str(path), "wb") as file:
            file.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            file.writeframes(struct.pack(f"<{len(samples)}h", *samples) * 4)
        return path

    limited = candidate(1, high_hz=5000)
    noisy = candidate(2, floor_db=-55)
    hissing = candidate(3, hiss=0.03)
    clean = candidate(4)
    assert tts_engine._reference_quality(clean)[0] == 1
    for path in (limited, noisy, hissing):
        assert tts_engine._reference_quality(path)[0] == 0
    assert tts_engine._select_output(target, 4) == (clean, 1.0)


def test_legacy_job_with_reference_defaults_to_turbo(tmp_path):
    job = TtsJob(TEXT, "calm", "org/model", tmp_path / "out.wav", ref_wav=tmp_path / "ref.wav")
    assert job.mode == "turbo" and job.style_caption == "calm"


async def test_invalid_numbered_candidates_never_enter_cache(tmp_path, dj):
    async def broken(job):
        job.output_path.with_stem("speech_002").write_bytes(b"invalid")
        write_wav(job.output_path)

    engine = TtsEngine(AppConfig(), GpuArbiter(RadioState()), refs_dir=tmp_path, runner=broken)
    with pytest.raises(ValueError, match="invalid speech WAV"):
        await engine.ensure_reference(dj)
    assert not list(tmp_path.iterdir())
