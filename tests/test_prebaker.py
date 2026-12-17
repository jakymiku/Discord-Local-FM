"""Offline show planning, real GPU gate + mocked audio, and local pack validation."""

import asyncio
import os
import wave
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from discord_local_fm.config import AppConfig
from discord_local_fm.core import prebaker
from discord_local_fm.core.controller import RadioController
from discord_local_fm.core.gpu_arbiter import GameModeError
from discord_local_fm.core.llm_client import Announcement, BatchPlan, TrackPlan
from discord_local_fm.core.models import BatchSettings, DJPersona, GpuSlot, RadioMode
from discord_local_fm.core.prebaker import (
    Prebaker,
    ShowScript,
    load_manifest,
    plan_show,
    show_planner,
)
from discord_local_fm.core.tts_engine import TtsEngine, TtsResult

DJ = DJPersona(
    dj_id="dj_1",
    name="テストDJ",
    voice_caption="静か",
    default_style_caption="静かに",
    news_style_caption="はっきり",
    persona_prompt="FM",
)
TRACK = TrackPlan(title_ja="架空の曲", music_caption_en="soft piano, instrumental")
TALK = Announcement(text="次の曲です。", style_caption="ゆっくり")


@pytest.mark.parametrize(
    ("minutes", "count"), [(30, 11), (60, 22), (120, 44), (180, 66), (720, 262)]
)
def test_music_covers_target_without_short_tail(minutes, count):
    plan = plan_show(minutes)
    assert plan.track_count == plan.talk_count == count
    assert sum(plan.durations) == minutes * 60
    assert 30 <= min(plan.durations) <= max(plan.durations) <= 165
    assert plan.talks.count(("news",)) == count // 3


def test_low_load_and_music_only():
    settings = BatchSettings(tracks_per_batch=4, announcements_per_batch=2)
    assert plan_show(10, batch=settings).talks == (
        (),
        ("announcement",),
        ("news",),
        ("announcement",),
    )
    settings.announcements_per_batch = 0
    assert plan_show(10, batch=settings, news_interval_tracks=1).talk_count == 0


@pytest.mark.parametrize("minutes", [9, 721, "60", 30.5, True])
def test_invalid_minutes(minutes):
    with pytest.raises(ValueError):
        plan_show(minutes)


def _wav(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 8000, 0, "NONE", ""))
        stream.writeframes(bytes(1600))


@pytest.fixture
def rig(tmp_path):
    config = AppConfig()
    config.tts.prefer_full = False
    config.prebake.default_minutes = 10
    controller = RadioController(config, {DJ.dj_id: DJ})
    events = []
    gpu, state = controller.gpu, controller.state

    async def plan(dj, schedule, mood):
        assert state.mode == RadioMode.PREBAKING
        assert state.active_gpu_slot == GpuSlot.LLM
        events.append("llm")
        return ShowScript(
            tracks=[TRACK] * schedule.track_count,
            announcements=[TALK] * schedule.talk_count,
        )

    async def music(req, caption):
        assert caption == TRACK.music_caption_en

        async def generate():
            assert state.active_gpu_slot == GpuSlot.MUSIC
            events.append("music")
            path = tmp_path / "tracks" / f"{req.request_id}.wav"
            _wav(path)
            return path

        return await gpu.run(GpuSlot.MUSIC, generate)

    async def speech(job):
        assert state.active_gpu_slot == GpuSlot.TTS
        assert job.mode == "full"
        events.append("ref" if job.ref_wav is None else job.style_caption)
        _wav(job.output_path)

    tts = TtsEngine(config, gpu, runner=speech, refs_dir=tmp_path / "refs")
    baker = Prebaker(config, gpu, planner=plan, music=music, tts=tts.synthesize, data_dir=tmp_path)
    return baker, events


async def test_three_passes_full_tts_and_playback_order(rig, tmp_path):
    baker, events = rig
    progress = []

    async def report(stage, done, total):
        assert not list((tmp_path / "shows").glob("*.json"))
        progress.append((stage, done, total))

    manifest = await baker.bake(DJ, "夜", progress=report)
    assert events == ["llm"] + ["music"] * 4 + [
        "ref", "ゆっくり", "ゆっくり", "はっきり", "ゆっくり"
    ]
    assert progress == [("llm", 1, 1)] + [
        (stage, i, 4) for stage in ("music", "tts") for i in range(1, 5)
    ]
    assert baker.arbiter.state.mode == RadioMode.REALTIME
    assert manifest.target_minutes == 10
    assert baker.load(manifest.show_id) == manifest
    assert [s.kind for s in manifest.segments][1::2] == [
        "announcement",
        "announcement",
        "news",
        "announcement",
    ]
    for track, talk in zip(manifest.segments[::2], manifest.segments[1::2], strict=True):
        assert track.kind == "track" and not track.audio_path.is_absolute()
        assert talk.bgm_path == track.audio_path
        assert talk.tts_engine == "full" and talk.ducking_db == -13


async def test_bounded_live_batches_run_only_in_the_llm_slot(rig):
    baker, events = rig
    batches = []

    async def generate(dj, batch, mood):
        assert baker.arbiter.state.active_gpu_slot == GpuSlot.LLM
        assert not events
        n, m = batch.tracks_per_batch, batch.announcements_per_batch
        batches.append((n, m))
        return BatchPlan(tracks=[TRACK] * n, announcements=[TALK] * m)

    baker.planner = show_planner(Mock(generate_batch=generate))
    baker.arbiter.state.batch.announcements_per_batch = 0
    show = await baker.bake(DJ, "テスト", minutes=60)
    assert batches == [(10, 0), (10, 0), (2, 0)]
    assert len(show.segments) == 22
    assert events == ["music"] * 22


async def test_invalid_script_and_wrong_voice_never_publish(rig, tmp_path):
    baker, events = rig
    baker.tts = AsyncMock(return_value=TtsResult(Path("unused.wav"), "turbo", 1, 1, 1))
    with pytest.raises(ValueError, match="full"):
        await baker.bake(DJ, "テスト")
    assert baker.tts.call_args.kwargs["force_full"] is True
    events.clear()
    baker.planner = AsyncMock(return_value=ShowScript(tracks=[TRACK], announcements=[]))
    with pytest.raises(ValueError, match="Incomplete"):
        await baker.bake(DJ, "テスト")
    assert events == []
    assert baker.arbiter.state.mode == RadioMode.REALTIME
    assert not (tmp_path / "shows").exists()


async def test_interrupt_at_pass_boundary_keeps_game_mode(rig, tmp_path):
    baker, events = rig

    def stop(*_):
        baker.arbiter.set_gamemode(True)

    with pytest.raises(GameModeError):
        await baker.bake(DJ, "夜", progress=stop)
    with pytest.raises(GameModeError):
        await baker.bake(DJ, "夜")
    assert events == ["llm"]
    assert baker.arbiter.gamemode_enabled
    assert not (tmp_path / "shows").exists()


async def test_cancellation_and_concurrent_bake(rig, tmp_path):
    baker, _ = rig
    started = asyncio.Event()

    async def waiting(*_):
        started.set()
        await asyncio.Event().wait()

    baker.planner = waiting
    task = asyncio.create_task(baker.bake(DJ, "夜"))
    await asyncio.wait_for(started.wait(), 2)
    with pytest.raises(RuntimeError, match="already"):
        await baker.bake(DJ, "朝")
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert baker.arbiter.state.mode == RadioMode.REALTIME
    assert baker.arbiter.state.active_gpu_slot == GpuSlot.IDLE
    assert not (tmp_path / "shows").exists()


async def test_atomic_no_clobber_and_publish_failure(rig, tmp_path, monkeypatch):
    baker, _ = rig
    monkeypatch.setattr(prebaker, "datetime", Mock(now=lambda: datetime(2026, 1, 2, 3, 4)))
    first = await baker.bake(DJ, "夜")
    second = await baker.bake(DJ, "朝")
    assert first.show_id == "show_20260102_0304"
    assert second.show_id.startswith(f"{first.show_id}_")
    assert baker.load(first.show_id) == first
    assert baker.load(second.show_id) == second
    publish = "rename" if os.name == "nt" else "hardlink_to"
    collisions = Mock(side_effect=FileExistsError)
    monkeypatch.setattr(Path, publish, collisions)
    with pytest.raises(FileExistsError, match="unique show ID"):
        await baker.bake(DJ, "昼")
    assert collisions.call_count == 4
    assert len(list((tmp_path / "shows").iterdir())) == 2
    monkeypatch.setattr(Path, publish, Mock(side_effect=OSError("disk error")))
    with pytest.raises(OSError, match="disk error"):
        await baker.bake(DJ, "昼")
    assert len(list((tmp_path / "shows").iterdir())) == 2


async def test_tampered_media_and_show_id_are_rejected(rig, tmp_path):
    baker, _ = rig
    show = await baker.bake(DJ, "夜")
    path = tmp_path / "shows" / f"{show.show_id}.json"
    for media in ("../local.wav", "tracks/../../x.wav", "voices/missing.wav", "//host/x.wav"):
        show.segments[1].bgm_path = Path(media)
        path.write_text(show.model_dump_json(), encoding="utf-8")
        with pytest.raises(ValueError):
            baker.load(show.show_id)
    show.segments[1].bgm_path = None
    valid_id = show.show_id
    show.show_id = "show_20260101_1300"
    path.write_text(show.model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="mismatch"):
        baker.load(valid_id)


async def test_reject_directory_symlink_before_start(rig, tmp_path):
    baker, events = rig
    try:
        (tmp_path / "shows").symlink_to(tmp_path, target_is_directory=True)
    except OSError:
        pytest.skip("No permission to create symlinks")
    with pytest.raises(ValueError, match="Linked"):
        await baker.bake(DJ, "夜")
    assert events == []


@pytest.mark.parametrize(
    "show_id", ["../show_20260101_1300", "x/y", "C:/x", "//host/x", "a" * 1000]
)
def test_show_id_is_not_a_path(show_id, tmp_path):
    with pytest.raises(ValueError):
        load_manifest(show_id, tmp_path)


async def test_fresh_game_mode_scheduler_loops_a_prebaked_pack_without_generation(rig, tmp_path):
    from discord_local_fm.core.scheduler import Scheduler

    baker, _ = rig
    manifest = await baker.bake(DJ, "夜", minutes=30)
    controller = RadioController(baker.config, {DJ.dj_id: DJ})
    producer = AsyncMock()
    scheduler = Scheduler(controller, data_dir=tmp_path, batch_producer=producer)
    controller.set_gamemode(True, manifest.show_id)
    for expected in [*manifest.segments, manifest.segments[0]]:
        item = await scheduler.next_segment()
        assert item.kind == expected.kind
        assert item.audio_path == tmp_path / expected.audio_path
        assert controller.state.active_gpu_slot == GpuSlot.IDLE
    producer.assert_not_awaited()


async def test_fallback_script_does_not_launch_hours_of_generation(rig):
    baker, events = rig
    client = Mock(
        generate_batch=AsyncMock(
            return_value=BatchPlan(tracks=[TRACK], announcements=[], fallback=True)
        )
    )
    baker.planner = show_planner(client)
    with pytest.raises(RuntimeError, match="fallback"):
        await baker.bake(DJ, "夜", minutes=720)
    client.generate_batch.assert_awaited_once()
    assert events == []


async def test_manifest_limit_and_missing_audio_after_publication(rig, tmp_path, monkeypatch):
    baker, _ = rig
    show = await baker.bake(DJ, "夜")
    with monkeypatch.context() as scope:
        scope.setattr(prebaker, "_MAX_BYTES", 10)
        with pytest.raises(ValueError, match="too large"):
            baker.load(show.show_id)
    (tmp_path / show.segments[0].audio_path).write_bytes(b"")
    with pytest.raises(ValueError):
        baker.load(show.show_id)
