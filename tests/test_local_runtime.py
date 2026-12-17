"""Ensure initial wiring shares a single GPU gate and stays offline."""

import socket

import pytest

from discord_local_fm.config import AppConfig
from discord_local_fm.core.gpu_arbiter import GameModeError
from discord_local_fm.core.models import GpuSlot


async def test_runtime_constructs_without_network_and_blocks_gpu_in_game_mode(
    tmp_path, monkeypatch
):
    from discord_local_fm.core.runtime import build_local_runtime

    def cannot_connect(*_args, **_kwargs):
        raise AssertionError("runtime initialization attempted a network connection")

    monkeypatch.setattr(socket.socket, "connect", cannot_connect)
    runtime = build_local_runtime(AppConfig(), {}, data_dir=tmp_path)
    runtime.controller.set_gamemode(True)

    async def gpu_job():
        raise AssertionError("a GPU job ran in game mode")

    with pytest.raises(GameModeError):
        await runtime.controller.gpu.run(GpuSlot.LLM, gpu_job)


async def test_prebaked_show_plays_in_game_mode_without_producers(tmp_path):
    import wave
    from types import SimpleNamespace

    from discord_local_fm.core.controller import RadioController
    from discord_local_fm.core.llm_client import Announcement, TrackPlan
    from discord_local_fm.core.models import DJPersona
    from discord_local_fm.core.prebaker import Prebaker, ShowScript
    from discord_local_fm.core.scheduler import Scheduler

    dj = DJPersona(
        dj_id="demo",
        name="試験DJ",
        voice_caption="calm",
        default_style_caption="measured",
        news_style_caption="neutral",
        persona_prompt="station host",
    )
    controller = RadioController(AppConfig(), {"demo": dj})
    seen = []

    def wav(path):
        path.parent.mkdir(exist_ok=True)
        with wave.open(str(path), "wb") as handle:
            handle.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
            handle.writeframes(bytes(320))
        return path

    async def script(_dj, plan, _mood):
        seen.append("plan")
        return ShowScript(
            tracks=[
                TrackPlan(title_ja="デモ曲", music_caption_en="soft piano")
                for _ in range(plan.track_count)
            ],
            announcements=[
                Announcement(text="次の曲です。", style_caption="測定用")
                for _ in range(plan.talk_count)
            ],
        )

    async def music(req, _caption):
        seen.append("music")
        return wav(tmp_path / "tracks" / f"{req.request_id}.wav")

    async def speech(_text, _dj, output, *, style_caption, force_full):
        assert style_caption and force_full
        seen.append("tts")
        return SimpleNamespace(audio_path=wav(output), mode="full")

    baker = Prebaker(
        controller.config,
        controller.gpu,
        planner=script,
        music=music,
        tts=speech,
        data_dir=tmp_path,
    )
    show = await baker.bake(dj, "instrumental", minutes=10)
    assert seen[0] == "plan" and seen[-1] == "tts"
    assert seen == sorted(seen, key=["plan", "music", "tts"].index)
    assert baker.load(show.show_id) == show

    async def unexpected(*_args):
        raise AssertionError("game mode invoked a producer")

    controller.set_gamemode(True, show.show_id)
    scheduler = Scheduler(controller, data_dir=tmp_path, batch_producer=unexpected)
    intro = await scheduler.next_segment()
    assert intro is not None and intro.kind == "announcement"
    track = await scheduler.next_segment()
    assert track is not None and track.kind == "track"
    assert intro.bgm_path == track.audio_path
    assert track.audio_path.is_relative_to(tmp_path / "tracks")
    assert controller.gpu.gamemode_enabled
