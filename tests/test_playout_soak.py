"""Deterministic virtual-hour radio soak; no live services or model weights."""

import asyncio
import wave
from pathlib import Path

from discord_local_fm.config import AppConfig
from discord_local_fm.core.models import DJPersona, GpuSlot, RadioMode, ShowSegment
from discord_local_fm.core.station import create_station

_SEGMENT_SECONDS = 60
_CYCLES = 12


def _tone(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, 8000, 0, "NONE", ""))
        audio.writeframes(b"\x10\x00\xf0\xff" * 80)
    return path


async def test_virtual_hour_survives_delays_game_mode_and_recovery(tmp_path):
    dj = DJPersona(
        dj_id="dj", name="DJ", persona_prompt="FM", voice_caption="clear",
        default_style_caption="calm", news_style_caption="reporting",
    )
    station = create_station(AppConfig(), {"dj": dj}, data_dir=tmp_path)
    controller, scheduler = station.controller, station.scheduler
    rendered = _tone(tmp_path / "tracks" / "ace-ready.wav")
    baseline = _tone(tmp_path / "tracks" / "baseline.wav")
    planned = ShowSegment(kind="track", audio_path=rendered, title="Fresh mix")
    current = set()
    entries = []
    releases = []
    phase = ""
    music_started = asyncio.Event()
    release_music = asyncio.Event()
    virtual_seconds = 0

    async def inside(slot, hold=False):
        assert not current
        assert controller.gpu.owns_slot(slot)
        assert controller.state.mode == RadioMode.REALTIME
        entries.append(slot)
        current.add(slot)
        try:
            if hold:
                music_started.set()
                await release_music.wait()
        finally:
            current.remove(slot)
            releases.append(slot)

    async def producer(_batch):
        await controller.gpu.run(GpuSlot.LLM, lambda: inside(GpuSlot.LLM))
        if phase == "failure":
            raise TimeoutError("simulated renderer timeout")
        await controller.gpu.run(
            GpuSlot.MUSIC, lambda: inside(GpuSlot.MUSIC, hold=phase == "delayed")
        )
        await controller.gpu.run(GpuSlot.TTS, lambda: inside(GpuSlot.TTS))
        return [planned]

    async def play(*, fresh=False):
        nonlocal virtual_seconds
        seg = await scheduler.next_segment()
        assert seg is not None
        assert seg.audio_path in {rendered, baseline}
        assert (seg.title == planned.title) is fresh
        scheduler.started(seg)
        virtual_seconds += _SEGMENT_SECONDS
        scheduler.played(seg)

    scheduler._batch_producer = producer
    scheduler._news_producer = None
    async with asyncio.timeout(10):
        for _ in range(_CYCLES):
            phase = "failure"
            await scheduler.prefetch()
            await play()  # Failed generation: rotate ready local tracks.

            phase = "delayed"
            music_started.clear()
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(scheduler.prefetch())
                await music_started.wait()
                await scheduler.prefetch()  # Competing host tick is a no-op.
                assert current == {GpuSlot.MUSIC}
                await play()  # Do not wait for the slow renderer to play a ready file.
                controller.set_gamemode(True)
            await controller.gpu.wait_idle()
            assert not current and controller.state.active_gpu_slot == GpuSlot.IDLE
            before = len(entries)
            await scheduler.prefetch()
            await play()
            await play()
            assert len(entries) == before  # No GPU activity while gaming.

            controller.set_gamemode(False)
            phase = "recovered"
            await scheduler.prefetch()
            await play(fresh=True)

    assert virtual_seconds == 3600
    assert entries == releases
    assert entries.count(GpuSlot.MUSIC) == _CYCLES * 2
    assert entries.count(GpuSlot.TTS) == _CYCLES
    assert not current and controller.state.active_gpu_slot == GpuSlot.IDLE
