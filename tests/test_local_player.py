"""Local playout with a deterministic, interruptible audio device."""

import asyncio
import ctypes as ct
import os
import threading
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from discord_local_fm.config import AppConfig
from discord_local_fm.core import local_player
from discord_local_fm.core.controller import RadioController
from discord_local_fm.core.local_player import WAVEFORMATEX, WAVEHDR, LocalRadioPlayer, WinMMOutput
from discord_local_fm.core.mixer import FRAME_BYTES
from discord_local_fm.core.models import ShowSegment
from discord_local_fm.core.spectrum import Spectrum


class Sink:
    def __init__(self):
        self.frames = []
        self.ready = asyncio.Event()
        self.loop = asyncio.get_running_loop()
        self.release = threading.Event()
        self.reset = Mock(side_effect=self.release.set)
        self.close = Mock()

    def write(self, frame):
        self.frames.append(frame)
        self.loop.call_soon_threadsafe(self.ready.set)
        if not self.release.wait(4):
            raise TimeoutError


@pytest.mark.parametrize("action", ["finish", "skip", "cancel", "error"])
async def test_local_playout(action, monkeypatch, tmp_path):
    controller = RadioController(AppConfig(), {})
    controller.set_volume(100)
    controller.set_gamemode(action == "cancel")
    segment = ShowSegment(kind="track", audio_path=Path("track.wav"))
    advanced = asyncio.Event()

    async def segments():
        yield segment
        advanced.set()
        await asyncio.Event().wait()

    stream = segments()
    scheduler = Mock(data_dir=tmp_path, next_segment=stream.__anext__, prefetch=AsyncMock())
    sink = Sink()
    spectrum = Mock(wraps=Spectrum())
    cleanup = Mock()

    class Source:
        def __init__(self, item, *, data_dir, executable, on_pcm, volume):
            assert item == segment and data_dir == tmp_path and executable == "decoder"
            self.cleanup = cleanup
            self.volume = volume
            self.tap = on_pcm

        def read(self):
            if len(sink.frames) == 2:
                if action == "error":
                    raise RuntimeError("decoder error")
                return b""
            frame = bytes([round(self.volume() * 100)]) * FRAME_BYTES
            self.tap(frame)
            return frame

    monkeypatch.setattr(local_player, "PCMSource", Source)
    player = LocalRadioPlayer(
        controller, scheduler, ffmpeg="decoder", spectrum=spectrum, sink_factory=lambda: sink
    )
    task = asyncio.create_task(player.run())
    try:
        await asyncio.wait_for(sink.ready.wait(), 2)
        scheduler.started.assert_called_once_with(segment)
        assert sink.frames == [bytes([50]) * FRAME_BYTES]
        token = spectrum.feed.call_args.args[0]
        spectrum.feed.assert_called_once_with(token, sink.frames[0])
        if action == "cancel":
            await asyncio.sleep(1.05)
            scheduler.prefetch.assert_not_awaited()
        else:
            scheduler.prefetch.assert_awaited()
            if action == "skip":
                assert controller.skip_track()
                sink.reset.assert_called()
            else:
                controller.set_volume(40)
                sink.release.set()
            if action == "error":
                await asyncio.wait_for(advanced.wait(), 2)
            else:
                await asyncio.wait_for(advanced.wait(), 0.5)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    if action == "finish":
        assert sink.frames[1] == bytes([20]) * FRAME_BYTES
        scheduler.played.assert_called_once_with(segment)
    else:
        scheduler.played.assert_not_called()
    cleanup.assert_called_once()
    spectrum.end.assert_called_once_with(token)
    sink.reset.assert_called()
    sink.close.assert_called_once()
    assert controller._skip_handler is None
    assert not controller.skip_track()


@pytest.mark.skipif(os.name != "nt", reason="Windows multimedia API")
def test_winmm_silence():
    assert ct.sizeof(WAVEFORMATEX) == 18
    assert ct.sizeof(WAVEHDR) == (48 if ct.sizeof(ct.c_void_p) == 8 else 32)
    try:
        sink = WinMMOutput()
    except OSError as exc:
        if exc.errno == 6 and "waveOutOpen" in str(exc):  # MMSYSERR_NODRIVER
            pytest.skip("No wave output device")
        raise
    try:
        for _ in range(2):
            sink.write(bytes(FRAME_BYTES))
        sink.reset()
    finally:
        sink.close()
        sink.close()
