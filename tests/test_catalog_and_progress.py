import asyncio
import os
import stat
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from discord_local_fm.config import AppConfig
from discord_local_fm.core.catalog import (
    list_library_tracks,
    load_track_catalog,
    record_track_metadata,
)
from discord_local_fm.core.controller import RadioController, format_eta
from discord_local_fm.core.models import ShowSegment, TrackMetadata, TrackRequest
from discord_local_fm.core.scheduler import Scheduler
from discord_local_fm.core.station import create_station


def audio(root, name="song.mp3"):
    folder = root / "tracks"
    folder.mkdir(exist_ok=True)
    path = folder / name
    path.write_bytes(b"music")
    return path


def test_catalog(tmp_path):
    old_path = audio(tmp_path, "old.mp3")
    os.utime(old_path, (1600000000, 1600000000))
    path = audio(tmp_path)
    (path.parent / "empty.mp3").touch()
    meta = TrackMetadata(filename=path.name, title="街", mood="lofi", theme="夜風")
    record_track_metadata(tmp_path, meta)
    current, old = list_library_tracks(tmp_path)
    assert current == meta and old.title == "old" and old.mood == "（過去の生成曲）"
    catalog = path.parent / "catalog.json"
    catalog.write_bytes(b"broken")
    assert load_track_catalog(tmp_path) == {}
    with pytest.raises(ValueError):
        TrackMetadata(filename="../bad.mp3", title="x", mood="y")
    ctrl = RadioController(AppConfig(), {})
    ctrl.set_library_handler(lambda *_: pytest.fail())
    for target in [0, 4, "../song.mp3", "empty.mp3"]:
        with pytest.raises(ValueError):
            ctrl.queue_library_track(target, data_dir=tmp_path)


def test_catalog_links(tmp_path, monkeypatch):
    path = audio(tmp_path)
    try:
        (path.parent / "catalog.json").symlink_to(path)
        (path.parent / "linked.mp3").symlink_to(path)
    except OSError:
        # Windows may deny link creation. Exercise the same lstat rejection.
        original = Path.lstat
        linked = path.parent / "linked.mp3"
        if not linked.exists():
            linked.write_bytes(b"fixture")

        def link_stat(candidate):
            if candidate in (linked, path.parent / "catalog.json"):
                return SimpleNamespace(st_mode=stat.S_IFLNK)
            return original(candidate)

        monkeypatch.setattr(Path, "lstat", link_stat)
    assert load_track_catalog(tmp_path) == {}
    assert [m.filename for m in list_library_tracks(tmp_path)] == [path.name]
    with pytest.raises(ValueError):
        record_track_metadata(tmp_path, TrackMetadata(filename=path.name, title="x", mood="y"))
    assert path.read_bytes() == b"music"


async def test_library_first_even_in_game(tmp_path):
    ctrl = RadioController(AppConfig(), {})
    producer = AsyncMock()
    scheduler = Scheduler(ctrl, data_dir=tmp_path, batch_producer=producer)
    audio(tmp_path, "a.mp3")
    selected = audio(tmp_path, "z.mp3")
    ctrl.set_gamemode(True)
    scheduler.enqueue_library_track(selected, "selected")
    assert (await scheduler.next_segment()).title == "selected"
    producer.assert_not_awaited()
    record_track_metadata(tmp_path, TrackMetadata(filename="a.mp3", title="旧曲", mood="pop"))
    assert (await scheduler.next_segment()).title == "旧曲"


async def test_progress(tmp_path, monkeypatch, caplog):
    caplog.set_level("INFO")
    ctrl = RadioController(AppConfig(), {})
    ctrl.config.gpu.yue2_live = False
    ctrl.config.gpu.ace_estimated_sec_per_min = 30
    for i in range(2):
        ctrl.queue_track(
            TrackRequest(request_id=str(i), duration_sec=60, mood="lofi", lyrics_text="raw-secret")
        )

    def snapshot():
        return [(p.status, p.estimated_wait_sec) for p in ctrl.get_request_progress()]

    assert snapshot() == [("queued", 45), ("queued", 105)]
    gate = asyncio.Event()

    async def render(req, intro):
        await gate.wait()
        return (
            ShowSegment(kind="announcement", audio_path=audio(tmp_path, "intro.wav")),
            ShowSegment(kind="track", audio_path=audio(tmp_path)),
        )

    scheduler = Scheduler(ctrl, data_dir=tmp_path, request_producer=render)
    monkeypatch.setattr(scheduler, "remaining", lambda: 30)
    task = asyncio.create_task(scheduler.prefetch())
    await asyncio.sleep(0)
    assert snapshot() == [("generating", 45), ("queued", 105)]
    gate.set()
    await task
    assert snapshot() == [("ready", 45), ("queued", 105)]
    assert "作成完了" in caplog.text and "raw-secret" not in caplog.text
    path = audio(tmp_path, "repeat.mp3")
    record_track_metadata(
        tmp_path, TrackMetadata(filename=path.name, title="過去曲", mood="pop", duration_sec=90)
    )
    ctrl.queue_library_track(path.name, data_dir=tmp_path)
    assert snapshot()[0] == ("ready", 135)
    assert (await scheduler.next_segment()).title == "過去曲"
    assert (await scheduler.next_segment()).kind == "announcement"
    assert snapshot()[0] == ("ready", 30)
    await scheduler.next_segment()
    assert snapshot()[0] == ("playing", 0)
    assert [format_eta(s) for s in (None, 45, 135)] == ["まもなく", "約45秒後", "約2分15秒後"]


async def test_batch_breaks_for_request(tmp_path, monkeypatch):
    station = create_station(AppConfig(), {}, data_dir=tmp_path)
    ctrl = station.controller
    ctrl.state.batch.tracks_per_batch = 2
    monkeypatch.setattr(station, "_require_music", lambda: None)
    monkeypatch.setattr(station, "_dj", lambda: None)
    song = SimpleNamespace(title_ja="街", music_caption_en="jazz")
    plan = SimpleNamespace(tracks=[song, song], announcements=[])
    monkeypatch.setattr(type(station._session), "run", AsyncMock(return_value=plan))

    async def generate(*args, **kwargs):
        ctrl.queue_track(TrackRequest(request_id="arrival", mood="rock"))
        return audio(tmp_path)

    music = AsyncMock(side_effect=generate)
    monkeypatch.setattr(station.runtime.music, "generate", music)
    scheduler = station.scheduler
    scheduler._request_producer = AsyncMock(
        return_value=(
            ShowSegment(kind="announcement", audio_path=audio(tmp_path, "intro.wav")),
            ShowSegment(kind="track", audio_path=audio(tmp_path, "requested.mp3")),
        )
    )
    await scheduler.prefetch()
    music.assert_awaited_once()
    scheduler._request_producer.assert_awaited_once()
    assert len(scheduler._batch) == 1
    assert ctrl.get_request_progress()[0].status == "ready"
    assert load_track_catalog(tmp_path)["song.mp3"].title == "街"
