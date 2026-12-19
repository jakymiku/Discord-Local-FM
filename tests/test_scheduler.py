"""Offline sequencing tests: no Discord connection or real GPU producers."""

import asyncio
import re
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from discord_local_fm.config import AppConfig
from discord_local_fm.core.catalog import record_generated
from discord_local_fm.core.controller import RadioController
from discord_local_fm.core.models import (
    BatchProfile,
    BatchSettings,
    ShowManifest,
    ShowSegment,
    TrackRequest,
)
from discord_local_fm.core.scheduler import Scheduler


@pytest.fixture
def radio() -> RadioController:
    return RadioController(AppConfig(), {})


def clip(root: Path, title: str, kind: str = "track") -> ShowSegment:
    audio = root / ("tracks" if kind == "track" else "voices") / f"{title}.wav"
    audio.parent.mkdir(exist_ok=True)
    audio.write_bytes(b"offline fixture")
    return ShowSegment(kind=kind, title=title, audio_path=audio)


async def titles(scheduler: Scheduler, count: int) -> list[str]:
    # Simulate the host finishing its prefetch before the current audio ends.
    result = []
    for _ in range(count):
        await scheduler.prefetch()
        result.append((await scheduler.next_segment()).title)
    return result


async def test_random_fallback_lru(radio, tmp_path, monkeypatch):
    paths = [clip(tmp_path, name).audio_path for name in "abc"]
    monkeypatch.setattr("discord_local_fm.core.scheduler.track_candidates", lambda root: paths)
    draw = Mock(side_effect=[0.8, 0.2, 0.5] * 4)
    monkeypatch.setattr("discord_local_fm.core.scheduler.random.random", draw)
    assert radio.set_fallback_playback(order="random") == ("random", False)
    scheduler = Scheduler(radio, data_dir=tmp_path)
    assert await titles(scheduler, 4) == ["b", "c", "a", "b"]


async def test_request_fallback_pool(radio, tmp_path):
    assert radio.set_fallback_playback(exclude_requests=True) == ("sequential", True)
    with pytest.raises(ValueError):
        radio.set_fallback_playback(order="bad", exclude_requests=False)
    for name, theme in [("a", None), ("b", "空")]:
        path = clip(tmp_path, name).audio_path
        req = TrackRequest(request_id=name, requester="listener", mood="jazz", lyrics_theme=theme)
        record_generated(tmp_path, path, req, name, "ace", is_request=not theme)
    scheduler = Scheduler(radio, data_dir=tmp_path)
    assert await titles(scheduler, 2) == ["a", "b"]
    clip(tmp_path, "c")
    assert await titles(scheduler, 2) == ["c", "c"]


async def test_prefetch_logs_safe_location_and_retries(radio, tmp_path, caplog):
    render = AsyncMock(side_effect=[RuntimeError("secret lyrics"), [clip(tmp_path, "retry")]])
    scheduler = Scheduler(radio, data_dir=tmp_path, batch_producer=render)
    await scheduler.prefetch()
    assert re.fullmatch(
        r"Radio producer unavailable: RuntimeError \(scheduler\.py:\d+\)", caplog.messages[-1]
    )
    assert "secret lyrics" not in caplog.text
    assert await titles(scheduler, 1) == ["retry"]


async def test_mood_change_keeps_priority_and_replaces_stale_batches(radio, tmp_path):
    moods = []

    async def render(settings):
        mood = radio.state.current_mood
        moods.append(mood)
        if mood == "jazz":
            radio.set_mood("rock")
        return [clip(tmp_path, mood)]

    radio.set_mood("ambient")
    scheduler = Scheduler(radio, data_dir=tmp_path, batch_producer=render)
    await scheduler.prefetch()
    priority = clip(tmp_path, "priority")
    scheduler.enqueue_library_track(priority.audio_path, priority.title)
    radio.set_mood("jazz")
    assert await titles(scheduler, 2) == ["priority", "rock"]
    assert moods == ["ambient", "jazz", "rock"]


@pytest.mark.parametrize("mood", ["", "a\nb", "bad\x7f", "a" * 401])
def test_invalid_default_mood(mood):
    with pytest.raises(ValueError):
        AppConfig(discord={"default_mood": mood})


async def test_fifo_intro_and_track_preempt_prefetched_batch(radio, tmp_path):
    batch = AsyncMock(return_value=[clip(tmp_path, "auto")])

    async def render(req, intro):
        assert req.requester in intro and (req.lyrics_theme or req.mood) in intro
        return clip(tmp_path, "DJ-" + req.request_id, "announcement"), clip(
            tmp_path, req.request_id
        )

    scheduler = Scheduler(radio, data_dir=tmp_path, batch_producer=batch, request_producer=render)
    await scheduler.prefetch()
    radio.queue_track(TrackRequest(request_id="A", requester="雪", mood="昼", lyrics_theme="桜"))
    radio.queue_track(TrackRequest(request_id="B", requester="月", mood="夜"))
    assert await titles(scheduler, 5) == ["DJ-A", "A", "DJ-B", "B", "auto"]
    assert radio.state.queued_requests == 0
    assert radio.state.current_track_title == "auto"
    batch.assert_awaited_once()


async def test_live_batch_configuration_and_news_substitution(radio, tmp_path):
    seen = []

    async def produce(settings: BatchSettings):
        n = settings.tracks_per_batch
        seen.append((n, settings.announcements_per_batch))
        songs = [clip(tmp_path, f"song{i}") for i in range(n)]
        for i in reversed(range(settings.announcements_per_batch)):
            songs.insert(i + 1, clip(tmp_path, "DJ", "announcement"))
        return songs

    news = AsyncMock(return_value=clip(tmp_path, "news", "news"))
    scheduler = Scheduler(radio, data_dir=tmp_path, batch_producer=produce, news_producer=news)
    assert await titles(scheduler, 4) == ["song0", "DJ", "song1", "DJ"]
    radio.set_batch(BatchProfile.RESPONSIVE)
    assert await titles(scheduler, 2) == ["song0", "news"]
    radio.set_batch(BatchProfile.LOW_LOAD)
    assert await titles(scheduler, 7) == ["song0", "DJ", "song1", "DJ", "song2", "news", "song3"]
    radio.set_batch(BatchProfile.CUSTOM, tracks=3, announcements=0)
    assert await titles(scheduler, 3) == ["song0", "song1", "song2"]
    assert seen == [(2, 2), (1, 1), (4, 2), (3, 0)]
    assert news.await_count == 2
    scheduler.request_news()
    assert await titles(scheduler, 1) == ["news"]


async def test_manual_news_waits_for_intro_song(radio, tmp_path):
    radio.queue_track(TrackRequest(request_id="r", mood="jazz"))
    scheduler = Scheduler(
        radio,
        data_dir=tmp_path,
        request_producer=AsyncMock(
            return_value=(clip(tmp_path, "intro", "announcement"), clip(tmp_path, "jazz"))
        ),
        news_producer=AsyncMock(return_value=clip(tmp_path, "weather", "news")),
    )
    assert await titles(scheduler, 1) == ["intro"]
    scheduler.request_news()
    assert await titles(scheduler, 2) == ["jazz", "weather"]


async def test_repeat_least_recently_played_after_failure(radio, tmp_path):
    scheduler = Scheduler(radio, data_dir=tmp_path, batch_producer=AsyncMock(side_effect=OSError))
    assert await scheduler.next_segment() is None
    for name in ("a", "b", "c"):
        clip(tmp_path, name)
    (tmp_path / "tracks" / "0.wav").touch()
    (tmp_path / "tracks" / "0.m3u").write_bytes(b"playlist")
    assert await titles(scheduler, 4) == ["a", "b", "c", "a"]
    (tmp_path / "tracks" / "b.wav").unlink()
    assert await titles(scheduler, 2) == ["c", "a"]


async def test_incomplete_request_preserved_until_safe(radio, tmp_path):
    request = radio.queue_track(TrackRequest(request_id="1", mood="jazz"))
    clip(tmp_path, "backup")
    intro = clip(tmp_path, "intro", "announcement")
    song = ShowSegment(kind="track", title="new", audio_path=Path("tracks/new.wav"))
    producer = AsyncMock(return_value=(intro, song))
    scheduler = Scheduler(radio, data_dir=tmp_path, request_producer=producer)
    assert await titles(scheduler, 1) == ["backup"]
    assert radio.request_queue == [request]
    clip(tmp_path, "new")
    assert await titles(scheduler, 2) == ["intro", "new"]
    assert not radio.request_queue


async def test_prefetch_does_not_block_or_double_submit_and_request_arriving_wins(radio, tmp_path):
    clip(tmp_path, "backup")
    started = asyncio.Event()
    release = asyncio.Event()

    async def render(settings):
        started.set()
        await release.wait()
        return [clip(tmp_path, "auto")]

    batch = AsyncMock(side_effect=render)
    req = AsyncMock(return_value=(clip(tmp_path, "intro", "announcement"), clip(tmp_path, "song")))
    scheduler = Scheduler(radio, data_dir=tmp_path, batch_producer=batch, request_producer=req)
    async with asyncio.timeout(3):
        pending = asyncio.create_task(scheduler.prefetch())
        await started.wait()
        assert await titles(scheduler, 1) == ["backup"]
        radio.queue_track(TrackRequest(request_id="1", mood="jazz"))
        release.set()
        await pending
    assert await titles(scheduler, 3) == ["intro", "song", "auto"]
    batch.assert_awaited_once()
    req.assert_awaited_once()


async def test_game_mode_uses_only_manifest_or_existing_tracks(radio, tmp_path):
    worker = AsyncMock(side_effect=AssertionError("producer in game mode"))
    scheduler = Scheduler(
        radio,
        data_dir=tmp_path,
        batch_producer=worker,
        request_producer=worker,
        news_producer=worker,
    )
    radio.queue_track(TrackRequest(request_id="1", mood="jazz"))
    scheduler.request_news()
    show = ShowManifest(
        show_id="show_20261217_1300",
        target_minutes=30,
        dj_id="dj_1",
        mood="jazz",
        segments=[
            clip(tmp_path, "DJ", "announcement"),
            clip(tmp_path, "song"),
        ],
    )
    for item in show.segments:
        item.audio_path = item.audio_path.relative_to(tmp_path)
    (tmp_path / "shows").mkdir()
    (tmp_path / "shows" / f"{show.show_id}.json").write_text(show.model_dump_json(), "utf-8")
    radio.set_gamemode(True, show.show_id)
    await scheduler.prefetch()
    assert await titles(scheduler, 4) == ["DJ", "song", "DJ", "song"]
    radio.set_gamemode(True, "show_20261217_1301")
    assert await titles(scheduler, 1) == ["song"]
    radio.set_gamemode(True)
    assert await titles(scheduler, 1) == ["song"]
    assert radio.get_status().queued_requests == 1
    worker.assert_not_called()


async def test_game_mode_during_request_does_not_consume_or_play_intro(radio, tmp_path):
    request = radio.queue_track(TrackRequest(request_id="1", mood="jazz"))

    async def switch(req, intro):
        radio.set_gamemode(True)
        return clip(tmp_path, "intro", "announcement"), clip(tmp_path, "ready")

    scheduler = Scheduler(radio, data_dir=tmp_path, request_producer=switch)
    assert await titles(scheduler, 1) == ["ready"]
    assert radio.request_queue == [request]


async def test_invalid_show_id_never_reaches_loader(radio, tmp_path):
    loader = Mock()
    scheduler = Scheduler(radio, data_dir=tmp_path, show_loader=loader)
    radio.set_gamemode(True, "../../private")
    with pytest.raises(ValueError, match="Invalid show ID"):
        await scheduler.next_segment()
    loader.assert_not_called()


async def test_lane_warm_start_never_waits_for_render_but_cold_start_can(radio, tmp_path):
    gate = asyncio.Event()

    async def delayed(settings):
        await gate.wait()
        return [clip(tmp_path, "generated")]

    batch = AsyncMock(side_effect=delayed)
    scheduler = Scheduler(radio, data_dir=tmp_path, batch_producer=batch)
    clip(tmp_path, "existing")
    async with asyncio.timeout(2):
        assert (await scheduler.next_segment()).title == "existing"
    batch.assert_not_called()
    (tmp_path / "tracks" / "existing.wav").unlink()
    gate.set()
    assert (await scheduler.next_segment()).title == "generated"
    batch.assert_awaited_once()


async def test_news_sequence_is_atomic_and_consecutive(radio, tmp_path):
    parts = [clip(tmp_path, str(i), "news") for i in range(3)]
    song = clip(tmp_path, "song")
    producer = AsyncMock(side_effect=[[*parts, song], parts])
    scheduler = Scheduler(radio, data_dir=tmp_path, news_producer=producer)
    scheduler.request_news()
    assert await titles(scheduler, 1) == ["song"]
    scheduler.request_news()
    assert await titles(scheduler, 4) == ["0", "1", "2", "song"]


async def test_save_history_through_talk(radio, tmp_path):
    first = clip(tmp_path, "first")
    second = clip(tmp_path, "second")
    talk = clip(tmp_path, "talk", "announcement")
    scheduler = Scheduler(
        radio,
        data_dir=tmp_path,
        batch_producer=AsyncMock(return_value=[first, second, talk]),
        news_producer=AsyncMock(return_value=clip(tmp_path, "news", "news")),
    )
    assert await titles(scheduler, 3) == ["first", "second", "talk"]
    assert radio.save_favorite(data_dir=tmp_path).title == "second"
    scheduler.request_news()
    assert await titles(scheduler, 1) == ["news"]
    for back, item in enumerate((second, first)):
        saved = radio.save_favorite(back=back, data_dir=tmp_path)
        assert saved.audio_path == item.audio_path
        assert saved.favorite_path == tmp_path / "favorites" / item.audio_path.name
        assert saved.favorite_path.read_bytes() == item.audio_path.read_bytes()
    radio.record_played_track(second.audio_path, "updated")
    assert radio.save_favorite(data_dir=tmp_path).title == "updated"
    assert radio.save_favorite(back=1, data_dir=tmp_path).title == "first"


def test_save_rejects_invalid_history(radio, tmp_path):
    with pytest.raises(ValueError, match="保存できる再生済みの曲がありません"):
        radio.save_favorite(data_dir=tmp_path)
    for back in (-1, 6):
        with pytest.raises(ValueError):
            radio.save_favorite(back=back, data_dir=tmp_path)
    voice = clip(tmp_path, "speech", "announcement")
    song = clip(tmp_path, "song")
    for path in (voice.audio_path, tmp_path / "tracks/../tracks/song.wav"):
        radio.record_played_track(path, "unsafe")
        with pytest.raises(ValueError):
            radio.save_favorite(data_dir=tmp_path)
    assert not (tmp_path / "favorites").exists()
    radio.record_played_track(song.audio_path, "ok")
    saved = radio.save_favorite(data_dir=tmp_path)
    saved.favorite_path.write_bytes(b"x" * saved.size_bytes)
    radio.save_favorite(data_dir=tmp_path)
    assert saved.favorite_path.read_bytes() == b"x" * saved.size_bytes


@pytest.mark.parametrize(
    ("title", "stem"),
    [("../evil", "evil"), ("a:b*c?", "abc"), ("-..*\x00", "song"), ("街" * 80, "街" * 64)],
)
def test_safe_attachment_name(radio, tmp_path, title, stem):
    radio.record_played_track(clip(tmp_path, "song").audio_path, title)
    assert radio.save_favorite(data_dir=tmp_path).filename == stem + ".wav"
