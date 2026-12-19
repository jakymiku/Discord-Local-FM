"""Drive the station with real queuing, GPU leases and files but no external services."""

import asyncio
import wave
from types import SimpleNamespace
from unittest.mock import ANY, AsyncMock, Mock

import pytest

from discord_local_fm.config import AppConfig
from discord_local_fm.core.catalog import load_track_catalog
from discord_local_fm.core.gpu_arbiter import GameModeError
from discord_local_fm.core.llm_client import Announcement, BatchPlan, LyricsPlan, TrackPlan
from discord_local_fm.core.llm_session import LLMSession
from discord_local_fm.core.models import (
    BatchProfile,
    DJPersona,
    GpuSlot,
    IntelItem,
    ListenerMail,
    LyricsMode,
    RadioMode,
    TrackRequest,
)
from discord_local_fm.core.station import create_station

DJ = DJPersona(
    dj_id="a",
    name="試験放送",
    persona_prompt="FM",
    voice_caption="clear",
    default_style_caption="calm",
    news_style_caption="reporting",
)
LYRICS = "[Verse]\n夜空を駆ける\n[Chorus]\n朝を待つ"


def wav(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 8000, 0, "NONE", ""))
        stream.writeframes(bytes(1600))
    return path


@pytest.fixture
def rig(tmp_path, monkeypatch):
    config = AppConfig()
    station = create_station(config, {"a": DJ}, data_dir=tmp_path)
    runtime, controller = station.runtime, station.controller
    assert station.scheduler.controller is controller is runtime.controller
    assert not list(tmp_path.iterdir())
    # A path fixture for production preflight, never executed: _generate is replaced.
    binary = tmp_path / "acemusic.exe"
    binary.write_bytes(b"placeholder")
    binary.chmod(0o700)
    monkeypatch.delenv("DLFM_ENGINES_DIR", raising=False)
    monkeypatch.delenv("DLFM_ACEMUSIC_BIN", raising=False)
    config.gpu.acemusic_bin = str(binary)
    events, songs, speech = [], [], []

    async def server(session, operation):
        assert session.arbiter is controller.gpu
        assert controller.state.active_gpu_slot == GpuSlot.LLM
        events.append("llm")
        return await operation(runtime.llm)

    async def batch(dj, settings, mood, **kwargs):
        return BatchPlan(
            tracks=[
                TrackPlan(title_ja=f"曲{i}", music_caption_en="piano, instrumental")
                for i in range(settings.tracks_per_batch)
            ],
            announcements=[
                Announcement(text=f"次の曲です。{i}", style_caption="friendly")
                for i in range(settings.announcements_per_batch)
            ],
        )

    async def music(caption, duration, seed, lyrics):
        assert controller.state.active_gpu_slot == GpuSlot.MUSIC
        events.append("music")
        songs.append((caption, duration, lyrics))
        return wav(tmp_path / "tracks" / f"{len(songs)}.wav")

    async def talk(job):
        assert controller.state.active_gpu_slot == GpuSlot.TTS
        if job.ref_wav is None:
            assert job.mode == "full" and job.style_caption is None
            events.append("ref")
        else:
            events.append("tts")
            speech.append(job)
        wav(job.output_path)

    monkeypatch.setattr(LLMSession, "run_in_slot", server)
    monkeypatch.setattr(runtime.music, "_generate", music)
    monkeypatch.setattr(runtime.tts, "_runner", talk)
    monkeypatch.setattr(runtime.intel, "fetch", AsyncMock(return_value=[]))
    monkeypatch.setattr(runtime.intel, "mark_read", Mock())
    monkeypatch.setattr(runtime.llm, "generate_batch", AsyncMock(side_effect=batch))
    monkeypatch.setattr(runtime.llm, "translate_caption", AsyncMock(return_value="jazz"))
    lyrics = LyricsPlan(title_ja="夜空", music_caption_en="vocal", lyrics=LYRICS)
    monkeypatch.setattr(runtime.llm, "generate_lyrics", AsyncMock(return_value=lyrics))
    return SimpleNamespace(
        station=station,
        radio=controller,
        runtime=runtime,
        queue=station.scheduler,
        events=events,
        songs=songs,
        speech=speech,
    )


@pytest.mark.parametrize(
    ("mode", "caption", "lyrics"),
    [
        (LyricsMode.INSTRUMENTAL, "jazz, instrumental", None),
        (LyricsMode.AUTO, "vocal", LYRICS),
        (LyricsMode.CUSTOM, "jazz", "カスタム歌詞\n二行目"),
    ],
)
async def test_request_lyrics_and_intro(rig, mode, caption, lyrics):
    rig.radio.queue_track(
        TrackRequest(
            request_id="req",
            requester="花子 [pause] @everyone ",
            mood="ジャズ",
            lyrics_mode=mode,
            lyrics_theme="夜空",
            duration_sec=42,
            lyrics_text=lyrics if mode == LyricsMode.CUSTOM else None,
        )
    )
    intro, song = await rig.queue.next_segment(), await rig.queue.next_segment()
    assert intro.kind == "announcement" and intro.bgm_path == song.audio_path
    assert song.kind == "track" and song.title == "夜空"
    meta = load_track_catalog(rig.station.data_dir)[song.audio_path.name]
    assert meta.is_request
    assert (meta.title, meta.theme, meta.mood) == ("夜空", "夜空", "ジャズ")
    assert (meta.lyrics_mode, meta.duration_sec, meta.engine) == (mode, 42, "ace")
    assert rig.songs == [(caption, 42, lyrics)]
    assert rig.radio.get_status().queued_requests == 0
    text = rig.speech[0].text
    assert "花子" in text and "夜空" in text and "@" not in text and "[" not in text
    llm = rig.runtime.llm
    if mode == LyricsMode.AUTO:
        llm.generate_lyrics.assert_awaited_once_with("ジャズ", "夜空")
        llm.translate_caption.assert_not_awaited()
    else:
        llm.translate_caption.assert_awaited_once_with(
            "ジャズ", instrumental=mode == LyricsMode.INSTRUMENTAL
        )
        llm.generate_lyrics.assert_not_awaited()


async def test_mood_change_stops_old_batch_after_current_song(rig, monkeypatch):
    rig.radio.set_batch(BatchProfile.CUSTOM, tracks=2, announcements=0)
    rig.radio.set_mood("ambient")
    original = rig.station._track
    moods = []

    async def track(req, *args):
        moods.append(req.mood)
        result = await original(req, *args)
        if req.mood == "ambient":
            rig.radio.set_mood("jazz")
        return result

    monkeypatch.setattr(rig.station, "_track", track)
    await rig.queue.prefetch()
    assert moods == ["ambient", "jazz", "jazz"]
    assert (await rig.queue.next_segment()).audio_path.name == "2.wav"


async def test_live_batch_then_music_only_and_mail(rig):
    rig.radio.set_batch(BatchProfile.LOW_LOAD)
    rig.radio.config.discord.default_track_duration = 95
    mail = rig.radio.send_mail(ListenerMail(sender="リスナー", message="おはよう！"))
    ready = [await rig.queue.next_segment() for _ in range(6)]
    assert [item.kind for item in ready] == [
        "track",
        "announcement",
        "track",
        "track",
        "announcement",
        "track",
    ]
    catalog = load_track_catalog(rig.station.data_dir)
    assert len(catalog) == 4 and not any(meta.is_request for meta in catalog.values())
    assert ready[1].bgm_path == ready[2].audio_path
    assert ready[4].bgm_path == ready[5].audio_path
    assert rig.events == ["llm"] + ["music"] * 4 + ["ref", "tts", "tts"]
    assert all(song[1] == 95 for song in rig.songs)
    kwargs = rig.runtime.llm.generate_batch.await_args.kwargs
    assert not rig.radio.config.intel.enabled
    assert kwargs["intel"] == [] and kwargs["now"].tzinfo is not None
    assert rig.runtime.llm.generate_batch.await_args.kwargs["mails"] == [mail]
    assert rig.radio.get_status().queued_mails == 0
    rig.radio.send_mail(mail)
    rig.radio.set_batch(BatchProfile.CUSTOM, tracks=1, announcements=0)
    await rig.queue.prefetch()
    assert rig.events[-2:] == ["llm", "music"]
    assert rig.radio.get_status().queued_mails == 1
    rig.runtime.intel.fetch.assert_not_awaited()


async def test_news_opt_in_category_speech_deadline_and_playback_ack(rig, tmp_path):
    item = IntelItem(category="tech", title="技術情報", summary="速報 [pause]", source_hash="t")
    intel = rig.runtime.intel
    intel.fetch.return_value = [item.model_copy(update={"category": "weather"}), item]
    assert not rig.radio.trigger_news("tech")
    rig.queue.request_news()
    rig.radio.set_batch(BatchProfile.RESPONSIVE)
    await rig.queue.prefetch()
    intel.fetch.assert_not_awaited()
    assert (await rig.queue.next_segment()).kind == "announcement"
    current = await rig.queue.next_segment()
    assert current.kind == "track"
    rig.radio.config.discord.default_track_duration = 30
    # Simulate playback of a different existing track as a 30s fallback.
    bed = wav(tmp_path / "tracks" / "existing.wav")
    rig.queue.started(current.model_copy(update={"audio_path": bed}))
    rig.radio.config.gpu.tts_safety_margin_sec = 31
    rig.radio.config.intel.enabled = True
    assert rig.radio.trigger_news("tech")
    await rig.queue.prefetch()
    news = await rig.queue.next_segment()
    assert news.kind == "news" and news.bgm_path == bed
    assert news.tts_engine == "turbo" and rig.speech[-1].style_caption == "reporting"
    assert "技術情報" in rig.speech[-1].text
    assert "[pause]" not in rig.speech[-1].text
    rig.queue.started(news)
    intel.mark_read.assert_not_called()
    rig.queue.played(news)
    rig.queue.played(news)
    intel.mark_read.assert_called_once_with(item)


async def test_auto_fallback_keeps_request_and_plays_existing_track(rig, tmp_path):
    rig.runtime.llm.generate_lyrics.return_value.fallback = True
    req = rig.radio.queue_track(TrackRequest(request_id="1", mood="test", lyrics_mode="auto"))
    backup = wav(tmp_path / "tracks" / "existing.wav")
    await rig.queue.prefetch()
    assert (await rig.queue.next_segment()).audio_path == backup
    assert rig.radio.request_queue == [req] and rig.events == ["llm"]


@pytest.mark.parametrize("unavailable", ["acemusic", "missing"])
async def test_missing_or_not_pinned_ace_is_playback_only(rig, tmp_path, unavailable):
    rig.radio.config.gpu.acemusic_bin = (
        "acemusic" if unavailable == "acemusic" else str(tmp_path / "missing.exe")
    )
    backup = wav(tmp_path / "tracks" / "existing.wav")
    await rig.queue.prefetch()
    rig.radio.queue_track(TrackRequest(request_id="1", mood="test"))
    await rig.queue.prefetch()
    assert (await rig.queue.next_segment()).audio_path == backup
    with pytest.raises(ValueError, match="acemusic"):
        await rig.station.prebake(10)
    assert not rig.events and len(rig.radio.request_queue) == 1


async def test_interrupt_live_and_do_not_generate_in_game_mode(rig, tmp_path):
    started = asyncio.Event()

    async def slow(*args, **kwargs):
        started.set()
        await asyncio.Event().wait()

    rig.runtime.llm.generate_batch.side_effect = slow
    backup = wav(tmp_path / "tracks" / "existing.wav")
    async with asyncio.timeout(3):
        job = asyncio.create_task(rig.queue.prefetch())
        await started.wait()
        rig.radio.set_gamemode(True)
        await job
        await rig.radio.gpu.wait_idle()
        await rig.queue.prefetch()
        assert (await rig.queue.next_segment()).audio_path == backup
        with pytest.raises(GameModeError):
            await rig.station.prebake(10)
    assert rig.events == ["llm"] and rig.radio.state.active_gpu_slot == GpuSlot.IDLE
    assert rig.radio.state.mode == RadioMode.GAMEMODE


async def test_prebake_single_lease_then_game_pack(rig):
    rig.radio.config.discord.default_track_duration = 300
    rig.radio.config.prebake.default_minutes = 10
    rig.radio.config.tts.prefer_full = False
    rig.radio.add_dj(DJ.model_copy(update={"dj_id": "b"}))
    async with asyncio.timeout(3):
        show = await rig.station.prebake(mood="trance", dj_id="b")
    catalog = load_track_catalog(rig.station.data_dir)
    assert {m.title for m in catalog.values()} == {"曲0", "曲1"}
    assert all(m.mood == "trance" and m.duration_sec == 300 for m in catalog.values())
    assert show.target_minutes == 10 and show.dj_id == "b" and show.mood == "trance"
    assert all(job.mode == "full" for job in rig.speech)
    assert rig.radio.state.mode == RadioMode.REALTIME and rig.radio.state.active_dj_id == "a"
    rig.radio.set_gamemode(True, show.show_id)
    await rig.queue.prefetch()
    assert (await rig.queue.next_segment()).tts_engine == "full"
    assert (await rig.queue.next_segment()).title == "曲0"
    assert rig.events == ["llm", "music", "music", "ref", "tts", "tts"]
    rig.runtime.intel.fetch.assert_not_awaited()


async def test_live_speech_rejects_linked_directory(rig, tmp_path):
    target = tmp_path / "other"
    target.mkdir()
    try:
        (tmp_path / "voices").symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("Directory links are unavailable")
    rig.radio.queue_track(TrackRequest(request_id="1", mood="test"))
    assert await rig.queue.next_segment() is None
    assert not list(target.iterdir()) and len(rig.radio.request_queue) == 1


@pytest.mark.parametrize(
    ("enabled", "live", "runway", "expected"),
    [
        (False, True, 100, False),
        (True, False, 100, False),
        (True, True, None, False),
        (True, True, 20, False),
        (True, True, 90, True),
    ],
)
async def test_yue2_live_uses_only_buffer_with_opt_in(
    rig, monkeypatch, enabled, live, runway, expected
):
    gpu = rig.radio.config.gpu
    gpu.yue2_enabled, gpu.yue2_live = enabled, live
    gpu.yue2_policy = "always"
    monkeypatch.setattr(rig.queue, "remaining", lambda: runway)
    generate = AsyncMock(return_value=wav(rig.station.data_dir / "tracks" / "next.wav"))
    monkeypatch.setattr(rig.runtime.music, "generate", generate)
    await rig.station._track(TrackRequest(request_id="test", mood="jazz"), "jazz", "Next")
    opts = generate.await_args.kwargs
    assert opts.get("use_yue2", False) is expected
    assert ("yue2_deadline" in opts) is expected


@pytest.mark.parametrize(("prebake", "expected"), [(False, False), (True, True)])
async def test_yue2_prebake_opt_in_independent_of_live(rig, monkeypatch, prebake, expected):
    gpu = rig.radio.config.gpu
    gpu.yue2_enabled, gpu.yue2_prebake = True, prebake
    gpu.yue2_policy = "always"
    generate = AsyncMock()
    monkeypatch.setattr(rig.runtime.music, "generate", generate)
    await rig.station._prebake_music(TrackRequest(request_id="test", mood="jazz"), "jazz")
    assert generate.await_args.kwargs.get("use_yue2", False) is expected


@pytest.mark.parametrize("prebake", [False, True])
@pytest.mark.parametrize(
    ("policy", "expected"),
    [
        ("alternate", [False, True, True, True, False, True]),
        ("vocals_only", [False, True, False, True, False, False]),
        ("always", [True] * 6),
    ],
)
async def test_yue2_selection_with_interleaved_vocals(rig, monkeypatch, prebake, policy, expected):
    gpu = rig.radio.config.gpu
    gpu.yue2_enabled = gpu.yue2_live = gpu.yue2_prebake = True
    assert gpu.yue2_policy == "alternate"
    gpu.yue2_policy = policy
    monkeypatch.setattr(rig.queue, "remaining", lambda: 90.0)
    generate = AsyncMock(return_value=wav(rig.station.data_dir / "tracks" / "next.wav"))
    monkeypatch.setattr(rig.runtime.music, "generate", generate)
    song = TrackRequest(request_id="song", mood="jazz")
    auto = TrackRequest(request_id="auto", mood="jazz", lyrics_mode=LyricsMode.AUTO)
    custom = TrackRequest(
        request_id="custom", mood="jazz", lyrics_mode=LyricsMode.CUSTOM, lyrics_text=LYRICS
    )
    for req, use in zip((song, auto, song, custom, song, song), expected, strict=True):
        if prebake:
            await rig.station._prebake_music(req, "jazz")
        else:
            await rig.station._track(req, "jazz", "Next")
        options = {"use_yue2": True} if use else {}
        if use and not prebake:
            options["yue2_deadline"] = ANY
        generate.assert_awaited_with(req, "jazz", lyrics=None, **options)


@pytest.mark.parametrize("mode", [LyricsMode.AUTO, LyricsMode.CUSTOM])
async def test_yue2_idle_vocals_and_short_buffer_preserve_next_turn(rig, monkeypatch, mode):
    gpu = rig.radio.config.gpu
    gpu.yue2_enabled = gpu.yue2_live = True
    song = TrackRequest(request_id="song", mood="jazz")
    vocal = TrackRequest(
        request_id="voice",
        mood="jazz",
        lyrics_mode=mode,
        lyrics_text=LYRICS if mode == LyricsMode.CUSTOM else None,
    )
    generate = AsyncMock(return_value=wav(rig.station.data_dir / "tracks" / "next.wav"))
    monkeypatch.setattr(rig.runtime.music, "generate", generate)
    choose = rig.station._choose_yue2
    assert not choose(song, prebake=False, remaining=90)[0]
    await rig.station._track(vocal, "jazz", "Next")
    generate.assert_awaited_once_with(vocal, "jazz", lyrics=None, use_yue2=True)
    assert choose(vocal, prebake=False, remaining=10) == (False, None)
    assert choose(song, prebake=False, remaining=gpu.yue2_live_reserve_sec) == (False, None)
    assert choose(song, prebake=False, remaining=90)[0]


async def test_fm_bulletin_uses_llm_runway_and_only_acks_on_air_items(rig, monkeypatch):
    rig.radio.config.intel.bulletin_mode = "short"
    items = [
        IntelItem(category="game", title="新作ゲーム発表", summary="", source_hash="a"),
        IntelItem(
            category="weather",
            title="東京都",
            summary="今夜は雨。",
            source_url="https://www.jma.go.jp/bosai/forecast/data/overview_forecast/130000.json",
            source_hash="b",
        ),
        IntelItem(
            category="rail",
            title="東北新幹線は運転見合わせ",
            summary="",
            source_url="https://traininfo.jreast.co.jp/train_info/shinkansen.aspx",
            source_hash="c",
        ),
    ]
    rig.radio.config.intel.enabled = True
    rig.runtime.intel.fetch.return_value = items
    monkeypatch.setattr(rig.queue, "remaining", lambda: 100.0)
    from discord_local_fm.core.bulletin import render_bulletin

    plan = AsyncMock(side_effect=lambda dj, candidates: render_bulletin(candidates))
    monkeypatch.setattr(rig.runtime.llm, "plan_bulletin", plan)
    news = await rig.station._news()
    assert news is not None
    plan.assert_awaited_once()
    assert "新作ゲーム" in rig.speech[-1].text and "今夜" in rig.speech[-1].text
    assert len(rig.speech[-1].text) <= 150
    rig.queue.started(news)
    assert {"a", "b"} <= rig.queue.on_air_hashes
    rig.runtime.intel.mark_read.assert_not_called()
    rig.queue.played(news)
    first = rig.runtime.intel.mark_read.call_count
    rig.queue.played(news)
    assert rig.runtime.intel.mark_read.call_count == first
    assert first >= 2


async def test_no_news_sources_means_no_bulletin(rig):
    rig.radio.config.intel.enabled = True
    assert await rig.station._news() is None
    assert not rig.speech


async def test_stale_traffic_does_not_replace_ready_intro(rig, tmp_path):
    from datetime import datetime, timedelta

    from discord_local_fm.core.models import ShowSegment

    stale = IntelItem(
        category="rail",
        title="新幹線が運休",
        summary="",
        source_hash="old",
        fetched_at=datetime.now() - timedelta(minutes=16),
    )
    old = ShowSegment(kind="news", audio_path=wav(tmp_path / "voices" / "old.wav"))
    intro = ShowSegment(kind="announcement", audio_path=wav(tmp_path / "voices" / "intro.wav"))
    rig.queue.remember(old.audio_path, 1, (stale,))
    rig.queue._priority.append(old)
    rig.queue._batch.append(intro)
    assert (await rig.queue.next_segment()).audio_path == intro.audio_path
    rig.runtime.intel.mark_read.assert_not_called()


@pytest.mark.parametrize("remaining, cities, articles", [(30, 2, 2), (3, 0, 6), (3, 1, 0)])
async def test_live_corner_limits_and_budget(rig, monkeypatch, remaining, cities, articles):
    from discord_local_fm.core.bulletin import Bulletin

    rig.radio.set_intel_enabled(True)
    rig.radio.set_intel_corner(weather_count=cities, news_count=articles, target_parts=2)
    weather = [
        IntelItem(
            category="weather", title=city, summary="今日は晴れ。",
            source_url="https://www.jma.go.jp/forecast", source_hash=city,
        )
        for city in ("東京", "大阪", "名古屋")
    ]
    news = [
        IntelItem(category="tech", title=f"新技術の発表{i}", summary="", source_hash=str(i))
        for i in range(7)
    ]
    rig.runtime.intel.fetch.return_value = weather + news
    expected = tuple(weather[:cities] + news[:articles])
    enrich = AsyncMock(side_effect=list)
    monkeypatch.setattr(rig.runtime.intel, "fetch_article_bodies", enrich)
    parts = ("天気とニュースをお伝えします。" * 5,) * 2
    generate = AsyncMock(return_value=Bulletin(" ".join(parts), expected, parts))
    monkeypatch.setattr(rig.runtime.llm, "generate_news_corner", generate)
    monkeypatch.setattr(rig.queue, "remaining", lambda: remaining)
    timeout = Mock(wraps=asyncio.timeout)
    monkeypatch.setattr(asyncio, "timeout", timeout)
    await rig.station._news()
    timeout.assert_any_call(120.0)
    enrich.assert_awaited_once_with(expected)
    generate.assert_awaited_once_with(DJ, list(expected), target_parts=2, now=ANY)
    assert tuple(job.text for job in rig.speech) == parts


async def test_disabled_corner_items_do_not_return_in_fallback(rig):
    rig.radio.set_intel_enabled(True)
    rig.radio.set_intel_corner(weather_count=0, news_count=0)
    rig.runtime.intel.fetch.return_value = [
        IntelItem(category="tech", title="新技術の発表", summary="", source_hash="tech")
    ]
    assert await rig.station._news() is None
    assert not rig.speech


@pytest.mark.parametrize("count", [5, 6])
async def test_corner_enriches_and_acks_only_after_last_part(rig, monkeypatch, tmp_path, count):
    many = AsyncMock(wraps=rig.runtime.tts.synthesize_many)
    monkeypatch.setattr(rig.runtime.tts, "synthesize_many", many)
    from discord_local_fm.core.bulletin import Bulletin

    rig.radio.config.intel.enabled = True
    intel = rig.runtime.intel
    item = IntelItem(category="tech", title="新技術の発表", summary="", source_hash="new")
    intel.fetch.return_value = [item]
    full = item.model_copy(update={"summary": "新しい技術の詳しい解説。" * 30})
    monkeypatch.setattr(intel, "fetch_article_bodies", AsyncMock(return_value=[full]))
    parts = ("あ" * 380,) + ("新しい技術についてお伝えします。" * 10,) * (count - 2) + ("い" * 50,)
    corner = Bulletin(" ".join(parts), (full,), parts)
    long_parts = ("あ" * 381, parts[1])
    oversized = Bulletin(" ".join(long_parts), (full,), long_parts)
    generate = AsyncMock(side_effect=[corner, RuntimeError("offline"), oversized])
    monkeypatch.setattr(rig.runtime.llm, "generate_news_corner", generate)
    bed = wav(tmp_path / "tracks" / "bed.wav")
    rig.queue.current_bed = bed
    rig.queue.request_news()
    await rig.queue.prefetch()
    intel.fetch_article_bodies.assert_awaited_once_with((item,))
    generate.assert_awaited_once_with(DJ, [full], target_parts=5, now=ANY)
    many.assert_awaited_once()
    assert rig.events == ["llm", "ref"] + ["tts"] * count
    assert tuple(job.text for job in rig.speech) == parts
    for _ in parts:
        segment = await rig.queue.next_segment()
        assert segment.kind == "news" and segment.bgm_path == bed
        rig.queue.started(segment)
        assert rig.queue.on_air_hashes == {"new"}
        intel.mark_read.assert_not_called()
        rig.queue.played(segment)
    intel.mark_read.assert_called_once_with(full)
    for _ in range(2):
        fallback = await rig.station._news()
        assert fallback.kind == "news" and item.title in rig.speech[-1].text
        assert len(rig.speech[-1].text) <= 150


@pytest.mark.parametrize("category", [None, "weather", "tech"])
async def test_weather_request(rig, monkeypatch, category):
    from discord_local_fm.core.bulletin import Bulletin

    rig.radio.config.intel.enabled = True
    rig.radio.set_intel_corner(weather_count=0)
    intel = rig.runtime.intel
    local = IntelItem(
        category="weather",
        title="静岡",
        summary="今日は、晴れるでしょう。",
        source_url="https://www.jma.go.jp/forecast",
        source_hash="local",
    )
    tech = IntelItem(category="tech", title="新技術の発表", summary="", source_hash="tech")
    intel.fetch.return_value = [tech, local.model_copy(update={"title": "東京"})]
    monkeypatch.setattr(intel, "fetch_weather_area", AsyncMock(return_value=local))
    expected = [local, tech] if category == "tech" else [local]
    parts = ("静岡の天気をお伝えします。" * 5,) * (5 if category == "tech" else 1)
    generate = AsyncMock(return_value=Bulletin(" ".join(parts), tuple(expected), parts))
    monkeypatch.setattr(rig.runtime.llm, "generate_news_corner", generate)
    assert rig.radio.trigger_news(category, area="静岡")
    await rig.queue.prefetch()
    intel.fetch_weather_area.assert_awaited_once_with("静岡")
    if category != "tech":
        intel.fetch.assert_not_awaited()
    generate.assert_awaited_once_with(DJ, expected, target_parts=len(parts), now=ANY)
    assert tuple(job.text for job in rig.speech) == parts
    assert rig.queue.news_area is rig.queue.news_category is None


async def test_short_weather_request_and_missing_forecast(rig, monkeypatch):
    rig.radio.config.intel.enabled = True
    rig.radio.config.intel.bulletin_mode = "short"
    local = IntelItem(
        category="weather",
        title="那覇",
        summary="今日は、晴れるでしょう。",
        source_url="https://www.jma.go.jp/forecast",
        source_hash="local",
    )
    intel = rig.runtime.intel
    fetch = AsyncMock(side_effect=[None, local])
    monkeypatch.setattr(intel, "fetch_weather_area", fetch)
    assert rig.radio.trigger_news(area="那覇")
    assert await rig.station._news() is None
    assert rig.radio.trigger_news(area="那覇")
    assert (await rig.station._news()).kind == "news"
    assert "那覇" in rig.speech[0].text
    intel.fetch.assert_not_awaited()
