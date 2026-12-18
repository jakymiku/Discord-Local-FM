"""Exercise real discord.py commands/modals against in-memory voice and interactions."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock

import discord
import pytest

from discord_local_fm.bot import create_bot, discord_radio
from discord_local_fm.config import AppConfig, DiscordConfig
from discord_local_fm.core.controller import RadioController
from discord_local_fm.core.models import BatchProfile, LyricsMode, RadioMode, ShowSegment
from discord_local_fm.core.scheduler import Scheduler

GUILD = 8765


def interaction(channel, *, staff=False, user=31, guild=GUILD):
    response = NS(send_message=AsyncMock(), send_modal=AsyncMock(), defer=AsyncMock())
    response.is_done = lambda: response.defer.called or response.send_message.called
    return NS(
        guild_id=guild,
        guild=channel.guild if guild else None,
        user=NS(id=user, display_name="PrivateUsername", bot=False, voice=NS(channel=channel)),
        permissions=discord.Permissions(manage_guild=staff),
        response=response,
        followup=NS(send=AsyncMock()),
    )


async def invoke(bot, route, actor, **kwargs):
    command = bot.tree.get_command("radio", guild=bot.scope)
    for name in route.split():
        command = command.get_command(name)
    await command.callback(command.binding, actor, **kwargs)
    for send in (actor.response.send_message, actor.followup.send):
        if send.called:
            assert send.call_args.kwargs["ephemeral"] is True
            assert send.call_args.kwargs["allowed_mentions"].to_dict() == {"parse": []}
            return send.call_args.args[0]
    return None


class Voice:
    def __init__(self, channel):
        self.channel = channel
        self.connected = True
        self.after = None
        self.plays = asyncio.Queue()

    def is_playing(self):
        return self.after is not None

    def is_connected(self):
        return self.connected

    def play(self, source, *, after):
        assert self.after is None
        self.after = after
        self.plays.put_nowait(source)

    def stop(self, error=None):
        callback, self.after = self.after, None
        if callback:
            callback(error)

    async def disconnect(self, *, force):
        assert force
        self.connected = False
        self.stop()


@pytest.fixture
async def station(tmp_path, monkeypatch):
    ctrl = RadioController(AppConfig(discord={"guild_id": GUILD}), {})
    segments = asyncio.Queue()
    scheduler = Scheduler(ctrl, data_dir=tmp_path)
    scheduler.next_segment = segments.get
    scheduler.started = Mock()
    scheduler.played = Mock()
    scheduler.prefetch = AsyncMock()
    channel = NS(
        id=777,
        guild=NS(id=GUILD, me=object()),
        type=discord.ChannelType.voice,
        permissions_for=Mock(return_value=discord.Permissions.all()),
    )
    voice = Voice(channel)
    channel.connect = AsyncMock(return_value=voice)
    bake = AsyncMock(return_value=NS(show_id="show_1"))
    pcm = Mock(side_effect=lambda segment, **kwargs: segment)
    monkeypatch.setattr(discord_radio, "PCMSource", pcm)
    bot = create_bot(ctrl, scheduler, prebake=bake, ffmpeg="my-ffmpeg")
    try:
        yield NS(
            bot=bot,
            ctrl=ctrl,
            channel=channel,
            voice=voice,
            pcm=pcm,
            segments=segments,
            scheduler=scheduler,
            bake=bake,
            admin=lambda: interaction(channel, staff=True),
            listener=lambda: interaction(channel),
        )
    finally:
        await bot.close()


@pytest.mark.parametrize("value", [0, -1, 2**64])
def test_refuse_implicit_or_invalid_guild(value):
    config = AppConfig()
    config.discord.guild_id = value
    ctrl = RadioController(config, {})
    with pytest.raises(ValueError, match="guild"):
        create_bot(ctrl, Scheduler(ctrl))


async def test_offline_creation_minimal_intents_and_single_guild_sync(station):
    bot = station.bot
    assert bot.intents == discord.Intents(guilds=True, voice_states=True)
    assert bot.allowed_mentions.to_dict() == {"parse": []}
    assert not bot.tree.get_commands()
    assert not bot.tree.get_commands(guild=discord.Object(id=123))
    group = bot.tree.get_command("radio", guild=bot.scope)
    assert group.guild_only
    commands = {option["name"]: option for option in group.to_dict(bot.tree)["options"]}
    assert set(commands) == {
        "join",
        "save",
        "leave",
        "queue",
        "queue_list",
        "library",
        "mail",
        "mood",
        "dj",
        "skip",
        "batch",
        "prebake",
        "gamemode",
        "news",
        "volume",
        "status",
    }
    assert {option["name"] for option in commands["dj"]["options"]} == {"select", "add"}
    assert {c["value"] for c in commands["queue"]["options"][1]["choices"]} == {
        "instrumental",
        "auto",
        "custom",
    }
    bot.tree.sync = AsyncMock()
    await bot.setup_hook()
    bot.tree.sync.assert_awaited_once_with(guild=bot.scope)
    station.channel.connect.assert_not_awaited()


async def test_refuse_dm_wrong_guild_other_vc_and_insufficient_permissions(station):
    s = station
    for guild in (None, 4321):
        invalid = interaction(s.channel, guild=guild, staff=True)
        assert await invoke(s.bot, "join", invalid) is None
    await invoke(s.bot, "join", s.listener())
    outside = s.admin()
    outside.user.voice = None
    await invoke(s.bot, "join", outside)
    s.channel.permissions_for.return_value.speak = False
    await invoke(s.bot, "join", s.admin())
    s.channel.connect.assert_not_awaited()
    s.channel.permissions_for.return_value.speak = True
    await invoke(s.bot, "join", s.admin())
    s.channel.connect.assert_awaited_once_with(self_deaf=True, reconnect=False)
    other = NS(**vars(s.channel))
    other.id += 1
    for route, kwargs in [
        ("leave", {}),
        ("gamemode", {"mode": "on"}),
        ("dj add", {}),
        ("prebake", {"minutes": 20}),
        ("mood", {"prompt": "not authorized"}),
    ]:
        actor = s.listener()
        await invoke(s.bot, route, actor, **kwargs)
        actor.response.send_modal.assert_not_awaited()
    await invoke(s.bot, "queue", interaction(other), mood="rejected")
    await invoke(s.bot, "leave", interaction(other, staff=True))
    await invoke(s.bot, "join", interaction(other, staff=True))
    assert s.voice.is_connected() and not s.ctrl.request_queue
    assert s.ctrl.state.mode == RadioMode.REALTIME
    assert s.ctrl.state.current_mood != "not authorized"
    assert s.channel.connect.await_count == 1
    s.bake.assert_not_awaited()


async def test_requests_multiline_lyrics_and_private_listing(station):
    s = station
    await invoke(s.bot, "join", s.admin())
    await invoke(s.bot, "queue", s.listener(), mood="private1")
    await invoke(
        s.bot,
        "queue",
        s.listener(),
        mood="private2",
        lyrics_mode=LyricsMode.AUTO,
        lyrics_theme="private3",
        duration=45,
    )
    actor = s.listener()
    await invoke(s.bot, "queue", actor, mood="private4", lyrics_mode=LyricsMode.CUSTOM)
    modal = actor.response.send_modal.call_args.args[0]
    assert len(s.ctrl.request_queue) == 2
    fields = modal.to_components()
    assert fields[0]["component"]["style"] == discord.TextStyle.paragraph.value
    fields[0]["component"]["value"] = "[Verse]\n空を見よう\n[Chorus]\n響け"
    modal._refresh(actor, fields, {})
    await modal.on_submit(interaction(s.channel, user=60))
    moved = s.listener()
    moved.user.voice = None
    await modal.on_submit(moved)
    assert len(s.ctrl.request_queue) == 2
    await modal.on_submit(s.listener())
    await modal.on_submit(s.listener())
    first, auto, custom = s.ctrl.request_queue
    assert first.lyrics_mode == LyricsMode.INSTRUMENTAL
    assert first.duration_sec == s.ctrl.config.discord.default_track_duration
    assert auto.lyrics_theme == "private3" and auto.duration_sec == 45
    assert custom.lyrics_text == fields[0]["component"]["value"]
    assert custom.requester == "匿名リスナー"
    await invoke(s.bot, "mail", s.listener(), message="private5 @everyone")
    assert s.ctrl.mail_queue[0].sender == "匿名リスナー"
    for command in ("queue_list", "status"):
        response = await invoke(s.bot, command, s.listener())
        assert "3件" in response and "private" not in response.lower()
        assert "空を見よう" not in response and "@everyone" not in response
    with pytest.raises(ValueError):
        await invoke(s.bot, "queue", s.listener(), mood="a\x00b")


@pytest.mark.parametrize("kwargs", [{"reset": True, "now": True}, {}])
async def test_mood_reset(station, kwargs):
    s = station
    await invoke(s.bot, "join", s.admin())
    s.ctrl.set_mood("jazz")
    changed, skip = Mock(), Mock(return_value=True)
    s.ctrl.set_mood_handler(changed)
    s.ctrl.set_skip_handler(skip)
    result = await invoke(s.bot, "mood", s.admin(), **kwargs)
    assert result == "曲調を初期設定に戻しました。"
    expected = DiscordConfig().default_mood
    assert s.ctrl.state.current_mood == s.ctrl.config.discord.default_mood == expected
    changed.assert_called_once_with()
    assert skip.call_count == int(kwargs.get("now", False))


async def test_mood_reset_rejects_prompt(station):
    s = station
    await invoke(s.bot, "join", s.admin())
    s.ctrl.set_mood("jazz")
    skip = Mock()
    s.ctrl.set_skip_handler(skip)
    result = await invoke(s.bot, "mood", s.admin(), prompt="rock", reset=True, now=True)
    assert result == "reset と prompt はどちらか一方を指定してください。"
    assert s.ctrl.state.current_mood == s.ctrl.config.discord.default_mood == "jazz"
    skip.assert_not_called()


async def test_admin_modal_permission_recheck_dj_and_station_controls(station):
    s = station
    await invoke(s.bot, "join", s.admin())
    admin = s.admin()
    await invoke(s.bot, "dj add", admin, preset="host")
    modal = admin.response.send_modal.call_args.args[0]
    fields = modal.to_components()
    for field, value in zip(fields, ["司会", "低め", "自然", "穏やか", "夜のDJ"], strict=True):
        field["component"]["value"] = value
    modal._refresh(admin, fields, {})
    await modal.on_submit(s.listener())  # same ID, but permission revoked
    assert not s.ctrl.djs
    await modal.on_submit(s.admin())
    await invoke(s.bot, "dj select", s.admin(), preset="host")
    assert s.ctrl.state.active_dj_id == "host"
    assert s.ctrl.djs["host"].ref_wav_path is None
    await invoke(s.bot, "mood", s.admin(), prompt="jazzy")
    await invoke(s.bot, "batch", s.admin(), preset=BatchProfile.CUSTOM, tracks=3, announcements=0)
    assert s.ctrl.state.current_mood == "jazzy"
    assert s.ctrl.state.batch.tracks_per_batch == 3
    assert s.ctrl.state.batch.announcements_per_batch == 0
    await invoke(s.bot, "prebake", s.admin(), minutes=20, mood="swing", dj="host")
    assert not s.bot.start_bake(20, None, None)
    await asyncio.wait_for(s.bot._bake, 1)
    s.bake.assert_awaited_once_with(20, mood="swing", dj_id="host")
    assert "show_1" in await invoke(s.bot, "status", s.admin())
    news = Mock()
    s.ctrl.set_news_handler(news)
    s.ctrl.config.intel.enabled = False
    await invoke(s.bot, "news", s.admin(), category="rail")
    news.assert_not_called()
    s.ctrl.config.intel.enabled = True
    await invoke(s.bot, "news", s.admin(), category="rail")
    news.assert_called_once_with("rail")
    with pytest.raises(ValueError):
        await invoke(s.bot, "gamemode", s.admin(), mode="on", show_id="../bad")
    assert s.ctrl.state.mode == RadioMode.REALTIME
    s.ctrl.gpu.wait_idle = AsyncMock()
    await invoke(s.bot, "gamemode", s.admin(), mode="on", show_id="show_1")
    s.ctrl.gpu.wait_idle.assert_awaited_once()
    assert s.ctrl.state.active_show_id == "show_1"
    assert not s.bot.start_bake(20, None, None)
    await invoke(s.bot, "gamemode", s.admin(), mode="off")
    assert s.ctrl.state.active_show_id is None


async def test_threaded_voice_natural_completion_skip_and_shutdown(station):
    s = station
    segments = [
        ShowSegment(kind=k, audio_path=f"{i}.wav")
        for i, k in enumerate(("track", "news", "announcement", "track"))
    ]
    for segment in segments:
        s.segments.put_nowait(segment)
    await invoke(s.bot, "join", s.admin())
    assert await asyncio.wait_for(s.voice.plays.get(), 1) == segments[0]
    gain = s.pcm.call_args.kwargs["volume"]
    s.pcm.assert_called_with(
        segments[0], data_dir=s.scheduler.data_dir, executable="my-ffmpeg", volume=gain
    )
    assert gain() == pytest.approx(0.35)
    await invoke(s.bot, "volume", s.admin(), level=100)
    assert gain() == 0.5
    s.scheduler.prefetch.assert_awaited()
    await asyncio.to_thread(s.voice.stop)
    assert await asyncio.wait_for(s.voice.plays.get(), 1) == segments[1]
    assert s.pcm.call_args.kwargs["volume"]() == 0.8
    assert s.ctrl.skip_track()
    assert await asyncio.wait_for(s.voice.plays.get(), 1) == segments[2]
    await invoke(s.bot, "mood", s.admin(), prompt="soul", now=True)
    assert await asyncio.wait_for(s.voice.plays.get(), 1) == segments[3]
    assert s.scheduler.started.call_count == 4
    s.scheduler.played.assert_called_once_with(segments[0])
    await invoke(s.bot, "leave", s.admin())
    assert not s.voice.is_connected() and not s.voice.is_playing()
    assert not s.ctrl.skip_track()
    s.scheduler.played.assert_called_once_with(segments[0])


async def test_decoder_rejected_no_leaked_source_or_error_content(station, caplog):
    s = station
    source = Mock()
    s.pcm.side_effect = None
    s.pcm.return_value = source
    s.voice.play = Mock(side_effect=RuntimeError("private token from decoder"))
    s.segments.put_nowait(ShowSegment(kind="news", audio_path="temp.wav"))
    await invoke(s.bot, "join", s.admin())
    await asyncio.sleep(0)
    source.cleanup.assert_called_once()
    s.scheduler.played.assert_not_called()
    actor = s.listener()
    await s.bot.tree.on_error(actor, RuntimeError("private token from interaction"))
    assert "private token" not in actor.response.send_message.call_args.args[0]
    assert "private token" not in caplog.text


async def test_gamemode_never_drives_producer_and_close_releases_voice(station):
    s = station
    s.ctrl.set_gamemode(True)
    s.segments.put_nowait(ShowSegment(kind="track", audio_path="game.wav"))
    await invoke(s.bot, "join", s.admin())
    await asyncio.wait_for(s.voice.plays.get(), 1)
    await s.bot.close()
    assert not s.voice.is_connected() and not s.ctrl.skip_track()
    s.scheduler.prefetch.assert_not_awaited()


async def test_volume_and_local_weather(station):
    s = station
    await invoke(s.bot, "join", s.admin())
    assert "現在の音量は 70%" in await invoke(s.bot, "volume", s.admin())
    await invoke(s.bot, "volume", s.listener(), level=110)
    assert s.ctrl.state.volume_percent == 70
    assert "80%" in await invoke(s.bot, "volume", s.admin(), level=80)
    assert "65%" in await invoke(s.bot, "volume", s.admin(), delta=-15)
    assert "どちらか一方" in await invoke(s.bot, "volume", s.admin(), level=50, delta=10)
    assert "音量：65%" in await invoke(s.bot, "status", s.admin())
    news = Mock()
    s.ctrl.config.intel.enabled = True
    s.ctrl.set_news_handler(news)
    assert "静岡の天気" in await invoke(s.bot, "news", s.admin(), area="静岡")
    assert "対応していない" in await invoke(s.bot, "news", s.admin(), area="架空都市")
    news.assert_called_once_with(None, "静岡")


@pytest.mark.parametrize("public,back", [(True, 0), (False, 1)])
async def test_save_attachment(station, tmp_path, public, back):
    s = station
    await invoke(s.bot, "join", s.admin())
    tracks = tmp_path / "tracks"
    tracks.mkdir()
    for name in ("first", "second"):
        path = tracks / f"{name}.mp3"
        path.write_bytes(name.encode())
        s.ctrl.record_played_track(path, name + "** @everyone https://example.org")
    actor = s.listener()
    cmd = s.bot.tree.get_command("radio", guild=s.bot.scope).get_command("save")
    await cmd.callback(cmd.binding, actor, public=public, back=back)
    actor.response.defer.assert_awaited_once_with(ephemeral=not public, thinking=True)
    args, kwargs = actor.followup.send.call_args
    expected = "first" if back else "second"
    assert expected in args[0] and str(tmp_path) not in args[0]
    assert "@everyone" not in args[0] and "https" not in args[0]
    assert kwargs["ephemeral"] is not public
    assert kwargs["allowed_mentions"].to_dict() == {"parse": []}
    attachment = kwargs["file"]
    assert isinstance(attachment, discord.File)
    assert attachment.filename.startswith(expected) and attachment.filename.endswith(".mp3")
    assert str(tmp_path) not in attachment.filename
    assert attachment.fp.name == str(tmp_path / "favorites" / f"{expected}.mp3")
    assert attachment.fp.closed


async def test_save_no_attachment(station, tmp_path):
    s = station
    await invoke(s.bot, "join", s.admin())
    actor = s.listener()
    message = await invoke(s.bot, "save", actor, public=False)
    assert "保存できる曲" in message and str(tmp_path) not in message
    assert "file" not in actor.followup.send.call_args.kwargs
    path = tmp_path / "tracks" / "large.mp3"
    path.parent.mkdir()
    with path.open("wb") as stream:
        stream.truncate(8 * 1024 * 1024 + 1)
    s.ctrl.record_played_track(path, "large")
    actor = s.listener()
    message = await invoke(s.bot, "save", actor, public=False)
    assert "ローカル" in message and str(tmp_path) not in message
    assert "file" not in actor.followup.send.call_args.kwargs
    assert (tmp_path / "favorites" / path.name).stat().st_size == path.stat().st_size


async def test_host_and_idle_disconnect(station):
    bot, ctrl, channel = station.bot, station.ctrl, station.channel
    actor = station.listener()
    ctrl.add_admin_user(actor.user.id)
    channel.members = [actor.user]
    assert await bot.allowed(actor, joining=True)
    await bot.change_voice(actor, joining=True)
    ctrl.remove_admin_user(actor.user.id)
    assert not await bot.allowed(station.listener())
    ctrl.set_idle_disconnect(1)
    inside, outside = NS(channel=channel), NS(channel=None)
    channel.members = [NS(bot=True)]
    await bot.on_voice_state_update(actor.user, inside, outside)
    timer = bot._idle_task
    assert timer is not None
    channel.members.append(actor.user)
    await bot.on_voice_state_update(actor.user, outside, inside)
    await asyncio.sleep(0)
    assert timer.cancelled() and bot._idle_task is None and station.voice.connected
    channel.members.remove(actor.user)
    await bot.on_voice_state_update(actor.user, inside, outside)
    await asyncio.wait_for(bot._idle_task, timeout=3)
    assert not station.voice.connected and bot._idle_task is None


async def test_library_and_ready(station, tmp_path):
    from discord_local_fm.core.catalog import record_track_metadata
    from discord_local_fm.core.models import TrackMetadata

    (tmp_path / "tracks").mkdir(exist_ok=True)
    (tmp_path / "tracks" / "one.mp3").write_bytes(b"test")
    record_track_metadata(
        tmp_path, TrackMetadata(filename="one.mp3", title="街", theme="夜風", mood="jazz")
    )

    s = station
    await invoke(s.bot, "join", s.admin())
    listing = await invoke(s.bot, "library", s.listener())
    assert "夜風" in listing and "jazz" in listing
    assert "再生目安" in await invoke(s.bot, "library", s.listener(), pick=1)
    assert s.scheduler._priority[0].title == "街"
    assert "再生目安" in await invoke(s.bot, "queue", s.listener(), mood="private")
    row = s.ctrl.get_request_progress()[0]
    row.status = "ready"
    s.ctrl.set_progress_provider(lambda: [row])
    for route in ("queue_list", "status"):
        response = await invoke(s.bot, route, s.listener())
        assert "作成完了" in response and "再生目安" in response and "private" not in response
