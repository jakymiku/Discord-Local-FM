"""Single-guild Discord client. Construction never logs in, syncs or joins voice."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from contextlib import closing, suppress

import discord
from discord import app_commands

from discord_local_fm.core.controller import RadioController, format_eta
from discord_local_fm.core.intel_fetcher import clean_text
from discord_local_fm.core.mixer import PCMSource
from discord_local_fm.core.models import RadioMode, SavedTrack, ShowManifest, ShowSegment
from discord_local_fm.core.scheduler import Scheduler
from discord_local_fm.core.spectrum import Spectrum

Prebake = Callable[..., Awaitable[ShowManifest]]
log = logging.getLogger(__name__)


def request_receipt(controller: RadioController, request_id: str) -> str:
    eta = next(
        (
            row.estimated_wait_sec
            for row in controller.get_request_progress()
            if row.request_id == request_id
        ),
        None,
    )
    return (
        f"リクエストを受け付けました（再生目安：{format_eta(eta)}）。"
        "/radio status で作成完了や待ち状況を確認できます。"
    )


async def reply(interaction: discord.Interaction, message: str) -> None:
    """Do not relay user content, local paths, or errors to a Discord channel."""
    send = (
        interaction.followup.send
        if interaction.response.is_done()
        else interaction.response.send_message
    )
    await send(message, ephemeral=True, allowed_mentions=discord.AllowedMentions.none())


async def command_error(interaction: discord.Interaction, error: Exception) -> None:
    """Do not let discord.py's default handlers log prompts, lyrics or tokens."""
    cause = getattr(error, "original", error)
    if isinstance(cause, app_commands.CommandOnCooldown):
        message = "連続での投稿は少し待ってからお試しください。"
    elif isinstance(cause, (ValueError, KeyError)):
        message = "入力内容・ID・空き枠を確認してください。"
    else:
        log.warning("Radio command failed: %s", type(cause).__name__)
        message = "操作に失敗しました。Botの権限と局の設定を確認してください。"
    with suppress(discord.HTTPException):
        await reply(interaction, message)


class StationTree(app_commands.CommandTree):
    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        # Reject DMs and stale global commands before even resolving names or errors.
        return interaction.guild_id == self.client.scope.id and not interaction.user.bot


class RadioBot(discord.Client):
    """Own the station's one voice player and any Discord-initiated prebake."""

    def __init__(
        self,
        controller: RadioController,
        scheduler: Scheduler,
        *,
        prebake: Prebake | None = None,
        ffmpeg: str = "ffmpeg",
        spectrum: Spectrum | None = None,
    ) -> None:
        from .commands import RadioCommands

        guild_id = controller.config.discord.guild_id
        if not 0 < guild_id < 2**64:
            raise ValueError("Set a positive discord.guild_id before starting the bot")
        intents = discord.Intents.none()
        intents.guilds = intents.voice_states = True
        super().__init__(intents=intents, allowed_mentions=discord.AllowedMentions.none())
        self.scope = discord.Object(id=guild_id)
        self.controller = controller
        self.scheduler = scheduler
        self.ffmpeg = ffmpeg
        self._spectrum = spectrum
        self.tree = StationTree(self)
        self.tree.add_command(RadioCommands(self), guild=self.scope)
        self.tree.error(command_error)
        self._prebake = prebake
        self._bake: asyncio.Task[None] | None = None
        self.bake_status = "未実行"
        self._idle_task: asyncio.Task[None] | None = None
        self.controller.idle_timeout_changed = self._reset_idle_timer
        self._voice_lock = asyncio.Lock()
        self._voice: discord.VoiceClient | None = None
        self._channel_id: int | None = None
        self._player: asyncio.Task[None] | None = None
        self._finished: asyncio.Future[bool] | None = None
        controller.set_skip_handler(self._skip)

    async def setup_hook(self) -> None:
        await self.tree.sync(guild=self.scope)

    async def allowed(
        self, interaction: discord.Interaction, *, listener: bool = False, joining: bool = False
    ) -> bool:
        """Fail closed. Recheck current voice state and privileges on modal submission."""
        if interaction.guild is None or not await self.tree.interaction_check(interaction):
            return False
        channel = getattr(getattr(interaction.user, "voice", None), "channel", None)
        if not listener and not (
            interaction.permissions.manage_guild
            or interaction.user.id in self.controller.config.discord.admin_user_ids
        ):
            await reply(interaction, "この操作にはサーバー管理権限またはホスト登録が必要です。")
        elif (
            channel is None
            or channel.guild.id != self.scope.id
            or channel.type != discord.ChannelType.voice
        ):
            await reply(interaction, "先にこのサーバーの音声チャンネルへ参加してください。")
        elif self._voice and self._voice.is_connected():
            if self._channel_id != channel.id or self._voice.channel.id != channel.id:
                await reply(interaction, "現在放送中の音声チャンネルから操作してください。")
            elif joining:
                await reply(interaction, "このチャンネルですでに放送中です。")
            else:
                return True
        elif not joining:
            await reply(interaction, "管理者が /radio join で放送を開始してください。")
        else:
            permissions = channel.permissions_for(channel.guild.me)
            if permissions.view_channel and permissions.connect and permissions.speak:
                return True
            await reply(interaction, "Botにチャンネルの閲覧・接続・発言権限が必要です。")
        return False

    async def send_favorite(
        self, interaction: discord.Interaction, saved: SavedTrack, *, public: bool
    ) -> None:
        if saved.size_bytes > 8 * 1024 * 1024:
            await reply(interaction, "8 MiBを超えるため、ローカルにのみ保存しました。")
            return
        title = clean_text(saved.title, 100)
        if "/" in title or "\\" in title:
            title = ""
        safe_title = discord.utils.escape_markdown(title or "タイトルなし")
        with closing(discord.File(saved.favorite_path, filename=saved.filename)) as attachment:
            await interaction.followup.send(
                f"保存しました：**{safe_title}**",
                file=attachment,
                ephemeral=not public,
                allowed_mentions=discord.AllowedMentions.none(),
            )

    async def change_voice(self, interaction: discord.Interaction, *, joining: bool) -> None:
        if not await self.allowed(interaction, joining=joining):
            return
        await interaction.response.defer(ephemeral=True, thinking=True)
        async with self._voice_lock:
            # Other joins/leaves or a user move can occur during the acknowledgement.
            if not await self.allowed(interaction, joining=joining):
                return
            channel = interaction.user.voice.channel
            await self._detach()
            if joining:
                voice = await channel.connect(self_deaf=True, reconnect=False)
                current = getattr(interaction.user.voice, "channel", None)
                if current != channel or voice.channel != channel:
                    await voice.disconnect(force=True)
                    await reply(interaction, "接続中にチャンネルが変わったため中止しました。")
                    return
                self._voice = voice
                self._channel_id = channel.id
                self._player = asyncio.create_task(self._stream(voice))
                self._refresh_idle_timer()
        await reply(interaction, "放送を開始しました。" if joining else "放送を終了しました。")

    @staticmethod
    def _human_listener_count(channel) -> int:
        return sum(1 for m in getattr(channel, "members", ()) if not getattr(m, "bot", False))

    def _reset_idle_timer(self) -> None:
        if self._idle_task:
            self._idle_task.cancel()
            self._idle_task = None
        self._refresh_idle_timer()

    def _refresh_idle_timer(self) -> None:
        voice = self._voice
        delay = self.controller.config.discord.idle_disconnect_sec
        if (
            not delay
            or not voice
            or not voice.is_connected()
            or self._human_listener_count(voice.channel)
        ):
            if self._idle_task:
                self._idle_task.cancel()
                self._idle_task = None
        elif not self._idle_task or self._idle_task.done():
            self._idle_task = asyncio.create_task(self._disconnect_when_idle(voice, delay))

    async def _disconnect_when_idle(self, voice: discord.VoiceClient, delay: int) -> None:
        try:
            await asyncio.sleep(delay)
            async with self._voice_lock:
                if (
                    voice is self._voice
                    and voice.is_connected()
                    and self.controller.config.discord.idle_disconnect_sec == delay
                    and not self._human_listener_count(voice.channel)
                ):
                    await self._detach()
                    log.info("Disconnected after %s seconds without listeners", delay)
        except discord.DiscordException:
            log.exception("Idle disconnect failed")
        finally:
            if self._idle_task is asyncio.current_task():
                self._idle_task = None

    async def on_voice_state_update(self, member, before, after) -> None:
        # Never keep broadcasting into a different VC after the bot is moved.
        if self.user and member.id == self.user.id and member.guild.id == self.scope.id:
            async with self._voice_lock:
                if (
                    before.channel
                    and before.channel.id == self._channel_id
                    and after.channel != before.channel
                ):
                    await self._detach()
        elif self._channel_id is not None and self._channel_id in (
            getattr(before.channel, "id", None),
            getattr(after.channel, "id", None),
        ):
            self._refresh_idle_timer()

    def _skip(self) -> bool:
        done = self._finished
        if done is None or done.done() or not self._voice or not self._voice.is_playing():
            return False
        done.set_result(False)  # A stop also invokes after(None); not a full airing.
        self._voice.stop()
        return True

    async def _play(self, voice: discord.VoiceClient, segment: ShowSegment) -> None:
        loop = asyncio.get_running_loop()
        done = loop.create_future()

        def finish(error: Exception | None) -> None:
            if not done.done():
                if error is None:
                    done.set_result(True)
                else:
                    done.set_exception(RuntimeError("Audio decoding or transport failed"))

        def after(error: Exception | None) -> None:
            # discord.py invokes this on the audio thread, sometimes after shutdown.
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(finish, error)

        base_gain = 0.50 if segment.kind == "track" else 0.80

        def volume() -> float:
            return self.controller.state.volume_percent / 100.0 * base_gain

        spectrum = self._spectrum
        if spectrum is None:
            source = PCMSource(
                segment, data_dir=self.scheduler.data_dir, executable=self.ffmpeg, volume=volume
            )
        else:
            token = spectrum.begin()

            def tap(frame: bytes) -> None:
                spectrum.feed(token, frame)

            try:
                source = PCMSource(
                    segment,
                    data_dir=self.scheduler.data_dir,
                    executable=self.ffmpeg,
                    on_pcm=tap,
                    volume=volume,
                )
            except BaseException:
                spectrum.end(token)
                raise
        try:
            voice.play(source, after=after)
        except BaseException:
            if spectrum is not None:
                spectrum.end(token)
            source.cleanup()  # Ownership transfers to discord.py only after a successful play.
            raise
        self._finished = done
        try:
            if segment.kind == "track":
                log.info(
                    "▶ 再生開始: %s",
                    " ".join((segment.title or segment.audio_path.stem).split())[:100],
                )
            if started := getattr(self.scheduler, "started", None):
                started(segment)
            if await done and (played := getattr(self.scheduler, "played", None)):
                played(segment)
        finally:
            if spectrum is not None:
                spectrum.end(token)
            self._finished = None
            if not done.done():
                done.cancel()
                voice.stop()

    async def _produce(self, voice: discord.VoiceClient) -> None:
        # Keep accepting requests during long tracks, not just at boundaries.
        while voice.is_connected():
            if voice.is_playing() and self.controller.state.mode == RadioMode.REALTIME:
                await self.scheduler.prefetch()
            await asyncio.sleep(1)

    async def _stream(self, voice: discord.VoiceClient) -> None:
        producer = asyncio.create_task(self._produce(voice))
        try:
            while voice.is_connected() and voice.channel.id == self._channel_id:
                try:
                    segment = await self.scheduler.next_segment()
                    if (
                        segment is not None
                        and voice.is_connected()
                        and voice.channel.id == self._channel_id
                    ):
                        await self._play(voice, segment)
                        continue
                except Exception as error:
                    log.warning("Radio playout unavailable: %s", type(error).__name__)
                await asyncio.sleep(3)  # Avoid spinning on missing audio or a bad decoder.
        finally:
            producer.cancel()
            await asyncio.gather(producer, return_exceptions=True)

    async def _detach(self) -> None:
        voice, self._voice = self._voice, None
        player, self._player = self._player, None
        self._channel_id = None
        idle, self._idle_task = self._idle_task, None
        if idle and idle is not asyncio.current_task():
            idle.cancel()
            await asyncio.gather(idle, return_exceptions=True)
        if player:
            player.cancel()
        if voice:
            voice.stop()
        if player:
            await asyncio.gather(player, return_exceptions=True)
        self.controller.state.current_track_title = None
        if voice:
            await voice.disconnect(force=True)

    def start_bake(self, minutes: int, mood: str | None, dj_id: str | None) -> bool:
        """Don't hold an interaction token for a job potentially lasting hours."""
        bake = self._prebake
        if (
            bake is None
            or self.controller.state.mode != RadioMode.REALTIME
            or (self._bake and not self._bake.done())
        ):
            return False

        async def run() -> None:
            try:
                manifest = await bake(minutes, mood=mood, dj_id=dj_id)
                self.bake_status = "完了"
                if re.fullmatch(r"[A-Za-z0-9_-]{1,64}", manifest.show_id):
                    self.bake_status += f": `{manifest.show_id}`"
            except (Exception, asyncio.CancelledError) as error:
                self.bake_status = "中断・失敗"
                log.warning("Radio prebake interrupted: %s", type(error).__name__)
                if isinstance(error, asyncio.CancelledError):
                    raise

        self.bake_status = "作成中"
        self._bake = asyncio.create_task(run())
        return True

    async def close(self) -> None:
        self.controller.idle_timeout_changed = None
        self.controller.set_skip_handler(None)
        if self._bake:
            self._bake.cancel()
            await asyncio.gather(self._bake, return_exceptions=True)
        try:
            async with self._voice_lock:
                await self._detach()
        finally:
            await super().close()


def create_bot(
    controller: RadioController,
    scheduler: Scheduler,
    *,
    prebake: Prebake | None = None,
    ffmpeg: str = "ffmpeg",
    spectrum: Spectrum | None = None,
) -> RadioBot:
    return RadioBot(controller, scheduler, prebake=prebake, ffmpeg=ffmpeg, spectrum=spectrum)
