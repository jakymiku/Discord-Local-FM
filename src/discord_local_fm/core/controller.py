"""Shared RadioController facade used by TUI, Discord Bot, and MCP Server."""

from __future__ import annotations

import re
import shutil
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from discord_local_fm.config import (
    AppConfig,
    DiscordConfig,
    GuildEntry,
    IntelConfig,
    recommended_yue2_reserve_sec,
)
from discord_local_fm.core import catalog
from discord_local_fm.core.gpu_arbiter import GpuArbiter
from discord_local_fm.core.intel_fetcher import resolve_weather_area
from discord_local_fm.core.mixer import resolve_audio_path
from discord_local_fm.core.models import (
    BatchProfile,
    BatchSettings,
    DJPersona,
    ListenerMail,
    LyricsMode,
    RadioState,
    RequestProgress,
    SavedTrack,
    TrackMetadata,
    TrackRequest,
)


def _attachment_name(title: str, source: Path) -> str:
    for value in (title, source.stem, "track"):
        stem = "".join(c for c in value if c.isprintable() and c not in '<>:"/\\|?*')
        stem = stem.lstrip(" .-")[:64].rstrip(" .")
        if stem and not re.fullmatch(
            r"CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9¹²³]",
            stem.partition(".")[0].rstrip(),
            re.IGNORECASE,
        ):
            return stem + source.suffix
    raise ValueError("Invalid track filename")


def _copy_favorite(source: Path, folder: Path, size: int) -> Path:
    if folder.is_symlink() or folder.is_junction():
        raise ValueError("Invalid favorites directory")
    folder.mkdir(exist_ok=True)
    target = folder / source.name
    if target.is_symlink() or target.is_junction():
        raise ValueError("Invalid favorite path")
    if target.exists():
        info = target.lstat()
        if not target.is_file() or info.st_nlink != 1:
            raise ValueError("Invalid favorite file")
        if info.st_size == size:
            return target

    # Publish only a complete copy, without writing through an existing path.
    temp = NamedTemporaryFile(dir=folder, delete=False)
    staging = Path(temp.name)
    try:
        with temp, source.open("rb") as audio:
            shutil.copyfileobj(audio, temp)
        staging.replace(target)
    finally:
        staging.unlink(missing_ok=True)
    return target


def format_eta(seconds: int | None) -> str:
    if not seconds or seconds < 0:
        return "まもなく"
    minutes, rest = divmod(seconds, 60)
    return "約" + (f"{minutes}分" if minutes else "") + (f"{rest}秒" if rest else "") + "後"


def progress_row(req: TrackRequest, status: str, wait: float) -> RequestProgress:
    return RequestProgress(
        request_id=req.request_id,
        title=(req.lyrics_theme or req.mood)[:100],
        mood=req.mood,
        requester=req.requester,
        lyrics_mode=req.lyrics_mode,
        duration_sec=req.duration_sec,
        status=status,
        estimated_wait_sec=round(wait),
    )


class RadioController:
    """Single source of truth for controlling Discord Local FM (see PLAN.md §2 & §3)."""

    def __init__(self, config: AppConfig, djs: dict[str, DJPersona]) -> None:
        self.config = config
        self.djs = dict(djs)
        self.state = RadioState(
            batch=config.batch.model_copy(),
            volume_percent=config.discord.default_volume_percent,
            current_mood=config.discord.default_mood,
        )
        if djs and self.state.active_dj_id not in djs:
            self.state.active_dj_id = next(iter(djs))
        self.gpu = GpuArbiter(self.state)
        self.request_queue: list[TrackRequest] = []
        self.mail_queue: list[ListenerMail] = []
        self._played_tracks: deque[tuple[Path, str]] = deque(maxlen=10)
        self._mood_handler: Callable[[], None] | None = None
        self._skip_handler: Callable[[], bool] | None = None
        self._news_handler: Callable[..., None] | None = None

        self.idle_timeout_changed: Callable[[], None] | None = None

        self.data_dir = Path("data")
        self._library_handler: Callable[[Path, str], None] | None = None
        self._progress_provider: Callable[[], list[RequestProgress]] | None = None
        self.remaining: Callable[[], float | None] = lambda: None

    def list_library_tracks(self, *, data_dir: Path = Path("data")) -> list[TrackMetadata]:
        return catalog.list_library_tracks(data_dir)

    def set_library_handler(self, handler: Callable[[Path, str], None] | None) -> None:
        self._library_handler = handler

    def queue_library_track(
        self, target: str | int, *, data_dir: Path = Path("data")
    ) -> TrackMetadata:
        tracks = self.list_library_tracks(data_dir=data_dir)
        if type(target) is int and 1 <= target <= len(tracks):
            meta = tracks[target - 1]
        else:
            meta = next((m for m in tracks if m.filename == target), None)
        if meta is None:
            raise ValueError("曲が見つかりません。")
        path = resolve_audio_path(Path("tracks") / meta.filename, data_dir=data_dir)
        if not self._library_handler:
            raise ValueError("放送を開始してください。")
        self._library_handler(path, meta.title)
        return meta

    def library_eta(self) -> str:
        return format_eta(round(self.remaining() or 0))

    def set_progress_provider(self, provider: Callable[[], list[RequestProgress]] | None) -> None:
        self._progress_provider = provider

    def generation_seconds(self, req: TrackRequest, use_yue2: bool | None = None) -> float:
        gpu = self.config.gpu
        if use_yue2 is None:
            use_yue2 = (
                gpu.yue2_enabled
                and gpu.yue2_live
                and (req.lyrics_mode != LyricsMode.INSTRUMENTAL or gpu.yue2_policy == "always")
            )
        rate = gpu.ace_estimated_sec_per_min
        if use_yue2 and req.duration_sec <= 360:
            rate += gpu.yue2_estimated_sec_per_min
        return rate * req.duration_sec / 60 + 15

    def pending_progress(
        self,
        playback: float,
        generating: tuple[TrackRequest, float] | None = None,
        use_yue2: bool | None = None,
        *,
        producer_free: float = 0,
    ) -> list[RequestProgress]:
        rows = []
        for req in self.request_queue:
            active = generating is not None and req is generating[0]
            seconds = self.generation_seconds(req, use_yue2 if active else None)
            if active:
                seconds = max(0, seconds - (time.monotonic() - generating[1]))
            start = max(playback, seconds if active else producer_free + seconds)
            # The single priority slot opens as the preceding song starts.
            producer_free = start
            rows.append(progress_row(req, "generating" if active else "queued", start))
            playback = start + req.duration_sec
        return rows

    def get_request_progress(self) -> list[RequestProgress]:
        return self._progress_provider() if self._progress_provider else self.pending_progress(0)

    def setup_manager(self, path: Path, plan=None):
        from discord_local_fm.setup_manager import SetupManager, current_plan

        return SetupManager(path.parent, config=self.config, plan=plan or current_plan(self.config))

    async def run_setup(
        self, path: Path, *, plan=None, action="save", token="", log=print, progress=None
    ):
        from discord_local_fm.config import save_app_config
        from discord_local_fm.setup_manager import (
            _safe,
            _set_paths,
            calibrate_music_tuning,
            save_discord_token,
        )

        manager = self.setup_manager(path, plan)
        cfg = manager.configure() if plan else self.config.model_copy(deep=True)
        failed = False
        if action in ("check", "update", "install"):
            updates = await manager.check_updates()
            for info in updates:
                cid = info.component_id
                log(
                    f"{cid}  {info.status}  {info.installed_version or '-'}"
                    f" → {info.latest_version or '-'}"
                )
                if action == "check" or (action == "update" and info.status != "update_available"):
                    continue
                try:
                    result = await manager.install_or_update(
                        cid, choice=manager.plan, progress=progress
                    )
                    _set_paths(cfg, result.paths)
                    log(f"{cid}  完了")
                except Exception as exc:
                    failed = True
                    reason = type(exc).__name__
                    if isinstance(exc, ValueError) and str(exc) in {
                        "許可外の配布先",
                        "Windows ZIP unavailable",
                        "Windows binary unavailable",
                        "missing executable",
                        "missing checksum",
                        "SHA-256 mismatch",
                        "Git required for Irodori source",
                        "incomplete download",
                        "unsafe ZIP entry",
                    }:
                        reason = str(exc)
                    log(f"{cid}  導入失敗 ({reason})")
            if action == "check" or (action == "update" and cfg == self.config):
                return not failed
        if action == "benchmark":
            from discord_local_fm.music_compare import run_music_compare

            if self.gpu.gamemode_enabled:
                raise ValueError("game mode")
            report = await run_music_compare(cfg, path.parent / "data", arbiter=self.gpu)
            if report.get("selected") != "yue2" or not report.get("yue2_seconds"):
                raise ValueError("YuE2 render unavailable")
            tuned = calibrate_music_tuning(
                report["ace_seconds"],
                report["yue2_seconds"],
                report.get("sample_duration_sec", 30),
                track_duration_sec=cfg.discord.default_track_duration,
            )
            tuned.yue2_policy = manager.plan.tuning.yue2_policy
            manager.plan.tuning = tuned
            cfg = manager.configure()
        _safe(path)
        if token:
            save_discord_token(path.parent / ".env", token)
        save_app_config(cfg, path)
        for section in type(cfg).model_fields:
            setattr(self.config, section, getattr(cfg, section))
        return not failed

    def set_idle_disconnect(self, seconds: int) -> int:
        if type(seconds) is not int or not 0 <= seconds <= 3600:
            raise ValueError("Invalid idle timeout")
        self.config.discord.idle_disconnect_sec = seconds
        if self.idle_timeout_changed:
            self.idle_timeout_changed()
        return seconds

    def set_default_volume(self, percent: int) -> int:
        self.config.discord.default_volume_percent = self.set_volume(percent)
        return percent

    def set_intel_enabled(self, enabled: bool) -> bool:
        self.config.intel.enabled = enabled
        return enabled

    def set_fallback_playback(
        self, *, order: Literal["sequential", "random"] | None = None,
        exclude_requests: bool | None = None,
    ) -> tuple[str, bool]:
        discord = self.config.discord
        options = {"fallback_track_order": order, "fallback_exclude_requests": exclude_requests}
        changes = {key: value for key, value in options.items() if value is not None}
        validated = DiscordConfig.model_validate(discord.model_dump() | changes)
        discord.fallback_track_order = validated.fallback_track_order
        discord.fallback_exclude_requests = validated.fallback_exclude_requests
        return discord.fallback_track_order, discord.fallback_exclude_requests

    def set_intel_corner(
        self, *, mode: Literal["corner", "short"] | None = None,
        weather_count: int | None = None, news_count: int | None = None,
        target_parts: int | None = None,
    ) -> IntelConfig:
        intel = self.config.intel
        options = {
            "bulletin_mode": mode,
            "corner_max_weather": weather_count,
            "corner_max_news": news_count,
            "corner_target_parts": target_parts,
        }
        changes = {key: value for key, value in options.items() if value is not None}
        # Validate all changes before updating the instance shared with IntelFetcher.
        validated = IntelConfig.model_validate(intel.model_dump() | changes)
        for key in changes:
            setattr(intel, key, getattr(validated, key))
        return intel

    def set_yue2_policy(self, policy: Literal["alternate", "always", "vocals_only"]) -> str:
        if policy not in ("alternate", "always", "vocals_only"):
            raise ValueError("Invalid YuE2 policy")
        self.config.gpu.yue2_policy = policy
        return policy

    def apply_yue2_reserve(self) -> float:
        gpu = self.config.gpu
        gpu.yue2_live_reserve_sec = recommended_yue2_reserve_sec(
            gpu.ace_estimated_sec_per_min,
            gpu.yue2_estimated_sec_per_min,
            self.config.discord.default_track_duration,
        )
        return gpu.yue2_live_reserve_sec

    def set_yue2_live(self, enabled: bool) -> bool:
        self.config.gpu.yue2_live = enabled
        return enabled

    @staticmethod
    def _check_id(value: int) -> None:
        if type(value) is not int or not 0 < value < 2**64:
            raise ValueError("Invalid Discord ID")

    def select_guild(self, guild_id: int, name: str | None = None) -> int:
        self._check_id(guild_id)
        if name is not None:
            self.add_guild(guild_id, name)
        self.config.discord.guild_id = guild_id
        return guild_id

    def add_guild(self, guild_id: int, name: str) -> GuildEntry:
        self._check_id(guild_id)
        entry = GuildEntry(id=guild_id, name=name.strip())
        guilds = self.config.discord.guilds
        for index, current in enumerate(guilds):
            if current.id == guild_id:
                guilds[index] = entry
                break
        else:
            guilds.append(entry)
        return entry

    def remove_guild(self, guild_id: int) -> bool:
        self._check_id(guild_id)
        cfg = self.config.discord
        before = len(cfg.guilds)
        cfg.guilds = [g for g in cfg.guilds if g.id != guild_id]
        if cfg.guild_id == guild_id:
            cfg.guild_id = 0
            return True
        return len(cfg.guilds) != before

    def add_admin_user(self, user_id: int) -> int:
        self._check_id(user_id)
        users = self.config.discord.admin_user_ids
        if user_id not in users:
            users.append(user_id)
        return user_id

    def remove_admin_user(self, user_id: int) -> bool:
        self._check_id(user_id)
        users = self.config.discord.admin_user_ids
        if user_id not in users:
            return False
        users[:] = [uid for uid in users if uid != user_id]
        return True

    def record_played_track(self, audio_path: Path, title: str) -> None:
        if self._played_tracks and self._played_tracks[0][0] == audio_path:
            self._played_tracks[0] = (audio_path, title)
        else:
            self._played_tracks.appendleft((audio_path, title))

    def save_favorite(self, *, back: int = 0, data_dir: Path = Path("data")) -> SavedTrack:
        if type(back) is not int or not 0 <= back <= 5:
            raise ValueError("何曲前かを0から5で指定してください")
        if back >= len(self._played_tracks):
            raise ValueError("保存できる再生済みの曲がありません")
        audio_path, title = self._played_tracks[back]
        source = resolve_audio_path(audio_path, data_dir=data_dir)
        root = data_dir.resolve()
        if (
            data_dir.is_symlink()
            or data_dir.is_junction()
            or not source.is_relative_to(root / "tracks")
        ):
            raise ValueError("保存できるのはtracks内の曲のみです")
        info = source.stat()
        if info.st_nlink != 1:
            raise ValueError("Linked tracks are not supported")
        favorite = _copy_favorite(source, root / "favorites", info.st_size)
        return SavedTrack(
            title=title,
            audio_path=source,
            favorite_path=favorite,
            filename=_attachment_name(title, source),
            size_bytes=favorite.stat().st_size,
        )

    def get_status(self) -> RadioState:
        self.state.queued_requests = len(self.request_queue)
        self.state.queued_mails = len(self.mail_queue)
        return self.state

    def queue_track(self, req: TrackRequest) -> TrackRequest:
        if len(self.request_queue) >= 50:
            raise ValueError("リクエストキューが満杯です")
        self.request_queue.append(req)
        self.state.queued_requests = len(self.request_queue)
        return req

    def set_batch(
        self,
        profile: BatchProfile,
        tracks: int | None = None,
        announcements: int | None = None,
    ) -> BatchSettings:
        if profile == BatchProfile.CUSTOM:
            self.state.batch = BatchSettings(
                profile=BatchProfile.CUSTOM,
                tracks_per_batch=(
                    tracks if tracks is not None else self.state.batch.tracks_per_batch
                ),
                announcements_per_batch=(
                    announcements
                    if announcements is not None
                    else self.state.batch.announcements_per_batch
                ),
            )
        else:
            self.state.batch = BatchSettings.from_profile(profile)
        return self.state.batch

    def set_gamemode(self, enabled: bool, show_id: str | None = None) -> RadioState:
        self.gpu.set_gamemode(enabled)
        self.state.active_show_id = show_id if enabled else None
        return self.state

    def set_dj(self, dj_id: str) -> DJPersona:
        if dj_id not in self.djs:
            raise KeyError(f"Unknown DJ preset: {dj_id}")
        self.state.active_dj_id = dj_id
        return self.djs[dj_id]

    def send_mail(self, mail: ListenerMail) -> ListenerMail:
        if len(self.mail_queue) >= 50:
            raise ValueError("お便りキューが満杯です")
        self.mail_queue.append(mail)
        self.state.queued_mails = len(self.mail_queue)
        return mail

    def set_tts_prefer_full(self, prefer_full: bool) -> bool:
        self.config.tts.prefer_full = bool(prefer_full)
        return self.config.tts.prefer_full

    def set_mood_handler(self, handler: Callable[[], None] | None) -> None:
        self._mood_handler = handler

    def set_mood(self, mood: str, *, now: bool = False) -> str:
        mood = self.config.discord.validate_mood(mood)
        if len(mood) > 400:
            raise ValueError("曲調は1〜400文字の1行で指定してください")
        self.state.current_mood = mood
        self.config.discord.default_mood = mood
        if self._mood_handler:
            self._mood_handler()
        if now:
            self.skip_track()
        return mood

    def reset_mood(self, *, now: bool = False) -> str:
        return self.set_mood(DiscordConfig().default_mood, now=now)

    def add_dj(self, dj: DJPersona) -> DJPersona:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", dj.dj_id):
            raise ValueError("DJ IDには半角英数字、ハイフン、下線が使えます")
        if dj.dj_id in self.djs:
            raise ValueError("同じIDのDJが登録されています")
        if len(self.djs) >= 50:
            raise ValueError("DJは最大50件です")
        self.djs[dj.dj_id] = dj
        return dj

    def set_skip_handler(self, handler: Callable[[], bool] | None) -> None:
        self._skip_handler = handler

    def skip_track(self) -> bool:
        return self._skip_handler() if self._skip_handler is not None else False

    def set_news_handler(self, handler: Callable[..., None] | None) -> None:
        self._news_handler = handler

    def set_volume(self, percent: int | None = None, *, delta: int | None = None) -> int:
        if percent is not None and delta is not None:
            raise ValueError("level と delta はどちらか一方を指定してください。")
        if delta is not None:
            if type(delta) is not int:
                raise ValueError("増減量は整数で指定してください。")
            percent = max(10, min(150, self.state.volume_percent + delta))
        if percent is not None:
            if type(percent) is not int or not 10 <= percent <= 150:
                raise ValueError("音量は10〜150の整数で指定してください。")
            self.state.volume_percent = percent
        return self.state.volume_percent

    def trigger_news(self, category: str | None = None, *, area: str | None = None) -> bool:
        if area is not None:
            resolve_weather_area(area)
        if category not in (None, "weather", "rail", "highway", "general", "game", "tech", "ai"):
            raise ValueError("未対応の情報カテゴリです")
        if self._news_handler is None or not self.config.intel.enabled:
            return False
        if area is None:
            self._news_handler(category)
        else:
            self._news_handler(category, area)
        return True
