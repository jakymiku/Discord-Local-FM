"""Shared RadioController facade used by TUI, Discord Bot, and MCP Server."""

from __future__ import annotations

import re
import shutil
from collections import deque
from collections.abc import Callable
from pathlib import Path
from tempfile import NamedTemporaryFile

from discord_local_fm.config import AppConfig
from discord_local_fm.core.gpu_arbiter import GpuArbiter
from discord_local_fm.core.intel_fetcher import resolve_weather_area
from discord_local_fm.core.mixer import resolve_audio_path
from discord_local_fm.core.models import (
    BatchProfile,
    BatchSettings,
    DJPersona,
    ListenerMail,
    RadioState,
    SavedTrack,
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


class RadioController:
    """Single source of truth for controlling Discord Local FM (see PLAN.md §2 & §3)."""

    def __init__(self, config: AppConfig, djs: dict[str, DJPersona]) -> None:
        self.config = config
        self.djs = dict(djs)
        self.state = RadioState(
            batch=config.batch.model_copy(), volume_percent=config.discord.default_volume_percent
        )
        if djs and self.state.active_dj_id not in djs:
            self.state.active_dj_id = next(iter(djs))
        self.gpu = GpuArbiter(self.state)
        self.request_queue: list[TrackRequest] = []
        self.mail_queue: list[ListenerMail] = []
        self._played_tracks: deque[tuple[Path, str]] = deque(maxlen=10)
        self._skip_handler: Callable[[], bool] | None = None
        self._news_handler: Callable[..., None] | None = None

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
        if data_dir.is_symlink() or data_dir.is_junction() or not source.is_relative_to(
            root / "tracks"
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

    def set_mood(self, mood: str, *, now: bool = False) -> str:
        mood = mood.strip()
        if not mood or len(mood) > 400 or any(ord(ch) < 32 for ch in mood):
            raise ValueError("曲調は1〜400文字の1行で指定してください")
        self.state.current_mood = mood
        if now:
            self.skip_track()
        return mood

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
