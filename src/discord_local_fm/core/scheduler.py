"""Single-consumer, bounded radio playout queue with optional async producers."""

from __future__ import annotations

import asyncio
import logging
import random
import re
import time
import traceback
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path

from discord_local_fm.core.catalog import load_track_catalog
from discord_local_fm.core.controller import RadioController, format_eta, progress_row
from discord_local_fm.core.mixer import resolve_audio_path, track_candidates
from discord_local_fm.core.models import (
    BatchSettings,
    RadioMode,
    RequestProgress,
    ShowManifest,
    ShowSegment,
    TrackRequest,
)

BatchProducer = Callable[[BatchSettings], Awaitable[Sequence[ShowSegment]]]
RequestProducer = Callable[[TrackRequest, str], Awaitable[tuple[ShowSegment, ShowSegment]]]
NewsProducer = Callable[[], Awaitable[ShowSegment | Sequence[ShowSegment] | None]]
ShowLoader = Callable[[str], ShowManifest]

log = logging.getLogger(__name__)


def _error_location(exc: Exception) -> str:
    """Prefer the deepest package frame without formatting source or exception text."""
    internal = fallback = ""
    for frame, lineno in traceback.walk_tb(exc.__traceback__):
        fallback = f" ({Path(frame.f_code.co_filename).name}:{lineno})"
        module = frame.f_globals.get("__name__")
        if isinstance(module, str) and module.partition(".")[0] == "discord_local_fm":
            internal = fallback
    return internal or fallback


class Scheduler:
    """Use one consumer: call next_segment at boundaries, run prefetch during playback.

    A prepared priority slot wins over a prepared batch, then existing tracks. Only
    a cold start with no local audio awaits rendering. The host must drive prefetch
    while audio plays (and after new requests) for continuous generation.
    Async producers own generation and must use controller.gpu for GPU work. The batch
    producer returns one ordered batch. The request producer renders a spoken intro
    from the provided text and returns (announcement, requested track). The news
    producer returns one bulletin, or None when there is no new material.
    Without producers, this is an offline player for existing tracks and shows.
    """

    def __init__(
        self,
        controller: RadioController,
        *,
        data_dir: Path = Path("data"),
        batch_producer: BatchProducer | None = None,
        request_producer: RequestProducer | None = None,
        news_producer: NewsProducer | None = None,
        show_loader: ShowLoader | None = None,
    ) -> None:
        self.controller = controller
        self.data_dir = data_dir
        self._batch_producer = batch_producer
        self._request_producer = request_producer
        self._news_producer = news_producer
        self._show_loader = show_loader
        self._batch: deque[ShowSegment] = deque()
        self._priority: deque[ShowSegment] = deque()
        self._producing = asyncio.Lock()
        self._manual_news = False
        self._since_news = 0
        self._play_index = 0
        self._last_played: dict[Path, int] = {}
        self._show: ShowManifest | None = None
        self._show_index = 0

        self._generating_request: tuple[TrackRequest, float] | None = None
        self.generating_yue2: bool | None = None
        # Segment identity distinguishes repeated reservations of the same file.
        self._ready_requests: dict[int, TrackRequest] = {}
        self._library: dict[int, int] = {}
        self._playing_request: tuple[Path, TrackRequest] | None = None
        self._durations: dict[Path, float] = {}
        controller.data_dir = data_dir
        controller.set_mood_handler(self.clear_batch)
        controller.set_library_handler(self.enqueue_library_track)
        controller.set_progress_provider(self.request_progress)
        controller.remaining = lambda: self.remaining()

    def clear_batch(self) -> None:
        self._batch.clear()

    def remaining(self) -> float | None:
        return None

    def played(self, segment: ShowSegment) -> None:
        self._playing_request = None

    def enqueue_library_track(self, path: Path, title: str) -> ShowSegment:
        item = self._checked(ShowSegment(kind="track", audio_path=path, title=title))
        meta = load_track_catalog(self.data_dir).get(item.audio_path.name)
        self._library[id(item)] = meta.duration_sec if meta else 165
        self._priority.appendleft(item)
        return item

    def request_progress(self) -> list[RequestProgress]:
        rows = []
        if self._playing_request:
            rows.append(progress_row(self._playing_request[1], "playing", 0))
        wait = self.remaining() or 0
        producer_free = 0
        for item in self._priority:
            producer_free = wait
            req = self._ready_requests.get(id(item))
            if req:
                rows.append(progress_row(req, "ready", wait))
            fallback = (
                self.controller.config.discord.default_track_duration
                if item.kind == "track"
                else 15
            )
            duration = self._durations.get(item.audio_path, req.duration_sec if req else fallback)
            wait += self._library.get(id(item), duration)
        return rows + self.controller.pending_progress(
            wait, self._generating_request, self.generating_yue2, producer_free=producer_free
        )

    @property
    def _realtime(self) -> bool:
        return self.controller.state.mode == RadioMode.REALTIME

    def request_news(self) -> None:
        """Schedule a bulletin without splitting an intro from its requested song."""
        self._manual_news = True

    def _checked(self, segment: ShowSegment) -> ShowSegment:
        paths = {"audio_path": resolve_audio_path(segment.audio_path, data_dir=self.data_dir)}
        if segment.bgm_path is not None:
            paths["bgm_path"] = resolve_audio_path(segment.bgm_path, data_dir=self.data_dir)
        return segment.model_copy(update=paths)

    async def _prepare_priority(self) -> None:
        interval = self.controller.config.discord.news_interval_tracks
        periodic = self.controller.state.batch.announcements_per_batch > 0
        if (
            self._news_producer
            and not (self.controller.request_queue and self._request_producer)
            and (self._manual_news or (periodic and self._since_news >= interval))
        ):
            self._manual_news = False
            self._since_news = 0
            news = await self._news_producer()
            if not self._realtime:
                return
            if news:
                parts = (news,) if isinstance(news, ShowSegment) else news
                if any(item.kind != "news" for item in parts):
                    raise ValueError("Expected a news segment")
                # Validate every path before committing any part of the corner.
                self._priority.extend([self._checked(item) for item in parts])
                return

        requests = self.controller.request_queue
        if requests and self._request_producer:
            req = requests[0]
            theme = req.lyrics_theme or req.mood
            intro = f"{req.requester}さんからのリクエスト。テーマは「{theme}」です。"
            self._generating_request = (req, time.monotonic())
            log.info("⚙ リクエスト生成中")
            try:
                voice, track = await self._request_producer(req, intro)
            finally:
                self._generating_request = None
                self.generating_yue2 = None
            if not self._realtime or not requests or requests[0] is not req:
                return
            if voice.kind != "announcement" or track.kind != "track":
                raise ValueError("Expected an announcement and a requested track")
            # Only consume the request when both files are ready and safe.
            voice, track = self._checked(voice), self._checked(track)
            self._priority.extend((voice, track))
            self._ready_requests[id(track)] = req
            requests.pop(0)
            self.controller.get_status()
            eta = next(
                row.estimated_wait_sec
                for row in self.request_progress()
                if row.status == "ready" and row.request_id == req.request_id
            )
            log.info("✅ リクエスト作成完了（再生目安: %s）", format_eta(eta))

    async def prefetch(self) -> None:
        """Prepare at most one automatic batch plus one priority slot. Never double-submit."""
        if not self._realtime or self._producing.locked() or self._priority:
            return
        async with self._producing:
            try:
                await self._prepare_priority()
                if self._priority or self._batch or not self._realtime or not self._batch_producer:
                    return
                while True:
                    mood = self.controller.state.current_mood
                    batch = self.controller.state.batch.model_copy()
                    ready = await self._batch_producer(batch)
                    if not self._realtime:
                        return
                    if mood == self.controller.state.current_mood:
                        break
                    await self._prepare_priority()
                    if self._priority or not self._realtime:
                        return
                tracks = sum(item.kind == "track" for item in ready)
                voices = sum(item.kind == "announcement" for item in ready)
                if (
                    not 1 <= tracks <= batch.tracks_per_batch
                    or voices > batch.announcements_per_batch
                    or tracks + voices != len(ready)
                ):
                    raise ValueError("Unexpected auto-batch size or segment kind")
                self._batch.extend([self._checked(item) for item in ready])
                # A request might have arrived during a long auto generation.
                await self._prepare_priority()
            except Exception as exc:
                # A failed rendering must not stop audio or expose lyrics/tokens in logs.
                # Caller cancellation (CancelledError) intentionally propagates.
                log.warning(
                    "Radio producer unavailable: %s%s", type(exc).__name__, _error_location(exc)
                )

    def _from_show(self, show_id: str) -> ShowSegment | None:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", show_id):
            raise ValueError("Invalid show ID")
        if self._show is None or self._show.show_id != show_id:
            try:
                if self._show_loader is None:
                    from discord_local_fm.core.prebaker import load_manifest

                    show = load_manifest(show_id, data_dir=self.data_dir)
                else:
                    show = self._show_loader(show_id)
            except FileNotFoundError:
                return None
            if show.show_id != show_id or not show.segments:
                raise ValueError("Show ID mismatch or empty show")
            self._show, self._show_index = show, 0
        items = self._show.segments
        for _ in items:
            item = items[self._show_index]
            self._show_index = (self._show_index + 1) % len(items)
            try:
                return self._checked(item)
            except ValueError:
                continue  # File removed during playout.
        return None

    def _repeat(self) -> ShowSegment | None:
        config = self.controller.config.discord
        catalog = load_track_catalog(self.data_dir)
        paths = list(track_candidates(self.data_dir))
        if config.fallback_exclude_requests:
            requests = {name for name, meta in catalog.items() if meta.is_request or meta.theme}
            paths = [path for path in paths if path.name not in requests] or paths

        def order(path: Path) -> tuple[int, str | float]:
            tie = random.random() if config.fallback_track_order == "random" else path.name
            return self._last_played.get(path, -1), tie

        for path in sorted(paths, key=order):
            try:
                meta = catalog.get(path.name)
                return self._checked(
                    ShowSegment(
                        kind="track", audio_path=path, title=meta.title if meta else path.stem
                    )
                )
            except ValueError:
                continue
        return None

    def _take_ready(self) -> ShowSegment | None:
        while self._priority or self._batch:
            if not self._realtime and (
                not self._priority or id(self._priority[0]) not in self._library
            ):
                return None
            if self._priority:
                item = self._priority.popleft()
            else:
                item = self._batch.popleft()
                if (
                    item.kind == "announcement"
                    and not self.controller.state.batch.announcements_per_batch
                ):
                    continue
            self._library.pop(id(item), None)
            req = self._ready_requests.pop(id(item), None)
            try:
                checked = self._checked(item)
            except ValueError:
                continue
            if checked.kind == "news" and self._batch and self._batch[0].kind == "announcement":
                self._batch.popleft()  # Substitute only if the bulletin can actually play.
            if req:
                self._playing_request = (checked.audio_path, req)
            return checked
        return None

    def _available(self) -> ShowSegment | None:
        state = self.controller.state
        if ready := self._take_ready():
            return ready
        if state.mode == RadioMode.GAMEMODE and state.active_show_id is not None:
            return self._from_show(state.active_show_id) or self._repeat()
        self._show = None
        return self._repeat()

    async def next_segment(self) -> ShowSegment | None:
        """Advance playout. Return None if no safe, playable local source is available."""
        self._playing_request = None
        item = self._available()
        if item is None and self._realtime and not self._producing.locked():
            await self.prefetch()
            # Recheck mode *after* awaiting: the user can start a game mid-render.
            item = self._available()
        state = self.controller.state
        if item is None:
            state.current_track_title = None
        elif item.kind == "track":
            self._play_index += 1
            self._last_played[item.audio_path] = self._play_index
            state.current_track_title = item.title or item.audio_path.stem
            self.controller.record_played_track(item.audio_path, state.current_track_title)
            if self._realtime:
                self._since_news += 1
        else:
            state.last_tts_mode = item.tts_engine
        return item
