"""The shared, lazy production graph for a local FM station."""

from __future__ import annotations

import asyncio
import secrets
import time
from datetime import datetime
from pathlib import Path

from discord_local_fm.config import AppConfig
from discord_local_fm.core.bulletin import build_bulletin, render_bulletin
from discord_local_fm.core.controller import RadioController
from discord_local_fm.core.gpu_arbiter import GameModeError
from discord_local_fm.core.intel_fetcher import clean_text
from discord_local_fm.core.llm_session import LLMSession
from discord_local_fm.core.mixer import resolve_audio_path
from discord_local_fm.core.models import (
    BatchSettings,
    DJPersona,
    IntelItem,
    LyricsMode,
    RadioMode,
    ShowManifest,
    ShowSegment,
    TrackRequest,
)
from discord_local_fm.core.prebaker import Prebaker, ShowPlan, ShowScript, show_planner
from discord_local_fm.core.runtime import LocalRuntime, build_local_runtime
from discord_local_fm.core.scheduler import Scheduler
from discord_local_fm.engines import resolve_engines


class LiveScheduler(Scheduler):
    """The voice host calls started on play and played only on successful completion."""

    def __init__(self, station: Station) -> None:
        super().__init__(
            station.controller,
            data_dir=station.data_dir,
            batch_producer=station._batch,
            request_producer=station._request,
            news_producer=station._news,
            show_loader=station._baker.load,
        )
        self._intel = station.runtime.intel
        self._deadline: float | None = None
        self._durations: dict[Path, float] = {}
        self._bulletins: dict[Path, tuple[IntelItem, ...]] = {}
        self.current_bed: Path | None = None
        self.news_category: str | None = None
        self.on_air_hashes: frozenset[str] = frozenset()

    def request_news(self, category: str | None = None) -> None:
        self.news_category = category
        super().request_news()

    def remember(
        self, path: Path, seconds: float, bulletin: tuple[IntelItem, ...] = ()
    ) -> None:
        # Bounded even when an output is skipped or superseded by a bulletin.
        self._durations[path] = seconds
        if bulletin:
            self._bulletins[path] = bulletin
        while len(self._durations) > 64:
            oldest = next(iter(self._durations))
            del self._durations[oldest]
            self._bulletins.pop(oldest, None)

    def _checked(self, segment: ShowSegment) -> ShowSegment:
        if segment.kind == "news":
            for item in self._bulletins.get(segment.audio_path, ()):
                if item.category in {"rail", "highway"}:
                    age = datetime.now(tz=item.fetched_at.tzinfo) - item.fetched_at
                    if not 0 <= age.total_seconds() <= 900:
                        self._bulletins.pop(segment.audio_path, None)
                        raise ValueError("Traffic bulletin expired before playback")
        return super()._checked(segment)

    def started(self, segment: ShowSegment) -> None:
        self.on_air_hashes = frozenset(
            item.source_hash for item in self._bulletins.get(segment.audio_path, ())
        )
        if segment.kind == "track":
            self.current_bed = segment.audio_path
        else:
            self.current_bed = segment.bgm_path
        # A generated track's requested length is an estimate, not a decoded duration.
        seconds = self._durations.get(segment.audio_path)
        if seconds is None and segment.kind == "track":
            seconds = self.controller.config.discord.default_track_duration
        self._deadline = time.monotonic() + seconds if seconds is not None else None

    def remaining(self) -> float | None:
        return None if self._deadline is None else max(0.0, self._deadline - time.monotonic())

    def played(self, segment: ShowSegment) -> None:
        self._deadline = None
        self.on_air_hashes = frozenset()
        if segment.kind == "news":
            for item in self._bulletins.pop(segment.audio_path, ()):
                self._intel.mark_read(item)


class Station:
    """One controller and one GPU gate for live requests, automatic shows and prebaking."""

    def __init__(self, runtime: LocalRuntime, data_dir: Path) -> None:
        self.runtime = runtime
        self.controller: RadioController = runtime.controller
        self.data_dir = data_dir
        config = self.controller.config
        self._session = LLMSession(config.llm, self.controller.gpu, client=runtime.llm)
        self._baker = Prebaker(
            config,
            self.controller.gpu,
            planner=self._plan_show,
            music=self._prebake_music,
            tts=runtime.tts.synthesize,
            data_dir=data_dir,
        )
        self.scheduler = LiveScheduler(self)
        self.controller.set_news_handler(self.scheduler.request_news)

    def _dj(self, dj_id: str | None = None) -> DJPersona:
        selected = self.controller.state.active_dj_id if dj_id is None else dj_id
        return self.controller.djs[selected]

    def _live(self) -> None:
        # Also stop between stages if a prebake took over while awaiting I/O.
        if self.controller.state.mode != RadioMode.REALTIME:
            raise GameModeError("Live generation paused")

    def _require_music(self) -> None:
        # A playback-only station can run without ACE. Never let an unconfigured
        # subprocess search the current directory or PATH when production starts.
        config = self.controller.config
        binary = resolve_engines(config).require("acemusic")
        if binary != config.gpu.acemusic_bin:
            raise ValueError("ACE Music must be activated before generation")

    async def _plan_show(self, dj: DJPersona, plan: ShowPlan, mood: str) -> ShowScript:
        # Prebaker already holds the LLM slot for the entire script.
        return await self._session.run_in_slot(lambda client: show_planner(client)(dj, plan, mood))

    def list_shows(self) -> list[ShowManifest]:
        """Return replayable local show packs for the station UI."""
        return self._baker.list_shows()

    async def prebake(
        self, minutes: int | None = None, *, mood: str | None = None, dj_id: str | None = None
    ) -> ShowManifest:
        """Overrides apply only to this show. No live headlines in a replayable pack."""
        self._live()
        self._require_music()
        return await self._baker.bake(
            self._dj(dj_id),
            self.controller.state.current_mood if mood is None else mood,
            minutes=minutes,
        )

    async def _prebake_music(
        self, req: TrackRequest, caption: str, *, lyrics: str | None = None
    ) -> Path:
        gpu = self.controller.config.gpu
        if gpu.yue2_enabled and gpu.yue2_prebake:
            return await self.runtime.music.generate(req, caption, lyrics=lyrics, use_yue2=True)
        return await self.runtime.music.generate(req, caption, lyrics=lyrics)

    async def _track(
        self, req: TrackRequest, caption: str, title: str, lyrics: str | None = None
    ) -> ShowSegment:
        self._live()
        gpu = self.controller.config.gpu
        now = time.monotonic()
        remaining = self.scheduler.remaining()
        if (
            gpu.yue2_enabled and gpu.yue2_live
            and remaining is not None and remaining > gpu.yue2_live_reserve_sec
        ):
            path = await self.runtime.music.generate(
                req, caption, lyrics=lyrics, use_yue2=True,
                yue2_deadline=now + remaining - gpu.yue2_live_reserve_sec,
            )
        else:
            path = await self.runtime.music.generate(req, caption, lyrics=lyrics)
        path = resolve_audio_path(path, data_dir=self.data_dir)
        self.scheduler.remember(path, req.duration_sec)
        return ShowSegment(kind="track", audio_path=path, title=title)

    async def _speak(
        self,
        dj: DJPersona,
        text: str,
        style: str,
        bed: Path | None,
        *,
        bulletin: tuple[IntelItem, ...] = (),
    ) -> ShowSegment:
        self._live()
        for folder in (self.data_dir / "voices", self.data_dir / "refs"):
            if folder.is_symlink() or folder.is_junction():
                raise ValueError("Linked speech directories are not supported")
        output = self.data_dir / "voices" / f"live_{secrets.token_hex(12)}.wav"
        speech = await self.runtime.tts.synthesize(
            text, dj, output, style_caption=style, remaining_sec=self.scheduler.remaining()
        )
        path = resolve_audio_path(speech.audio_path, data_dir=self.data_dir)
        self.scheduler.remember(path, speech.duration_sec, bulletin)
        return ShowSegment(
            kind="news" if bulletin else "announcement",
            title="ニュース・天気・交通" if len(bulletin) > 1 else (
                clean_text(bulletin[0].title, 100) if bulletin else dj.name
            ),
            audio_path=path,
            bgm_path=bed,
            tts_engine=speech.mode,
        )

    async def _request(self, req: TrackRequest, intro: str) -> tuple[ShowSegment, ShowSegment]:
        self._live()
        self._require_music()
        dj = self._dj()
        lyrics = None
        if req.lyrics_mode == LyricsMode.AUTO:
            plan = await self._session.run(
                lambda client: client.generate_lyrics(req.mood, req.lyrics_theme or req.mood)
            )
            if plan.fallback:
                # Never claim that a generic fallback is the requested original lyric.
                raise RuntimeError("Requested lyrics unavailable")
            title, caption, lyrics = plan.title_ja, plan.music_caption_en, plan.lyrics
        else:
            instrumental = req.lyrics_mode == LyricsMode.INSTRUMENTAL
            caption = await self._session.run(
                lambda client: client.translate_caption(req.mood, instrumental=instrumental)
            )
            title = clean_text(req.lyrics_theme or req.mood, 100)
            # The worker reads CUSTOM from req.lyrics_text; never send it to the LLM.
        voice = await self._speak(dj, clean_text(intro, 300), dj.default_style_caption, None)
        track = await self._track(req, caption, title, lyrics)
        voice.bgm_path = track.audio_path
        return voice, track

    async def _batch(self, settings: BatchSettings) -> list[ShowSegment]:
        self._live()
        self._require_music()
        dj, mood = self._dj(), self.controller.state.current_mood
        queue = self.controller.mail_queue
        mails = queue[: settings.announcements_per_batch]
        plan = await self._session.run(
            lambda client: client.generate_batch(dj, settings, mood, mails=mails)
        )
        tracks = []
        for song in plan.tracks:
            req = TrackRequest(
                request_id=f"live_{secrets.token_hex(8)}",
                mood=mood,
                duration_sec=self.controller.config.discord.default_track_duration,
            )
            tracks.append(await self._track(req, song.music_caption_en, song.title_ja))

        # Spread talks evenly, including non-integral ratios such as 4 songs : 2 talks.
        segments = []
        index = 0
        for i, track in enumerate(tracks, start=1):
            while index < i * len(plan.announcements) // len(tracks):
                talk = plan.announcements[index]
                segments.append(
                    await self._speak(dj, talk.text, talk.style_caption, track.audio_path)
                )
                index += 1
            segments.append(track)
        self._live()
        if mails and not plan.fallback and queue[: len(mails)] == mails:
            del queue[: len(mails)]
            self.controller.get_status()
        return segments

    async def _news(self) -> ShowSegment | None:
        self._live()
        category, self.scheduler.news_category = self.scheduler.news_category, None
        if not self.controller.config.intel.enabled:
            return None
        items = await self.runtime.intel.fetch()
        self._live()
        candidates = build_bulletin(
            [item for item in items if item.source_hash not in self.scheduler.on_air_hashes],
            category=category,
        )
        bulletin = render_bulletin(candidates)
        if bulletin is None:
            return None
        dj = self._dj()
        # Leave room to render speech; if nothing is on air, use the fast grounded
        # template rather than add a cold LLM start before playback can resume.
        remaining = self.scheduler.remaining()
        margin = self.controller.config.gpu.tts_safety_margin_sec
        budget = min(30.0, remaining - margin) if remaining is not None else 0.0
        if budget >= 5:
            try:
                async with asyncio.timeout(budget):
                    planned = await self._session.run(
                        lambda client: client.plan_bulletin(dj, candidates)
                    )
                if planned is not None:
                    bulletin = planned
            except (OSError, RuntimeError, TimeoutError, ValueError):
                # Service missing, late or temporarily unavailable: retain the
                # original grounded wording. Cancellation is not swallowed.
                self._live()
        self._live()
        bed = self.scheduler.current_bed
        if bed is not None:
            try:
                bed = resolve_audio_path(bed, data_dir=self.data_dir)
            except ValueError:
                bed = None
        return await self._speak(
            dj, bulletin.text, dj.news_style_caption, bed, bulletin=bulletin.items
        )


def create_station(
    config: AppConfig, djs: dict[str, DJPersona], *, data_dir: Path = Path("data")
) -> Station:
    """Build without starting services, fetching news, or copying/loading any weights."""
    root = data_dir.resolve()
    return Station(build_local_runtime(config, djs, data_dir=root), root)
