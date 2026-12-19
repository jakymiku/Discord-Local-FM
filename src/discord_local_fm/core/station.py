"""The shared, lazy production graph for a local FM station."""

from __future__ import annotations

import asyncio
import secrets
import time
from datetime import datetime, timedelta
from pathlib import Path

from discord_local_fm.config import AppConfig
from discord_local_fm.core.bulletin import build_bulletin, render_bulletin, select_corner_items
from discord_local_fm.core.catalog import load_track_catalog, record_generated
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
from discord_local_fm.core.tts_engine import TtsResult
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
        self._bulletins: dict[Path, tuple[IntelItem, ...]] = {}
        self._nonfinal: set[Path] = set()
        self.current_bed: Path | None = None
        self.news_area: str | None = None
        self.news_category: str | None = None
        self.on_air_hashes: frozenset[str] = frozenset()

    def request_news(self, category: str | None = None, area: str | None = None) -> None:
        self.news_area = area
        self.news_category = category
        super().request_news()

    def remember(self, path: Path, seconds: float, bulletin: tuple[IntelItem, ...] = ()) -> None:
        # Bounded even when an output is skipped or superseded by a bulletin.
        self._durations[path] = seconds
        if bulletin:
            self._bulletins[path] = bulletin
        while len(self._durations) > 64:
            oldest = next(iter(self._durations))
            del self._durations[oldest]
            self._bulletins.pop(oldest, None)
            self._nonfinal.discard(oldest)

    def defer_ack(self, segment: ShowSegment) -> None:
        self._nonfinal.add(segment.audio_path)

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
            meta = load_track_catalog(self.data_dir).get(segment.audio_path.name)
            seconds = (
                meta.duration_sec if meta else self.controller.config.discord.default_track_duration
            )
        self._deadline = time.monotonic() + seconds if seconds is not None else None

    def remaining(self) -> float | None:
        return None if self._deadline is None else max(0.0, self._deadline - time.monotonic())

    def played(self, segment: ShowSegment) -> None:
        super().played(segment)
        self._deadline = None
        self.on_air_hashes = frozenset()
        if segment.kind == "news":
            items = self._bulletins.pop(segment.audio_path, ())
            if segment.audio_path in self._nonfinal:
                self._nonfinal.remove(segment.audio_path)
                return
            for item in items:
                self._intel.mark_read(item)


class Station:
    """One controller and one GPU gate for live requests, automatic shows and prebaking."""

    def __init__(self, runtime: LocalRuntime, data_dir: Path) -> None:
        self.runtime = runtime
        self.controller: RadioController = runtime.controller
        self.data_dir = data_dir
        self._yue2_next_instrumental: bool = False
        config = self.controller.config
        self._session = LLMSession(config.llm, self.controller.gpu, client=runtime.llm)
        self._baker = Prebaker(
            config,
            self.controller.gpu,
            planner=self._plan_show,
            music=self._prebake_music,
            music_engine=lambda: getattr(runtime.music, "last_engine", "ace"),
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

    def _choose_yue2(
        self, req: TrackRequest, *, prebake: bool, remaining: float | None = None
    ) -> tuple[bool, float | None]:
        gpu = self.controller.config.gpu
        if not gpu.yue2_enabled or not (gpu.yue2_prebake if prebake else gpu.yue2_live):
            return False, None

        has_vocals = req.lyrics_mode != LyricsMode.INSTRUMENTAL
        deadline = None
        if not prebake:
            if remaining is None:
                if not has_vocals:
                    return False, None
            elif remaining <= gpu.yue2_live_reserve_sec:
                return False, None
            else:
                deadline = time.monotonic() + remaining - gpu.yue2_live_reserve_sec

        if has_vocals or gpu.yue2_policy == "always":
            return True, deadline
        if gpu.yue2_policy == "vocals_only":
            return False, deadline

        use = self._yue2_next_instrumental
        self._yue2_next_instrumental = not use
        return use, deadline

    async def _prebake_music(
        self, req: TrackRequest, caption: str, *, lyrics: str | None = None
    ) -> Path:
        use, _ = self._choose_yue2(req, prebake=True)
        if use:
            return await self.runtime.music.generate(req, caption, lyrics=lyrics, use_yue2=True)
        return await self.runtime.music.generate(req, caption, lyrics=lyrics)

    async def _track(
        self, req: TrackRequest, caption: str, title: str, lyrics: str | None = None,
        *, is_request: bool = False,
    ) -> ShowSegment:
        self._live()
        remaining = self.scheduler.remaining()
        use, deadline = self._choose_yue2(req, prebake=False, remaining=remaining)
        self.scheduler.generating_yue2 = (
            use
            if self.controller.request_queue and self.controller.request_queue[0] is req
            else None
        )
        if use and deadline is not None:
            path = await self.runtime.music.generate(
                req, caption, lyrics=lyrics, use_yue2=True, yue2_deadline=deadline
            )
        elif use:
            path = await self.runtime.music.generate(req, caption, lyrics=lyrics, use_yue2=True)
        else:
            path = await self.runtime.music.generate(req, caption, lyrics=lyrics)
        path = resolve_audio_path(path, data_dir=self.data_dir)
        record_generated(
            self.data_dir,
            path,
            req,
            title,
            getattr(self.runtime.music, "last_engine", "yue2" if use else "ace"),
            is_request=is_request,
        )
        self.scheduler.remember(path, req.duration_sec)
        return ShowSegment(kind="track", audio_path=path, title=title)

    def _voice_path(self) -> Path:
        self._live()
        for folder in (self.data_dir / "voices", self.data_dir / "refs"):
            if folder.is_symlink() or folder.is_junction():
                raise ValueError("Linked speech directories are not supported")
        return self.data_dir / "voices" / f"live_{secrets.token_hex(12)}.wav"

    async def _speak_many(
        self, dj: DJPersona, texts: tuple[str, ...], style: str, bed: Path | None,
        *, bulletin: tuple[IntelItem, ...] = (),
    ) -> list[ShowSegment]:
        if len(texts) <= 1 or not hasattr(self.runtime.tts, "synthesize_many"):
            return [await self._speak(dj, text, style, bed, bulletin=bulletin) for text in texts]
        results = await self.runtime.tts.synthesize_many(
            [(text, self._voice_path()) for text in texts], dj,
            style_caption=style, remaining_sec=self.scheduler.remaining(),
        )
        return [self._speech_segment(dj, speech, bed, bulletin) for speech in results]

    async def _speak(
        self,
        dj: DJPersona,
        text: str,
        style: str,
        bed: Path | None,
        *,
        bulletin: tuple[IntelItem, ...] = (),
    ) -> ShowSegment:
        output = self._voice_path()
        speech = await self.runtime.tts.synthesize(
            text, dj, output, style_caption=style, remaining_sec=self.scheduler.remaining()
        )
        return self._speech_segment(dj, speech, bed, bulletin)

    def _speech_segment(
        self, dj: DJPersona, speech: TtsResult, bed: Path | None, bulletin: tuple[IntelItem, ...]
    ) -> ShowSegment:
        path = resolve_audio_path(speech.audio_path, data_dir=self.data_dir)
        self.scheduler.remember(path, speech.duration_sec, bulletin)
        return ShowSegment(
            kind="news" if bulletin else "announcement",
            title="ニュース・天気・交通"
            if len(bulletin) > 1
            else (clean_text(bulletin[0].title, 100) if bulletin else dj.name),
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
        track = await self._track(req, caption, title, lyrics, is_request=True)
        voice.bgm_path = track.audio_path
        return voice, track

    async def _batch(self, settings: BatchSettings) -> list[ShowSegment]:
        self._live()
        self._require_music()
        dj, mood = self._dj(), self.controller.state.current_mood
        queue = self.controller.mail_queue
        mails = queue[: settings.announcements_per_batch]
        remaining = self.scheduler.remaining()
        air_now = datetime.now().astimezone() + timedelta(
            seconds=min(max(remaining or 0.0, 0.0), 300.0)
        )
        plan = await self._session.run(
            lambda client: client.generate_batch(
                dj, settings, mood, mails=mails, intel=[], now=air_now
            )
        )
        if mood != self.controller.state.current_mood:
            return []
        tracks = []
        for song in plan.tracks:
            req = TrackRequest(
                request_id=f"live_{secrets.token_hex(8)}",
                mood=mood,
                duration_sec=self.controller.config.discord.default_track_duration,
            )
            tracks.append(await self._track(req, song.music_caption_en, song.title_ja))
            if mood != self.controller.state.current_mood:
                return []

            if self.controller.request_queue:
                break

        # Spread talks evenly, including non-integral ratios such as 4 songs : 2 talks.
        segments = []
        index = 0
        for i, track in enumerate(tracks, start=1):
            while index < i * len(plan.announcements) // len(plan.tracks):
                talk = plan.announcements[index]
                segments.append(
                    await self._speak(dj, talk.text, talk.style_caption, track.audio_path)
                )
                if mood != self.controller.state.current_mood:
                    return []
                index += 1
            segments.append(track)
        self._live()
        if (
            mails
            and len(tracks) == len(plan.tracks)
            and not plan.fallback
            and queue[: len(mails)] == mails
        ):
            del queue[: len(mails)]
            self.controller.get_status()
        return segments

    async def _news(self) -> ShowSegment | list[ShowSegment] | None:
        self._live()
        area, self.scheduler.news_area = self.scheduler.news_area, None
        category, self.scheduler.news_category = self.scheduler.news_category, None
        config = self.controller.config.intel
        if not config.enabled:
            return None
        target_parts = config.corner_target_parts
        items = []
        if area is None or category not in (None, "weather"):
            fetched = await self.runtime.intel.fetch()
            self._live()
            items = [
                item
                for item in fetched
                if item.source_hash not in self.scheduler.on_air_hashes
                and (area is None or item.category == category)
            ]
        if area is not None:
            forecast = await self.runtime.intel.fetch_weather_area(area)
            self._live()
            if forecast:
                items.insert(0, forecast)
            if category in (None, "weather"):
                target_parts = 1
                category = "weather"
            else:
                # The requested category is already filtered above. Include weather too.
                category = None
        short = config.bulletin_mode == "short"
        corner = () if short else select_corner_items(
            items, category=category,
            max_weather=1 if area is not None else config.corner_max_weather,
            max_news=config.corner_max_news,
        )
        candidates = build_bulletin(items if short else corner, category=category)
        bulletin = render_bulletin(candidates)
        if not corner and bulletin is None:
            return None
        dj = self._dj()
        remaining = self.scheduler.remaining()
        margin = self.controller.config.gpu.tts_safety_margin_sec
        try:
            if corner:
                # The scheduler can air a completed corner at a later track boundary.
                async with asyncio.timeout(120.0):
                    self._live()
                    enriched = await self.runtime.intel.fetch_article_bodies(corner)
                    self._live()
                    planned = await self._session.run(
                        lambda client: client.generate_news_corner(
                            dj,
                            enriched,
                            target_parts=target_parts,
                            now=datetime.now().astimezone()
                            + timedelta(seconds=min(max(remaining or 0.0, 0.0), 300.0) + 45.0),
                        )
                    )
                # The wire schema is more permissive than the live clip budget.
                # Only an explicit one-part target may air a single generated clip.
                if (
                    planned
                    and min(2, target_parts) <= len(planned.parts) <= 6
                    and (area is None or target_parts != 1 or len(planned.parts) == 1)
                    and all(50 <= len(part) <= 380 for part in planned.parts)
                ):
                    bulletin = planned
            elif short and remaining is not None and remaining - margin >= 5:
                async with asyncio.timeout(min(30.0, remaining - margin)):
                    planned = await self._session.run(
                        lambda client: client.plan_bulletin(dj, candidates)
                    )
                bulletin = planned or bulletin
        except (OSError, RuntimeError, TimeoutError, ValueError):
            pass  # Retain the extractive fallback. Cancellation still propagates.
        self._live()
        if bulletin is None:
            return None
        bed = self.scheduler.current_bed
        if bed is not None:
            try:
                bed = resolve_audio_path(bed, data_dir=self.data_dir)
            except ValueError:
                bed = None
        segments = await self._speak_many(
            dj, bulletin.parts or (bulletin.text,), dj.news_style_caption, bed,
            bulletin=bulletin.items,
        )
        for segment in segments[:-1]:
            self.scheduler.defer_ack(segment)
        return segments[0] if len(segments) == 1 else segments


def create_station(
    config: AppConfig, djs: dict[str, DJPersona], *, data_dir: Path = Path("data")
) -> Station:
    """Build without starting services, fetching news, or copying/loading any weights."""
    root = data_dir.resolve()
    return Station(build_local_runtime(config, djs, data_dir=root), root)
