"""Build a show in three passes; publish only complete, playable manifests."""

from __future__ import annotations

import inspect
import os
import re
import secrets
import stat
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, Protocol

from pydantic import BaseModel, Field

from discord_local_fm.config import AppConfig, PrebakeConfig
from discord_local_fm.core.catalog import record_generated
from discord_local_fm.core.gpu_arbiter import GameModeError, GpuArbiter
from discord_local_fm.core.llm_client import Announcement, LLMClient, TrackPlan
from discord_local_fm.core.mixer import resolve_audio_path
from discord_local_fm.core.models import (
    BatchSettings,
    DJPersona,
    GpuSlot,
    RadioMode,
    ShowManifest,
    ShowSegment,
    TrackRequest,
)
from discord_local_fm.core.tts_engine import TtsResult

_MAX_TRACKS_PER_MINUTE = 60 // 30  # Minimum TrackRequest duration is 30 seconds.
_MAX_TALKS_PER_TRACK = 10
_MAX_TRACKS = 720 * _MAX_TRACKS_PER_MINUTE
_MAX_TALKS = _MAX_TRACKS * _MAX_TALKS_PER_TRACK
_MAX_BYTES = 8 * 1024 * 1024
type Talk = Literal["announcement"]


@dataclass(frozen=True, slots=True)
class ShowPlan:
    """Music covers the target even without speech. Talk breaks add airtime."""

    durations: tuple[int, ...]
    talks: tuple[tuple[Talk, ...], ...]  # Intros before each track, in playback order.

    @property
    def track_count(self) -> int:
        return len(self.durations)

    @property
    def talk_count(self) -> int:
        return sum(map(len, self.talks))


def plan_show(
    minutes: int,
    *,
    track_duration: int = 165,
    news_interval_tracks: int = 3,
    batch: BatchSettings | None = None,
) -> ShowPlan:
    """Spread spare seconds across tracks instead of requesting a tiny final track."""
    PrebakeConfig.model_validate({"default_minutes": minutes}, strict=True)
    if type(track_duration) is not int or not 30 <= track_duration <= 600:
        raise ValueError("Invalid track duration")
    # Retain interval validation for callers. Replayable shows have no live headlines.
    if type(news_interval_tracks) is not int or not 1 <= news_interval_tracks <= 20:
        raise ValueError("Invalid news interval")
    settings = BatchSettings.model_validate((batch or BatchSettings()).model_dump(), strict=True)
    n, m = settings.tracks_per_batch, settings.announcements_per_batch
    seconds = minutes * 60
    count = (seconds + track_duration - 1) // track_duration
    duration, extra = divmod(seconds, count)
    talks: list[tuple[Talk, ...]] = []
    for i in range(1, count + 1):
        due = i * m // n - (i - 1) * m // n
        talks.append(("announcement",) * due)
    return ShowPlan(tuple(duration + (i < extra) for i in range(count)), tuple(talks))


class ShowScript(BaseModel):
    """Same validated items as a live batch, with bounds for a whole show."""

    tracks: list[TrackPlan] = Field(min_length=1, max_length=_MAX_TRACKS)
    announcements: list[Announcement] = Field(max_length=_MAX_TALKS)


type Planner = Callable[[DJPersona, ShowPlan, str], Awaitable[ShowScript]]
type Progress = Callable[[str, int, int], Awaitable[None] | None]


class SpeechJob(Protocol):
    async def __call__(
        self, text: str, dj: DJPersona, output_path: Path, *, style_caption: str, force_full: bool
    ) -> TtsResult: ...


def show_planner(client: LLMClient) -> Planner:
    """Plan in one LLM slot, keeping each request within the live API's 10/10 cap.

    This adapter does not own a model process or fetch live news. A production
    planner must own server setup and teardown *inside* its call.
    """

    async def plan(dj: DJPersona, schedule: ShowPlan, mood: str) -> ShowScript:
        tracks, announcements = [], []
        start = 0
        while start < schedule.track_count:
            end, talks = start, 0
            for slots in schedule.talks[start : start + 10]:
                if talks + len(slots) > 10:
                    break
                talks += len(slots)
                end += 1
            batch = BatchSettings(tracks_per_batch=end - start, announcements_per_batch=talks)
            result = await client.generate_batch(dj, batch, mood)
            if result.fallback:
                raise RuntimeError("Cannot prebake a full show from a fallback script")
            tracks.extend(result.tracks)
            announcements.extend(result.announcements)
            start = end
        return ShowScript(tracks=tracks, announcements=announcements)

    return plan


def _check_inputs(dj_id: str, mood: str) -> None:
    if not re.fullmatch(r"[\w-]{1,64}", dj_id):
        raise ValueError("Invalid DJ ID")
    if not isinstance(mood, str) or not mood.strip() or len(mood) > 400 or "\x00" in mood:
        raise ValueError("Invalid mood")


def _directory(root: Path, name: str) -> Path:
    path = root / name
    if path.is_symlink() or path.is_junction():
        raise ValueError("Linked show directories are not supported")
    if path.exists() and not path.is_dir():
        raise NotADirectoryError(path)
    return path


def _validate_manifest(show: ShowManifest, root: Path) -> None:
    _check_inputs(show.dj_id, show.mood)
    PrebakeConfig(default_minutes=show.target_minutes)
    tracks = sum(s.kind == "track" for s in show.segments)
    if (
        not 1 <= tracks <= show.target_minutes * _MAX_TRACKS_PER_MINUTE
        or len(show.segments) - tracks > tracks * _MAX_TALKS_PER_TRACK
    ):
        raise ValueError("Invalid show length")
    checked: set[Path] = set()
    for segment in show.segments:
        if not -15 <= segment.ducking_db <= -12:
            raise ValueError("Invalid ducking level")
        for path in (segment.audio_path, segment.bgm_path):
            if path is not None and path not in checked:
                if (
                    path.anchor
                    or not path.parts
                    or path.parts[0] not in {"tracks", "voices", "jingles"}
                ):
                    raise ValueError("Expected a data-relative media path")
                resolve_audio_path(path, data_dir=root)
                checked.add(path)


def load_manifest(show_id: str, data_dir: Path = Path("data")) -> ShowManifest:
    """Load by ID only, never a path. Recheck all assets at playback time."""
    if not isinstance(show_id, str) or not re.fullmatch(
        r"show_[0-9]{8}_[0-9]{4}(?:_[a-f0-9]{8})?", show_id
    ):
        raise ValueError("Invalid show ID")
    root = data_dir.resolve()
    path = _directory(root, "shows") / f"{show_id}.json"
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise ValueError("Expected a regular manifest file")
    with path.open("rb") as f:
        raw = f.read(_MAX_BYTES + 1)
    if len(raw) > _MAX_BYTES:
        raise ValueError("Manifest too large")
    show = ShowManifest.model_validate_json(raw, strict=True)
    if show.show_id != show_id:
        raise ValueError("Show ID mismatch")
    _validate_manifest(show, root)
    return show


def _publish(show: ShowManifest, root: Path) -> None:
    _validate_manifest(show, root)
    directory = _directory(root, "shows")
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as staging:
        temp = Path(staging) / "manifest.tmp"
        base = show.show_id
        for _ in range(4):
            raw = show.model_dump_json(indent=2).encode()
            if len(raw) > _MAX_BYTES:
                raise ValueError("Manifest too large")
            temp.write_bytes(raw)
            try:
                # Same-volume, atomic no-clobber publication, including on NTFS.
                target = directory / f"{show.show_id}.json"
                if os.name == "nt":
                    temp.rename(target)
                else:
                    target.hardlink_to(temp)
                return
            except FileExistsError:
                show.show_id = f"{base}_{secrets.token_hex(4)}"
        raise FileExistsError("Could not allocate a unique show ID")


class Prebaker:
    """Pass bound MusicWorker.generate and TtsEngine.synthesize methods.

    Both workers acquire the shared GPU gate themselves. Only the injected
    planner receives its slot here. No model, network or GPU work on construction.
    """

    def __init__(
        self,
        config: AppConfig,
        arbiter: GpuArbiter,
        *,
        planner: Planner,
        music: Callable[[TrackRequest, str], Awaitable[Path]],
        music_engine: Callable[[], str] = lambda: "ace",
        tts: SpeechJob,
        data_dir: Path = Path("data"),
    ) -> None:
        self.music_engine = music_engine
        self.config, self.arbiter = config, arbiter
        self.planner, self.music, self.tts = planner, music, tts
        self.data_dir = data_dir.resolve()

    def list_shows(self) -> list[ShowManifest]:
        """Read finished shows newest first, skipping broken and linked files."""
        try:
            directory = _directory(self.data_dir.resolve(), "shows")
            candidates = sorted(directory.glob("show_*.json"), reverse=True)
        except (OSError, ValueError):
            return []
        shows = []
        # Cap disk work per list action, even on a very old archive.
        for candidate in candidates[:100]:
            try:
                shows.append(self.load(candidate.stem))
            except (OSError, ValueError):
                continue
        return sorted(
            shows, key=lambda show: (show.created_at.isoformat(), show.show_id), reverse=True
        )

    def load(self, show_id: str) -> ShowManifest:
        return load_manifest(show_id, self.data_dir)

    async def bake(
        self,
        dj: DJPersona,
        mood: str,
        *,
        minutes: int | None = None,
        progress: Progress | None = None,
    ) -> ShowManifest:
        state = self.arbiter.state
        if self.arbiter.gamemode_enabled:
            raise GameModeError("Cannot prebake in game mode")
        if state.mode == RadioMode.PREBAKING:
            raise RuntimeError("A show is already being prepared")
        _check_inputs(dj.dj_id, mood)
        minutes = self.config.prebake.default_minutes if minutes is None else minutes
        schedule = plan_show(
            minutes,
            track_duration=self.config.discord.default_track_duration,
            news_interval_tracks=self.config.discord.news_interval_tracks,
            batch=state.batch,
        )
        root = self.data_dir
        for name in ("shows", "tracks", "voices"):
            _directory(root, name)

        async def step(stage: str, done: int, total: int) -> None:
            if progress:
                callback = progress(stage, done, total)
                if inspect.isawaitable(callback):
                    await callback
            if state.mode != RadioMode.PREBAKING:
                raise GameModeError("Prebake interrupted by game mode")

        state.mode = RadioMode.PREBAKING
        try:
            script = await self.arbiter.run(GpuSlot.LLM, lambda: self.planner(dj, schedule, mood))
            if (len(script.tracks), len(script.announcements)) != (
                schedule.track_count,
                schedule.talk_count,
            ):
                raise ValueError("Incomplete show script")
            await step("llm", 1, 1)

            nonce = secrets.token_hex(8)
            tracks = []
            for i, track in enumerate(script.tracks):
                request = TrackRequest(
                    request_id=f"show_{nonce}_{i}", mood=mood, duration_sec=schedule.durations[i]
                )
                audio = await self.music(request, track.music_caption_en)
                path = resolve_audio_path(audio, data_dir=root).relative_to(root)
                record_generated(root, path, request, track.title_ja, self.music_engine())
                tracks.append(ShowSegment(kind="track", audio_path=path, title=track.title_ja))
                await step("music", i + 1, schedule.track_count)

            segments = []
            index = 0
            for track, slots in zip(tracks, schedule.talks, strict=True):
                for kind in slots:
                    talk = script.announcements[index]
                    output = _directory(root, "voices") / f"show_{nonce}_{index}.wav"
                    result = await self.tts(
                        talk.text,
                        dj,
                        output,
                        style_caption=talk.style_caption,
                        force_full=True,
                    )
                    if result.mode != "full":
                        raise ValueError("Prebaked speech must use full TTS")
                    path = resolve_audio_path(result.audio_path, data_dir=root).relative_to(root)
                    segments.append(
                        ShowSegment(
                            kind=kind,
                            audio_path=path,
                            bgm_path=track.audio_path,
                            title=dj.name,
                            tts_engine="full",
                        )
                    )
                    index += 1
                    await step("tts", index, schedule.talk_count)
                segments.append(track)

            now = datetime.now()
            show = ShowManifest(
                show_id=now.strftime("show_%Y%m%d_%H%M"),
                created_at=now,
                target_minutes=minutes,
                dj_id=dj.dj_id,
                mood=mood,
                segments=segments,
            )
            _publish(show, root)
            return show
        finally:
            if state.mode == RadioMode.PREBAKING:
                state.mode = RadioMode.REALTIME
