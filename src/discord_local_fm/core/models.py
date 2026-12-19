"""Shared Pydantic data contracts across Core, TUI, Discord Bot, and MCP."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class LyricsMode(StrEnum):
    INSTRUMENTAL = "instrumental"
    AUTO = "auto"
    CUSTOM = "custom"


class BatchProfile(StrEnum):
    RESPONSIVE = "responsive"
    BALANCED = "balanced"
    LOW_LOAD = "low_load"
    CUSTOM = "custom"


class RadioMode(StrEnum):
    REALTIME = "realtime"
    GAMEMODE = "gamemode"
    PREBAKING = "prebaking"


class GpuSlot(StrEnum):
    IDLE = "idle"
    MUSIC = "slot_a_music"
    LLM = "slot_b_llm"
    TTS = "slot_c_tts"


class BatchSettings(BaseModel):
    profile: BatchProfile = BatchProfile.BALANCED
    tracks_per_batch: int = Field(default=2, ge=1, le=10)
    announcements_per_batch: int = Field(default=2, ge=0, le=10)

    @classmethod
    def from_profile(cls, profile: BatchProfile) -> BatchSettings:
        presets = {
            BatchProfile.RESPONSIVE: (1, 1),
            BatchProfile.BALANCED: (2, 2),
            BatchProfile.LOW_LOAD: (4, 2),
        }
        tracks, announcements = presets.get(profile, (2, 2))
        return cls(
            profile=profile,
            tracks_per_batch=tracks,
            announcements_per_batch=announcements,
        )


class DJPersona(BaseModel):
    dj_id: str
    name: str
    voice_caption: str
    default_style_caption: str
    news_style_caption: str
    persona_prompt: str
    ref_wav_path: Path | None = None


class TrackRequest(BaseModel):
    request_id: str
    mood: str
    lyrics_mode: LyricsMode = LyricsMode.INSTRUMENTAL
    lyrics_theme: str | None = None
    lyrics_text: str | None = None
    requester: str = "listener"
    duration_sec: int = Field(default=165, ge=30, le=600)
    created_at: datetime = Field(default_factory=datetime.now)


class TrackMetadata(BaseModel):
    is_request: bool = False
    filename: str
    title: str
    mood: str
    theme: str | None = None
    lyrics_mode: LyricsMode = LyricsMode.INSTRUMENTAL
    duration_sec: int = Field(default=165, ge=1, le=3600)
    engine: Literal["ace", "yue2", "unknown"] = "unknown"
    created_at: datetime = Field(default_factory=datetime.now)

    @field_validator("filename")
    @classmethod
    def basename(cls, value: str) -> str:
        if not value or value in {".", ".."} or any(c in value for c in "/\\:\0"):
            raise ValueError("Expected a track filename")
        return value


class RequestProgress(BaseModel):
    request_id: str
    title: str
    mood: str
    requester: str
    lyrics_mode: LyricsMode = LyricsMode.INSTRUMENTAL
    duration_sec: int = 165
    status: Literal["queued", "generating", "ready", "playing"]
    estimated_wait_sec: int | None = None


class ListenerMail(BaseModel):
    sender: str
    message: str
    created_at: datetime = Field(default_factory=datetime.now)


class IntelItem(BaseModel):
    category: Literal["weather", "rail", "highway", "general", "game", "tech", "ai"]
    title: str
    summary: str
    source_url: str | None = None
    source_hash: str
    fetched_at: datetime = Field(default_factory=datetime.now)


class SavedTrack(BaseModel):
    title: str
    audio_path: Path
    favorite_path: Path
    filename: str
    size_bytes: int


class ShowSegment(BaseModel):
    kind: Literal["track", "announcement", "news"]
    audio_path: Path
    bgm_path: Path | None = None
    ducking_db: float = -13.0
    title: str = ""
    tts_engine: Literal["full", "turbo", "none"] = "none"


class ShowManifest(BaseModel):
    show_id: str
    created_at: datetime = Field(default_factory=datetime.now)
    target_minutes: int
    dj_id: str
    mood: str
    segments: list[ShowSegment] = Field(default_factory=list)


class RadioState(BaseModel):
    volume_percent: int = Field(default=70, ge=10, le=150)
    mode: RadioMode = RadioMode.REALTIME
    active_gpu_slot: GpuSlot = GpuSlot.IDLE
    active_dj_id: str = "dj_1"
    current_mood: str = "lo-fi chill radio, soft drums, warm keys, gentle bass"
    current_track_title: str | None = None
    batch: BatchSettings = Field(default_factory=BatchSettings)
    last_tts_mode: Literal["full", "turbo", "none"] = "none"
    last_tts_rtf: float | None = None
    queued_requests: int = 0
    queued_mails: int = 0
    active_show_id: str | None = None
