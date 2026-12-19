"""TOML configuration loader and validator for Discord Local FM."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal

from pydantic import BaseModel, Field, field_validator

from discord_local_fm.core.models import BatchProfile, BatchSettings, DJPersona


class UiConfig(BaseModel):
    default_tui: bool = True


class GuildEntry(BaseModel):
    id: int = Field(gt=0, lt=2**64)
    name: str = Field(min_length=1, max_length=80)


class DiscordConfig(BaseModel):
    fallback_track_order: Literal["sequential", "random"] = "sequential"
    fallback_exclude_requests: bool = False
    guilds: list[GuildEntry] = Field(default_factory=list)
    admin_user_ids: list[Annotated[int, Field(gt=0, lt=2**64)]] = Field(default_factory=list)
    idle_disconnect_sec: int = Field(default=60, ge=0, le=3600)
    default_volume_percent: int = Field(default=70, ge=10, le=150)
    guild_id: int = Field(default=0, ge=0, lt=2**64)
    default_track_duration: int = Field(default=165, ge=30, le=600)
    news_interval_tracks: int = Field(default=3, ge=1, le=20)
    default_mood: str = Field(
        default="lo-fi chill radio, soft drums, warm keys, gentle bass",
        min_length=1,
        max_length=400,
    )

    @field_validator("default_mood")
    @classmethod
    def validate_mood(cls, mood: str) -> str:
        if not mood.strip() or any(ord(c) < 32 or 127 <= ord(c) <= 159 for c in mood):
            raise ValueError("曲調は1〜400文字の1行で指定してください")
        return mood.strip()


class McpConfig(BaseModel):
    enabled: bool = True
    transport: Literal["stdio", "streamable-http"] = "streamable-http"
    host: str = "127.0.0.1"
    port: int = Field(default=8765, ge=1024, le=65535)
    auth_token: str = ""


def recommended_yue2_reserve_sec(
    ace_sec_per_min: float, yue2_sec_per_min: float, duration_sec: int
) -> float:
    """Advisory 75% generation budget, bounded to the configurable live reserve."""
    return min(300.0, max(5.0, (ace_sec_per_min + yue2_sec_per_min) * duration_sec / 60 * 0.75))


class GpuConfig(BaseModel):
    ffmpeg_bin: Path | None = None
    ace_estimated_sec_per_min: float = Field(default=18.0, ge=1.0, le=600.0)
    yue2_estimated_sec_per_min: float = Field(default=48.0, ge=1.0, le=600.0)
    acemusic_bin: str = "acemusic"
    acemusic_backend: Literal["auto", "acemusic_cli", "am_server"] = "auto"
    acemusic_device: str | None = None
    acemusic_extra_lib_dirs: list[Path] = Field(default_factory=list)
    acemusic_mp3_bitrate: int = Field(default=128, ge=64, le=320)
    acemusic_models_dir: Path | None = None
    acemusic_low_vram: bool = True
    acemusic_staged: bool = True
    tts_safety_margin_sec: float = Field(default=25.0, ge=5.0)
    yue2_enabled: bool = False
    yue2_prebake: bool = False
    yue2_live: bool = False
    yue2_policy: Literal["alternate", "always", "vocals_only"] = "alternate"
    yue2_bin: Path | None = None
    yue2_model_path: Path | None = None
    yue2_vae_path: Path | None = None
    yue2_device: str | None = None
    yue2_timeout_sec: int = Field(default=600, ge=1, le=1800)
    yue2_live_reserve_sec: float = Field(default=25.0, ge=5.0, le=300.0)


class LlmConfig(BaseModel):
    backend: Literal["polystrata", "llama_server"] = "polystrata"
    base_url: str = "http://127.0.0.1:8080/v1"
    model: str = "Qwen4-35B-A3B-Enpitsu-JA-v2.1"
    model_path: Path | None = None
    llama_server_bin: Path | None = None
    polystrata_dir: Path | None = None
    polystrata_vram_reserve_mib: int = Field(default=768, ge=0)
    polystrata_threads: int = Field(default=8, ge=0)
    ram_experts_mib: int = Field(default=6144, ge=1024)
    logit_bias_path: Path | None = None
    temperature: float = Field(default=0.6, ge=0.0, le=2.0)
    min_p: float = Field(default=0.05, ge=0.0, le=1.0)
    presence_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    reasoning_budget_tokens: int = Field(default=1024, ge=0, le=8192)
    reasoning_loop_recovery: Literal["off", "stop", "recover", "wrap"] = "wrap"


class TtsConfig(BaseModel):
    sentence_pause_sec: float = Field(default=0.35, ge=0.0, le=2.0)
    irodori_infer_py: Path | None = None
    irodori_python: Path | None = None
    full_checkpoint: str = "Aratako/Irodori-TTS-v5-Small"
    turbo_checkpoint: str = "Aratako/Irodori-TTS-v5-Small-MF"
    full_checkpoint_path: Path | None = None
    turbo_checkpoint_path: Path | None = None
    prefer_full: bool = False
    use_ref_for_full: bool = True
    ref_num_candidates: int = Field(default=6, ge=1, le=8)
    full_cfg_scale_speaker: float | None = Field(default=3.0, ge=0.0, le=15.0)


class PrebakeConfig(BaseModel):
    default_minutes: int = Field(default=120, ge=10, le=720)
    always_use_full_tts: bool = True


class IntelConfig(BaseModel):
    enabled: bool = False
    bulletin_mode: Literal["corner", "short"] = "corner"
    corner_target_parts: int = Field(default=5, ge=1, le=6)
    corner_max_weather: int = Field(default=5, ge=0, le=5)
    corner_max_news: int = Field(default=4, ge=0, le=6)
    rustxng_url: str = "http://127.0.0.1:29483"
    rustxng_bin: Path | None = None
    lightpanda_bin: str = "lightpanda"
    lightpanda_enabled: bool = False
    weather_scope: Literal["major_cities", "national"] = "major_cities"
    rail_scope: str = "national_shinkansen_and_major"
    highway_scope: str = "national_congestion_and_closure"
    news_categories: list[str] = Field(default_factory=lambda: ["general", "game", "tech", "ai"])


class AppConfig(BaseModel):
    ui: UiConfig = Field(default_factory=UiConfig)
    discord: DiscordConfig = Field(default_factory=DiscordConfig)
    batch: BatchSettings = Field(default_factory=BatchSettings)
    mcp: McpConfig = Field(default_factory=McpConfig)
    gpu: GpuConfig = Field(default_factory=GpuConfig)
    llm: LlmConfig = Field(default_factory=LlmConfig)
    tts: TtsConfig = Field(default_factory=TtsConfig)
    prebake: PrebakeConfig = Field(default_factory=PrebakeConfig)
    intel: IntelConfig = Field(default_factory=IntelConfig)


MODEL_REFERENCE_FIELDS = (
    ("gpu", "acemusic_models_dir"),
    ("gpu", "yue2_model_path"),
    ("gpu", "yue2_vae_path"),
    ("llm", "model_path"),
    ("tts", "full_checkpoint_path"),
    ("tts", "turbo_checkpoint_path"),
)


def check_model_reference(path: Path, *, directory: bool = False) -> Path:
    """Verify a configured local input; never download, move or copy weights."""
    path = path.expanduser()
    if PureWindowsPath(path).drive.startswith("\\"):
        raise ValueError("Network and device paths are not supported")
    resolved = path.absolute()
    if directory:
        if not resolved.is_dir():
            raise ValueError("Expected an existing model directory")
    elif not resolved.is_file() or not resolved.stat().st_size:
        raise ValueError("Expected an existing nonempty model file")
    return resolved


def load_app_config(path: Path) -> AppConfig:
    with path.open("rb") as f:
        raw = tomllib.load(f)
    # TOML has no null; omission restores the numeric default.
    tts = raw.get("tts")
    if isinstance(tts, dict) and tts.get("full_cfg_scale_speaker") == "off":
        tts["full_cfg_scale_speaker"] = None
    batch = raw.get("batch")
    if isinstance(batch, dict) and (profile := batch.get("profile", "balanced")) != "custom":
        preset = BatchSettings.from_profile(BatchProfile(profile))
        for k in ("tracks_per_batch", "announcements_per_batch"):
            batch.setdefault(k, getattr(preset, k))
        if any(
            batch[k] != getattr(preset, k) for k in ("tracks_per_batch", "announcements_per_batch")
        ):
            # Preserve numerical overrides without displaying a misleading preset label.
            batch["profile"] = "custom"
    config = AppConfig.model_validate(raw)
    # The same config works regardless of the process working directory.
    for section, field in (
        *MODEL_REFERENCE_FIELDS,
        ("gpu", "ffmpeg_bin"),
        ("tts", "irodori_infer_py"),
        ("tts", "irodori_python"),
        ("gpu", "yue2_bin"),
        ("llm", "polystrata_dir"),
        ("llm", "llama_server_bin"),
        ("llm", "logit_bias_path"),
        ("intel", "rustxng_bin"),
    ):
        owner = getattr(config, section)
        selected = getattr(owner, field)
        if selected is not None:
            selected = selected.expanduser()
            setattr(
                owner,
                field,
                selected if selected.is_absolute() else path.absolute().parent / selected,
            )
    config.gpu.acemusic_extra_lib_dirs = [
        path.absolute().parent / directory.expanduser()
        for directory in config.gpu.acemusic_extra_lib_dirs
    ]
    return config


def save_app_config(config: AppConfig, path: Path) -> None:
    """Write the flat settings tables and guild array without runtime credentials."""
    data = config.model_dump(mode="json", exclude_none=True)
    data["mcp"]["auth_token"] = ""
    if config.tts.full_cfg_scale_speaker is None:
        data["tts"]["full_cfg_scale_speaker"] = "off"
    guilds = data["discord"].pop("guilds")
    lines = []
    for section, values in data.items():
        lines.append(f"[{section}]")
        for key, value in values.items():
            # Scalars and homogeneous scalar lists share JSON's basic string syntax.
            literal = json.dumps(value, ensure_ascii=False, allow_nan=False)
            lines.append(f"{key} = {literal}")
        lines.append("")
        if section == "discord":
            for guild in guilds:
                lines.extend(
                    [
                        "[[discord.guilds]]",
                        f"id = {guild['id']}",
                        f"name = {json.dumps(guild['name'], ensure_ascii=False)}",
                        "",
                    ]
                )
    content = "\n".join(lines).replace("\x7f", r"\u007f")
    tmp = NamedTemporaryFile(dir=path.parent, delete=False)
    staged = Path(tmp.name)
    try:
        with tmp:
            tmp.write(content.encode("utf-8"))
        load_app_config(staged)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def load_dj_personas(path: Path) -> dict[str, DJPersona]:
    with path.open("rb") as f:
        raw = tomllib.load(f)
    djs_raw = raw.get("djs", {})
    personas: dict[str, DJPersona] = {}
    for dj_id, payload in djs_raw.items():
        personas[dj_id] = DJPersona(dj_id=dj_id, **payload)
    return personas
