"""Compose the local adapters without opening any connection or starting a worker."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from discord_local_fm.config import AppConfig
from discord_local_fm.core.controller import RadioController
from discord_local_fm.core.intel_fetcher import IntelFetcher
from discord_local_fm.core.llm_client import LLMClient
from discord_local_fm.core.models import DJPersona
from discord_local_fm.core.music_worker import MusicWorker
from discord_local_fm.core.tts_engine import TtsEngine


@dataclass(frozen=True, slots=True)
class LocalRuntime:
    """Generation adapters share the controller's GPU gate.

    The language client does not own its server. A production caller must arrange
    server startup and unload within the language-model slot before calling it.
    """

    controller: RadioController
    music: MusicWorker
    tts: TtsEngine
    intel: IntelFetcher
    llm: LLMClient


def build_local_runtime(
    config: AppConfig,
    djs: dict[str, DJPersona],
    *,
    data_dir: Path = Path("data"),
) -> LocalRuntime:
    controller = RadioController(config, djs)
    return LocalRuntime(
        controller=controller,
        music=MusicWorker(config.gpu, controller.gpu, data_dir=data_dir),
        tts=TtsEngine(config, controller.gpu, refs_dir=data_dir / "refs"),
        intel=IntelFetcher(
            config.intel,
            cache_dir=data_dir / "cache",
            enable_lightpanda=config.intel.enabled and config.intel.lightpanda_enabled,
        ),
        llm=LLMClient(config.llm),
    )
