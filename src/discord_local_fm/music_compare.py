"""Compare two renders of one music-code stream without opening a live station."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import mkdtemp

from discord_local_fm.config import AppConfig
from discord_local_fm.core.gpu_arbiter import GpuArbiter
from discord_local_fm.core.models import LyricsMode, RadioState, TrackRequest
from discord_local_fm.core.music_worker import MusicWorker
from discord_local_fm.core.yue2_engine import _paths
from discord_local_fm.engines import resolve_engines


async def run_music_compare(
    config: AppConfig, data_dir: Path, *, arbiter: GpuArbiter | None = None
) -> dict:
    cfg = config.model_copy(deep=True)
    gpu = cfg.gpu
    if not gpu.yue2_enabled:
        raise ValueError("Set gpu.yue2_enabled to compare")
    gpu.acemusic_bin = resolve_engines(cfg).require("acemusic")
    if gpu.acemusic_backend != "am_server" and (
        gpu.acemusic_backend != "auto" or Path(gpu.acemusic_bin).stem.lower() != "am-server"
    ):
        raise ValueError("The comparison requires native am-server")
    _paths(gpu)

    data_dir = data_dir.absolute()
    cache = data_dir / "cache"
    for folder in (data_dir, cache):
        if folder.resolve() != folder or folder.is_junction():
            raise ValueError("Use a local data directory without links")
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix="music-ab-", dir=cache))
    comparison = run_dir / "cache" / "comparison"
    comparison.parent.mkdir(mode=0o700)
    worker = MusicWorker(gpu, arbiter or GpuArbiter(RadioState()), data_dir=run_dir)
    request = TrackRequest(
        request_id="music-comparison",
        mood="深夜のラジオ",
        duration_sec=30,
        lyrics_mode=LyricsMode.INSTRUMENTAL,
    )
    await worker.generate(
        request,
        "Warm late-night jazz trio, upright bass, brush drums, no vocals, instrumental",
        seed=1861,
        use_yue2=True,
        comparison_dir=comparison,
    )
    report = json.loads((comparison / "timings.json").read_text(encoding="utf-8"))
    return {
        **report,
        "sample_duration_sec": request.duration_sec,
        "directory": comparison.relative_to(data_dir).as_posix(),
    }
