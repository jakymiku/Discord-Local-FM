"""Local track metadata. Only validated media on disk is playable."""

import json
import logging
import stat
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

from .mixer import _check_local, _local_stat, resolve_audio_path, track_candidates
from .models import TrackMetadata, TrackRequest

_lock = Lock()


def _catalog_path(data_dir: Path, *, create: bool = False) -> Path:
    root = data_dir.absolute()
    folder = root / "tracks"
    _check_local(folder)
    if create:
        root.mkdir(parents=True, exist_ok=True)
    _local_stat(root)
    if create:
        folder.mkdir(exist_ok=True)
    _local_stat(folder)
    path = folder / "catalog.json"
    try:
        if not stat.S_ISREG(_local_stat(path).st_mode):
            raise ValueError("Invalid catalog")
    except FileNotFoundError:
        pass
    return path


def load_track_catalog(data_dir: Path) -> dict[str, TrackMetadata]:
    try:
        raw = json.loads(_catalog_path(data_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return {}
    result = {}
    if isinstance(raw, dict):
        for key, entry in raw.items():
            try:
                meta = TrackMetadata.model_validate(entry)
                if meta.filename == key:
                    result[key] = meta
            except ValueError:
                continue
    return result


def record_track_metadata(data_dir: Path, meta: TrackMetadata) -> None:
    with _lock:
        path = _catalog_path(data_dir, create=True)
        catalog = load_track_catalog(data_dir)
        catalog[meta.filename] = meta
        stream = NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False)
        temp = Path(stream.name)
        try:
            with stream:
                json.dump(
                    {k: v.model_dump(mode="json") for k, v in catalog.items()},
                    stream,
                    ensure_ascii=False,
                )
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def record_generated(
    root: Path, path: Path, req: TrackRequest, title: str, engine: str, *, is_request: bool = False
) -> None:
    meta = TrackMetadata(
        filename=path.name,
        title=title,
        mood=req.mood,
        theme=req.lyrics_theme,
        is_request=is_request,
        lyrics_mode=req.lyrics_mode,
        duration_sec=req.duration_sec,
        engine=engine,
    )
    try:
        record_track_metadata(root, meta)
    except (ValueError, OSError) as exc:
        # Never regenerate an already published song just because indexing failed.
        logging.getLogger(__name__).warning("Track catalog unavailable: %s", type(exc).__name__)


def list_library_tracks(data_dir: Path) -> list[TrackMetadata]:
    catalog = load_track_catalog(data_dir)
    tracks = []
    try:
        _local_stat(data_dir)
    except (ValueError, OSError):
        return []
    for path in track_candidates(data_dir):
        try:
            path = resolve_audio_path(path, data_dir=data_dir)
            meta = catalog.get(path.name) or TrackMetadata(
                filename=path.name,
                title=path.stem,
                mood="（過去の生成曲）",
                created_at=datetime.fromtimestamp(path.stat().st_mtime),
            )
            tracks.append((meta.created_at.timestamp(), meta.filename, meta))
        except (OSError, ValueError, OverflowError):
            continue
    return [item[2] for item in sorted(tracks, reverse=True)]
