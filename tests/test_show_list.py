"""Browse finished show manifests without starting generation."""

from datetime import datetime
from pathlib import Path

from discord_local_fm.config import AppConfig
from discord_local_fm.core.gpu_arbiter import GpuArbiter
from discord_local_fm.core.models import RadioState, ShowManifest, ShowSegment
from discord_local_fm.core.prebaker import Prebaker


def test_only_playable_saved_shows_sorted_newest_first(tmp_path):
    baker = Prebaker(
        AppConfig(),
        GpuArbiter(RadioState()),
        planner=None,
        music=None,
        tts=None,
        data_dir=tmp_path,
    )
    assert baker.list_shows() == []
    shows = tmp_path / "shows"
    shows.mkdir()
    music = tmp_path / "tracks"
    music.mkdir()
    audio = music / "song.mp3"
    audio.write_bytes(b"placeholder")
    for day in (1, 2, 3):
        show = ShowManifest(
            show_id=f"show_2026120{day}_1200",
            created_at=datetime(2026, 12, day, 12),
            target_minutes=60,
            dj_id="dj_1",
            mood="jazz",
            segments=[
                ShowSegment(
                    kind="track",
                    title="Jazz",
                    audio_path=Path("tracks") / ("song.mp3" if day < 3 else "gone.mp3"),
                )
            ],
        )
        (shows / f"{show.show_id}.json").write_text(show.model_dump_json(), encoding="utf-8")
    (shows / "show_20261204_1200.json").write_text("not JSON", encoding="utf-8")
    assert [show.show_id for show in baker.list_shows()] == [
        "show_20261202_1200",
        "show_20261201_1200",
    ]
