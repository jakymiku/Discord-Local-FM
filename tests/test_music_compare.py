import json
from unittest.mock import AsyncMock, Mock

import pytest

from discord_local_fm.config import AppConfig
from discord_local_fm.main import main
from discord_local_fm.music_compare import run_music_compare


async def test_music_compare_isolated_and_uses_one_request(tmp_path, monkeypatch):
    cfg = AppConfig()
    cfg.gpu.yue2_enabled = True
    cfg.gpu.acemusic_backend = "am_server"
    resolved = Mock()
    resolved.require.return_value = "am-server.exe"
    monkeypatch.setattr("discord_local_fm.music_compare.resolve_engines", lambda _: resolved)
    monkeypatch.setattr("discord_local_fm.music_compare._paths", Mock())

    async def generate(request, caption, *, seed, use_yue2, comparison_dir):
        assert request.duration_sec == 30 and request.lyrics_mode == "instrumental"
        assert seed == 1861 and use_yue2 and "instrumental" in caption
        assert not comparison_dir.exists()
        comparison_dir.mkdir()
        (comparison_dir / "timings.json").write_text(
            '{"selected":"yue2","ace_seconds":5,"yue2_seconds":7}', encoding="utf-8"
        )

    start = Mock()
    start.return_value.generate = AsyncMock(side_effect=generate)
    monkeypatch.setattr("discord_local_fm.music_compare.MusicWorker", start)
    report = await run_music_compare(cfg, tmp_path)
    assert report["selected"] == "yue2"
    assert (tmp_path / report["directory"] / "timings.json").is_file()
    assert not (tmp_path / "tracks").exists()
    assert cfg.gpu.acemusic_bin == "acemusic"
    start.return_value.generate.assert_awaited_once()


@pytest.mark.parametrize(("selected", "code"), [("yue2", 0), ("ace", 2)])
def test_compare_cli_reports_ace_fallback_without_success(
    tmp_path, monkeypatch, capsys, selected, code
):
    monkeypatch.setattr(
        "discord_local_fm.music_compare.run_music_compare",
        AsyncMock(return_value={"selected": selected}),
    )
    assert main(["--compare-music", "--data-dir", str(tmp_path)]) == code
    assert json.loads(capsys.readouterr().out) == {"selected": selected}


def test_compare_cannot_start_discord():
    with pytest.raises(SystemExit) as err:
        main(["--compare-music", "--discord"])
    assert err.value.code == 2
