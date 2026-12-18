"""Offline SDK, isolated stdio child and socket-free HTTP tests. No GPU or external API."""

import asyncio
import sys
from pathlib import Path

import httpx
import pytest
from mcp import Client, StdioServerParameters
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from discord_local_fm.config import AppConfig, load_dj_personas
from discord_local_fm.core.controller import RadioController
from discord_local_fm.core.models import GpuSlot, ShowManifest, ShowSegment
from discord_local_fm.mcp.server import create_server, run_mcp

ROOT = Path(__file__).resolve().parents[1]
PRESETS = ROOT / "config/djs.example.toml"
DJ = {
    "dj_id": "new_9",
    "name": "夜更かし",
    "voice_caption": "静かな声",
    "default_style_caption": "ゆっくり",
    "news_style_caption": "丁寧に",
    "persona_prompt": "少し眠そうな深夜番組のDJ",
}


@pytest.fixture
def controller(monkeypatch):
    monkeypatch.delenv("DLFM_MCP_AUTH_TOKEN", raising=False)
    cfg = AppConfig()
    cfg.mcp.transport = "stdio"
    return RadioController(cfg, load_dj_personas(PRESETS))


async def call(server, name, /, **params):
    result = await server.call_tool(f"radio_{name}", params)
    assert not result.is_error
    return result.structured_content


async def test_stdio_cli_handshake_tools_and_error(tmp_path):
    (tmp_path / "config.toml").write_text('[mcp]\ntransport = "stdio"\n', encoding="utf-8")
    child = StdioServerParameters(
        command=sys.executable,
        args=["-m", "discord_local_fm.main", "--mcp", "--djs", str(PRESETS)],
        cwd=tmp_path,
        env={"PYTHONPATH": str(ROOT / "src")},
    )
    async with Client(child, read_timeout_seconds=15) as client:
        tools = (await client.list_tools()).tools
        assert {tool.name for tool in tools} == {
            "radio_get_status",
            "radio_list_library",
            "radio_queue_library_track",
            "radio_get_request_progress",
            "radio_save_favorite",
            "radio_queue_track",
            "radio_set_batch",
            "radio_prebake_show",
            "radio_set_gamemode",
            "radio_set_mood",
            "radio_set_dj",
            "radio_add_dj",
            "radio_send_mail",
            "radio_set_volume",
            "radio_trigger_news",
            "radio_skip_track",
        }
        assert all(t.input_schema["additionalProperties"] is False for t in tools)
        assert (await client.call_tool("radio_set_dj", {"dj_id": "missing"})).is_error
        assert await call(client, "set_mood", mood="夜のジャズ") == {"mood": "夜のジャズ"}
        assert (await call(client, "get_status"))["current_mood"] == "夜のジャズ"


async def test_requests_mail_and_presets_share_state_without_exposing_content(controller):
    controller.config.discord.default_track_duration = 120
    server = create_server(controller)
    modes = [
        {},
        {"lyrics_mode": "auto", "lyrics_theme": "冬の海", "duration_sec": 60},
        {"lyrics_mode": "custom", "lyrics_text": "private lyrics\n二番"},
    ]
    for index, params in enumerate(modes, 1):
        reply = await call(server, "queue_track", mood="海", **params)
        assert reply == {
            "request_id": controller.request_queue[-1].request_id,
            "queued_requests": index,
        }
    assert len({r.request_id for r in controller.request_queue}) == 3
    assert [r.duration_sec for r in controller.request_queue] == [120, 60, 120]
    assert controller.request_queue[-1].lyrics_text == modes[-1]["lyrics_text"]
    assert await call(server, "send_mail", sender="J", message="private mail") == {
        "queued_mails": 1
    }
    assert controller.mail_queue[0].sender == "J"
    assert (await call(server, "set_batch", profile="low_load"))["tracks_per_batch"] == 4
    await call(server, "set_batch", profile="custom", tracks=3, announcements=0)
    await call(server, "add_dj", **DJ)
    assert controller.djs[DJ["dj_id"]].ref_wav_path is None
    await call(server, "set_dj", dj_id=DJ["dj_id"])
    status = await call(server, "get_status")
    assert status["active_dj_id"] == DJ["dj_id"]
    assert status["queued_mails"] == 1 and status["queued_requests"] == 3
    assert status["batch"] == {
        "profile": "custom",
        "tracks_per_batch": 3,
        "announcements_per_batch": 0,
    }
    assert "private" not in str(status)
    with pytest.raises(ToolError, match="already"):
        await call(server, "add_dj", **DJ)


async def test_invalid_arguments_rejected_before_mutation(controller):
    server = create_server(controller)
    initial = await call(server, "get_status")
    invalid = [
        ("set_batch", {"profile": "custom", "tracks": 11}),
        ("set_batch", {"profile": "custom", "tracks": True}),
        ("set_batch", {"profile": "custom", "announcements": -1}),
        ("set_batch", {"profile": "balanced", "tracks": 3}),
        ("set_batch", {"profile": "bogus"}),
        ("queue_track", {"mood": "pop", "duration_sec": 29}),
        ("queue_track", {"mood": "pop", "lyrics_mode": "custom"}),
        ("queue_track", {"mood": "pop", "lyrics_text": "private value"}),
        ("queue_track", {"mood": "pop", "lyrics_theme": "private value"}),
        ("set_mood", {"mood": "  "}),
        ("set_mood", {"mood": "x" * 401}),
        ("set_dj", {"dj_id": "absent"}),
        ("add_dj", {**DJ, "dj_id": "../file"}),
        ("add_dj", {**DJ, "ref_wav_path": "private value"}),
        ("send_mail", {"message": "x\x00z"}),
        ("set_gamemode", {"enabled": "false"}),
        ("set_gamemode", {"enabled": True, "show_id": "..\\path"}),
        ("set_gamemode", {"enabled": False, "show_id": "abc"}),
        ("trigger_news", {"category": "custom"}),
        ("prebake_show", {"minutes": 721}),
        ("prebake_show", {"minutes": 60}),
    ]
    for tool, args in invalid:
        with pytest.raises(ToolError) as err:
            await call(server, tool, **args)
        assert "private value" not in str(err.value)
    assert await call(server, "get_status") == initial
    assert DJ["dj_id"] not in controller.djs


async def test_playback_hooks_do_not_claim_success_when_disconnected(controller):
    server = create_server(controller)
    assert await call(server, "trigger_news") == {"queued": False}
    assert await call(server, "skip_track") == {"skipped": False}
    requests = []
    controller.set_news_handler(requests.append)
    controller.set_skip_handler(lambda: True)
    controller.config.intel.enabled = True
    assert await call(server, "trigger_news", category="weather") == {"queued": True}
    assert requests == ["weather"]
    assert await call(server, "skip_track") == {"skipped": True}


async def test_prebake_returns_only_summary_and_game_mode_waits_for_cleanup(controller):
    calls = []

    async def bake(minutes, *, mood, dj_id):
        calls.append((minutes, mood, dj_id))
        if minutes == 30:
            raise RuntimeError("private-worker-command")
        return ShowManifest(
            show_id="mix_1",
            target_minutes=minutes,
            mood=mood,
            dj_id=dj_id,
            segments=[ShowSegment(kind="track", audio_path=Path("private.wav"))],
        )

    server = create_server(controller, prebake=bake)
    args = dict(minutes=10, mood="jazz", dj_id="dj_2")
    assert await call(server, "prebake_show", **args) == {
        "show_id": "mix_1",
        "minutes": 10,
        "segments": 1,
    }
    assert calls == [(10, "jazz", "dj_2")]
    with pytest.raises(ToolError) as failure:
        await call(server, "prebake_show", minutes=30)
    assert "private" not in str(failure.value)
    started = asyncio.Event()
    stopped = asyncio.Event()

    async def worker():
        try:
            started.set()
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            stopped.set()

    job = asyncio.create_task(controller.gpu.run(GpuSlot.MUSIC, worker))
    await started.wait()
    status = await call(server, "set_gamemode", enabled=True, show_id="mix_1")
    assert stopped.is_set() and status["active_gpu_slot"] == "idle"
    assert status["mode"] == "gamemode" and status["active_show_id"] == "mix_1"
    with pytest.raises(RuntimeError):
        await job
    with pytest.raises(ToolError):
        await call(server, "prebake_show", **args)
    assert len(calls) == 2
    assert (await call(server, "set_gamemode", enabled=False))["mode"] == "realtime"


async def test_http_fail_closed_before_listening(controller):
    cfg = controller.config.mcp
    cfg.transport = "streamable-http"
    for host, token in [
        ("0.0.0.0", "ok"),
        ("example.test", "ok"),
        ("127.0.0.1", ""),
        ("::1", "   "),
    ]:
        cfg.host, cfg.auth_token = host, token
        with pytest.raises(ValueError):
            create_server(controller)
    cfg.enabled = False
    cfg.auth_token = "valid"
    with pytest.raises(ValueError):
        create_server(controller)


async def test_http_mcp_auth_origin_and_size_guards(controller, monkeypatch):
    controller.config.mcp.transport = "streamable-http"
    controller.config.mcp.auth_token = "old-token"
    monkeypatch.setenv("DLFM_MCP_AUTH_TOKEN", "test-token")
    seen = []

    async def serve(server, *, host, port, **settings):
        seen.append((host, port))
        app = server.streamable_http_app(host=host, **settings)
        headers = {
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": "2025-11-25",
        }
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url=f"http://{host}:{port}",
                headers=headers,
            ) as client,
        ):
            rpc = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "radio_set_mood", "arguments": {"mood": "piano"}},
            }
            for auth in ("", "Bearer old-token", "Basic test-token"):
                response = await client.post("/mcp", json=rpc, headers={"Authorization": auth})
                assert response.status_code == 401
                assert response.headers["www-authenticate"].startswith("Bearer")
                assert "test-token" not in response.text
            client.headers["Authorization"] = "Bearer test-token"
            for header in ({"Origin": "http://evil.test"}, {"Host": "evil.test"}):
                response = await client.post("/mcp", json=rpc, headers=header)
                assert response.status_code in (403, 421)
            assert (await client.post("/mcp", json={"x": "a" * (129 * 1024)})).status_code == 413
            assert controller.state.current_mood != "piano"
            response = await client.post("/mcp", json=rpc)
            assert response.status_code == 200
            assert response.json()["result"]["structuredContent"] == {"mood": "piano"}

    monkeypatch.setattr(MCPServer, "run_streamable_http_async", serve)
    await run_mcp(controller)
    assert seen == [("127.0.0.1", 8765)]
    assert controller.state.current_mood == "piano"


async def test_volume_and_area(controller):
    server = create_server(controller)
    assert await call(server, "set_volume", percent=120) == {"volume_percent": 120}
    assert await call(server, "set_volume", delta=40) == {"volume_percent": 150}
    assert await call(server, "set_volume", delta=-200) == {"volume_percent": 10}
    for params in ({"percent": 9}, {"percent": 151}, {"percent": 80, "delta": 0}):
        with pytest.raises(ToolError):
            await call(server, "set_volume", **params)
    assert controller.set_volume() == 10
    requests = []
    controller.config.intel.enabled = True
    controller.set_news_handler(lambda category, area: requests.append((category, area)))
    assert await call(server, "trigger_news", area="札幌") == {"queued": True}
    with pytest.raises(ToolError):
        await call(server, "trigger_news", area="月面")
    assert requests == [(None, "札幌")]


async def test_save_favorite(controller, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    server = create_server(controller)
    with pytest.raises(ToolError):
        await call(server, "save_favorite")
    path = tmp_path / "data/tracks/song.mp3"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"audio")
    controller.record_played_track(path, "街の灯り")
    assert await call(server, "save_favorite") == {
        "title": "街の灯り",
        "filename": "街の灯り.mp3",
        "size_bytes": 5,
    }
    assert (tmp_path / "data/favorites/song.mp3").read_bytes() == b"audio"
    for back in (-1, 6, True, "0"):
        with pytest.raises(ToolError):
            await call(server, "save_favorite", back=back)


async def test_library_progress(controller, tmp_path):
    from discord_local_fm.core.catalog import record_track_metadata
    from discord_local_fm.core.models import TrackMetadata

    (tmp_path / "tracks").mkdir(exist_ok=True)
    (tmp_path / "tracks" / "one.mp3").write_bytes(b"test")
    record_track_metadata(
        tmp_path, TrackMetadata(filename="one.mp3", title="街", theme="夜風", mood="jazz")
    )

    from discord_local_fm.core.scheduler import Scheduler

    scheduler = Scheduler(controller, data_dir=tmp_path)
    server = create_server(controller)
    listing = await call(server, "list_library")
    assert listing["tracks"][0]["theme"] == "夜風" and str(tmp_path) not in str(listing)
    assert (await call(server, "queue_library_track", target=1))["filename"] == "one.mp3"
    assert (await scheduler.next_segment()).title == "街"
    await call(server, "queue_track", mood="jazz")
    assert (await call(server, "get_request_progress"))["requests"][0]["status"] == "queued"
