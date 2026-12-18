"""Native hybrid audio tests with synthetic data only."""

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import pytest

from discord_local_fm.config import GpuConfig
from discord_local_fm.core import music_worker, yue2_engine
from discord_local_fm.core.gpu_arbiter import GpuArbiter
from discord_local_fm.core.models import GpuSlot, LyricsMode, RadioState, TrackRequest
from discord_local_fm.core.yue2_engine import get_ace_codes


def multipart(mime, body):
    return b"--track\r\nContent-Type: " + mime + b"\r\n\r\n" + body + b"\r\n--track--\r\n"


@pytest.mark.parametrize("value", ["32,410,81", "2,three", ""])
async def test_ace_codes_multipart(value):
    def handle(request):
        assert dict(request.url.params) == {"id": "ab42", "result": "1"}
        return httpx.Response(
            200,
            headers={"Content-Type": "multipart/mixed; boundary=track"},
            content=multipart(b"application/json", json.dumps({"music_tokens": value}).encode()),
        )

    async with httpx.AsyncClient(
        base_url="http://127.0.0.1", transport=httpx.MockTransport(handle)
    ) as client:
        if value == "32,410,81":
            assert await get_ace_codes(client, "ab42") == value
        else:
            with pytest.raises(ValueError, match="codes"):
                await get_ace_codes(client, "ab42")


@pytest.mark.parametrize(
    "enabled,requested,outcome",
    [
        (False, True, "ace"),
        (True, False, "ace"),
        (True, True, "ok"),
        (True, True, "fail"),
        (True, True, "cancel"),
        (True, True, "expired"),
        (True, True, "short"),
    ],
)
async def test_hybrid_retains_default_and_fallback(
    tmp_path, monkeypatch, enabled, requested, outcome
):

    state = RadioState()
    config = GpuConfig(acemusic_backend="am_server", yue2_enabled=enabled)
    worker = music_worker.MusicWorker(config, GpuArbiter(state), tmp_path)
    marks = []
    ticks = [100.0]
    if outcome in {"expired", "short"}:
        monkeypatch.setattr(music_worker, "monotonic", lambda: ticks[0])
        deadline = 101.0 if outcome == "expired" else 106.99
    else:
        deadline = None
    comparison_dir = tmp_path / "cache" / "compare" if outcome in {"ok", "fail"} else None
    monkeypatch.setattr(music_worker, "_native_models", lambda *_: {})
    monkeypatch.setattr(music_worker, "_native_options", lambda *_: [])

    async def ace(models, options, env, payload, output, *, want_codes=False, codes_deadline=None):
        assert state.active_gpu_slot == GpuSlot.MUSIC
        assert want_codes == (enabled and requested)
        output.write_bytes(b"ace")
        marks.append("ace_exited")
        ticks[0] = 102.0
        return "1,2,3" if want_codes else None

    async def yue(config, env, port, codes, caption, lyrics, seed, output, *, transport):
        assert state.active_gpu_slot == GpuSlot.MUSIC and marks == ["ace_exited"]
        assert outcome not in {"expired", "short"}
        assert codes == "1,2,3"
        output.write_bytes(b"yue2")
        if outcome == "fail":
            raise RuntimeError
        if outcome == "cancel":
            raise asyncio.CancelledError

    monkeypatch.setattr(worker, "_render_native", ace)
    monkeypatch.setattr(music_worker, "render_yue2", yue)
    request = TrackRequest.model_construct(duration_sec=30, lyrics_mode=LyricsMode.INSTRUMENTAL)
    if outcome == "cancel":
        with pytest.raises(asyncio.CancelledError):
            await worker.generate(request, "jazz", use_yue2=requested)
        assert not list((tmp_path / "tracks").iterdir())
    else:
        output = await worker.generate(
            request,
            "jazz",
            use_yue2=requested,
            yue2_deadline=deadline,
            comparison_dir=comparison_dir,
        )
        assert output.read_bytes() == (b"yue2" if outcome == "ok" else b"ace")
        assert list((tmp_path / "tracks").iterdir()) == [output]
    if comparison_dir is not None:
        assert (comparison_dir / "ace.mp3").read_bytes() == b"ace"
        timing = json.loads((comparison_dir / "timings.json").read_text())
        assert timing["ace_seconds"] >= 0
        if outcome == "ok":
            assert (comparison_dir / "yue2.mp3").read_bytes() == b"yue2"
            assert timing["selected"] == "yue2"
            assert timing["yue2_seconds"] >= 0
        else:
            assert not (comparison_dir / "yue2.mp3").exists()
            assert timing["selected"] == "ace"
            assert timing["yue2_seconds"] is None
    assert state.active_gpu_slot == GpuSlot.IDLE


async def test_yue_server_protocol(tmp_path, monkeypatch):
    bin_path, model, vae, output = (
        tmp_path / name for name in ("yue-server.exe", "model.gguf", "vae.gguf", "out.mp3")
    )
    for path in (bin_path, model, vae):
        path.write_bytes(b"fixture")
    config = GpuConfig(
        yue2_bin=bin_path,
        yue2_model_path=model,
        yue2_vae_path=vae,
        yue2_device="CUDA0",
    )
    calls = []

    @asynccontextmanager
    async def owned(args, *, cwd, env):
        assert args == [
            str(bin_path),
            "--host",
            "127.0.0.1",
            "--port",
            "9899",
            "--max-batch",
            "1",
            "--model",
            str(model),
            "--vae",
            str(vae),
            "--device",
            "CUDA0",
        ]
        assert cwd == bin_path.parent
        try:
            yield SimpleNamespace(returncode=None)
        finally:
            calls.append("reaped")

    def handle(request):
        calls.append(request.url.path)
        if request.url.path == "/props":
            return httpx.Response(
                200,
                json={
                    "model": str(model),
                    "vae": str(vae),
                    "defaults": {"semantic_tokens": ""},
                },
            )
        if request.url.path == "/synth":
            data = json.loads(request.content)
            assert data["semantic_tokens"] == "1,2,3" and data["cot"] == "off"
            assert data["lyrics"] == "歌詞"
            return httpx.Response(200, json={"id": "abc"})
        assert request.url.path == "/job"
        if request.url.params.get("result"):
            return httpx.Response(
                200,
                headers={"Content-Type": "multipart/mixed; boundary=track"},
                content=multipart(b"audio/mpeg", b"fake-mp3"),
            )
        return httpx.Response(200, json={"status": "done"})

    monkeypatch.setattr(yue2_engine, "managed_process", owned)
    await yue2_engine.render_yue2(
        config,
        {},
        9899,
        "1,2,3",
        "jazz",
        "歌詞",
        42,
        output,
        transport=httpx.MockTransport(handle),
    )
    assert calls == ["/props", "/synth", "/job", "/job", "reaped"]
    assert output.read_bytes() == b"fake-mp3"
