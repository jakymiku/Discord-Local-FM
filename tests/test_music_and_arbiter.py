"""No ACE installation, network connection, models or GPU needed."""

import asyncio
from pathlib import Path

import httpx
import pytest

from discord_local_fm.config import GpuConfig
from discord_local_fm.core import music_worker
from discord_local_fm.core.gpu_arbiter import GameModeError, GpuArbiter, run_process
from discord_local_fm.core.models import GpuSlot, LyricsMode, RadioMode, RadioState, TrackRequest
from discord_local_fm.core.music_worker import MusicWorker


async def test_exclusive_slots_include_worker_teardown():
    state = RadioState()
    arbiter = GpuArbiter(state)
    active = []

    async def job(slot):
        assert state.active_gpu_slot == slot
        assert not active
        active.append(slot)
        try:
            await asyncio.sleep(0)
            return slot
        finally:
            await asyncio.sleep(0)
            assert state.active_gpu_slot == slot
            active.pop()

    slots = [GpuSlot.LLM, GpuSlot.MUSIC, GpuSlot.TTS] * 3
    results = await asyncio.gather(*(arbiter.run(s, lambda s=s: job(s)) for s in slots))
    assert results == slots
    assert state.active_gpu_slot == GpuSlot.IDLE


async def test_gamemode_cancels_running_and_invalidates_waiters():
    arbiter = GpuArbiter(RadioState())
    started, cleaning, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def render():
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await release.wait()

    async def forbidden():
        pytest.fail("queued or blocked job started")

    active = asyncio.create_task(arbiter.run(GpuSlot.TTS, render))
    await started.wait()
    queued = asyncio.create_task(arbiter.run(GpuSlot.LLM, forbidden))
    await asyncio.sleep(0)
    arbiter.set_gamemode(True)
    await cleaning.wait()
    arbiter.set_gamemode(True)
    with pytest.raises(GameModeError):
        await arbiter.run(GpuSlot.MUSIC, forbidden)
    idle = asyncio.create_task(arbiter.wait_idle())
    await asyncio.sleep(0)
    assert arbiter.state.active_gpu_slot == GpuSlot.TTS
    assert not idle.done()
    arbiter.set_gamemode(False)
    release.set()
    for task in (active, queued):
        with pytest.raises(GameModeError):
            await task
    await idle
    assert arbiter.state.active_gpu_slot == GpuSlot.IDLE
    assert await arbiter.run(GpuSlot.LLM, lambda: asyncio.sleep(0, result="ok")) == "ok"


async def test_cancellation_cannot_skip_cleanup():
    arbiter = GpuArbiter(RadioState())
    started, cleaning, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def render():
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await release.wait()

    task = asyncio.create_task(arbiter.run(GpuSlot.MUSIC, render))
    await started.wait()
    task.cancel()
    await cleaning.wait()
    task.cancel()
    await asyncio.sleep(0)
    assert arbiter.state.active_gpu_slot == GpuSlot.MUSIC
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert arbiter.state.active_gpu_slot == GpuSlot.IDLE


async def test_invalid_slots_and_nested_requests_fail_without_deadlock():
    arbiter = GpuArbiter(RadioState())
    with pytest.raises(ValueError):
        await arbiter.run(GpuSlot.IDLE, lambda: asyncio.sleep(0))
    with pytest.raises(RuntimeError, match="nested"):
        await arbiter.run(GpuSlot.LLM, lambda: arbiter.run(GpuSlot.TTS, lambda: asyncio.sleep(0)))
    assert arbiter.state.active_gpu_slot == GpuSlot.IDLE


class Process:
    """A foreground child; wait() only returns after an explicit exit."""

    def __init__(self, status=None, output=b""):
        self.returncode = None
        self.output = output
        self.exited = asyncio.Event()
        self.reaped = False
        if status is not None:
            self.exit(status)

    def exit(self, status):
        self.returncode = status
        self.exited.set()

    def terminate(self):
        self.exit(-15)

    def kill(self):
        self.exit(-9)

    async def wait(self):
        await self.exited.wait()
        self.reaped = True
        return self.returncode

    async def communicate(self):
        await self.wait()
        return self.output, b""


class AceCLI:
    status = b'{"running":false}'
    ready = "ready"
    identity = "acemusic"
    run_code = 0
    audio = b"ID3-test"

    def __init__(self):
        self.commands = []
        self.processes = []
        self.rendering = asyncio.Event()

    async def spawn(self, *args, **options):
        self.commands.append((args, options))
        if args[1] == "ps":
            proc = Process(0, self.status)
        elif args[1] == "serve":
            self.server = proc = Process()
        elif args[1] == "run":
            assert self.server.returncode is None
            output = Path(args[args.index("-o") + 1])
            output.write_bytes(self.audio)
            self.rendering.set()
            proc = Process(self.run_code)
        else:
            assert args[1:3] == ("service", "stop")
            self.server.exit(0)
            proc = Process(0)
        self.processes.append(proc)
        return proc


@pytest.fixture
def ace(monkeypatch):
    cli = AceCLI()

    async def get(client, path):
        assert str(client.base_url) == "http://127.0.0.1:43100"
        if path == "/api/identity":
            return httpx.Response(
                200, json={"service": cli.identity}, request=httpx.Request("GET", path)
            )
        assert path == "/api/info"
        return httpx.Response(
            200, json={"readiness": cli.ready}, request=httpx.Request("GET", path)
        )

    monkeypatch.setattr(asyncio, "create_subprocess_exec", cli.spawn)
    monkeypatch.setattr(music_worker, "_unused_port", lambda: 43100)
    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    return cli


def request(mode=LyricsMode.INSTRUMENTAL):
    return TrackRequest(
        request_id="../not-a-filename",
        mood="夕暮れ",
        duration_sec=90,
        lyrics_mode=mode,
        lyrics_text="[Verse]\n私の歌\n" if mode == LyricsMode.CUSTOM else None,
    )


@pytest.mark.parametrize("mode", list(LyricsMode))
async def test_cli_modes_and_isolated_lifecycle(ace, tmp_path, monkeypatch, mode):
    monkeypatch.setenv("DISCORD_TOKEN", "test-secret")
    monkeypatch.setenv("DLFM_MCP_AUTH_TOKEN", "test-secret")
    monkeypatch.setenv("ACEMUSIC_HOST", "https://external.invalid")
    arbiter = GpuArbiter(RadioState())
    exe = r"C:\Program Files\ACE Music\acemusic.exe"
    worker = MusicWorker(GpuConfig(acemusic_bin=exe), arbiter, tmp_path)
    caption = 'soft keys & "echo" | rain'
    lyrics = "[Chorus]\n星と風"
    path = await worker.generate(request(mode), caption, lyrics=lyrics, seed=0)
    assert path == tmp_path / "tracks/0001-s0.mp3"
    assert path.read_bytes() == ace.audio
    assert [cmd[1] for cmd, _ in ace.commands] == ["ps", "serve", "run", "service"]
    assert "--staged" in ace.commands[1][0]
    for args, options in ace.commands:
        assert args[0] == exe and options["shell"] is False
        env = options["env"]
        assert "DISCORD_TOKEN" not in env and "DLFM_MCP_AUTH_TOKEN" not in env
        assert env["ACEMUSIC_LOW_VRAM"] == "1"
        if args[1] == "ps":
            assert "ACEMUSIC_HOST" not in env
        else:
            assert env["ACEMUSIC_HOST"] == "http://127.0.0.1:43100"
    run = ace.commands[2][0]
    assert "--staged" not in run
    assert run[run.index("--seed") + 1] == "0"
    assert run[run.index("--duration") + 1] == "90"
    if mode == LyricsMode.INSTRUMENTAL:
        assert run[2] == caption + ", instrumental"
        assert "--lyrics-file" not in run
        assert not list((tmp_path / "lyrics").iterdir())
    else:
        assert run[2] == caption
        lyrics_path = Path(run[run.index("--lyrics-file") + 1])
        assert lyrics_path == tmp_path / "lyrics/0001-s0.txt"
        expected = lyrics if mode == LyricsMode.AUTO else request(mode).lyrics_text
        assert expected not in run
        assert lyrics_path.read_text(encoding="utf-8") == expected
    assert all(proc.reaped for proc in ace.processes)
    assert arbiter.state.active_gpu_slot == GpuSlot.IDLE


async def test_two_tracks_resume_numbering_and_disable_optional_flags(ace, tmp_path, monkeypatch):
    monkeypatch.setenv("ACEMUSIC_LOW_VRAM", "1")
    ace.ready = "cold"
    config = GpuConfig(acemusic_low_vram=False, acemusic_staged=False)
    worker = MusicWorker(config, GpuArbiter(RadioState()), tmp_path)
    (tmp_path / "tracks").mkdir()
    earlier = tmp_path / "tracks/0008-s0.mp3"
    earlier.write_bytes(b"existing")
    paths = await asyncio.gather(*(worker.generate(request(), "lo-fi", seed=0) for _ in range(2)))
    assert [p.name for p in paths] == ["0009-s0.mp3", "0010-s0.mp3"]
    assert earlier.read_bytes() == b"existing"
    assert all("--staged" not in args for args, _ in ace.commands)
    assert all(opts["env"]["ACEMUSIC_LOW_VRAM"] == "0" for _, opts in ace.commands)
    assert all(proc.reaped for proc in ace.processes)


async def test_invalid_requests_and_game_mode_have_no_side_effects(ace, tmp_path):
    worker = MusicWorker(GpuConfig(), GpuArbiter(RadioState()), tmp_path)
    for caption in ("", "--cover", "hello\x00"):
        with pytest.raises(ValueError):
            await worker.generate(request(), caption)
    with pytest.raises(ValueError):
        await worker.generate(request(), "piano", seed=-1)
    with pytest.raises(ValueError):
        await worker.generate(request(LyricsMode.AUTO), "pop")
    with pytest.raises(ValueError):
        await worker.generate(
            request(LyricsMode.CUSTOM).model_copy(update={"lyrics_text": ""}), "pop"
        )
    worker.arbiter.set_gamemode(True)
    with pytest.raises(GameModeError):
        await worker.generate(request(), "piano")
    assert not ace.commands and not list(tmp_path.iterdir())


async def test_does_not_stop_or_reuse_an_existing_service(ace, tmp_path):
    ace.status = b'{"running":true}'
    worker = MusicWorker(GpuConfig(), GpuArbiter(RadioState()), tmp_path)
    with pytest.raises(RuntimeError, match="existing"):
        await worker.generate(request(), "lo-fi")
    assert [args[1] for args, _ in ace.commands] == ["ps"]


async def test_rejects_an_unexpected_listener_without_sending_lyrics_or_stop(ace, tmp_path):
    ace.identity = "unrelated"
    worker = MusicWorker(GpuConfig(), GpuArbiter(RadioState()), tmp_path)
    with pytest.raises(RuntimeError, match="Unexpected process"):
        await worker.generate(request(LyricsMode.CUSTOM), "lo-fi")
    assert [args[1] for args, _ in ace.commands] == ["ps", "serve"]
    assert ace.server.reaped
    assert not list((tmp_path / "lyrics").iterdir())


@pytest.mark.parametrize("failure", ["nonzero", "empty", "startup", "gamemode"])
async def test_failed_track_leaves_no_partial_files_or_resident_model(ace, tmp_path, failure):
    worker = MusicWorker(GpuConfig(), GpuArbiter(RadioState()), tmp_path)
    if failure == "nonzero":
        ace.run_code = 7
    elif failure == "empty":
        ace.audio = b""
    elif failure == "startup":
        ace.ready = "failed"
    elif failure == "gamemode":
        ace.run_code = None
    task = asyncio.create_task(worker.generate(request(LyricsMode.CUSTOM), "pop"))
    if failure == "gamemode":
        await ace.rendering.wait()
        worker.arbiter.set_gamemode(True)
        await worker.arbiter.wait_idle()
        assert worker.arbiter.state.mode == RadioMode.GAMEMODE
    with pytest.raises(GameModeError if failure == "gamemode" else RuntimeError):
        await task
    assert all(proc.reaped for proc in ace.processes)
    assert worker.arbiter.state.active_gpu_slot == GpuSlot.IDLE
    assert not list((tmp_path / "tracks").iterdir())
    assert not list((tmp_path / "lyrics").iterdir())


async def test_cancel_during_spawn_still_reaps_child(monkeypatch):
    spawning, resume = asyncio.Event(), asyncio.Event()
    proc = Process()

    async def spawn(*args, **kwargs):
        spawning.set()
        await resume.wait()
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    task = asyncio.create_task(run_process(["test-worker"], timeout=30))
    await spawning.wait()
    task.cancel()
    await asyncio.sleep(0)
    resume.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert proc.reaped and proc.returncode == -15


async def test_worker_deadline_escalates_to_kill_before_releasing(monkeypatch):
    class UnresponsiveProcess(Process):
        terminating = False

        def terminate(self):
            self.terminating = True

        async def wait(self):
            if self.terminating and self.returncode is None:
                raise TimeoutError
            return await super().wait()

    proc = UnresponsiveProcess()

    async def spawn(*args, **kwargs):
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    with pytest.raises(TimeoutError):
        await run_process(["test-worker"], timeout=0.01)
    assert proc.reaped and proc.returncode == -9


@pytest.mark.parametrize("args", [[], ["bad\x00"], ["a.CmD"], ["bad.bat "], "tool --args"])
async def test_no_shell_commands(ace, args):
    with pytest.raises(ValueError):
        await run_process(args, timeout=10)
    assert not ace.commands


async def test_existing_ace_model_root_passed_without_copying(ace, tmp_path):
    existing = tmp_path / "Existing models" / "ace"
    existing.mkdir(parents=True)
    weight = existing / "weight.bin"
    weight.write_bytes(b"original weight")
    data = tmp_path / "station"
    worker = MusicWorker(GpuConfig(acemusic_models_dir=existing), GpuArbiter(RadioState()), data)
    result = await worker.generate(request(), "warm piano")
    serve, settings = next((a, opts) for a, opts in ace.commands if a[1] == "serve")
    assert serve[serve.index("--models") + 1] == str(existing)
    assert settings["env"]["HF_HUB_OFFLINE"] == "1"
    assert result.is_file()
    assert weight.read_bytes() == b"original weight"
    assert not list(data.rglob("weight.bin"))


async def test_missing_ace_model_root_stops_before_any_process(ace, tmp_path):
    worker = MusicWorker(
        GpuConfig(acemusic_models_dir=tmp_path / "missing"), GpuArbiter(RadioState()), tmp_path
    )
    with pytest.raises(ValueError, match="model directory"):
        await worker.generate(request(), "warm piano")
    assert not ace.commands
