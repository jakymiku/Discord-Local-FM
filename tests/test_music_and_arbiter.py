"""No ACE installation, network connection, models or GPU needed."""

import asyncio
import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from discord_local_fm.config import GpuConfig, load_app_config
from discord_local_fm.core import music_worker
from discord_local_fm.core.gpu_arbiter import GameModeError, GpuArbiter, run_process
from discord_local_fm.core.models import GpuSlot, LyricsMode, RadioMode, RadioState, TrackRequest
from discord_local_fm.core.music_worker import MusicWorker


@pytest.mark.parametrize("action", ["return", "raise", "nest", "gamemode"])
async def test_eager_slot_before_first_await(action):
    arbiter = GpuArbiter(RadioState())

    async def job():
        if action == "nest":
            return await arbiter.run(GpuSlot.TTS, lambda: asyncio.sleep(0))
        if action == "gamemode":
            arbiter.set_gamemode(True)
            await asyncio.sleep(0)
            pytest.fail("Worker was not cancelled")
        assert arbiter.owns_slot(GpuSlot.LLM)
        assert arbiter.state.active_gpu_slot == GpuSlot.LLM
        if action == "raise":
            raise ValueError("job failed")
        return 42

    loop = asyncio.get_running_loop()
    prev = loop.get_task_factory()
    loop.set_task_factory(asyncio.eager_task_factory)
    try:
        async with asyncio.timeout(2):
            if action == "return":
                assert await arbiter.run(GpuSlot.LLM, job) == 42
            elif action == "raise":
                with pytest.raises(ValueError, match="job failed"):
                    await arbiter.run(GpuSlot.LLM, job)
            elif action == "nest":
                with pytest.raises(RuntimeError, match="GPU slots cannot be nested"):
                    await arbiter.run(GpuSlot.LLM, job)
            else:
                with pytest.raises(GameModeError):
                    await arbiter.run(GpuSlot.LLM, job)
        assert arbiter.state.active_gpu_slot == GpuSlot.IDLE
        assert arbiter._active is None
    finally:
        loop.set_task_factory(prev)


async def test_lazy_gamemode_cancels_before_worker_starts():
    arbiter = GpuArbiter(RadioState())
    asyncio.get_running_loop().call_soon(arbiter.set_gamemode, True)
    with pytest.raises(GameModeError):
        await arbiter.run(GpuSlot.LLM, lambda: pytest.fail("Worker started"))
    assert arbiter.state.active_gpu_slot == GpuSlot.IDLE
    assert arbiter._active is None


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


async def test_explicit_cli_overrides_native_filename(ace, tmp_path):
    cfg = GpuConfig(acemusic_bin="am-server.exe", acemusic_backend="acemusic_cli")
    await MusicWorker(cfg, GpuArbiter(RadioState()), tmp_path).generate(request(), "jazz")
    assert [args[1] for args, _ in ace.commands] == ["ps", "serve", "run", "service"]


class NativeServer:
    def __init__(self, root):
        self.models = {}
        for role in ("lm", "dit", "decoder"):
            path = root / f"ACE-Music-V1-Flash-{role}-Q8_0.gguf"
            path.write_bytes(b"fixture")
            self.models[role] = path
        self.commands = []
        self.requests = []
        self.processes = []
        self.polling = asyncio.Event()
        self.failure = None
        self.data = root / "station"
        self.worker = MusicWorker(
            GpuConfig(acemusic_bin="AM-Server.exe", acemusic_models_dir=root),
            GpuArbiter(RadioState()),
            self.data,
            transport=httpx.MockTransport(self.handle),
        )

    async def spawn(self, *args, **options):
        assert self.worker.arbiter.state.active_gpu_slot == GpuSlot.MUSIC
        self.commands.append((args, options))
        self.processes.append(Process())
        return self.processes[-1]

    async def handle(self, req):
        assert self.processes[-1].returncode is None
        assert str(req.url).startswith("http://127.0.0.1:43100/")
        route = (req.method, req.url.raw_path.decode())
        self.requests.append(route)
        if route == ("GET", "/health"):
            return httpx.Response(200, json={"status": "ok"})
        if route == ("GET", "/props"):
            props = {role: str(path) for role, path in self.models.items()}
            if self.failure != "defaults":
                props["defaults"] = {}
            if self.failure == "identity":
                props["dit"] = "foreign.gguf"
            return httpx.Response(200, json=props)
        if route == ("POST", "/synth"):
            self.payload = json.loads(req.content)
            self.polling.clear()
            return httpx.Response(200, json={"id": "ab42"})
        if route == ("GET", "/job?id=ab42"):
            if self.failure == "exit":
                self.processes[-1].exit(1)
                return httpx.Response(200, json={"status": "running"})
            if self.failure in ("failed", "cancelled"):
                return httpx.Response(200, json={"status": self.failure})
            if self.polling.is_set():
                return httpx.Response(200, json={"status": "done"})
            self.polling.set()
            if self.failure in ("gamemode", "timeout"):
                await asyncio.Event().wait()
            return httpx.Response(200, json={"status": "running"})
        if route == ("POST", "/job?id=ab42&cancel=1"):
            raise httpx.ConnectError("cancel unavailable")
        assert route == ("GET", "/job?id=ab42&stream=0")
        assert len(list((self.data / "tracks").glob("*.mp3"))) == len(self.commands) - 1
        mime = "text/html" if self.failure == "mime" else "audio/mpeg"
        audio = b"" if self.failure == "empty" else b"ID3-audio"
        return httpx.Response(200, content=audio, headers={"Content-Type": mime})


@pytest.fixture
def native(tmp_path, monkeypatch):
    server = NativeServer(tmp_path)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", server.spawn)
    monkeypatch.setattr(music_worker, "_unused_port", lambda: 43100)
    return server


async def test_native_modes_and_numbering(native, tmp_path, monkeypatch):
    config = tmp_path / "radio.toml"
    config.write_text('[gpu]\nacemusic_extra_lib_dirs = ["cuda 13", "bin"]\n')
    dirs = load_app_config(config).gpu.acemusic_extra_lib_dirs
    assert dirs == [tmp_path / "cuda 13", tmp_path / "bin"]
    for directory in dirs:
        directory.mkdir()
    monkeypatch.setenv("DISCORD_TOKEN", "secret")
    monkeypatch.setenv("DLFM_MCP_AUTH_TOKEN", "secret")
    worker = native.worker
    cfg = worker.config
    cfg.acemusic_extra_lib_dirs = dirs
    cfg.acemusic_device = "CUDA0"
    cfg.acemusic_mp3_bitrate = 192
    for index, mode in enumerate(LyricsMode, 1):
        req = request(mode)
        path = await worker.generate(req, "jazz", lyrics="auto song", seed=42)
        assert path == native.data / f"tracks/{index:04d}-s42.mp3"
        assert path.read_bytes() == b"ID3-audio"
        assert native.processes[-1].reaped
        args, opts = native.commands[-1]
        assert args[:7] == (
            cfg.acemusic_bin,
            "--host",
            "127.0.0.1",
            "--port",
            "43100",
            "--max-batch",
            "1",
        )
        assert ("--low-vram" in args) == cfg.acemusic_low_vram
        assert args[args.index("--device") + 1] == "CUDA0"
        for role, model in native.models.items():
            assert args[args.index(f"--{role}") + 1] == str(model)
        env = opts["env"]
        assert not opts["shell"]
        assert env["PATH"] == os.pathsep.join([*map(str, dirs), os.environ["PATH"]])
        assert env["HF_HUB_OFFLINE"] == env["TRANSFORMERS_OFFLINE"] == "1"
        assert "DISCORD_TOKEN" not in env and "DLFM_MCP_AUTH_TOKEN" not in env
        assert native.requests == [
            ("GET", "/health"),
            ("GET", "/props"),
            ("POST", "/synth"),
            ("GET", "/job?id=ab42"),
            ("GET", "/job?id=ab42"),
            ("GET", "/job?id=ab42&stream=0"),
        ]
        native.requests.clear()
        instrumental = mode == LyricsMode.INSTRUMENTAL
        lyrics = "" if instrumental else req.lyrics_text or "auto song"
        assert native.payload == {
            "caption": "jazz, instrumental" if instrumental else "jazz",
            "lyrics": lyrics,
            "duration": 90.0,
            "seed": 42,
            "lm_seed": 42,
            "streaming": False,
            "output_format": "mp3",
            "mp3_bitrate": 192,
        }
        saved = native.data / f"lyrics/{path.stem}.txt"
        if instrumental:
            assert not saved.exists()
        else:
            assert saved.read_text(encoding="utf-8") == lyrics
        cfg.acemusic_backend = "am_server"
        cfg.acemusic_bin = "renamed.exe"
        cfg.acemusic_low_vram = False


@pytest.mark.parametrize("redirect", ["weight", "library"])
async def test_native_rejects_reparse_points(native, tmp_path, monkeypatch, redirect):
    library = tmp_path / "cuda"
    library.mkdir()
    native.worker.config.acemusic_extra_lib_dirs = [library]
    unsafe = native.models["lm"] if redirect == "weight" else library
    original = Path.lstat

    def lstat(path):
        info = original(path)
        if path == unsafe:
            return SimpleNamespace(
                st_mode=info.st_mode, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT
            )
        return info

    monkeypatch.setattr(Path, "lstat", lstat)
    with pytest.raises(ValueError):
        await native.worker.generate(request(), "jazz")
    assert not native.commands


@pytest.mark.parametrize("bad", ["missing", "duplicate", "empty", "device", "relative", "file"])
async def test_native_invalid_inputs_before_spawn(native, tmp_path, bad):
    cfg = native.worker.config
    if bad == "missing":
        native.models["lm"].unlink()
    elif bad == "duplicate":
        (tmp_path / "other-decoder-Q8.gguf").write_bytes(b"x")
    elif bad == "empty":
        native.models["dit"].write_bytes(b"")
    elif bad == "device":
        cfg.acemusic_device = "CUDA0 --host"
    else:
        cfg.acemusic_extra_lib_dirs = [
            Path("relative") if bad == "relative" else native.models["lm"]
        ]
    with pytest.raises(ValueError):
        await native.worker.generate(request(), "jazz")
    assert not native.commands


@pytest.mark.parametrize(
    "failure",
    [
        "identity",
        "exit",
        "defaults",
        "failed",
        "cancelled",
        "empty",
        "mime",
        "large",
        "gamemode",
        "timeout",
    ],
)
async def test_native_cleanup(native, failure, monkeypatch):
    native.failure = failure
    worker = native.worker
    if failure == "large":
        monkeypatch.setattr(music_worker, "_MAX_MP3_BYTES", 4)
    if failure == "timeout":
        worker.generation_timeout = 0.1
    task = asyncio.create_task(worker.generate(request(LyricsMode.CUSTOM), "jazz"))
    if failure == "gamemode":
        await asyncio.wait_for(native.polling.wait(), 3)
        worker.arbiter.set_gamemode(True)
        await worker.arbiter.wait_idle()
    expected = {"gamemode": GameModeError, "timeout": TimeoutError}.get(failure, RuntimeError)
    with pytest.raises(expected):
        await task
    if failure in ("identity", "defaults"):
        assert native.requests == [("GET", "/health"), ("GET", "/props")]
    if failure in ("gamemode", "timeout"):
        assert native.requests[-1] == ("POST", "/job?id=ab42&cancel=1")
    assert native.processes[0].reaped
    assert worker.arbiter.state.active_gpu_slot == GpuSlot.IDLE
    for folder in ("tracks", "lyrics"):
        assert not list((native.data / folder).iterdir())


def test_recommended_yue2_reserve():
    from discord_local_fm.config import recommended_yue2_reserve_sec

    assert recommended_yue2_reserve_sec(18, 48, 90) == 74.25
    assert recommended_yue2_reserve_sec(1, 1, 30) == 5
    assert recommended_yue2_reserve_sec(600, 600, 600) == 300
