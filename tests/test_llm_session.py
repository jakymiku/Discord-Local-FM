"""Offline lifecycle tests: no listeners, external services, model downloads or GPU."""

import asyncio
import json
import os
import re
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from discord_local_fm.config import LlmConfig
from discord_local_fm.core import gpu_arbiter, llm_session
from discord_local_fm.core.gpu_arbiter import GameModeError, GpuArbiter
from discord_local_fm.core.llm_session import LLMSession
from discord_local_fm.core.models import GpuSlot, RadioState


class Child:
    returncode = None
    reaped = False

    def terminate(self):
        self.returncode = -15

    async def wait(self):
        assert self.returncode is not None
        await asyncio.sleep(0)
        self.reaped = True
        return self.returncode


class Server:
    def __init__(self, tmp_path):
        self.arbiter = GpuArbiter(RadioState())
        self.exe = tmp_path / "verified engine.exe"
        self.exe.write_bytes(b"mock")
        self.exe.chmod(0o755)
        self.model = tmp_path / "外部参照 & FM.gguf"
        self.model.write_bytes(b"mock GGUF")
        self.config = LlmConfig(backend="llama_server", model_path=self.model)
        self.port_check = Mock()
        self.children = []
        self.paths = []
        self.alias = self.config.model
        self.health = [200]

    def session(self, **kwargs):
        return LLMSession(
            self.config, self.arbiter, transport=httpx.MockTransport(self.respond), **kwargs
        )

    async def spawn(self, *args, **kwargs):
        assert self.arbiter.state.active_gpu_slot == GpuSlot.LLM
        assert not self.children or self.children[-1].reaped
        self.args = args
        self.options = kwargs
        self.alias = args[args.index("--alias") + 1]
        self.children.append(Child())
        return self.children[-1]

    def respond(self, request):
        assert self.arbiter.owns_slot(GpuSlot.LLM)
        assert request.url.host == "127.0.0.1" and request.url.port == 8080
        path = request.url.path
        self.paths.append(path)
        if path == "/health":
            code = self.health.pop(0) if len(self.health) > 1 else self.health[0]
            return httpx.Response(code, json={"status": "ok"})
        if path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": self.alias}]})
        assert request.method == "POST" and path == "/v1/chat/completions"
        assert json.loads(request.content)["model"] == self.alias
        message = {"content": json.dumps({"caption": "blues"})}
        return httpx.Response(200, json={"choices": [{"message": message}]})


@pytest.fixture
def server(monkeypatch, tmp_path):
    fixture = Server(tmp_path)
    monkeypatch.delenv("DLFM_POLYSTRATA_DIR", raising=False)
    monkeypatch.delenv("DLFM_LLM_EXTERNAL_CPU", raising=False)
    monkeypatch.delenv("DLFM_POLYSTRATA_BRIDGE", raising=False)
    monkeypatch.setenv("DLFM_LLM_SERVER_BIN", str(fixture.exe))
    monkeypatch.setattr(llm_session, "_check_port", fixture.port_check)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fixture.spawn)
    return fixture


async def generate(client):
    return await client.translate_caption("ブルース")


async def test_eager_session_owns_llm_slot(server):
    loop = asyncio.get_running_loop()
    prev = loop.get_task_factory()
    loop.set_task_factory(asyncio.eager_task_factory)
    try:
        assert await server.session().run(generate) == "blues, instrumental"
        assert server.children[0].reaped
    finally:
        loop.set_task_factory(prev)


@pytest.mark.parametrize("backend", ["llama_server", "polystrata"])
async def test_owned_server_is_ready_then_reaped_before_music(server, monkeypatch, backend):
    for name in ("DISCORD_TOKEN", "DLFM_MCP_AUTH_TOKEN", "LLAMA_ARG_HOST", "HF_TOKEN"):
        monkeypatch.setenv(name, "never-inherit")
    server.config.backend = backend
    if backend == "polystrata":
        monkeypatch.setenv("DLFM_POLYSTRATA_BRIDGE", "1")
    server.health = [503, 200]
    session = server.session()
    assert session.validate() == server.exe.resolve()
    assert not server.children and not server.paths

    async def play():
        assert server.children[0].reaped
        return "ready"

    jobs = await asyncio.gather(session.run(generate), server.arbiter.run(GpuSlot.MUSIC, play))
    assert jobs == ["blues, instrumental", "ready"]
    assert server.paths == ["/health", "/health", "/v1/models", "/v1/chat/completions"]
    server.port_check.assert_called_once_with("127.0.0.1", 8080)
    args = server.args
    assert args[0] == str(server.exe.resolve())
    assert args[args.index("--model") + 1] == str(server.model)
    assert args[args.index("--host") + 1] == "127.0.0.1"
    assert args[args.index("--port") + 1] == "8080"
    assert args[args.index("--alias") + 1] == server.alias != server.config.model
    if backend == "polystrata":
        assert args[args.index("--ram-experts-mib") + 1] == "6144"
    else:
        assert "--ram-experts-mib" not in args and "--offline" in args
    assert server.options["shell"] is False
    assert "never-inherit" not in server.options["env"].values()
    assert server.options["env"]["HF_HUB_OFFLINE"] == "1"
    assert server.model.read_bytes() == b"mock GGUF"
    assert list(server.model.parent.glob("*.gguf")) == [server.model]
    assert server.arbiter.state.active_gpu_slot == GpuSlot.IDLE


async def test_prebake_can_reuse_one_lease_not_steal_or_nest_it(server):
    session = server.session()
    with pytest.raises(RuntimeError, match="exclusive"):
        await session.run_in_slot(generate)
    with pytest.raises(RuntimeError, match="exclusive"):
        await server.arbiter.run(GpuSlot.MUSIC, lambda: session.run_in_slot(generate))

    async def plan(client):
        with pytest.raises(RuntimeError, match="exclusive"):
            await session.run_in_slot(generate)
        return await generate(client), await generate(client)

    async def prebake():
        with pytest.raises(RuntimeError, match="exclusive"):
            await asyncio.create_task(session.run_in_slot(generate))
        return await session.run_in_slot(plan)

    assert await server.arbiter.run(GpuSlot.LLM, prebake) == ("blues, instrumental",) * 2
    assert len(server.children) == 1 and server.children[0].reaped


@pytest.mark.parametrize("mode", ["gamemode", "cancel", "operation_error", "exit"])
async def test_interrupt_never_leaves_server_running(server, mode):
    started = asyncio.Event()

    async def blocked(client):
        started.set()
        if mode == "operation_error":
            raise LookupError("failed generation")
        if mode == "exit":
            server.children[0].returncode = 9
            return "not valid"
        await asyncio.Event().wait()

    task = asyncio.create_task(server.session().run(blocked))
    await asyncio.wait_for(started.wait(), timeout=2)
    if mode == "gamemode":
        server.arbiter.set_gamemode(True)
        await server.arbiter.wait_idle()
        with pytest.raises(GameModeError):
            await server.session().run(generate)
    if mode == "cancel":
        task.cancel()
    error = {
        "exit": RuntimeError,
        "operation_error": LookupError,
        "gamemode": GameModeError,
        "cancel": asyncio.CancelledError,
    }[mode]
    with pytest.raises(error):
        await task
    assert len(server.children) == 1 and server.children[0].reaped
    assert server.arbiter.state.active_gpu_slot == GpuSlot.IDLE


@pytest.mark.parametrize("mode", ["timeout", "hijacked", "redirect", "exited", "busy"])
async def test_startup_failure_never_sends_prompt_or_adopts_an_existing_service(server, mode):
    if mode == "timeout":
        server.health = [503]
    elif mode == "redirect":
        server.health = [302]
    elif mode == "busy":
        server.port_check.side_effect = RuntimeError("busy")
    else:
        original = server.respond

        def replace(request):
            if mode == "hijacked":
                server.alias = "unrelated server"
            else:
                server.children[0].returncode = 1
            return original(request)

        server.respond = replace
    with pytest.raises((TimeoutError, RuntimeError, httpx.HTTPStatusError)):
        await server.session(startup_timeout=0.05).run(generate)
    assert "/v1/chat/completions" not in server.paths
    assert len(server.children) == (0 if mode == "busy" else 1)
    assert all(proc.reaped for proc in server.children)


async def test_external_cpu_explicit_only_no_child_and_no_unload(server, monkeypatch):
    monkeypatch.delenv("DLFM_LLM_SERVER_BIN")
    server.config.model_path = None
    with pytest.raises(ValueError, match="DLFM_LLM_SERVER_BIN"):
        await server.session().run(generate)
    assert not server.paths
    monkeypatch.setenv("DLFM_LLM_EXTERNAL_CPU", "1")
    assert server.session().validate() is None
    assert await server.session().run(generate) == "blues, instrumental"
    assert server.paths == ["/v1/models", "/v1/chat/completions"]
    assert not server.children and not server.port_check.called
    server.alias = "other model"
    with pytest.raises(RuntimeError, match="expected loaded model"):
        await server.session().run(generate)
    assert server.paths.count("/v1/chat/completions") == 1


@pytest.mark.parametrize(
    "case",
    [
        "remote",
        "https",
        "relative",
        "missing",
        "bat",
        "bad_model",
        "missing_model",
        "polystrata",
        "stock",
        "unexpected_bridge",
        "conflict",
    ],
)
async def test_invalid_config_fails_before_spawn_or_request(server, monkeypatch, case):
    if case == "remote":
        server.config.base_url = "https://remote.invalid/v1"
    if case == "https":
        server.config.base_url = "https://localhost:8080/v1"
    if case == "relative":
        monkeypatch.setenv("DLFM_LLM_SERVER_BIN", "llama-server.exe")
    if case == "missing":
        monkeypatch.setenv("DLFM_LLM_SERVER_BIN", str(server.exe.with_name("missing.exe")))
    if case in ("bat", "stock"):
        binary = server.exe.with_name("run.bat" if case == "bat" else "strata-poly.exe")
        binary.write_bytes(b"mock")
        binary.chmod(0o755)
        monkeypatch.setenv("DLFM_LLM_SERVER_BIN", str(binary))
    if case == "bad_model":
        server.config.model_path = server.exe
    if case == "missing_model":
        server.config.model_path = None
    if case in ("polystrata", "stock"):
        server.config.backend = "polystrata"
    if case in ("unexpected_bridge", "stock"):
        monkeypatch.setenv("DLFM_POLYSTRATA_BRIDGE", "1")
    if case == "conflict":
        monkeypatch.setenv("DLFM_LLM_EXTERNAL_CPU", "1")
    with pytest.raises(ValueError):
        await server.session().run(generate)
    assert not server.children and not server.paths and not server.port_check.called


def test_split_model_uses_first_and_all_siblings_no_copy_or_weight_reads(server, monkeypatch):
    first = server.model.with_name("分割 FM-00001-of-00002.gguf")
    second = first.with_name("分割 FM-00002-of-00002.gguf")
    first.write_bytes(b"part 1")
    server.config.model_path = first
    with pytest.raises(ValueError):
        server.session().validate()
    second.write_bytes(b"")
    with pytest.raises(ValueError):
        server.session().validate()
    second.write_bytes(b"part 2")
    server.config.model_path = second
    with pytest.raises(ValueError, match="first GGUF shard"):
        server.session().validate()
    files = set(first.parent.iterdir())
    with monkeypatch.context() as patch:
        patch.setattr(llm_session.Path, "open", lambda *a, **k: pytest.fail("opened a weight file"))
        assert llm_session.check_llm_model(first) == first
    assert set(first.parent.iterdir()) == files


async def test_llama_engine_in_explicit_bundle_is_used_directly(server, monkeypatch):
    bundled = server.exe.parent / "engines" / "llm" / "llama-server.exe"
    bundled.parent.mkdir(parents=True)
    bundled.write_bytes(b"mock")
    bundled.chmod(0o755)
    monkeypatch.delenv("DLFM_LLM_SERVER_BIN")
    monkeypatch.setenv("DLFM_ENGINES_DIR", str(bundled.parent.parent))
    assert await server.session().run(generate) == "blues, instrumental"
    assert server.args[0] == str(bundled)
    server.config.backend = "polystrata"
    monkeypatch.setenv("DLFM_POLYSTRATA_BRIDGE", "1")
    with pytest.raises(ValueError):
        server.session().validate()
    assert len(server.children) == 1


@pytest.fixture
def native(server, monkeypatch, tmp_path):
    root = tmp_path / "native engine"
    server.config.backend = "polystrata"
    monkeypatch.delenv("DLFM_LLM_SERVER_BIN")
    monkeypatch.setenv("DLFM_POLYSTRATA_DIR", str(root))
    server.root = root
    server.engine = root / ("engine/strata-poly.exe" if os.name == "nt" else "engine/strata-poly")
    server.python = root / ("venv/Scripts/python.exe" if os.name == "nt" else "venv/bin/python")
    server.script = root / "terminal/serve/server.py"
    for path in (server.engine, server.python, server.script):
        path.parent.mkdir(parents=True)
        path.write_bytes(b"mock")
        path.chmod(0o755)
    server.pack = root / "packs/FM_9"
    (server.pack / "tokenizer").mkdir(parents=True)
    (server.pack / "expert-profile.txt").write_bytes(b"profile")
    lib = "Lib" if os.name == "nt" else "lib/python3.12"
    package = root / "venv" / lib / "site-packages/nvidia/cuda"
    server.libs = [package / sub for sub in ("bin", "bin/x86_64", "lib")]
    for path in reversed(server.libs):
        path.mkdir(parents=True, exist_ok=True)

    async def spawn(*args, **kwargs):
        server.runtime = Path(args[args.index("--config") + 1])
        server.data = json.loads(server.runtime.read_text(encoding="utf8"))
        server.alias = server.data["model_name"]
        server.args = args
        server.options = kwargs
        server.children.append(Child())
        return server.children[-1]

    original = server.respond

    def respond(request):
        if request.url.path == "/health":
            server.paths.append("/health")
            return httpx.Response(200, json={"loaded": len(server.paths) > 1})
        return original(request)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    server.respond = respond
    return server


@pytest.mark.parametrize("reserve,threads", [(768, 8), (255, 0)])
async def test_native_runtime(native, reserve, threads):
    native.config.polystrata_vram_reserve_mib = reserve
    native.config.polystrata_threads = threads
    assert await native.session().run(generate) == "blues, instrumental"
    assert native.paths == ["/health", "/health", "/v1/models", "/v1/chat/completions"]
    assert native.args == (
        str(native.python),
        str(native.script),
        "--engine",
        "strata",
        "--config",
        str(native.runtime),
        "--port",
        "8080",
    )
    assert native.options["cwd"] == native.root / "terminal"
    assert native.options["env"]["HF_HUB_OFFLINE"] == "1"
    assert re.fullmatch("dlfm-[0-9a-f]{32}", native.alias)
    assert native.data == {
        "exe": str(native.engine),
        "args": [
            "--model",
            str(native.model),
            "--max-context",
            "8192",
            "--expert-profile",
            str(native.pack / "expert-profile.txt"),
            "--kv",
            "fp16",
        ]
        + (["--vram-reserve-mib", "768", "--threads", "8"] if threads else []),
        "lib_dirs": list(map(str, [native.engine.parent, *native.libs])),
        "cwd": str(native.root / "terminal"),
        "tokenizer": str(native.pack / "tokenizer"),
        "model_name": native.alias,
        "display_name": native.model.stem,
        "host": "127.0.0.1",
        "port": 8080,
        "parallel": 1,
        "reasoning_loop_recovery": "wrap",
        "reasoning_budget_tokens": 1024,
    }
    assert native.runtime.name == "runtime.json" and not native.runtime.parent.exists()
    assert native.children[0].reaped
    assert native.arbiter.state.active_gpu_slot == GpuSlot.IDLE


async def test_native_gamemode(native, monkeypatch):
    stopped = Mock(return_value=True)
    job = Mock(return_value=stopped)
    monkeypatch.setattr(gpu_arbiter, "_windows_job", job)
    if os.name == "nt":
        monkeypatch.setattr(Child, "pid", 12345, raising=False)
    started = asyncio.Event()

    async def block(client):
        started.set()
        await asyncio.Event().wait()

    task = asyncio.create_task(native.session().run(block))
    await asyncio.wait_for(started.wait(), 2)
    native.arbiter.set_gamemode(True)
    await native.arbiter.wait_idle()
    with pytest.raises(GameModeError):
        await task
    if os.name == "nt":
        job.assert_called_once_with(12345)
        stopped.assert_called_once_with()
    assert native.children[0].reaped and not native.runtime.parent.exists()
    assert native.arbiter.state.active_gpu_slot == GpuSlot.IDLE


@pytest.mark.parametrize("case", ["expert-profile.txt", "tokenizer", "external", "relative"])
async def test_native_invalid_before_launch(native, monkeypatch, case):
    if case == "external":
        native.config.model_path = None
        monkeypatch.setenv("DLFM_LLM_EXTERNAL_CPU", "1")
    elif case == "relative":
        monkeypatch.setenv("DLFM_POLYSTRATA_DIR", "relative")
    else:
        (native.pack / case).rename(native.pack / "missing")
    with pytest.raises(ValueError):
        await native.session().run(generate)
    assert not native.children and not native.paths and not native.port_check.called
