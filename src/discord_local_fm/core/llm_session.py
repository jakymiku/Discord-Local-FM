"""One foreground language server per GPU lease, or an explicitly external CPU service."""

from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
import socket
from collections.abc import Awaitable, Callable
from pathlib import Path

import httpx

from discord_local_fm.config import AppConfig, LlmConfig, check_model_reference
from discord_local_fm.core.gpu_arbiter import GameModeError, GpuArbiter, managed_process
from discord_local_fm.core.intel_fetcher import bounded_request, local_endpoint
from discord_local_fm.core.llm_client import LLMClient
from discord_local_fm.core.models import GpuSlot
from discord_local_fm.engines import resolve_engines

type Operation[T] = Callable[[LLMClient], Awaitable[T]]


def check_llm_model(path: Path) -> Path:
    """Check an entry GGUF and its conventionally named shards by file metadata only."""
    first = check_model_reference(path)
    if first.suffix.lower() != ".gguf":
        raise ValueError("Expected a local GGUF entry file")
    parts = re.fullmatch(r"(.+)-([0-9]{5})-of-([0-9]{5})", first.stem, re.I)
    if parts:
        count = int(parts[3])
        if parts[2] != "00001" or not 1 <= count <= 1024:
            raise ValueError("Select the first GGUF shard of a valid split model")
        for i in range(2, count + 1):
            sibling = first.with_name(f"{parts[1]}-{i:05d}-of-{parts[3]}{first.suffix}")
            check_model_reference(sibling)
    return first


def _check_port(host: str, port: int) -> None:
    """Do not take over an existing listener. Also check a unique alias after startup."""
    with socket.socket(socket.AF_INET6 if host == "::1" else socket.AF_INET) as sock:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            sock.bind((host, port))
        except OSError as exc:
            raise RuntimeError(
                "LLM port unavailable; check llm.base_url and existing servers"
            ) from exc


def _child_env() -> dict[str, str]:
    # Inherited LLAMA_ARG_* can load other weights, enable tools or change the listener.
    allowed = {
        "PATH",
        "WINDIR",
        "SYSTEMROOT",
        "SYSTEMDRIVE",
        "TEMP",
        "TMP",
        "TMPDIR",
        "HOME",
        "USERPROFILE",
        "LOCALAPPDATA",
        "APPDATA",
        "LANG",
        "LC_ALL",
        "CUDA_VISIBLE_DEVICES",
        "CUDA_PATH",
        "LD_LIBRARY_PATH",
        "OMP_NUM_THREADS",
    }
    env = {k: v for k, v in os.environ.items() if k.upper() in allowed}
    return {**env, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}


async def _get(client: httpx.AsyncClient, url: str) -> dict:
    raw = await bounded_request(client, "GET", url, timeout=3, limit=256 * 1024)
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Invalid LLM server response")
    return data


async def _verify_model(client: httpx.AsyncClient, base: str, alias: str) -> None:
    models = (await _get(client, base + "/models")).get("data")
    if isinstance(models, list):
        for model in models:
            if isinstance(model, dict) and model.get("id") == alias:
                status = model.get("status")
                if status is None or isinstance(status, dict) and status.get("value") == "loaded":
                    return
    raise RuntimeError("LLM server does not advertise the expected loaded model")


class LLMSession:
    """Run an entire script pass before releasing the GPU to music or speech.

    Stock PolyStrata uses a separate API launcher and engine. Only a verified
    foreground bridge with llama-server flags, endpoints and shutdown semantics
    may opt in. No setup scripts, service reuse or stopping other applications.
    """

    def __init__(
        self,
        config: LlmConfig,
        arbiter: GpuArbiter,
        *,
        client: LLMClient | None = None,
        startup_timeout: float = 300,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.config = config.model_copy()
        self.arbiter = arbiter
        self._base = local_endpoint(config.base_url, "/v1")
        self._client = client or LLMClient(config, transport=transport)
        self._transport = transport
        self._startup_timeout = startup_timeout
        self._running = False

    def validate(self) -> Path | None:
        """Check configuration without launching or connecting. None means external CPU."""
        binary = os.getenv("DLFM_LLM_SERVER_BIN", "")
        bridge = os.getenv("DLFM_POLYSTRATA_BRIDGE") == "1"
        if os.getenv("DLFM_LLM_EXTERNAL_CPU") == "1":
            if binary or bridge or self.config.model_path is not None:
                raise ValueError("External CPU mode cannot also configure a managed LLM")
            if not self.config.model.strip():
                raise ValueError("An external CPU service requires llm.model")
            return None
        url = httpx.URL(self._base)
        if url.scheme != "http" or not url.port or url.port < 1024:
            raise ValueError("Managed LLM requires loopback HTTP with an explicit port >= 1024")
        if self.config.model_path is None:
            raise ValueError("Managed LLM requires DLFM_LLM_SERVER_BIN and llm.model_path")
        path = Path(resolve_engines(AppConfig(llm=self.config)).require("llm"))
        name = path.stem.lower()
        if name in {"strata-poly", "polystrata"}:
            raise ValueError("The stock PolyStrata launcher is not a foreground HTTP server")
        if self.config.backend == "polystrata":
            if not bridge or name == "llama-server":
                raise ValueError("A verified foreground DLFM_POLYSTRATA_BRIDGE=1 is required")
        elif bridge:
            raise ValueError("DLFM_POLYSTRATA_BRIDGE conflicts with llama_server")
        # Recheck the configured GGUF every time. Never search or download a replacement.
        check_llm_model(self.config.model_path)
        return path

    async def _ready(self, proc: asyncio.subprocess.Process, alias: str) -> None:
        async with (
            asyncio.timeout(self._startup_timeout),
            httpx.AsyncClient(transport=self._transport, trust_env=False) as http,
        ):
            while proc.returncode is None:
                try:
                    health = await _get(http, self._base.removesuffix("/v1") + "/health")
                    if health.get("status") != "ok":
                        raise RuntimeError("Unexpected LLM health response")
                    await _verify_model(http, self._base, alias)
                    if proc.returncode is None:
                        return
                    break
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code != 503:
                        raise
                except (httpx.ConnectError, httpx.TimeoutException, TimeoutError):
                    pass  # Still binding or loading the model.
                await asyncio.sleep(0.25)
        raise RuntimeError(f"LLM server exited during startup ({proc.returncode})")

    async def run[T](self, operation: Operation[T]) -> T:
        return await self.arbiter.run(GpuSlot.LLM, lambda: self.run_in_slot(operation))

    async def run_in_slot[T](self, operation: Operation[T]) -> T:
        """For Prebaker, which already owns an LLM lease. Do not nest or share a lease."""
        if self.arbiter.gamemode_enabled:
            raise GameModeError("LLM disabled in game mode")
        if not self.arbiter.owns_slot(GpuSlot.LLM) or self._running:
            raise RuntimeError("An exclusive LLM slot is required")
        self._running = True
        try:
            path = self.validate()
            if path is None:
                # User attests CPU-only. We cannot verify GPU residency or unload this service.
                async with httpx.AsyncClient(transport=self._transport, trust_env=False) as http:
                    await _verify_model(http, self._base, self.config.model)
                return await operation(self._client)
            url = httpx.URL(self._base)
            assert url.port is not None
            _check_port(url.host, url.port)
            # A fresh ID prevents an unrelated listener winning the bind race from
            # receiving the show script. Keep this alias local to a single launch.
            alias = "dlfm-" + secrets.token_hex(16)
            config = self.config.model_copy(update={"model": alias})
            client = LLMClient(config, transport=self._transport)
            args = [
                str(path),
                "--host",
                url.host,
                "--port",
                str(url.port),
                "--alias",
                alias,
                *client.server_args,
            ]
            if config.backend == "llama_server":
                args.extend(["--offline", "--no-webui", "--parallel", "1", "--ctx-size", "8192"])
            async with managed_process(args, env=_child_env(), cwd=path.parent) as proc:
                await self._ready(proc, alias)
                result = await operation(client)
                if proc.returncode is not None:
                    raise RuntimeError(f"LLM server died during generation ({proc.returncode})")
                return result
        finally:
            self._running = False
