"""One ACE Music v1 Flash track per GPU lease, with no shared resident service."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import secrets
import shutil
import socket
import stat
from contextlib import suppress
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from time import monotonic

import httpx

from discord_local_fm.config import GpuConfig, check_model_reference
from discord_local_fm.core.gpu_arbiter import GpuArbiter, managed_process, run_process
from discord_local_fm.core.models import GpuSlot, LyricsMode, TrackRequest
from discord_local_fm.core.yue2_engine import get_ace_codes, render_yue2
from discord_local_fm.engines import _absolute_local, checked_stat

_LOG = logging.getLogger(__name__)
_MAX_MP3_BYTES = 64 * 1024 * 1024
_NUMBERED_FILE = re.compile(r"([0-9]+)-s[0-9]+\.(?:mp3|txt)", re.IGNORECASE)


def _unused_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


async def _check_default_service(binary: str, env: dict[str, str]) -> None:
    """Never take over a desktop session or load a second copy of its models."""
    async with (
        asyncio.timeout(10),
        managed_process([binary, "ps", "--json"], env=env, capture_stdout=True) as proc,
    ):
        output, _ = await proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError("Cannot check ACE Music service status")
        try:
            status = json.loads(output)
        except ValueError as exc:
            raise RuntimeError("Invalid ACE Music service status") from exc
        if not isinstance(status, dict) or status.get("running") is not False:
            raise RuntimeError("Close the existing ACE Music service before generating tracks")


async def _wait_ready(server: asyncio.subprocess.Process, host: str) -> None:
    async with httpx.AsyncClient(base_url=host, timeout=2, trust_env=False) as client:
        while server.returncode is None:
            try:
                identity = await client.get("/api/identity")
                identity.raise_for_status()
                if identity.json().get("service") != "acemusic":
                    raise RuntimeError("Unexpected process on the ACE Music port")
                response = await client.get("/api/info")
            except (httpx.ConnectError, httpx.TimeoutException):
                # The foreground service may still be preparing its runtime.
                pass
            else:
                response.raise_for_status()
                readiness = response.json().get("readiness")
                # A cold service is live; the run client wakes its models.
                if readiness in ("ready", "cold"):
                    if server.returncode is None:
                        return
                    break
                if readiness != "warming":
                    raise RuntimeError("ACE Music did not load its models")
            await asyncio.sleep(0.5)
    raise RuntimeError(f"ACE Music service exited during startup ({server.returncode})")


def _next_stem(tracks_dir: Path, lyrics_dir: Path, seed: int) -> str:
    last = max(
        (
            int(match[1])
            for folder in (tracks_dir, lyrics_dir)
            for path in folder.iterdir()
            if (match := _NUMBERED_FILE.fullmatch(path.name))
        ),
        default=0,
    )
    return f"{last + 1:04d}-s{seed}"


def _native_models(root: Path | None) -> dict[str, Path]:
    if root is None:
        raise ValueError("am-server requires acemusic_models_dir")
    try:
        root = _absolute_local(str(root.expanduser().absolute()))
        checked_stat(root)
        root = check_model_reference(root, directory=True)
        files = list(root.iterdir())
        models = {}
        for role in ("lm", "dit", "decoder"):
            matches = [p for p in files if p.match(f"*-{role}-*.gguf", case_sensitive=False)]
            if len(matches) != 1 or matches[0] in models.values():
                raise ValueError(f"Expected exactly one distinct {role} GGUF")
            model = _absolute_local(str(matches[0]))
            info = checked_stat(model)
            if not stat.S_ISREG(info.st_mode) or not info.st_size:
                raise ValueError(f"Expected nonempty {role} GGUF")
            models[role] = model
        return models
    except OSError as exc:
        raise ValueError("Cannot access am-server models") from exc


def _native_options(config: GpuConfig, env: dict[str, str]) -> list[str]:
    options = ["--low-vram"] if config.acemusic_low_vram else []
    device = config.acemusic_device
    if device is not None:
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9:_-]{0,31}", device):
            raise ValueError("Invalid acemusic_device")
        options.extend(["--device", device])
    dirs = []
    for directory in config.acemusic_extra_lib_dirs:
        path = _absolute_local(str(directory))
        try:
            if os.pathsep in str(path) or not stat.S_ISDIR(checked_stat(path).st_mode):
                raise ValueError("Invalid am-server library directory")
        except OSError as exc:
            raise ValueError("Cannot access am-server library directory") from exc
        dirs.append(str(path))
    if dirs:
        if env.get("PATH"):
            dirs.append(env["PATH"])
        env["PATH"] = os.pathsep.join(dirs)
    return options


def _json_object(response: httpx.Response) -> dict:
    if response.status_code != 200:
        raise RuntimeError(f"am-server HTTP error ({response.status_code})")
    try:
        data = response.json()
    except ValueError as exc:
        raise RuntimeError("Invalid am-server JSON") from exc
    if not isinstance(data, dict):
        raise RuntimeError("Expected am-server JSON object")
    return data


async def _native_ready(
    client: httpx.AsyncClient, server: asyncio.subprocess.Process, models: dict[str, Path]
) -> None:
    while server.returncode is None:
        try:
            health = await client.get("/health", timeout=2)
            if _json_object(health).get("status") != "ok":
                raise RuntimeError("Unexpected am-server health status")
            props = _json_object(await client.get("/props", timeout=2))
        except (httpx.ConnectError, httpx.TimeoutException):
            await asyncio.sleep(0.5)
            continue
        if not isinstance(props.get("defaults"), dict) or any(
            not isinstance(props.get(role), str) or PureWindowsPath(props[role]).name != model.name
            for role, model in models.items()
        ):
            raise RuntimeError("Unexpected process or models on the am-server port")
        if server.returncode is None:
            return
    raise RuntimeError("am-server exited during startup")


async def _download_mp3(client: httpx.AsyncClient, job: str, output: Path) -> None:
    async with client.stream("GET", "/job", params={"id": job, "stream": 0}) as response:
        mime = response.headers.get("content-type", "").partition(";")[0].strip().lower()
        if response.status_code != 200 or mime != "audio/mpeg":
            raise RuntimeError("Expected am-server MP3 response")
        with output.open("xb") as file:
            async for chunk in response.aiter_bytes():
                if file.tell() + len(chunk) > _MAX_MP3_BYTES:
                    raise RuntimeError("am-server MP3 exceeds size limit")
                file.write(chunk)
            if not file.tell():
                raise RuntimeError("Empty am-server MP3")


async def _native_job(
    client: httpx.AsyncClient,
    server: asyncio.subprocess.Process,
    payload: dict,
    output: Path,
    *,
    want_codes: bool = False,
    codes_deadline: float | None = None,
) -> str | None:
    job = _json_object(await client.post("/synth", json=payload)).get("id")
    if not isinstance(job, str) or not re.fullmatch(r"[0-9a-fA-F]{1,128}", job):
        raise RuntimeError("Invalid am-server job ID")
    try:
        while server.returncode is None:
            status = _json_object(await client.get("/job", params={"id": job})).get("status")
            if status == "done" and server.returncode is None:
                await _download_mp3(client, job, output)
                if want_codes:
                    try:
                        seconds = (
                            10 if codes_deadline is None else min(10, codes_deadline - monotonic())
                        )
                        if seconds <= 0:
                            return None
                        async with asyncio.timeout(seconds):
                            return await get_ace_codes(client, job)
                    except (httpx.HTTPError, TimeoutError, ValueError) as exc:
                        _LOG.warning(
                            "ACE music codes unavailable; retaining ACE audio (%s)",
                            type(exc).__name__,
                        )
                return None
            if status != "running":
                raise RuntimeError("am-server job did not complete")
            await asyncio.sleep(0.5)
        raise RuntimeError("am-server exited during generation")
    except asyncio.CancelledError:
        if server.returncode is None:
            with suppress(Exception):
                async with asyncio.timeout(1):
                    await client.post("/job", params={"id": job, "cancel": 1}, timeout=1)
        raise


def _save_comparison(
    target: Path, ace: Path, selected: Path, ace_seconds: float, yue2_seconds: float | None
) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.mkdir()  # refuse to overwrite a previous comparison
    items = [("ace.mp3", ace)]
    if selected != ace:
        items.append(("yue2.mp3", selected))
    for name, source in items:
        with source.open("rb") as incoming, (target / name).open("xb") as outgoing:
            shutil.copyfileobj(incoming, outgoing)
    with (target / "timings.json").open("x", encoding="utf-8") as report:
        json.dump(
            {
                "ace_seconds": ace_seconds,
                "yue2_seconds": yue2_seconds,
                "selected": "yue2" if selected != ace else "ace",
            },
            report,
            indent=2,
        )


class MusicWorker:
    """Generate from an already translated caption and, in auto mode, prepared lyrics."""

    def __init__(
        self,
        config: GpuConfig,
        arbiter: GpuArbiter,
        data_dir: Path = Path("data"),
        *,
        startup_timeout: float = 300,
        generation_timeout: float = 1800,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.config = config
        self.arbiter = arbiter
        self.data_dir = data_dir.resolve()
        self.startup_timeout = startup_timeout
        self.generation_timeout = generation_timeout
        self.transport = transport

    async def generate(
        self,
        request: TrackRequest,
        caption: str,
        *,
        lyrics: str | None = None,
        seed: int | None = None,
        use_yue2: bool = False,
        yue2_deadline: float | None = None,
        comparison_dir: Path | None = None,
    ) -> Path:
        caption = caption.strip()
        if not caption or caption.startswith("-") or "\x00" in caption or len(caption) > 4096:
            raise ValueError("Expected a nonempty music caption, not a CLI option")
        if seed is None:
            seed = secrets.randbits(32)
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Seed must be an unsigned 32-bit integer")
        if request.lyrics_mode == LyricsMode.INSTRUMENTAL:
            lyrics = None
            if not re.search(r"\binstrumental\b", caption, re.IGNORECASE):
                caption += ", instrumental"
        else:
            if request.lyrics_mode == LyricsMode.CUSTOM:
                lyrics = request.lyrics_text
            if not lyrics or not lyrics.strip() or "\x00" in lyrics or len(lyrics) > 20_000:
                raise ValueError("Provide custom lyrics or generate auto lyrics before music")

        duration = request.duration_sec
        if type(duration) is not int or not 30 <= duration <= 600:
            raise ValueError("Track duration must be between 30 and 600 seconds")
        if not use_yue2 and comparison_dir is None:
            return await self.arbiter.run(
                GpuSlot.MUSIC, lambda: self._generate(caption, duration, seed, lyrics)
            )
        return await self.arbiter.run(
            GpuSlot.MUSIC,
            lambda: self._generate(
                caption,
                duration,
                seed,
                lyrics,
                use_yue2=use_yue2,
                yue2_deadline=yue2_deadline,
                comparison_dir=comparison_dir,
            ),
        )

    async def _generate(
        self,
        caption: str,
        duration: int,
        seed: int,
        lyrics: str | None,
        *,
        use_yue2: bool = False,
        yue2_deadline: float | None = None,
        comparison_dir: Path | None = None,
    ) -> Path:
        binary = self.config.acemusic_bin
        model_dir = self.config.acemusic_models_dir
        backend = self.config.acemusic_backend
        native = backend == "am_server" or (
            backend == "auto" and Path(binary).stem.lower() == "am-server"
        )
        if comparison_dir is not None:
            cache = self.data_dir / "cache"
            comparison_dir = comparison_dir.absolute()
            if (
                not (native and use_yue2 and self.config.yue2_enabled and duration <= 360)
                or comparison_dir.parent != cache
                or comparison_dir.resolve() != comparison_dir
                or comparison_dir.exists()
            ):
                raise ValueError(
                    "Choose a new comparison directory in data/cache and enable native YuE2"
                )
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        env.pop("ACEMUSIC_HOST", None)
        if native:
            models = _native_models(model_dir)
            options = _native_options(self.config, env)
        else:
            if model_dir is not None:
                check_model_reference(model_dir, directory=True)
            env["ACEMUSIC_LOW_VRAM"] = "1" if self.config.acemusic_low_vram else "0"
            await _check_default_service(binary, env)

        tracks_dir = self.data_dir / "tracks"
        lyrics_dir = self.data_dir / "lyrics"
        for directory in (tracks_dir, lyrics_dir):
            if directory.resolve() != directory:
                raise ValueError("Generated files must stay in the radio data directory")
            directory.mkdir(parents=True, exist_ok=True)
        stem = _next_stem(tracks_dir, lyrics_dir, seed)
        target = tracks_dir / f"{stem}.mp3"
        # Keep the service's library and partial files out of the playable list.
        with TemporaryDirectory(dir=tracks_dir, prefix=".ace-") as staging:
            output = Path(staging) / target.name
            lyrics_path = lyrics_dir / f"{stem}.txt"
            wrote_lyrics = False
            try:
                if lyrics is not None:
                    with lyrics_path.open("x", encoding="utf-8", newline="") as file:
                        wrote_lyrics = True
                        file.write(lyrics)
                if native:
                    payload = {
                        "caption": caption,
                        "lyrics": lyrics or "",
                        "duration": float(duration),
                        "seed": seed,
                        "lm_seed": seed,
                        "streaming": False,
                        "output_format": "mp3",
                        "mp3_bitrate": self.config.acemusic_mp3_bitrate,
                    }
                    want_codes = (
                        use_yue2
                        and self.config.yue2_enabled
                        and duration <= 360
                        and (yue2_deadline is None or monotonic() < yue2_deadline)
                    )
                    ace_started = monotonic()
                    if want_codes:
                        codes = await self._render_native(
                            models,
                            options,
                            env,
                            payload,
                            output,
                            want_codes=True,
                            codes_deadline=yue2_deadline,
                        )
                    else:
                        await self._render_native(models, options, env, payload, output)
                        codes = None
                    ace_output = output
                    ace_elapsed = monotonic() - ace_started
                    yue_elapsed = None
                    remaining = None if yue2_deadline is None else yue2_deadline - monotonic()
                    if codes and (remaining is None or remaining >= 5.0):
                        rendered = Path(staging) / "yue2.mp3"
                        yue_started = monotonic()
                        try:
                            async with asyncio.timeout(remaining):
                                await render_yue2(
                                    self.config,
                                    {
                                        k: v
                                        for k, v in os.environ.items()
                                        if k.upper() not in {"DISCORD_TOKEN", "DLFM_MCP_AUTH_TOKEN"}
                                    },
                                    _unused_port(),
                                    codes,
                                    caption,
                                    lyrics,
                                    seed,
                                    rendered,
                                    transport=self.transport,
                                )
                            if (
                                rendered.is_symlink()
                                or not rendered.is_file()
                                or not rendered.stat().st_size
                            ):
                                raise RuntimeError("YuE2 returned without a nonempty MP3")
                        except (
                            httpx.HTTPError,
                            OSError,
                            TimeoutError,
                            ValueError,
                            RuntimeError,
                        ) as exc:
                            _LOG.warning(
                                "YuE2 failed; retaining ACE audio (%s)", type(exc).__name__
                            )
                        else:
                            yue_elapsed = monotonic() - yue_started
                            _LOG.info(
                                "ACE-to-YuE2 seconds: ACE %.2f, YuE2 %.2f",
                                ace_elapsed,
                                yue_elapsed,
                            )
                            output = rendered
                    if comparison_dir is not None:
                        _save_comparison(
                            comparison_dir, ace_output, output, ace_elapsed, yue_elapsed
                        )
                else:
                    args = [
                        binary,
                        "run",
                        caption,
                        "--seed",
                        str(seed),
                        "--duration",
                        str(duration),
                        "-o",
                        str(output),
                        "--quiet",
                    ]
                    if wrote_lyrics:
                        args.extend(["--lyrics-file", str(lyrics_path)])
                    await self._render(args, env, Path(staging) / "library")
                if output.is_symlink() or not output.is_file() or output.stat().st_size == 0:
                    raise RuntimeError("ACE Music returned without a nonempty MP3")
                # Publish atomically without replacing an existing recording.
                if os.name == "nt":
                    output.rename(target)
                else:
                    target.hardlink_to(output)
                self.last_engine = "yue2" if output.name == "yue2.mp3" else "ace"
            except BaseException:
                if wrote_lyrics:
                    lyrics_path.unlink(missing_ok=True)
                raise
        return target

    async def _render_native(
        self,
        models: dict[str, Path],
        options: list[str],
        env: dict[str, str],
        payload: dict,
        output: Path,
        *,
        want_codes: bool = False,
        codes_deadline: float | None = None,
    ) -> str | None:
        port = _unused_port()
        args = [
            self.config.acemusic_bin,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--max-batch",
            "1",
        ]
        for role, model in models.items():
            args.extend([f"--{role}", str(model)])
        async with (
            managed_process(args + options, env=env) as server,
            httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{port}",
                trust_env=False,
                follow_redirects=False,
                transport=self.transport,
                timeout=self.generation_timeout,
            ) as client,
        ):
            async with asyncio.timeout(self.startup_timeout):
                await _native_ready(client, server, models)
            async with asyncio.timeout(self.generation_timeout):
                if not want_codes:
                    return await _native_job(client, server, payload, output)
                return await _native_job(
                    client, server, payload, output, want_codes=True, codes_deadline=codes_deadline
                )

    async def _render(self, args: list[str], env: dict[str, str], library: Path) -> None:
        # 'run' is a client, not a one-shot model process. '--staged' is a
        # launch option. Own the foreground server and pin every client to it.
        port = _unused_port()
        host = f"http://127.0.0.1:{port}"
        env = {**env, "ACEMUSIC_HOST": host}
        binary = args[0]
        library.mkdir()
        serve = [binary, "serve", "--port", str(port), "--out", str(library)]
        if self.config.acemusic_models_dir is not None:
            model_dir = check_model_reference(self.config.acemusic_models_dir, directory=True)
            serve.extend(["--models", str(model_dir)])
        if self.config.acemusic_staged:
            serve.append("--staged")
        async with managed_process(serve, env=env) as server:
            async with asyncio.timeout(self.startup_timeout):
                await _wait_ready(server, host)
            try:
                await run_process(args, timeout=self.generation_timeout, env=env)
            finally:
                # 'stop' alone only stops a song. 'service stop' unloads models.
                # The process context also reaps a failed or stalled service.
                if server.returncode is None:
                    await run_process([binary, "service", "stop", "--quiet"], timeout=55, env=env)
                    await asyncio.wait_for(server.wait(), timeout=10)
