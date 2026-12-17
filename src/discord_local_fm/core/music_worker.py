"""One ACE Music v1 Flash track per GPU lease, with no shared resident service."""

from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
import socket
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

from discord_local_fm.config import GpuConfig, check_model_reference
from discord_local_fm.core.gpu_arbiter import GpuArbiter, managed_process, run_process
from discord_local_fm.core.models import GpuSlot, LyricsMode, TrackRequest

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
    ) -> None:
        self.config = config
        self.arbiter = arbiter
        self.data_dir = data_dir.resolve()
        self.startup_timeout = startup_timeout
        self.generation_timeout = generation_timeout

    async def generate(
        self,
        request: TrackRequest,
        caption: str,
        *,
        lyrics: str | None = None,
        seed: int | None = None,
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
        return await self.arbiter.run(
            GpuSlot.MUSIC,
            lambda: self._generate(caption, duration, seed, lyrics),
        )

    async def _generate(self, caption: str, duration: int, seed: int, lyrics: str | None) -> Path:
        binary = self.config.acemusic_bin
        model_dir = self.config.acemusic_models_dir
        if model_dir is not None:
            check_model_reference(model_dir, directory=True)
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        env.pop("ACEMUSIC_HOST", None)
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
            lyrics_path = lyrics_dir / f"{stem}.txt"
            wrote_lyrics = False
            try:
                if lyrics is not None:
                    with lyrics_path.open("x", encoding="utf-8", newline="") as file:
                        wrote_lyrics = True
                        file.write(lyrics)
                    args.extend(["--lyrics-file", str(lyrics_path)])
                await self._render(args, env, Path(staging) / "library")
                if output.is_symlink() or not output.is_file() or output.stat().st_size == 0:
                    raise RuntimeError("ACE Music returned without a nonempty MP3")
                # Publish atomically without replacing an existing recording.
                if os.name == "nt":
                    output.rename(target)
                else:
                    target.hardlink_to(output)
            except BaseException:
                if wrote_lyrics:
                    lyrics_path.unlink(missing_ok=True)
                raise
        return target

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
