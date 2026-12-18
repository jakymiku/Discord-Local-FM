"""Optional YuE2 Studio renderer, independent of Studio's UI and MCP."""

from __future__ import annotations

import asyncio
import json
import re
import stat
from email import policy
from email.parser import BytesParser
from pathlib import Path

import httpx

from discord_local_fm.config import GpuConfig, check_model_reference
from discord_local_fm.core.gpu_arbiter import managed_process
from discord_local_fm.engines import _absolute_local, checked_stat

_RESULT_LIMIT = 24 * 1024 * 1024
_MAX_CODES = 9_000  # 25 Hz, up to six minutes of YuE2 audio


async def _result_part(client: httpx.AsyncClient, job: str, mime: str) -> bytes:
    async with client.stream("GET", "/job", params={"id": job, "result": 1}) as response:
        response.raise_for_status()
        content_type = response.headers.get("content-type", "")
        if content_type.split(";", 1)[0].strip().lower() != "multipart/mixed":
            raise ValueError("Expected multipart engine result")
        if len(content_type) > 256 or "\n" in content_type or "\r" in content_type:
            raise ValueError("Invalid multipart Content-Type")
        blob = bytearray(f"Content-Type: {content_type}\r\n\r\n".encode("ascii"))
        async for chunk in response.aiter_bytes():
            if len(blob) + len(chunk) > _RESULT_LIMIT:
                raise ValueError("Engine result exceeds size limit")
            blob.extend(chunk)
    envelope = BytesParser(policy=policy.default).parsebytes(bytes(blob))
    if not envelope.is_multipart() or envelope.defects:
        raise ValueError("Invalid multipart engine result")
    parts = [p for p in envelope.iter_parts() if p.get_content_type() == mime]
    if len(parts) != 1 or parts[0].is_multipart():
        raise ValueError("Expected one matching engine result part")
    data = parts[0].get_payload(decode=True)
    if not data or parts[0].defects:
        raise ValueError("Invalid engine result part")
    return data


async def get_ace_codes(client: httpx.AsyncClient, job: str) -> str:
    replay = json.loads(await _result_part(client, job, "application/json"))
    codes = replay.get("music_tokens") if isinstance(replay, dict) else None
    if not isinstance(codes, str) or len(codes) > _MAX_CODES * 6:
        raise ValueError("Missing or oversized ACE music codes")
    tokens = codes.split(",")
    if len(tokens) > _MAX_CODES or not all(re.fullmatch(r"[0-9]{1,5}", t) for t in tokens):
        raise ValueError("Invalid ACE music codes")
    return codes


def _paths(config: GpuConfig) -> tuple[Path, Path, Path]:
    if config.yue2_bin is None or config.yue2_model_path is None or config.yue2_vae_path is None:
        raise ValueError("Set YuE2 Studio engine, model and VAE paths")
    binary = _absolute_local(str(config.yue2_bin))
    info = checked_stat(binary)
    if (
        not stat.S_ISREG(info.st_mode)
        or not info.st_size
        or binary.suffix.lower() in {".bat", ".cmd"}
    ):
        raise ValueError("Expected a YuE2 server executable")
    model = check_model_reference(config.yue2_model_path)
    vae = check_model_reference(config.yue2_vae_path)
    if model == vae or any(p.suffix.lower() != ".gguf" for p in (model, vae)):
        raise ValueError("Expected separate YuE2 model and VAE GGUF files")
    return binary, model, vae


async def render_yue2(
    config: GpuConfig,
    env: dict[str, str],
    port: int,
    codes: str,
    caption: str,
    lyrics: str | None,
    seed: int,
    output: Path,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> None:
    binary, model, vae = _paths(config)
    args = [
        str(binary),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--max-batch",
        "1",
        "--model",
        str(model),
        "--vae",
        str(vae),
    ]
    if config.yue2_device is not None:
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9:_-]{0,31}", config.yue2_device):
            raise ValueError("Invalid YuE2 device")
        args.extend(["--device", config.yue2_device])
    async with (
        asyncio.timeout(config.yue2_timeout_sec),
        managed_process(args, env=env, cwd=binary.parent) as server,
        httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{port}",
            trust_env=False,
            follow_redirects=False,
            timeout=5,
            transport=transport,
        ) as client,
    ):
        while server.returncode is None:
            try:
                props = await client.get("/props")
            except (httpx.ConnectError, httpx.TimeoutException):
                await asyncio.sleep(0.25)
                continue
            props.raise_for_status()
            details = props.json()
            defaults = details.get("defaults") if isinstance(details, dict) else None
            if (
                not isinstance(defaults, dict)
                or "semantic_tokens" not in defaults
                or details.get("model") != str(model)
                or details.get("vae") != str(vae)
            ):
                raise ValueError("Unexpected process or models on YuE2 port")
            if server.returncode is None:
                break
        else:
            raise RuntimeError("YuE2 exited before startup")
        response = await client.post(
            "/synth",
            json={
                "style": caption,
                "lyrics": lyrics or "",
                "cot": "off",
                "semantic_tokens": codes,
                "seed": seed,
                "output_format": "mp3",
                "mp3_bitrate": config.acemusic_mp3_bitrate,
            },
        )
        response.raise_for_status()
        data = response.json()
        job = data.get("id") if isinstance(data, dict) else None
        if not isinstance(job, str) or not re.fullmatch(r"[0-9a-fA-F]{1,128}", job):
            raise ValueError("Invalid YuE2 job ID")
        while server.returncode is None:
            response = await client.get("/job", params={"id": job})
            response.raise_for_status()
            data = response.json()
            status = data.get("status") if isinstance(data, dict) else None
            if status == "done":
                audio = await _result_part(client, job, "audio/mpeg")
                with output.open("xb") as file:
                    file.write(audio)
                return
            if status != "running":
                break
            await asyncio.sleep(0.25)
        raise RuntimeError("YuE2 job did not complete")
