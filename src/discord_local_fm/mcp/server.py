"""Local, opt-in MCP control of the station. No listener or model starts on import."""

from __future__ import annotations

import os
import re
import secrets
from collections.abc import Awaitable, Callable
from functools import wraps
from typing import Annotated, Literal, Protocol
from uuid import uuid4

from mcp.server import MCPServer
from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.tools import Tool
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import Field, StrictBool, StrictInt, StringConstraints

from discord_local_fm import __version__
from discord_local_fm.core.controller import RadioController
from discord_local_fm.core.models import (
    BatchProfile,
    DJPersona,
    ListenerMail,
    LyricsMode,
    RadioMode,
    ShowManifest,
    TrackRequest,
)

Identifier = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
Line = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, pattern=r"^[^\x00-\x1f\x7f]+$")
]
Name = Annotated[Line, Field(max_length=80)]
Mood = Annotated[Line, Field(max_length=400)]
Lyrics = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=20_000,
        pattern=r"^[^\x00-\x08\x0b\x0c\x0e-\x1f\x7f]+$",
    ),
]
Category = Literal["weather", "rail", "highway", "general", "game", "tech", "ai"]


class Prebake(Protocol):
    async def __call__(
        self, minutes: int | None = None, *, mood: str | None = None, dj_id: str | None = None
    ) -> ShowManifest: ...


class _LocalBearer:
    """No discovery, login, or token introspection calls. Stdio rejects all HTTP."""

    def __init__(self, token: str | None) -> None:
        self._token = token

    async def verify_token(self, token: str) -> AccessToken | None:
        if self._token and token.isascii() and secrets.compare_digest(token, self._token):
            return AccessToken(token=token, client_id="local-radio", scopes=[])
        return None


def _tools(controller: RadioController, prebake: Prebake | None) -> list[Tool]:
    tools = []

    def expose(fn: Callable[..., Awaitable[dict]]) -> Tool:
        # Async handlers keep controller mutations on the station's event loop.
        @wraps(fn)
        async def call(**kwargs):
            try:
                return await fn(**kwargs)
            except ToolError:
                raise
            except Exception as exc:
                # Workers can raise errors containing paths, secrets or song text.
                raise ToolError(f"Station operation failed ({type(exc).__name__})") from None

        tool = Tool.from_function(call)
        # SDK argument models normally ignore extras. Reject e.g. ref_wav_path
        # instead of silently accepting an unintended or misspelled parameter.
        model = tool.fn_metadata.arg_model
        model.model_config.update(extra="forbid", hide_input_in_errors=True)
        model.model_rebuild(force=True)
        tool.parameters = model.model_json_schema(by_alias=True)
        tools.append(tool)
        return tool

    @expose
    async def radio_list_library() -> dict[str, object]:
        """List playable tracks newest first."""
        return {
            "tracks": [
                m.model_dump(mode="json")
                for m in controller.list_library_tracks(data_dir=controller.data_dir)
            ]
        }

    @expose
    async def radio_queue_library_track(target: StrictInt | str) -> dict[str, object]:
        """Reserve a track by one-based index or filename."""
        return controller.queue_library_track(target, data_dir=controller.data_dir).model_dump(
            mode="json"
        )

    @expose
    async def radio_get_request_progress() -> dict[str, object]:
        """List request states and estimated wait times."""
        return {
            "requests": [row.model_dump(mode="json") for row in controller.get_request_progress()]
        }

    @expose
    async def radio_get_status() -> dict[str, object]:
        """Current station state and queue counts, not settings, mail or lyrics."""
        return controller.get_status().model_dump(mode="json")

    @expose
    async def radio_save_favorite(
        back: Annotated[StrictInt, Field(ge=0, le=5)] = 0,
    ) -> dict[str, object]:
        """Save the current or a recent song locally and return its metadata."""
        saved = controller.save_favorite(back=back)
        return saved.model_dump(include={"title", "filename", "size_bytes"})

    @expose
    async def radio_queue_track(
        mood: Mood,
        lyrics_mode: LyricsMode = LyricsMode.INSTRUMENTAL,
        lyrics_theme: Annotated[Line, Field(max_length=500)] | None = None,
        lyrics_text: Lyrics | None = None,
        requester: Name = "listener",
        duration_sec: Annotated[StrictInt, Field(ge=30, le=600)] | None = None,
    ) -> dict[str, object]:
        """Queue a song. Only custom accepts (and requires) lyrics_text; auto may take a theme."""
        if (lyrics_mode == LyricsMode.CUSTOM) != (lyrics_text is not None):
            raise ToolError("Supply lyrics_text only for custom lyrics, where it is required")
        if lyrics_theme is not None and lyrics_mode != LyricsMode.AUTO:
            raise ToolError("lyrics_theme requires auto lyrics")
        req = controller.queue_track(
            TrackRequest(
                request_id=uuid4().hex,
                mood=mood,
                lyrics_mode=lyrics_mode,
                lyrics_theme=lyrics_theme,
                lyrics_text=lyrics_text,
                requester=requester,
                duration_sec=duration_sec or controller.config.discord.default_track_duration,
            )
        )
        return {
            "request_id": req.request_id,
            "queued_requests": controller.get_status().queued_requests,
        }

    @expose
    async def radio_set_batch(
        profile: BatchProfile,
        tracks: Annotated[StrictInt, Field(ge=1, le=10)] | None = None,
        announcements: Annotated[StrictInt, Field(ge=0, le=10)] | None = None,
    ) -> dict[str, object]:
        """Select a preset, or custom with one or both counts (zero announcements = music only)."""
        if (profile == BatchProfile.CUSTOM) != (tracks is not None or announcements is not None):
            raise ToolError("Use explicit counts with custom only")
        return controller.set_batch(profile, tracks, announcements).model_dump(mode="json")

    @expose
    async def radio_prebake_show(
        minutes: Annotated[StrictInt, Field(ge=10, le=720)] | None = None,
        mood: Mood | None = None,
        dj_id: Identifier | None = None,
    ) -> dict[str, object]:
        """Render a local show and return its ID when complete. Overrides affect this show only."""
        if prebake is None or controller.state.mode != RadioMode.REALTIME:
            raise ToolError("Prebaking is unavailable or the station is busy")
        if dj_id is not None and dj_id not in controller.djs:
            raise ToolError("Unknown DJ ID")
        show = await prebake(minutes, mood=mood, dj_id=dj_id)
        return {
            "show_id": show.show_id,
            "minutes": show.target_minutes,
            "segments": len(show.segments),
        }

    @expose
    async def radio_set_gamemode(
        enabled: StrictBool, show_id: Identifier | None = None
    ) -> dict[str, object]:
        """Disable GPU generation and select an optional prepared show, or resume live mode."""
        if not enabled and show_id is not None:
            raise ToolError("show_id requires game mode")
        controller.set_gamemode(enabled, show_id)
        if enabled:
            await controller.gpu.wait_idle()
        return controller.get_status().model_dump(mode="json")

    @expose
    async def radio_set_mood(mood: Mood, now: StrictBool = False) -> dict[str, str]:
        """Set the station mood. now also requests a skip of the current track."""
        return {"mood": controller.set_mood(mood, now=now)}

    @expose
    async def radio_set_dj(dj_id: Identifier) -> dict[str, str]:
        """Switch to a registered DJ."""
        try:
            dj = controller.set_dj(dj_id)
        except KeyError:
            raise ToolError("Unknown DJ ID") from None
        return {"dj_id": dj.dj_id, "name": dj.name}

    @expose
    async def radio_add_dj(
        dj_id: Identifier,
        name: Name,
        voice_caption: Mood,
        default_style_caption: Annotated[Line, Field(max_length=100)],
        news_style_caption: Annotated[Line, Field(max_length=100)],
        persona_prompt: Annotated[Line, Field(max_length=800)],
    ) -> dict[str, str]:
        """Register an in-memory DJ for this session. Does not overwrite presets or accept files."""
        if dj_id in controller.djs:
            raise ToolError("DJ ID already exists")
        dj = controller.add_dj(
            DJPersona(
                dj_id=dj_id,
                name=name,
                voice_caption=voice_caption,
                default_style_caption=default_style_caption,
                news_style_caption=news_style_caption,
                persona_prompt=persona_prompt,
            )
        )
        return {"dj_id": dj.dj_id, "name": dj.name}

    @expose
    async def radio_send_mail(
        message: Annotated[Line, Field(max_length=300)], sender: Name = "listener"
    ) -> dict[str, int]:
        """Queue a listener message for the DJ; does not send an external email."""
        controller.send_mail(ListenerMail(sender=sender, message=message))
        return {"queued_mails": controller.get_status().queued_mails}

    @expose
    async def radio_set_volume(
        percent: StrictInt | None = None, delta: StrictInt | None = None
    ) -> dict[str, int]:
        """Read playback volume or set it by percentage or relative change."""
        return {"volume_percent": controller.set_volume(percent, delta=delta)}

    @expose
    async def radio_trigger_news(
        category: Category | None = None, area: str | None = None
    ) -> dict[str, bool]:
        """Request a bulletin from the station; queued=false when not available."""
        return {"queued": controller.trigger_news(category, area=area)}

    @expose
    async def radio_skip_track() -> dict[str, bool]:
        """Skip current playback; skipped=false if there is no player."""
        return {"skipped": controller.skip_track()}

    return tools


def create_server(controller: RadioController, *, prebake: Prebake | None = None) -> MCPServer:
    """Build a shared-controller MCP server without binding sockets or starting services."""
    cfg = controller.config.mcp
    if not cfg.enabled:
        raise ValueError("MCP is disabled")
    token = None
    if cfg.transport == "streamable-http":
        if cfg.host not in {"127.0.0.1", "::1", "localhost"}:
            raise ValueError("MCP HTTP requires a loopback host")
        token = os.environ.get("DLFM_MCP_AUTH_TOKEN") or cfg.auth_token
        if len(token) > 512 or not re.fullmatch(r"[A-Za-z0-9._~+/-]+=*", token):
            raise ValueError("Set DLFM_MCP_AUTH_TOKEN to a valid bearer token before serving HTTP")
    elif cfg.transport != "stdio":
        raise ValueError("Unsupported MCP transport")

    # No OAuth metadata routes: this is a pre-shared local credential, not an issuer.
    return MCPServer(
        "Discord Local FM",
        version=__version__,
        tools=_tools(controller, prebake),
        auth=AuthSettings(issuer_url="http://127.0.0.1", resource_server_url=None),
        token_verifier=_LocalBearer(token),
        log_level="WARNING",
    )


async def run_mcp(controller: RadioController, *, prebake: Prebake | None = None) -> None:
    """Run the explicitly selected MCP transport until shutdown."""
    server = create_server(controller, prebake=prebake)
    cfg = controller.config.mcp
    if cfg.transport == "stdio":
        await server.run_stdio_async()
        return

    # Never resolve a name at bind time. Only accept the chosen local origin.
    host = "127.0.0.1" if cfg.host == "localhost" else cfg.host
    address = f"[::1]:{cfg.port}" if host == "::1" else f"{host}:{cfg.port}"
    hosts = [address]
    if cfg.host == "localhost":
        hosts.append(f"localhost:{cfg.port}")
    await server.run_streamable_http_async(
        host=host,
        port=cfg.port,
        streamable_http_path="/mcp",
        stateless_http=True,
        json_response=True,
        max_request_body_size=128 * 1024,
        transport_security=TransportSecuritySettings(
            allowed_hosts=hosts, allowed_origins=[f"http://{h}" for h in hosts]
        ),
    )
