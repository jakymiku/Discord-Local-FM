"""Shared RadioController facade used by TUI, Discord Bot, and MCP Server."""

from __future__ import annotations

from discord_local_fm.config import AppConfig
from discord_local_fm.core.gpu_arbiter import GpuArbiter
from discord_local_fm.core.models import (
    BatchProfile,
    BatchSettings,
    DJPersona,
    ListenerMail,
    RadioState,
    TrackRequest,
)


class RadioController:
    """Single source of truth for controlling Discord Local FM (see PLAN.md §2 & §3)."""

    def __init__(self, config: AppConfig, djs: dict[str, DJPersona]) -> None:
        self.config = config
        self.djs = djs
        self.state = RadioState(batch=config.batch.model_copy())
        if djs and self.state.active_dj_id not in djs:
            self.state.active_dj_id = next(iter(djs))
        self.gpu = GpuArbiter(self.state)
        self.request_queue: list[TrackRequest] = []
        self.mail_queue: list[ListenerMail] = []

    def get_status(self) -> RadioState:
        self.state.queued_requests = len(self.request_queue)
        self.state.queued_mails = len(self.mail_queue)
        return self.state

    def queue_track(self, req: TrackRequest) -> TrackRequest:
        self.request_queue.append(req)
        self.state.queued_requests = len(self.request_queue)
        return req

    def set_batch(
        self,
        profile: BatchProfile,
        tracks: int | None = None,
        announcements: int | None = None,
    ) -> BatchSettings:
        if profile == BatchProfile.CUSTOM:
            self.state.batch = BatchSettings(
                profile=BatchProfile.CUSTOM,
                tracks_per_batch=(
                    tracks if tracks is not None else self.state.batch.tracks_per_batch
                ),
                announcements_per_batch=(
                    announcements
                    if announcements is not None
                    else self.state.batch.announcements_per_batch
                ),
            )
        else:
            self.state.batch = BatchSettings.from_profile(profile)
        return self.state.batch

    def set_gamemode(self, enabled: bool, show_id: str | None = None) -> RadioState:
        self.gpu.set_gamemode(enabled)
        self.state.active_show_id = show_id if enabled else None
        return self.state

    def set_dj(self, dj_id: str) -> DJPersona:
        if dj_id not in self.djs:
            raise KeyError(f"Unknown DJ preset: {dj_id}")
        self.state.active_dj_id = dj_id
        return self.djs[dj_id]

    def send_mail(self, mail: ListenerMail) -> ListenerMail:
        self.mail_queue.append(mail)
        self.state.queued_mails = len(self.mail_queue)
        return mail
