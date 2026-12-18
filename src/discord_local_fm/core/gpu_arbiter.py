"""Serialize all work on one GPU and keep ownership through worker teardown."""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import TypeVar

from discord_local_fm.core.models import GpuSlot, RadioMode, RadioState

T = TypeVar("T")


class GameModeError(RuntimeError):
    """A GPU job was blocked or interrupted to make room for a game."""


async def _finish(cleanup: Awaitable[object]) -> None:
    """Defer even a second cancellation until teardown has completed."""
    pending = asyncio.ensure_future(cleanup)
    cancelled = False
    while not pending.done():
        try:
            await asyncio.shield(pending)
        except asyncio.CancelledError:
            cancelled = True
    pending.result()
    if cancelled:
        raise asyncio.CancelledError


class GpuArbiter:
    """One instance per controller, shared by music, language and speech jobs.

    Jobs must release any resident model in their own finally block. Use
    managed_process for a foreground subprocess, not an untracked daemon.
    """

    def __init__(self, state: RadioState) -> None:
        self.state = state
        self._lock = asyncio.Lock()
        self._active: asyncio.Task[object] | None = None
        self._generation = 0

    @property
    def gamemode_enabled(self) -> bool:
        return self.state.mode == RadioMode.GAMEMODE

    def owns_slot(self, slot: GpuSlot) -> bool:
        """Whether this exact worker task owns the requested slot, not just an observer."""
        return (
            self._active is not None
            and self._active is asyncio.current_task()
            and self.state.active_gpu_slot == slot
        )

    def _cancel_active(self) -> None:
        if self._active is not None and not self._active.cancelling():
            self._active.cancel()

    def set_gamemode(self, enabled: bool) -> None:
        """Close admission synchronously. Await wait_idle() before reporting release."""
        if enabled:
            self.state.mode = RadioMode.GAMEMODE
            # Invalidate jobs already queued, even if mode is quickly toggled back.
            self._generation += 1
            self._cancel_active()
        elif self.gamemode_enabled:
            self.state.mode = RadioMode.REALTIME

    async def wait_idle(self) -> None:
        """Wait for the current worker's unload/exit and pending handoffs."""
        async with self._lock:
            pass

    async def run(self, slot: GpuSlot, job: Callable[[], Awaitable[T]]) -> T:
        """Submit a lazy job factory; blocked jobs never start or create coroutines."""
        if not isinstance(slot, GpuSlot) or slot == GpuSlot.IDLE:
            raise ValueError("Expected a music, LLM, or TTS slot")
        if self.gamemode_enabled:
            raise GameModeError("GPU generation disabled in game mode")
        caller = asyncio.current_task()
        if caller is self._active:
            raise RuntimeError("GPU slots cannot be nested")
        generation = self._generation

        async def invoke() -> T:
            # Eager factories enter the job before create_task returns.
            self._active = asyncio.current_task()
            return await job()

        async with self._lock:
            if self.gamemode_enabled or generation != self._generation:
                raise GameModeError("Queued GPU job interrupted by game mode")
            try:
                self.state.active_gpu_slot = slot
                worker = asyncio.create_task(invoke())
                if not worker.done():
                    # Lazy workers must be cancellable before their first tick.
                    self._active = worker
                try:
                    return await asyncio.shield(worker)
                except asyncio.CancelledError:
                    self._cancel_active()
                    await _finish(asyncio.gather(worker, return_exceptions=True))
                    if generation != self._generation and caller and not caller.cancelling():
                        raise GameModeError("Running GPU job interrupted by game mode") from None
                    raise
            finally:
                self._active = None
                self.state.active_gpu_slot = GpuSlot.IDLE


def _windows_job(pid: int) -> Callable[[], bool] | None:
    """Keep a handle to this worker's descendants even if the launcher exits."""
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        return None
    process = kernel.OpenProcess(0x0100 | 0x0001, False, pid)  # SET_QUOTA | TERMINATE
    try:
        if not process or not kernel.AssignProcessToJobObject(job, process):
            kernel.CloseHandle(job)
            return None
    finally:
        if process:
            kernel.CloseHandle(process)

    def terminate() -> bool:
        try:
            return bool(kernel.TerminateJobObject(job, 1))
        finally:
            kernel.CloseHandle(job)

    return terminate


async def _kill_tree(pid: int) -> None:
    if os.name == "nt":
        # Use the system copy, never a taskkill.exe found in the working directory.
        if "SystemRoot" not in os.environ:
            return
        tool = Path(os.environ["SystemRoot"]) / "System32/taskkill.exe"
        with suppress(OSError, subprocess.SubprocessError):
            await asyncio.to_thread(
                subprocess.run,
                [str(tool), "/PID", str(pid), "/T", "/F"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW,
                timeout=5,
                check=True,
            )
    else:
        with suppress(OSError):
            os.killpg(pid, signal.SIGKILL)


async def _reap(spawn: asyncio.Task[asyncio.subprocess.Process]) -> None:
    # Cancellation can land while Windows is still creating the child.
    proc = await spawn
    pid = getattr(proc, "pid", None)
    terminate_job = getattr(proc, "_dlfm_terminate_job", None)
    terminated = terminate_job is not None and terminate_job()
    if not terminated and isinstance(pid, int) and pid > 0 and proc.returncode is None:
        # taskkill needs a live parent to identify its descendants.
        await _kill_tree(pid)
    if proc.returncode is None:
        with suppress(ProcessLookupError):
            proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=5)
        except TimeoutError:
            if isinstance(pid, int) and pid > 0:
                await _kill_tree(pid)
            with suppress(ProcessLookupError):
                proc.kill()
    await proc.wait()


@asynccontextmanager
async def managed_process(
    args: Sequence[str],
    *,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
    capture_stdout: bool = False,
) -> AsyncIterator[asyncio.subprocess.Process]:
    """Own a foreground child through cancellation; drain captured stdout via communicate."""
    if (
        not args
        or isinstance(args, (str, bytes))
        or any(not isinstance(arg, str) or "\x00" in arg for arg in args)
        or not args[0].strip()
        # Windows can route batch files through cmd.exe even with shell=False.
        or args[0].rstrip(" .").lower().endswith((".bat", ".cmd"))
    ):
        raise ValueError("Expected executable and separate command arguments")
    child_env = {
        k: v
        for k, v in (os.environ if env is None else env).items()
        if k.upper() not in {"DISCORD_TOKEN", "DLFM_MCP_AUTH_TOKEN"}
    }

    async def launch() -> asyncio.subprocess.Process:
        proc = await asyncio.create_subprocess_exec(
            *args,
            shell=False,
            start_new_session=os.name != "nt",
            cwd=cwd,
            env=child_env,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE if capture_stdout else asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        pid = getattr(proc, "pid", None)
        if os.name == "nt" and isinstance(pid, int) and pid > 0 and proc.returncode is None:
            proc._dlfm_terminate_job = _windows_job(pid)
        return proc

    spawn = asyncio.create_task(launch())
    try:
        yield await asyncio.shield(spawn)
    finally:
        await _finish(_reap(spawn))


async def run_process(
    args: Sequence[str],
    *,
    timeout: float,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
) -> None:
    """Run one noninteractive worker. Never include lyrics or prompts in errors."""
    async with asyncio.timeout(timeout), managed_process(args, env=env, cwd=cwd) as proc:
        status = await proc.wait()
        if status != 0:
            raise RuntimeError(f"{Path(args[0]).name} exited with status {status}")
