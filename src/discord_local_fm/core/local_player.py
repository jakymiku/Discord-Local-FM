"""Local 48 kHz stereo playout for the shared station."""

from __future__ import annotations

import asyncio
import ctypes as ct
import logging
import os
import shutil
import subprocess
import threading
from collections.abc import Callable
from contextlib import ExitStack, suppress
from typing import Protocol

from discord_local_fm.core.controller import RadioController
from discord_local_fm.core.mixer import FRAME_BYTES, PCMSource
from discord_local_fm.core.models import RadioMode, ShowSegment
from discord_local_fm.core.scheduler import Scheduler
from discord_local_fm.core.spectrum import Spectrum

log = logging.getLogger(__name__)


class AudioSink(Protocol):
    def write(self, frame: bytes) -> None: ...
    def reset(self) -> None: ...
    def close(self) -> None: ...


WORD, DWORD, DWORD_PTR, HANDLE = ct.c_uint16, ct.c_uint32, ct.c_size_t, ct.c_void_p
WHDR_DONE, WHDR_INQUEUE = 1, 16
WAVE_FORMAT_PCM, WAVE_MAPPER, CALLBACK_EVENT = 1, 0xFFFFFFFF, 0x00050000


class WAVEFORMATEX(ct.Structure):
    _pack_ = 1
    _fields_ = [
        ("wFormatTag", WORD),
        ("nChannels", WORD),
        ("nSamplesPerSec", DWORD),
        ("nAvgBytesPerSec", DWORD),
        ("nBlockAlign", WORD),
        ("wBitsPerSample", WORD),
        ("cbSize", WORD),
    ]


class WAVEHDR(ct.Structure):
    _fields_ = [
        ("lpData", ct.c_void_p),
        ("dwBufferLength", DWORD),
        ("dwBytesRecorded", DWORD),
        ("dwUser", DWORD_PTR),
        ("dwFlags", DWORD),
        ("dwLoops", DWORD),
        ("lpNext", ct.c_void_p),
        ("reserved", DWORD_PTR),
    ]


def _check(result, func, args):
    if result:
        raise OSError(result, f"{func.__name__} failed (MMRESULT {result})")
    return result


class WinMMOutput:
    """One writer, with reset allowed concurrently from the controller."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._generation = 0
        self._index = 0
        self._buffers = [ct.create_string_buffer(FRAME_BYTES) for _ in range(8)]
        self._headers = [WAVEHDR(ct.addressof(buf), FRAME_BYTES) for buf in self._buffers]
        self._device = HANDLE()
        self._mm = mm = ct.WinDLL("winmm.dll")
        self._kernel = kernel = ct.WinDLL("kernel32.dll", use_last_error=True)
        kernel.CreateEventW.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_wchar_p]
        kernel.CreateEventW.restype = HANDLE
        kernel.WaitForSingleObject.argtypes = [HANDLE, DWORD]
        kernel.WaitForSingleObject.restype = DWORD
        kernel.CloseHandle.argtypes = [HANDLE]
        kernel.CloseHandle.restype = ct.c_int
        header_args = [HANDLE, ct.POINTER(WAVEHDR), DWORD]
        for func, args in (
            (
                mm.waveOutOpen,
                [ct.POINTER(HANDLE), DWORD, ct.POINTER(WAVEFORMATEX), DWORD_PTR, DWORD_PTR, DWORD],
            ),
            (mm.waveOutPrepareHeader, header_args),
            (mm.waveOutWrite, header_args),
            (mm.waveOutUnprepareHeader, header_args),
            (mm.waveOutReset, [HANDLE]),
            (mm.waveOutClose, [HANDLE]),
        ):
            func.argtypes = args
            func.restype = DWORD
            func.errcheck = _check

        fmt = WAVEFORMATEX(WAVE_FORMAT_PCM, 2, 48000, 192000, 4, 16, 0)
        with ExitStack() as stack:
            self._event = kernel.CreateEventW(None, False, False, None)
            if not self._event:
                raise ct.WinError(ct.get_last_error())
            stack.callback(kernel.CloseHandle, self._event)
            mm.waveOutOpen(
                ct.byref(self._device), WAVE_MAPPER, ct.byref(fmt), self._event, 0, CALLBACK_EVENT
            )
            stack.callback(mm.waveOutClose, self._device)
            for header in self._headers:
                args = self._device, ct.byref(header), ct.sizeof(header)
                mm.waveOutPrepareHeader(*args)
                stack.callback(mm.waveOutUnprepareHeader, *args)
            stack.callback(mm.waveOutReset, self._device)
            self._resources = stack.pop_all()

    def _wait(self) -> None:
        if self._kernel.WaitForSingleObject(self._event, 100) == 0xFFFFFFFF:
            raise ct.WinError(ct.get_last_error())

    @staticmethod
    def _busy(header: WAVEHDR) -> bool:
        return header.dwFlags & (WHDR_DONE | WHDR_INQUEUE) == WHDR_INQUEUE

    def write(self, frame: bytes) -> None:
        if len(frame) != FRAME_BYTES:
            raise ValueError("Expected a 20 ms PCM frame")
        generation = self._generation
        while True:
            with self._lock:
                if generation != self._generation or not self._device:
                    return
                header = self._headers[self._index]
                if not self._busy(header):
                    ct.memmove(header.lpData, frame, FRAME_BYTES)
                    self._mm.waveOutWrite(self._device, ct.byref(header), ct.sizeof(header))
                    self._index = (self._index + 1) % len(self._headers)
                    return
            self._wait()

    def drain(self) -> None:
        while any(map(self._busy, self._headers)):
            self._wait()

    def reset(self) -> None:
        with self._lock:
            if self._device:
                self._generation += 1
                self._mm.waveOutReset(self._device)

    def close(self) -> None:
        with self._lock:
            self._device = None
            self._resources.close()


class _PipeOutput:
    def __init__(self, command: list[str]) -> None:
        self.command = command
        self.process: subprocess.Popen | None = None
        self.lock = threading.Lock()

    def write(self, frame: bytes) -> None:
        with self.lock:
            if self.process is None:
                self.process = subprocess.Popen(
                    self.command,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    env={
                        k: v
                        for k, v in os.environ.items()
                        if k.upper() not in {"DISCORD_TOKEN", "DLFM_MCP_AUTH_TOKEN"}
                    },
                )
            process = self.process
        process.stdin.write(frame)

    def drain(self) -> None:
        process = self.process
        if process:
            process.stdin.close()
            if process.wait():
                raise RuntimeError("Local audio player failed")
            self.process = None

    def reset(self) -> None:
        with self.lock:
            process, self.process = self.process, None
        if process:
            process.kill()
            process.wait()
            with suppress(BrokenPipeError):
                process.stdin.close()

    close = reset


def open_default_sink() -> AudioSink:
    if os.name == "nt":
        return WinMMOutput()
    for name, args in (
        ("ffplay", "-nodisp -autoexit -f s16le -ar 48000 -ch_layout stereo -i -"),
        ("paplay", "--raw --format=s16le --rate=48000 --channels=2"),
        ("aplay", "-t raw -f S16_LE -r 48000 -c 2"),
    ):
        if executable := shutil.which(name):
            return _PipeOutput([executable, *args.split()])
    raise RuntimeError("Local playback requires ffplay, paplay or aplay")


class LocalRadioPlayer:
    def __init__(
        self,
        controller: RadioController,
        scheduler: Scheduler,
        *,
        ffmpeg: str = "ffmpeg",
        spectrum: Spectrum | None = None,
        sink_factory: Callable[[], AudioSink] | None = None,
    ) -> None:
        self.controller = controller
        self.scheduler = scheduler
        self.ffmpeg = ffmpeg
        self.spectrum = spectrum
        self._factory = sink_factory or open_default_sink
        self._stop: threading.Event | None = None
        self._sink: AudioSink
        self._source: PCMSource | None = None

    def _skip(self) -> bool:
        if self._stop is None or self._stop.is_set():
            return False
        self._stop.set()
        self._sink.reset()
        # Interrupt a blocked ffmpeg read as well as a full device buffer.
        self._cleanup_source()
        return True

    def _cleanup_source(self) -> None:
        source, self._source = self._source, None
        if source is not None:
            source.cleanup()

    async def _produce(self) -> None:
        while True:
            if (
                self._stop is not None
                and not self._stop.is_set()
                and self.controller.state.mode == RadioMode.REALTIME
                and not self.controller.gpu.gamemode_enabled
            ):
                try:
                    await self.scheduler.prefetch()
                except Exception as exc:
                    log.warning("Local prefetch unavailable: %s", type(exc).__name__)
            await asyncio.sleep(1)

    async def _play(self, segment: ShowSegment) -> None:
        sink = self._sink
        stop = threading.Event()
        base_gain = 0.50 if segment.kind == "track" else 0.80

        def volume() -> float:
            return self.controller.state.volume_percent / 100.0 * base_gain

        with ExitStack() as stack:
            tap = None
            if self.spectrum is not None:
                token = self.spectrum.begin()
                stack.callback(self.spectrum.end, token)

                def tap(frame: bytes) -> None:
                    self.spectrum.feed(token, frame)

            source = PCMSource(
                segment,
                data_dir=self.scheduler.data_dir,
                executable=self.ffmpeg,
                on_pcm=tap,
                volume=volume,
            )
            self._source = source
            stack.callback(self._cleanup_source)

            def pump() -> None:
                while not stop.is_set():
                    frame = source.read()
                    if stop.is_set():
                        return
                    if not frame:
                        if drain := getattr(sink, "drain", None):
                            drain()
                        return
                    sink.write(frame)

            if segment.kind == "track":
                log.info(
                    "▶ 再生開始: %s",
                    " ".join((segment.title or segment.audio_path.stem).split())[:100],
                )
            if started := getattr(self.scheduler, "started", None):
                started(segment)
            self._stop = stop
            worker = asyncio.create_task(asyncio.to_thread(pump))
            try:
                await asyncio.shield(worker)
                if not stop.is_set() and (played := getattr(self.scheduler, "played", None)):
                    played(segment)
            except asyncio.CancelledError:
                try:
                    self._skip()
                finally:
                    await asyncio.gather(worker, return_exceptions=True)
                raise
            except Exception:
                if not stop.is_set():
                    sink.reset()
                    raise
            finally:
                self._stop = None
                if stop.is_set():
                    sink.reset()

    async def run(self) -> None:
        with ExitStack() as stack:
            self._sink = self._factory()
            stack.callback(self._sink.close)
            stack.callback(self._sink.reset)
            self.controller.set_skip_handler(self._skip)
            stack.callback(self.controller.set_skip_handler, None)
            producer = asyncio.create_task(self._produce())
            try:
                while True:
                    try:
                        segment = await self.scheduler.next_segment()
                        if segment is not None:
                            await self._play(segment)
                            continue
                    except Exception as exc:
                        log.warning("Local playout unavailable: %s", type(exc).__name__)
                    await asyncio.sleep(1)
            finally:
                producer.cancel()
                await asyncio.gather(producer, return_exceptions=True)
