"""Bounded snapshot of outbound audio; frequency analysis runs in the display thread."""

from __future__ import annotations

import cmath
import math
import struct
from threading import Lock
from time import monotonic

from rich.text import Text

_SAMPLE_RATE = 48_000
_LENGTH = 960  # One Discord PCM frame per channel.
_PCM = struct.Struct(f"<{_LENGTH * 2}h")
_CENTERS = (60, 110, 180, 300, 500, 800, 1300, 2100, 3400, 5500, 8900, 14400)
_FFT_SIZE = 1024
_BIT_ORDER = tuple(int(f"{i:010b}"[::-1], 2) for i in range(_FFT_SIZE))
_ROOTS = tuple(cmath.exp(-1j * math.tau * i / _FFT_SIZE) for i in range(_FFT_SIZE // 2))
_CROSSOVERS = tuple(math.sqrt(a * b) for a, b in zip(_CENTERS[:-1], _CENTERS[1:], strict=True))
_EDGES = (1, *(math.ceil(hz * _FFT_SIZE / _SAMPLE_RATE) for hz in _CROSSOVERS), 513)
_WINDOW = tuple(0.5 - 0.5 * math.cos(math.tau * i / (_LENGTH - 1)) for i in range(_LENGTH))
_BARS = "▁▂▃▄▅▆▇█"
_STALE_SECONDS = 0.4
_COLORS = (
    "#f58b50", "#f9a045", "#f9b650", "#f2ce52", "#cdda59", "#a3dd63",
    "#77db76", "#5bd898", "#4ed6b6", "#51d4ce", "#65cce6", "#83c3fc",
)


def _power(channel: tuple[int, ...]) -> list[float]:
    values = [complex(v * w) for v, w in zip(channel, _WINDOW, strict=True)]
    values.extend([0j] * (_FFT_SIZE - _LENGTH))
    buf = [values[i] for i in _BIT_ORDER]
    size = 2
    while size <= _FFT_SIZE:
        half = size // 2
        step = _FFT_SIZE // size
        for base in range(0, _FFT_SIZE, size):
            for offset in range(half):
                a, b = base + offset, base + offset + half
                delta = _ROOTS[offset * step] * buf[b]
                buf[a], buf[b] = buf[a] + delta, buf[a] - delta
        size *= 2
    return [z.real * z.real + z.imag * z.imag for z in buf[:513]]


def _bands(pcm: bytes) -> tuple[float, ...]:
    samples = _PCM.unpack(pcm)
    left = _power(samples[::2])
    right = _power(samples[1::2])

    # Combine channel energies instead of summing waveforms (opposite phase is still audible).
    full_scale = sum(_WINDOW) * 32768 / 2
    return tuple(
        math.sqrt(max((left[i] + right[i]) / 2 for i in range(low, high))) / full_scale
        for low, high in zip(_EDGES[:-1], _EDGES[1:], strict=True)
    )


class Spectrum:
    """No per-frame queues or FFT in the voice callback; drop a frame on contention."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._owner: object | None = None
        self._latest: tuple[float, bytes] | None = None

    def begin(self) -> object:
        token = object()
        with self._lock:
            self._owner = token
            self._latest = None
        return token

    def end(self, token: object) -> None:
        with self._lock:
            if self._owner is token:
                self._owner = None
                self._latest = None

    def feed(self, token: object, frame: bytes) -> None:
        if len(frame) != _PCM.size or not self._lock.acquire(blocking=False):
            return
        try:
            if self._owner is token:
                self._latest = (monotonic(), frame)
        finally:
            self._lock.release()

    def _display_bars(self) -> str | None:
        with self._lock:
            latest = self._latest
        if latest is None or monotonic() - latest[0] > _STALE_SECONDS:
            return None
        db = (20 * math.log10(max(0.00001, value)) for value in _bands(latest[1]))
        return "".join(_BARS[max(0, min(7, int((d + 54) / 6)))] for d in db)

    def render(self) -> str:
        return "低  " + (self._display_bars() or "─" * len(_CENTERS)) + "  高"

    def render_colored(self) -> Text:
        bars = self._display_bars()
        text = Text()
        text.append("低  ", style="dim")
        if bars is None:
            text.append("─" * len(_CENTERS), style="dim")
        else:
            for bar, color in zip(bars, _COLORS, strict=True):
                text.append(bar, style=color)
        text.append("  高", style="dim")
        return text
