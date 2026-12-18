import math
import struct
from io import BytesIO
from unittest.mock import Mock

import pytest

from discord_local_fm.core import spectrum
from discord_local_fm.core.mixer import FRAME_BYTES, PCMSource
from discord_local_fm.core.models import ShowSegment


def tone(hz):
    samples = (int(24_000 * math.sin(math.tau * hz * i / 48_000)) for i in range(960))
    return b"".join(struct.pack("<hh", value, -value) for value in samples)


@pytest.mark.parametrize(("hz", "band"), [(300, 3), (2100, 7), (8900, 10)])
def test_bands_resolve_frequency_even_when_stereo_is_out_of_phase(hz, band):
    levels = spectrum._bands(tone(hz))
    assert max(range(len(levels)), key=levels.__getitem__) == band


def test_spectrum_resets_and_discards_delayed_frames(monkeypatch):
    now = 10.0
    monkeypatch.setattr(spectrum, "monotonic", lambda: now)
    meter = spectrum.Spectrum()
    idle = meter.render()
    stale = meter.begin()
    meter.feed(stale, tone(300))
    assert "█" in meter.render()
    now += 1
    assert meter.render() == idle
    current = meter.begin()
    meter.feed(stale, tone(300))
    assert meter.render() == idle
    meter.feed(current, tone(2100))
    active = meter.render()
    assert active != idle
    meter.end(stale)
    assert meter.render() == active
    meter.end(current)
    assert meter.render() == idle


def test_pcm_tap_sees_the_exact_padded_frame(tmp_path, monkeypatch):
    path = tmp_path / "tracks" / "backing.wav"
    path.parent.mkdir()
    path.write_bytes(b"fixture")
    process = Mock()
    process.stdout = BytesIO(b"ABCD")
    process.wait.return_value = 0
    monkeypatch.setattr("discord_local_fm.core.mixer.subprocess.Popen", lambda *_a, **_kw: process)
    tap = Mock()
    source = PCMSource(ShowSegment(kind="track", audio_path=path), data_dir=tmp_path, on_pcm=tap)
    frame = source.read()
    assert len(frame) == FRAME_BYTES and frame.startswith(b"ABCD")
    tap.assert_called_once_with(frame)
    assert source.read() == b""
    tap.assert_called_once()


def test_render_colored_uses_gradient_on_real_signal():
    meter = spectrum.Spectrum()
    token = meter.begin()
    meter.feed(token, tone(300))
    result = meter.render_colored()
    assert result.plain == meter.render()
    assert len({span.style for span in result.spans}) == 13
