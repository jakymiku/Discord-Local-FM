"""Opt-in local engine discovery. No PATH search, execution, downloads or model I/O.

The operator must first verify the distribution and explicitly trust its absolute
location. A successful probe checks filesystem availability, not authenticity,
model compatibility or installed Python dependencies.
"""

from __future__ import annotations

import os
import re
import stat
import sys
from collections.abc import Iterable, Mapping, MutableMapping
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath

from discord_local_fm.config import AppConfig

_TOOLS = {
    "acemusic": ("DLFM_ACEMUSIC_BIN", "acemusic/acemusic.exe"),
    "irodori_infer": ("IRODORI_INFER_PY", "irodori/infer.py"),
    "irodori_python": ("IRODORI_PYTHON", "irodori/.venv/Scripts/python.exe"),
    "llm": ("DLFM_LLM_SERVER_BIN", "llm/llama-server.exe"),
    "ffmpeg": ("DLFM_FFMPEG_BIN", "ffmpeg/ffmpeg.exe"),
}
_WIN_DEVICE = re.compile(r"CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9¹²³]", re.I)
_NOT_BRIDGES = {"llama-server", "strata-poly", "polystrata"}


def _absolute_local(value: str) -> Path:
    # Check syntax before touching the filesystem, including UNC/device paths,
    # alternate data streams and Windows' implicit trailing-dot/space aliases.
    if not value or value != value.strip() or any(ord(c) < 32 for c in value):
        raise ValueError
    path = Path(value)
    win = PureWindowsPath(value)
    if (
        not path.is_absolute()
        or win.drive.startswith("\\")
        or value.startswith("//")
        or any(
            p.endswith((".", " "))
            or _WIN_DEVICE.fullmatch(p.split(".", 1)[0].rstrip())
            or any(c in p for c in '<>:"|?*')
            for p in win.parts[1:]
        )
    ):
        raise ValueError
    return path


def checked_stat(path: Path) -> os.stat_result:
    """Reject redirects in every component before using a trusted local path."""
    for part in (*reversed(path.parents), path):
        info = part.lstat()
        if stat.S_ISLNK(info.st_mode) or (
            getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise ValueError
    return info


@dataclass(frozen=True)
class PolyStrata:
    root: Path = field(repr=False)

    @property
    def engine(self) -> Path:
        return self.root / "engine" / ("strata-poly.exe" if os.name == "nt" else "strata-poly")

    @property
    def python(self) -> Path:
        return self.root / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

    @property
    def server(self) -> Path:
        return self.root / "terminal/serve/server.py"

    def check(self) -> None:
        _check_file("llm", self.engine, bundled=True)
        _check_file("llm", self.python, bundled=True)
        info = checked_stat(self.server)
        if not stat.S_ISREG(info.st_mode) or not info.st_size:
            raise ValueError
        if not os.access(self.server, os.R_OK):
            raise ValueError


def _check_file(name: str, path: Path, *, bundled: bool) -> None:
    script = name == "irodori_infer"
    if script:
        if path.name != "infer.py":
            raise ValueError
    elif os.name == "nt" and path.suffix.lower() != ".exe":
        raise ValueError
    elif path.suffix.lower() not in ("", ".exe") and not (
        name == "irodori_python" and path.suffix[1:].isdigit()
    ):
        raise ValueError

    # Refuse redirects in bundled tools, including Windows junctions. Keep
    # explicit POSIX venv python symlinks intact: resolving them drops the venv.
    if os.name == "nt" or bundled:
        checked_stat(path)
    elif name != "irodori_python" and path.is_symlink():
        raise ValueError
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or not info.st_size:
        raise ValueError
    if not os.access(path, os.R_OK if script else os.X_OK):
        raise ValueError


@dataclass(frozen=True)
class Engines:
    """Snapshot of path choices. Validate only requested tools before activation."""

    _choices: dict[str, tuple[str, bool]] = field(repr=False)
    _polystrata: bool
    native: bool = False

    def _probe(self, name: str) -> tuple[str, Path | None]:
        if name not in _TOOLS:
            raise ValueError("Unknown engine")
        if name not in self._choices:
            return "missing", None
        raw, bundled = self._choices[name]
        try:
            path = _absolute_local(raw)
            if name == "llm" and self.native:
                PolyStrata(path).check()
                return "ok", path
            if bundled:
                path /= _TOOLS[name][1]
            if name == "llm" and self._polystrata and path.stem.lower() in _NOT_BRIDGES:
                raise ValueError
            _check_file(name, path, bundled=bundled)
        except FileNotFoundError:
            return "missing", None
        except (OSError, ValueError):
            return "invalid", None
        return "ok", path

    def report(self) -> dict[str, str]:
        """Path-free diagnostics safe to include in the CLI or a test report."""
        return {name: self._probe(name)[0] for name in _TOOLS}

    def require(self, name: str) -> str:
        status, path = self._probe(name)
        if path is None:
            key = "DLFM_POLYSTRATA_DIR" if name == "llm" and self.native else _TOOLS[name][0]
            raise ValueError(f"{name}: {status} (check {key})")
        return str(path)

    def activate(
        self,
        config: AppConfig,
        *,
        required: Iterable[str] = tuple(_TOOLS),
        environ: MutableMapping[str, str] | None = None,
    ) -> None:
        """Call only at explicit runtime startup, before creating any workers."""
        resolved = {key: self.require(key) for key in required}
        env = os.environ if environ is None else environ
        if self.native and "llm" in resolved:
            env["DLFM_POLYSTRATA_DIR"] = resolved.pop("llm")
        env.update({_TOOLS[key][0]: path for key, path in resolved.items()})
        if "acemusic" in resolved:
            config.gpu.acemusic_bin = resolved["acemusic"]


def resolve_engines(config: AppConfig, *, environ: Mapping[str, str] | None = None) -> Engines:
    """Select explicit environment > config > trusted bundle, never CWD.

    A present but broken override must not silently select a different binary.
    Without a bundle the existing TTS adapter can use the current interpreter.
    PolyStrata requires an explicit bridge or native installation.
    """
    env = os.environ if environ is None else environ
    polystrata = config.llm.backend == "polystrata"
    bundled_llm = not polystrata and env.get("DLFM_LLM_EXTERNAL_CPU") != "1"
    choices: dict[str, tuple[str, bool]] = {}
    configured = {
        "llm": config.llm.llama_server_bin if bundled_llm else None,
        "ffmpeg": config.gpu.ffmpeg_bin,
        "irodori_infer": config.tts.irodori_infer_py,
        "irodori_python": config.tts.irodori_python,
    }
    for name, (variable, _) in _TOOLS.items():
        if variable in env:
            choices[name] = (env[variable], False)
        elif configured.get(name) is not None:
            choices[name] = (str(configured[name]), False)
        elif name == "acemusic" and config.gpu.acemusic_bin != "acemusic":
            choices[name] = (config.gpu.acemusic_bin, False)
        elif "DLFM_ENGINES_DIR" in env and (name != "llm" or bundled_llm):
            choices[name] = (env["DLFM_ENGINES_DIR"], True)
        elif name == "irodori_python":
            # An interpreter launched through ../venv/bin/python may retain "..".
            # Normalize this one trusted default without dereferencing the venv.
            choices[name] = (os.path.normpath(sys.executable), False)
    native = polystrata and "llm" not in choices and (
        "DLFM_POLYSTRATA_DIR" in env or config.llm.polystrata_dir is not None
    )
    if native:
        choices["llm"] = (env.get("DLFM_POLYSTRATA_DIR", str(config.llm.polystrata_dir)), False)
    return Engines(choices, polystrata, native)
