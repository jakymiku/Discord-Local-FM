"""All engine probes use metadata-only stand-ins. Do not launch any tool."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from discord_local_fm.config import AppConfig, load_app_config
from discord_local_fm.engines import resolve_engines

LAYOUT = {
    "acemusic": ("DLFM_ACEMUSIC_BIN", "acemusic/acemusic.exe"),
    "irodori_infer": ("IRODORI_INFER_PY", "irodori/infer.py"),
    "irodori_python": ("IRODORI_PYTHON", "irodori/.venv/Scripts/python.exe"),
    "llm": ("DLFM_LLM_SERVER_BIN", "llm/llama-server.exe"),
    "ffmpeg": ("DLFM_FFMPEG_BIN", "ffmpeg/ffmpeg.exe"),
}


def _standin(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"raise AssertionError('engine must never be executed')")
    path.chmod(0o600 if path.suffix == ".py" else 0o700)
    return str(path)


@pytest.fixture
def bundle(tmp_path: Path) -> Path:
    root = tmp_path / "動作確認 Private Engines"
    for _, relative in LAYOUT.values():
        _standin(root / relative)
    return root


@pytest.fixture
def cfg() -> AppConfig:
    config = AppConfig()
    config.llm.backend = "llama_server"
    return config


def test_preflight_and_activation_are_separate(
    bundle: Path, cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("executed an engine"))
    env = {"DLFM_ENGINES_DIR": str(bundle)}
    original = env.copy()
    cfg.llm.model_path = bundle.parent / "external" / "not-read.gguf"
    initial = cfg.model_copy(deep=True)
    engines = resolve_engines(cfg, environ=env)
    assert engines.report() == dict.fromkeys(LAYOUT, "ok")
    assert str(bundle) not in repr(engines)
    assert cfg == initial and env == original
    engines.activate(cfg, environ=env)
    for name, (key, relative) in LAYOUT.items():
        assert env[key] == engines.require(name) == str(bundle / relative)
    assert cfg.gpu.acemusic_bin == env["DLFM_ACEMUSIC_BIN"]
    assert cfg.llm == initial.llm
    assert not cfg.llm.model_path.parent.exists()


def test_no_implicit_bundle_cwd_or_path(
    bundle: Path, cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(bundle.parent)
    bundle.rename("engines")
    _standin(Path("infer.py"))
    _standin(Path("ffmpeg.exe"))
    engines = resolve_engines(cfg, environ={"PATH": str(Path.cwd())})
    assert engines.report() == {**dict.fromkeys(LAYOUT, "missing"), "irodori_python": "ok"}
    assert engines.require("irodori_python") == os.path.normpath(sys.executable)


def test_external_engines_take_precedence(bundle: Path, cfg: AppConfig) -> None:
    other = bundle.parent / "既存の場所"
    cfg.gpu.acemusic_bin = _standin(other / "custom.exe")
    env = {"DLFM_ENGINES_DIR": str(bundle)}
    assert resolve_engines(cfg, environ=env).require("acemusic") == cfg.gpu.acemusic_bin
    for name, (key, relative) in LAYOUT.items():
        env[key] = _standin(other / relative)
        assert resolve_engines(cfg, environ=env).require(name) == env[key]
    env["DLFM_ENGINES_DIR"] = "untrusted-relative"
    assert resolve_engines(cfg, environ=env).report() == dict.fromkeys(LAYOUT, "ok")


@pytest.mark.parametrize("name", LAYOUT)
@pytest.mark.parametrize("bad", ["", " ", "relative.exe", r"\\server\share\tool.exe"])
def test_bad_override_never_falls_back(bundle: Path, cfg: AppConfig, name: str, bad: str) -> None:
    cfg.gpu.acemusic_bin = str(bundle / LAYOUT["acemusic"][1])
    env = {"DLFM_ENGINES_DIR": str(bundle), LAYOUT[name][0]: bad}
    engines = resolve_engines(cfg, environ=env)
    assert engines.report()[name] == "invalid"
    with pytest.raises(ValueError, match=name):
        engines.require(name)


def test_reject_bad_config_and_bad_bundle(cfg: AppConfig, bundle: Path) -> None:
    cfg.gpu.acemusic_bin = "relative.exe"
    for raw in (str(bundle), "engines", "", r"\\?\C:\tools", "//network/share"):
        report = resolve_engines(cfg, environ={"DLFM_ENGINES_DIR": raw}).report()
        assert report["acemusic"] == "invalid"
        if raw != str(bundle):
            assert set(report.values()) == {"invalid"}


@pytest.mark.parametrize(
    "filename", ["x.bat", "x.cmd", "x.ps1", "x.py", "NUL.exe", "x.exe:stream.exe", "x.exe "]
)
def test_refuse_scripts_device_and_stream_names(
    tmp_path: Path, cfg: AppConfig, filename: str
) -> None:
    path = tmp_path / filename
    if filename.endswith((".bat", ".cmd", ".ps1", ".py")):
        _standin(path)
    engines = resolve_engines(cfg, environ={"DLFM_FFMPEG_BIN": str(path)})
    assert engines.report()["ffmpeg"] == "invalid"


def test_activation_is_selective_and_no_partial_updates(bundle: Path, cfg: AppConfig) -> None:
    env = {
        "DLFM_ENGINES_DIR": str(bundle),
        "DLFM_LLM_EXTERNAL_CPU": "1",
        "IRODORI_INFER_PY": str(bundle / "private-token" / "infer.py"),
    }
    original = env.copy()
    engines = resolve_engines(cfg, environ=env)
    with pytest.raises(ValueError) as exc:
        engines.activate(cfg, required=("acemusic", "irodori_infer"), environ=env)
    assert "private-token" not in str(exc.value) + repr(engines.report())
    assert env == original and cfg.gpu.acemusic_bin == "acemusic"
    engines.activate(cfg, required=("ffmpeg",), environ=env)
    assert env == {**original, "DLFM_FFMPEG_BIN": str(bundle / "ffmpeg/ffmpeg.exe")}
    assert cfg.gpu.acemusic_bin == "acemusic"
    with pytest.raises(ValueError, match="Unknown engine"):
        engines.require("not-a-tool")


def test_unusable_files_and_changed_selection_are_rechecked(bundle: Path, cfg: AppConfig) -> None:
    env = {
        "DLFM_ENGINES_DIR": str(bundle),
        "IRODORI_INFER_PY": _standin(bundle / "other.py"),
        "IRODORI_PYTHON": str(bundle / "missing.exe"),
        "DLFM_ACEMUSIC_BIN": str(bundle / "acemusic"),
    }
    engines = resolve_engines(cfg, environ=env)
    assert engines.report() == {
        "acemusic": "invalid",
        "irodori_infer": "invalid",
        "irodori_python": "missing",
        "llm": "ok",
        "ffmpeg": "ok",
    }
    Path(engines.require("ffmpeg")).write_bytes(b"")
    with pytest.raises(ValueError, match="invalid"):
        engines.activate(cfg, required=("ffmpeg",), environ=env)
    assert "DLFM_FFMPEG_BIN" not in env


@pytest.mark.skipif(os.name == "nt", reason="POSIX executable permissions only")
def test_executable_permission_required(cfg: AppConfig, tmp_path: Path) -> None:
    path = tmp_path / "ffmpeg"
    _standin(path)
    path.chmod(0o600)
    assert (
        resolve_engines(cfg, environ={"DLFM_FFMPEG_BIN": str(path)}).report()["ffmpeg"] == "invalid"
    )


def test_no_bundle_redirect(cfg: AppConfig, tmp_path: Path) -> None:
    root = tmp_path / "engines"
    root.mkdir()
    _standin(tmp_path / "outside" / "ffmpeg.exe")
    try:
        (root / "ffmpeg").symlink_to(tmp_path / "outside", target_is_directory=True)
    except OSError:
        pytest.skip("Creating directory symlinks is unavailable")
    engines = resolve_engines(cfg, environ={"DLFM_ENGINES_DIR": str(root)})
    assert engines.report()["ffmpeg"] == "invalid"


def test_polystrata_requires_explicit_bridge_not_bundled_llama_server(bundle: Path) -> None:
    cfg = AppConfig()
    env = {"DLFM_ENGINES_DIR": str(bundle)}
    assert resolve_engines(cfg, environ=env).report()["llm"] == "missing"
    env["DLFM_LLM_SERVER_BIN"] = str(bundle / "llm/llama-server.exe")
    assert resolve_engines(cfg, environ=env).report()["llm"] == "invalid"
    env["DLFM_LLM_SERVER_BIN"] = _standin(bundle / "llm/foreground-bridge.exe")
    assert resolve_engines(cfg, environ=env).require("llm") == env["DLFM_LLM_SERVER_BIN"]


def test_external_cpu_does_not_activate_an_installed_llm(cfg: AppConfig, bundle: Path) -> None:
    env = {"DLFM_ENGINES_DIR": str(bundle), "DLFM_LLM_EXTERNAL_CPU": "1"}
    engines = resolve_engines(cfg, environ=env)
    installed = [key for key, status in engines.report().items() if status == "ok"]
    engines.activate(cfg, required=installed, environ=env)
    assert "DLFM_LLM_SERVER_BIN" not in env
    assert "DLFM_ACEMUSIC_BIN" in env


def test_native_polystrata_probe_and_activation(tmp_path):
    toml = tmp_path / "app.toml"
    toml.write_text('[llm]\npolystrata_dir = "native"', encoding="utf8")
    cfg = load_app_config(toml)
    root = tmp_path / "native"
    assert cfg.llm.polystrata_dir == root
    env = {}
    engines = resolve_engines(cfg, environ=env)
    assert engines.report()["llm"] == "missing"
    _standin(root / ("engine/strata-poly.exe" if os.name == "nt" else "engine/strata-poly"))
    _standin(root / ("venv/Scripts/python.exe" if os.name == "nt" else "venv/bin/python"))
    server = root / "terminal/serve/server.py"
    _standin(server)
    assert engines.report()["llm"] == "ok"
    engines.activate(cfg, required=["llm"], environ=env)
    assert env == {"DLFM_POLYSTRATA_DIR": str(root)}
    for override, status in [
        ("", "invalid"),
        ("relative", "invalid"),
        ("//host/share", "invalid"),
        (str(tmp_path / "missing"), "missing"),
    ]:
        env["DLFM_POLYSTRATA_DIR"] = override
        assert resolve_engines(cfg, environ=env).report()["llm"] == status
    env["DLFM_LLM_SERVER_BIN"] = _standin(tmp_path / "bridge.exe")
    assert resolve_engines(cfg, environ=env).require("llm") == env["DLFM_LLM_SERVER_BIN"]
    server.write_bytes(b"")
    assert engines.report()["llm"] == "invalid"
    server.unlink()
    assert engines.report()["llm"] == "missing"


def test_toml_paths_and_explicit_overrides(bundle, tmp_path):
    path = bundle / "config.toml"
    path.write_text(
        '[gpu]\nffmpeg_bin="ffmpeg/ffmpeg.exe"\n[tts]\n'
        'irodori_infer_py="irodori/infer.py"\n'
        'irodori_python="irodori/.venv/Scripts/python.exe"\n', encoding="utf8"
    )
    config = load_app_config(path)
    for name in ("ffmpeg", "irodori_infer", "irodori_python"):
        key, relative = LAYOUT[name]
        assert resolve_engines(config, environ={}).require(name) == str(bundle / relative)
        override = _standin(tmp_path / relative)
        assert resolve_engines(config, environ={key: override}).require(name) == override
