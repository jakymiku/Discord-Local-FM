import hashlib
import io
import zipfile

import httpx
import pytest

from discord_local_fm import setup_manager as sm
from discord_local_fm.config import AppConfig, recommended_yue2_reserve_sec


def spec(v=12288, ram=32768):
    return sm.probe_hardware(nvidia_smi_output=f"RTX, {v}", ram_mib=ram, cpu_threads=12)


@pytest.mark.parametrize(
    ("v", "ram", "backend", "size", "ace", "yue"),
    [
        (24576, 32768, "llama_server", "14B", 12, 32),
        (12288, 32768, "polystrata", "35B", 18, 48),
        (12288, 16384, "llama_server", "8B", 18, 48),
        (8192, 16384, "llama_server", "8B", 26, 70),
        (0, 8192, "llama_server", "4B", 45, 120),
    ],
)
def test_tiers(v, ram, backend, size, ace, yue):
    hw = spec(v, ram)
    assert hw.has_cuda == bool(v)
    p = sm.recommend_profile(hw)
    assert p.llm.backend == backend and size in p.llm.model_name
    assert (p.tuning.ace_sec_per_min, p.tuning.yue2_sec_per_min) == (ace, yue)
    assert p.tuning.yue2_live_reserve_sec == recommended_yue2_reserve_sec(ace, yue, 165)


def test_plan():
    p = sm.recommend_profile(spec())
    assert p.llm.ram_experts_mib == 8192
    p.use_yue2 = False
    cfg = AppConfig()
    cfg.gpu.yue2_enabled = True
    cfg.intel.enabled = True
    off = sm.apply_plan_to_config(cfg, p)
    assert not any(
        (off.gpu.yue2_enabled, off.gpu.yue2_prebake, off.gpu.yue2_live, off.intel.enabled)
    )
    p.use_yue2 = p.enable_intel = True
    p.tuning = sm.calibrate_music_tuning(10, 20, 30)
    on = sm.apply_plan_to_config(off, p)
    assert on.intel.enabled and on.gpu.yue2_live
    assert on.gpu.ace_estimated_sec_per_min == 20 and on.gpu.yue2_estimated_sec_per_min == 40
    assert on.gpu.yue2_live_reserve_sec == recommended_yue2_reserve_sec(20, 40, 165)


async def test_download(tmp_path):
    def handle(req):
        assert req.url.host == "github.com"
        if req.url.path == "/bad":
            return httpx.Response(302, headers={"location": "https://bad.example/x"})
        return httpx.Response(200, content=b"hello")

    m = sm.SetupManager(
        tmp_path, transport=httpx.MockTransport(handle), plan=sm.recommend_profile(spec())
    )
    dest = tmp_path / "file"
    for url in ("http://github.com", "https://bad.example", "https://github.com/bad"):
        with pytest.raises(ValueError):
            await m.download_file(url, dest)
    with pytest.raises(ValueError):
        await m.download_file("https://github.com", tmp_path.parent / "oops")
    assert not dest.exists()
    assert await m.download_file("https://github.com", dest) == hashlib.sha256(b"hello").hexdigest()
    with pytest.raises(FileExistsError):
        await m.download_file("https://github.com", dest)
    assert dest.read_bytes() == b"hello"


def test_zip_token(tmp_path):
    path = tmp_path / "bad.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("../bad", "bad")
    with pytest.raises(ValueError):
        sm.safe_extract_zip(path, tmp_path / "test")
    env = tmp_path / ".env"
    env.write_bytes(b"OTHER=42\r\nDISCORD_TOKEN=old\r\n")
    sm.save_discord_token(env, "new")
    with pytest.raises(ValueError):
        sm.save_discord_token(env, "x\nOTHER=a")
    assert env.read_bytes() == b"OTHER=42\r\nDISCORD_TOKEN=new\r\n"


async def test_updates(tmp_path):
    version = "7.1"

    def handle(req):
        if req.url.path.endswith("release-version"):
            return httpx.Response(200, text=version)
        if req.url.host == "api.github.com":
            return httpx.Response(200, json={"tag_name": "v1"})
        if req.url.host == "huggingface.co":
            return httpx.Response(200, json={"sha": "abc"})
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("bin/ffmpeg.exe", version)
        return httpx.Response(200, content=buf.getvalue())

    p = sm.recommend_profile(spec())
    m = sm.SetupManager(tmp_path, transport=httpx.MockTransport(handle), plan=p)
    assert [i.status for i in await m.check_updates(["ffmpeg", "llm"])] == ["not_installed"] * 2
    first = await m.install_or_update("ffmpeg", choice=p)
    assert (await m.check_updates(["ffmpeg"]))[0].status == "up_to_date"
    version = "8.0"
    assert (await m.check_updates(["ffmpeg"]))[0].status == "update_available"
    second = await m.install_or_update("ffmpeg", choice=p)
    assert first.paths["gpu.ffmpeg_bin"].read_text() == "7.1"
    assert second.paths["gpu.ffmpeg_bin"].read_text() == "8.0"


async def test_failed_install_does_not_publish_partial_files(tmp_path):
    plan = sm.recommend_profile(spec(8192))

    def handle(req):
        if req.url.host == "api.github.com":
            return httpx.Response(
                200,
                json={
                    "tag_name": "b1",
                    "assets": [
                        {
                            "name": "llama-b1-bin-win-cpu-x64.zip",
                            "browser_download_url": "https://github.com/server.zip",
                        }
                    ],
                },
            )
        if req.url.host == "huggingface.co":
            if "/api/" in req.url.path:
                return httpx.Response(200, json={"sha": "abcdef"})
            return httpx.Response(503)
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as z:
            z.writestr("bin/llama-server.exe", "exe")
        return httpx.Response(200, content=data.getvalue())

    manager = sm.SetupManager(tmp_path, transport=httpx.MockTransport(handle), plan=plan)
    with pytest.raises(httpx.HTTPStatusError):
        await manager.install_or_update("llm", choice=plan)
    assert not list(tmp_path.iterdir())
    assert (await manager.install_or_update("yue2", choice=sm.recommend_profile(spec(0)))).skipped


async def test_benchmark_uses_controller_lock(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock

    from discord_local_fm.core.controller import RadioController

    radio = RadioController(AppConfig(), {})
    compare = AsyncMock(return_value={"selected": "yue2", "ace_seconds": 10, "yue2_seconds": 20})
    monkeypatch.setattr("discord_local_fm.music_compare.run_music_compare", compare)
    path = tmp_path / "config.toml"
    plan = sm.recommend_profile(spec())
    radio.set_gamemode(True)
    with pytest.raises(ValueError):
        await radio.run_setup(path, plan=plan, action="benchmark")
    compare.assert_not_called()
    radio.set_gamemode(False)
    await radio.run_setup(path, plan=plan, action="benchmark")
    assert compare.await_args.kwargs["arbiter"] is radio.gpu
    assert radio.config.gpu.ace_estimated_sec_per_min == 20
    assert radio.config.gpu.yue2_estimated_sec_per_min == 40


async def test_existing_is_preserved(tmp_path):
    exe = tmp_path / "engines/ffmpeg/ffmpeg.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"operator")
    plan = sm.recommend_profile(spec())
    manager = sm.SetupManager(
        tmp_path, plan=plan, transport=httpx.MockTransport(lambda r: pytest.fail())
    )
    result = await manager.install_or_update("ffmpeg", choice=plan)
    assert result.paths["gpu.ffmpeg_bin"] == exe
    assert manager.manifest.components["ffmpeg"].source == "existing"
    assert exe.read_bytes() == b"operator"


async def test_optional_rustxng_install_and_checksum(tmp_path):
    binary = b"rustxng-bin"
    good_sha = hashlib.sha256(binary).hexdigest()
    exe_name = "rustxng-v1.0.0-x86_64-pc-windows-msvc.exe"
    checksum_body = f"{good_sha}  {exe_name}\n"

    def handle(req):
        if req.url.host == "api.github.com":
            base = "https://github.com/RustXNG/RustXNG/releases/download/v1.0.0"
            return httpx.Response(
                200,
                json={
                    "tag_name": "v1.0.0",
                    "assets": [
                        {"name": exe_name, "browser_download_url": f"{base}/{exe_name}"},
                        {
                            "name": f"{exe_name}.sha256",
                            "browser_download_url": f"{base}/{exe_name}.sha256",
                        },
                        {"name": "LICENSE", "browser_download_url": f"{base}/LICENSE"},
                        {"name": "NOTICE", "browser_download_url": f"{base}/NOTICE"},
                    ],
                },
            )
        if req.url.path.endswith(".sha256"):
            return httpx.Response(200, text=checksum_body)
        if req.url.path.endswith("LICENSE"):
            return httpx.Response(200, text="AGPL-3.0")
        if req.url.path.endswith("NOTICE"):
            return httpx.Response(200, text="Notice")
        return httpx.Response(200, content=binary)

    plan = sm.recommend_profile(spec())
    manager = sm.SetupManager(tmp_path, transport=httpx.MockTransport(handle), plan=plan)
    assert (await manager.install_or_update("rustxng", choice=plan)).skipped

    plan.install_rustxng = True
    plan.enable_intel = True
    checksum_body = f"{'0' * 64}  {exe_name}\n"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        await manager.install_or_update("rustxng", choice=plan)
    assert not (tmp_path / "engines/rustxng").exists()

    checksum_body = f"{good_sha}  {exe_name}\n"
    result = await manager.install_or_update("rustxng", choice=plan)
    installed = result.paths["intel.rustxng_bin"]
    assert installed.read_bytes() == binary
    assert (installed.parent / "LICENSE").read_text() == "AGPL-3.0"
    assert (installed.parent / "NOTICE").read_text() == "Notice"
    assert (await manager.check_updates(["rustxng"]))[0].status == "up_to_date"
    cfg = manager.configure()
    assert cfg.intel.rustxng_bin == installed and cfg.intel.enabled
