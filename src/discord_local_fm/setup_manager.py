"""Offline recommendations and opt-in, local component installation."""

from __future__ import annotations

import asyncio
import ctypes
import hashlib
import os
import re
import shutil
import stat
import subprocess
import tempfile
import zipfile
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath
from typing import Literal
from uuid import uuid4

import httpx
from pydantic import BaseModel, Field

from discord_local_fm.config import AppConfig, GuildEntry, recommended_yue2_reserve_sec
from discord_local_fm.engines import _absolute_local


class HardwareSpec(BaseModel):
    gpu_name: str = "CPU / 不明"
    vram_mib: int = Field(default=0, ge=0)
    ram_mib: int
    cpu_threads: int
    has_cuda: bool = False


def _memory():
    if os.name == "nt":
        status = (ctypes.c_ulonglong * 8)()
        status[0] = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(status):
            return status[1] // 1048576
    else:
        try:
            return int(Path("/proc/meminfo").read_text().split()[1]) // 1024
        except (OSError, IndexError, ValueError):
            pass
    return 0


def probe_hardware(
    *,
    nvidia_smi_output: str | None = None,
    ram_mib: int | None = None,
    cpu_threads: int | None = None,
) -> HardwareSpec:
    spec = HardwareSpec(
        ram_mib=_memory() if ram_mib is None else ram_mib,
        cpu_threads=cpu_threads or os.cpu_count() or 4,
    )
    try:
        if nvidia_smi_output is None:
            tool = (
                Path(os.environ["SystemRoot"]) / "System32/nvidia-smi.exe"
                if os.name == "nt"
                else "nvidia-smi"
            )
            nvidia_smi_output = subprocess.check_output(
                [tool, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                text=True,
                timeout=4,
                stderr=subprocess.DEVNULL,
            )
        name, size = nvidia_smi_output.splitlines()[0].rsplit(",", 1)
        if name.strip() and int(size) > 0:
            spec.gpu_name = name.strip()
            spec.vram_mib = int(size)
            spec.has_cuda = True
    except (OSError, subprocess.SubprocessError, ValueError, IndexError, KeyError):
        pass
    return spec


Backend = Literal["polystrata", "llama_server"]


class LlmRecommendation(BaseModel):
    tier: Literal["high_vram", "mid_vram_moe", "mid_vram_dense", "low_vram", "cpu"]
    backend: Backend
    model_name: str
    hf_repo: str
    hf_filename: str
    ram_experts_mib: int
    reason: str


def _dense(size: int, tier: str):
    name = f"Qwen3-{size}B-Q4_K_M"
    return LlmRecommendation(
        tier=tier,
        backend="llama_server",
        model_name=name,
        hf_repo=f"unsloth/Qwen3-{size}B-GGUF",
        hf_filename=name + ".gguf",
        ram_experts_mib=1024,
        reason={
            14: "全層をGPUに載せて高速生成",
            8: "軽量でRAM消費を抑えつつ高速生成",
            4: "少ないVRAMやCPUでも扱いやすい小型モデル",
        }[size],
    )


def _moe(ram):
    name = "Qwen4-35B-A3B-Enpitsu-JA-v2.1-Q4_K_M"
    return LlmRecommendation(
        tier="mid_vram_moe",
        backend="polystrata",
        model_name=name,
        hf_repo="yasono-enpitsu/Qwen4-35B-A3B-Enpitsu-JA",
        hf_filename=name + "-00001-of-00002.gguf",
        ram_experts_mib=min(10240, max(4096, ram // 4)),
        reason="日本語表現重視。MoEの一部をRAMに置きVRAMを節約",
    )


def recommend_llm_options(spec: HardwareSpec) -> list[LlmRecommendation]:
    v, r = spec.vram_mib, spec.ram_mib
    moe, dense = _moe(r), _dense(8, "mid_vram_dense")
    if v >= 20000:
        return [_dense(14, "high_vram"), moe]
    if v >= 10000 and r >= 24576:
        return [moe, dense]
    if v >= 7500:
        return [dense, moe] if r >= 16384 else [dense]
    return [_dense(4, "low_vram" if v else "cpu")]


class MusicTuning(BaseModel):
    ace_sec_per_min: float = Field(gt=0, allow_inf_nan=False)
    yue2_sec_per_min: float = Field(gt=0, allow_inf_nan=False)
    yue2_live_reserve_sec: float
    yue2_policy: Literal["alternate", "vocals_only", "always"] = "alternate"


def calibrate_music_tuning(
    ace_sec: float, yue2_sec: float, sample_duration_sec: int, *, track_duration_sec: int = 165
) -> MusicTuning:
    if min(sample_duration_sec, track_duration_sec) <= 0:
        raise ValueError("invalid duration")
    a, y = ace_sec * 60 / sample_duration_sec, yue2_sec * 60 / sample_duration_sec
    return MusicTuning(
        ace_sec_per_min=a,
        yue2_sec_per_min=y,
        yue2_live_reserve_sec=recommended_yue2_reserve_sec(a, y, track_duration_sec),
    )


def estimate_music_tuning(
    spec: HardwareSpec, *, use_yue2: bool, duration_sec: int = 165
) -> MusicTuning:
    table = [(20000, 12, 32), (11000, 18, 48), (7500, 26, 70), (0, 45, 120)]
    rates = next((a, y) for limit, a, y in table if spec.vram_mib >= limit)
    tuning = calibrate_music_tuning(*rates, 60, track_duration_sec=duration_sec)
    if spec.vram_mib < 11000:
        tuning.yue2_policy = "vocals_only"
    return tuning


class SetupPlan(BaseModel):
    use_yue2: bool = False
    llm: LlmRecommendation
    tuning: MusicTuning
    enable_intel: bool = False
    install_rustxng: bool = False
    guild_id: int | None = None
    guild_name: str | None = None
    admin_user_id: int | None = None


def recommend_profile(spec: HardwareSpec, duration_sec: int = 165) -> SetupPlan:
    use = spec.vram_mib >= 7500
    return SetupPlan(
        use_yue2=use,
        llm=recommend_llm_options(spec)[0],
        tuning=estimate_music_tuning(spec, use_yue2=use, duration_sec=duration_sec),
    )


def apply_plan_to_config(config: AppConfig, plan: SetupPlan) -> AppConfig:
    cfg = config.model_copy(deep=True)
    gpu, llm, d = cfg.gpu, cfg.llm, cfg.discord
    gpu.yue2_enabled = gpu.yue2_live = gpu.yue2_prebake = plan.use_yue2
    gpu.ace_estimated_sec_per_min = plan.tuning.ace_sec_per_min
    gpu.yue2_estimated_sec_per_min = plan.tuning.yue2_sec_per_min
    gpu.yue2_live_reserve_sec = plan.tuning.yue2_live_reserve_sec
    gpu.yue2_policy = plan.tuning.yue2_policy
    if (
        llm.model_path
        and plan.llm.model_name.lower() not in llm.model_path.name.lower()
        and llm.model != plan.llm.model_name
    ):
        llm.model_path = None
    llm.backend, llm.model, llm.ram_experts_mib = (
        plan.llm.backend,
        plan.llm.model_name,
        plan.llm.ram_experts_mib,
    )
    cfg.intel.enabled = plan.enable_intel
    if plan.guild_id is not None:
        d.guild_id = plan.guild_id
        if plan.guild_name:
            entry = GuildEntry(id=d.guild_id, name=plan.guild_name)
            d.guilds = [g for g in d.guilds if g.id != d.guild_id] + [entry]
    if plan.admin_user_id is not None and plan.admin_user_id not in d.admin_user_ids:
        d.admin_user_ids.append(plan.admin_user_id)
    return AppConfig.model_validate(cfg.model_dump())


_ALLOWED_DOWNLOAD_HOSTS = {
    "github.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
    "huggingface.co",
    "cdn-lfs.hf.co",
    "cdn-lfs-us-1.hf.co",
    "www.gyan.dev",
}
Progress = Callable[[int, int | None], None]


def _safe(path: Path, root: Path | None = None) -> Path:
    if ".." in path.parts or PureWindowsPath(path).drive.startswith("\\"):
        raise ValueError("unsafe path")
    path = _absolute_local(str(path.absolute()))
    if root is not None:
        path.relative_to(root)
    for part in (*reversed(path.parents), path):
        try:
            info = part.lstat()
        except FileNotFoundError:
            break
        if (
            stat.S_ISLNK(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise ValueError("linked path")
    return path


def _atomic(path, data):
    path = _safe(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(data)
            f.close()
            temp.replace(path)
        finally:
            f.close()
            temp.unlink(missing_ok=True)


def save_discord_token(env_path: Path, token: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9._-]+", token):
        raise ValueError("invalid token")
    path = _safe(env_path)
    raw = path.read_bytes() if path.exists() else b""
    bom = raw[:3] if raw.startswith(b"\xef\xbb\xbf") else b""
    body = raw[len(bom) :]
    line = b"DISCORD_TOKEN=" + token.encode()
    body, n = re.subn(rb"(?m)^[ \t]*(?:export[ \t]+)?DISCORD_TOKEN[ \t]*=[^\r\n]*", line, body)
    if not n:
        nl = b"\r\n" if b"\r\n" in body else b"\n"
        body += (nl if body and not body.endswith(b"\n") else b"") + line + nl
    _atomic(path, bom + body)


def safe_extract_zip(archive: Path, dest: Path) -> None:
    root = _safe(dest)
    with zipfile.ZipFile(_safe(archive)) as z:
        members = []
        for item in z.infolist():
            name = item.filename.replace("\\", "/")
            if (
                name.startswith("/")
                or ":" in name
                or ".." in name.split("/")
                or stat.S_ISLNK(item.external_attr >> 16)
                or item.external_attr & 0x400
            ):
                raise ValueError("unsafe ZIP entry")
            members.append((item, _safe(root / name, root)))
        for item, target in members:
            if item.is_dir():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(item) as source, target.open("xb") as out:
                shutil.copyfileobj(source, out)


class ComponentSpec(BaseModel):
    field: str
    executable: str
    folder: str
    github: str = ""
    asset: str = ""
    models: dict[str, tuple[str, str]] = {}
    optional: bool = False


_TTS = "Irodori-TTS-v5-Small"
_STUDIO = "timoncool/YuE2-Studio"
COMPONENTS = {
    "ffmpeg": ComponentSpec(field="gpu.ffmpeg_bin", executable="ffmpeg.exe", folder="ffmpeg"),
    "irodori_tts": ComponentSpec(
        field="tts.irodori_infer_py",
        executable="infer.py",
        folder="irodori",
        github="Aratako/Irodori-TTS",
        models={
            f"tts.{kind}_checkpoint_path": ("Aratako/" + _TTS + suffix, "model.safetensors")
            for kind, suffix in [("full", ""), ("turbo", "-MF")]
        },
    ),
    "acemusic": ComponentSpec(
        field="gpu.acemusic_bin",
        executable="am-server.exe",
        folder="acemusic",
        github=_STUDIO,
        asset=r".*win.*\.zip",
        models={
            role: (
                "Serveurperso/ACE-Music-V1-Flash-GGUF",
                f"ACE-Music-V1-Flash-{role}-{quant}.gguf",
            )
            for role, quant in [("lm", "Q8_0"), ("dit", "Q8_0"), ("decoder", "F32")]
        },
    ),
    "yue2": ComponentSpec(
        field="gpu.yue2_bin",
        executable="yue-server.exe",
        folder="yue2",
        github=_STUDIO,
        asset=r".*win.*\.zip",
        optional=True,
        models={
            "gpu.yue2_model_path": ("Serveurperso/YuE2-GGUF", "YuE2-3B-Q5_K_M.gguf"),
            "gpu.yue2_vae_path": ("Serveurperso/YuE2-GGUF", "YuE2-Vae-F32.gguf"),
        },
    ),
    "llm": ComponentSpec(
        field="llm.llama_server_bin",
        executable="llama-server.exe",
        folder="llm",
        github="ggml-org/llama.cpp",
        asset=r"llama-.*-bin-win-(?:cuda-.*|cpu)-x64\.zip",
    ),
    "rustxng": ComponentSpec(
        field="intel.rustxng_bin",
        executable="rustxng.exe",
        folder="rustxng",
        github="RustXNG/RustXNG",
        asset=r"rustxng-.*-x86_64-pc-windows-msvc\.exe",
        optional=True,
    ),
}


def _components(plan):
    specs = COMPONENTS.copy()
    if not plan.use_yue2:
        specs.pop("yue2")
    if not plan.install_rustxng:
        specs.pop("rustxng")
    llm = plan.llm
    engine = specs["llm"]
    if llm.backend == "polystrata":
        engine = ComponentSpec(
            field="llm.polystrata_dir",
            executable="strata-poly.exe",
            folder="polystrata",
            github="simplexai-labs/PolyStrata",
            asset=r"strata-poly-windows-x64-.*\.zip",
        )
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", llm.hf_repo) or not re.fullmatch(
        r"[A-Za-z0-9_.-]+\.gguf", llm.hf_filename
    ):
        raise ValueError("invalid model reference")
    models = {"llm.model_path": (llm.hf_repo, llm.hf_filename)}
    if "00001-of-00002" in llm.hf_filename:
        models["second"] = (llm.hf_repo, llm.hf_filename.replace("00001-of", "00002-of"))
    specs["llm"] = engine.model_copy(update={"models": models})
    return specs


class InstalledComponent(BaseModel):
    installed_version: str
    source: Literal["downloaded", "existing"]
    path: Path
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    etag_or_sha: str = ""
    paths: dict[str, Path] = {}


class SetupManifest(BaseModel):
    components: dict[str, InstalledComponent] = {}


class UpdateInfo(BaseModel):
    component_id: str
    status: Literal["up_to_date", "update_available", "not_installed", "unknown"]
    installed_version: str | None = None
    latest_version: str | None = None


class ComponentInstallResult(BaseModel):
    component_id: str
    paths: dict[str, Path] = {}
    skipped: bool = False


def _filename(repo, name):
    return repo.split("/")[-1] + ".safetensors" if name == "model.safetensors" else name


def _exists(path):
    try:
        p = _safe(path)
        return p.is_file() and p.stat().st_size > 0
    except (ValueError, OSError):
        return False


def _set_paths(cfg, paths):
    for key, path in paths.items():
        if "." not in key:
            continue
        group, field = key.split(".")
        setattr(getattr(cfg, group), field, str(path) if field == "acemusic_bin" else path)
        if field == "acemusic_bin":
            cfg.gpu.acemusic_backend = "auto"


def _source_archive(repo: str, revision: str, dest: Path) -> None:
    """Fetch a pinned source tree without checkout, hooks or redirects."""
    if repo != "Aratako/Irodori-TTS" or not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("invalid source revision")
    git = shutil.which("git", path=os.defpath if os.name != "nt" else os.environ["PATH"])
    if not git:
        raise ValueError("Git required for Irodori source")
    env = {key: val for key, val in os.environ.items() if not key.upper().startswith("GIT_")}
    env.update(
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_TERMINAL_PROMPT="0",
        GIT_ALLOW_PROTOCOL="https",
    )

    def run(*args):
        subprocess.run(
            [git, "-c", "http.followRedirects=false", "-c", "core.hooksPath=" + os.devnull, *args],
            env=env,
            cwd=dest.parent,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=180,
        )

    run("init", "--bare", "--template=", "source.git")
    run(
        "--git-dir=source.git",
        "fetch",
        "--depth=1",
        "--no-tags",
        f"https://github.com/{repo}.git",
        revision,
    )
    run("--git-dir=source.git", "archive", "--format=zip", "--output=" + str(dest), revision)


class SetupManager:
    apply_plan_to_config = staticmethod(apply_plan_to_config)
    save_discord_token = staticmethod(save_discord_token)

    def __init__(
        self,
        root: Path = Path("."),
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        plan: SetupPlan | None = None,
        config: AppConfig | None = None,
    ):
        self.root = _safe(root)
        self.transport = transport
        self._releases = {}
        self.config = config or AppConfig()
        self.plan = plan or recommend_profile(probe_hardware())
        self.manifest_path = _safe(self.root / "data/setup_manifest.json")
        self.manifest = (
            SetupManifest.model_validate_json(self.manifest_path.read_bytes())
            if self.manifest_path.exists()
            else SetupManifest()
        )

    def _client(self):
        return httpx.AsyncClient(transport=self.transport, timeout=30, trust_env=False)

    async def download_file(self, url: str, dest: Path, *, progress: Progress | None = None) -> str:
        target = _safe(self.root / dest, self.root)
        if target.exists():
            raise FileExistsError(target)
        digest = hashlib.sha256()
        async with self._client() as client:
            req = client.build_request("GET", url, headers={"Accept-Encoding": "identity"})
            for _ in range(7):
                u = req.url
                if (
                    u.scheme != "https"
                    or u.host not in _ALLOWED_DOWNLOAD_HOSTS
                    or u.userinfo
                    or u.port
                ):
                    raise ValueError("許可外の配布先")
                response = await client.send(req, stream=True)
                try:
                    if response.next_request:
                        req = response.next_request
                        continue
                    response.raise_for_status()
                    total = int(response.headers.get("content-length", "0")) or None
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
                        temp = Path(f.name)
                        try:
                            async for chunk in response.aiter_bytes(1024 * 1024):
                                digest.update(chunk)
                                f.write(chunk)
                                if progress:
                                    progress(f.tell(), total)
                            if not f.tell() or (total and total != f.tell()):
                                raise ValueError("incomplete download")
                            f.close()
                            dest_path = _safe(target, self.root)
                            if dest_path.exists():
                                raise FileExistsError(dest_path)
                            temp.replace(dest_path)
                        finally:
                            f.close()
                            temp.unlink(missing_ok=True)
                    return digest.hexdigest()
                finally:
                    await response.aclose()
        raise ValueError("too many redirects")

    def detect_existing(
        self, config: AppConfig, *, search_roots: Sequence[Path] = ()
    ) -> dict[str, Path]:
        roots = [self.root / "engines", self.root / "models", *search_roots]
        found = {}
        for cid, spec in _components(self.plan).items():
            group, key = spec.field.split(".")
            configured = getattr(getattr(config, group), key)
            candidates = []
            if configured:
                path = Path(configured)
                if key == "polystrata_dir":
                    path = path / "engine" / spec.executable
                candidates.append(self.root / path)
            if cid == "acemusic":
                candidates.extend(root / spec.folder / "acemusic.exe" for root in roots)
            candidates.extend(root / spec.folder / spec.executable for root in roots)
            record = self.manifest.components.get(cid)
            if record and record.path.name.lower() == spec.executable.lower():
                candidates.insert(1 if configured else 0, self.root / record.path)
            for root in roots:
                try:
                    candidates.extend(_safe(root).rglob(spec.executable))
                except (OSError, ValueError):
                    continue
            for path in candidates:
                if _exists(path):
                    found[cid] = path.absolute()
                    break
            for field, (repo, name) in spec.models.items():
                paths = []
                if "." in field:
                    group, key = field.split(".")
                    current = getattr(getattr(config, group), key)
                    if current and (
                        cid != "llm" or self.plan.llm.model_name.lower() in current.name.lower()
                    ):
                        paths.append(current)
                if cid == "acemusic" and config.gpu.acemusic_models_dir:
                    directory = _safe(config.gpu.acemusic_models_dir)
                    paths.extend(directory.glob(f"*-{field}-*.gguf"))
                if field == "second" and "llm.model_path" in found:
                    paths.append(found["llm.model_path"].with_name(name))
                if (
                    record
                    and field in record.paths
                    and record.paths[field].name == _filename(repo, name)
                ):
                    paths.append(self.root / record.paths[field])
                for root in roots:
                    try:
                        paths.extend(_safe(root).rglob(_filename(repo, name)))
                    except (ValueError, OSError):
                        continue
                for path in paths:
                    if field == "second" and (
                        "llm.model_path" not in found
                        or path.parent != found["llm.model_path"].parent
                    ):
                        continue
                    if _exists(path):
                        found[field] = path.absolute()
                        break
        if "second" in _components(self.plan)["llm"].models and "second" not in found:
            found.pop("llm.model_path", None)
        return found

    def existing_paths(self, cid, found):
        spec = _components(self.plan)[cid]
        paths = {}
        if cid in found:
            exe = found[cid]
            paths[spec.field] = exe.parent.parent if spec.folder == "polystrata" else exe
        for key in spec.models:
            if key in found:
                paths[key] = found[key]
        if cid == "acemusic" and all(k in found for k in spec.models):
            dirs = {found[k].parent for k in spec.models}
            if len(dirs) == 1:
                paths["gpu.acemusic_models_dir"] = dirs.pop()
        return paths

    def configure(self):
        cfg = apply_plan_to_config(self.config, self.plan)
        found = self.detect_existing(cfg)
        for cid in _components(self.plan):
            _set_paths(cfg, self.existing_paths(cid, found))
        return cfg

    async def _metadata(self, cid, spec):
        versions = []
        urls = {}
        async with self._client() as client:
            if cid == "ffmpeg":
                base = "https://www.gyan.dev/ffmpeg/builds/"
                version = (
                    (await client.get(base + "release-version")).raise_for_status().text.strip()
                )
                if not re.fullmatch(r"[\d.]+", version):
                    raise ValueError("bad version")
                versions.append(version)
                urls[cid] = base + "ffmpeg-release-essentials.zip"
            else:
                api = f"https://api.github.com/repos/{spec.github}/"
                endpoint = "releases/latest"
                if cid == "acemusic":
                    endpoint = "releases?per_page=100"
                if cid == "irodori_tts":
                    endpoint = "commits/main"
                release = (await client.get(api + endpoint)).raise_for_status().json()
                if cid == "acemusic":
                    release = next(
                        (
                            r
                            for r in release
                            if r["tag_name"].startswith("music-runtime-")
                            and "acemusic.cpp" in r["name"].lower()
                        ),
                        {},
                    )
                if cid == "irodori_tts":
                    versions.append(release["sha"])
                    urls[cid] = f"https://github.com/{spec.github}/archive/{release['sha']}.zip"
                else:
                    versions.append(release["tag_name"])
                    matched_name = ""
                    assets = release.get("assets", [])
                    for asset in assets:
                        if re.fullmatch(spec.asset, asset["name"], re.I) and not re.search(
                            "arm64|volta", asset["name"], re.I
                        ):
                            urls[cid] = asset["browser_download_url"]
                            matched_name = asset["name"]
                            if "cuda" in asset["name"].lower():
                                break
                    if cid == "rustxng" and matched_name:
                        by_name = {a["name"]: a["browser_download_url"] for a in assets}
                        if sha_url := by_name.get(f"{matched_name}.sha256"):
                            urls["sha256"] = sha_url
                        for extra_key, extra_name in (("license", "LICENSE"), ("notice", "NOTICE")):
                            if extra_url := by_name.get(extra_name):
                                urls[extra_key] = extra_url
            revisions = {}
            for key, (repo, name) in spec.models.items():
                if repo not in revisions:
                    response = (
                        await client.get(f"https://huggingface.co/api/models/{repo}")
                    ).raise_for_status()
                    revisions[repo] = response.json().get("sha") or response.headers["etag"].strip(
                        '"'
                    )
                    versions.append(revisions[repo])
                urls[key] = f"https://huggingface.co/{repo}/resolve/{revisions[repo]}/{name}"
        result = "+".join(versions), urls
        self._releases[cid] = (spec, result)
        return result

    async def check_updates(self, selected: Sequence[str] | None = None) -> list[UpdateInfo]:
        results = []
        found = self.detect_existing(self.config)
        for cid, spec in _components(self.plan).items():
            if selected is not None and cid not in selected:
                continue
            local = self.manifest.components.get(cid)
            info = UpdateInfo(
                component_id=cid,
                status="unknown",
                installed_version=local.installed_version if local else None,
            )
            try:
                version, _ = await self._metadata(cid, spec)
                info.latest_version = version
                if not local and cid in found and all(key in found for key in spec.models):
                    info.status = "unknown"
                elif (
                    not local
                    or not _exists(self.root / local.path)
                    or any(
                        not _exists(self.root / path)
                        for key, path in local.paths.items()
                        if key in spec.models
                    )
                ):
                    info.status = "not_installed"
                elif local.source == "downloaded":
                    info.status = (
                        "up_to_date"
                        if version in (local.installed_version, local.etag_or_sha)
                        else "update_available"
                    )
            except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
                pass
            results.append(info)
        return results

    async def install_or_update(
        self, component_id: str, *, choice: SetupPlan, progress: Progress | None = None
    ) -> ComponentInstallResult:
        cid = component_id
        self.plan = choice
        if cid == "yue2" and not choice.use_yue2:
            return ComponentInstallResult(component_id=cid, skipped=True)
        if cid == "rustxng" and not choice.install_rustxng:
            return ComponentInstallResult(component_id=cid, skipped=True)
        spec = _components(choice)[cid]
        found = self.detect_existing(self.config)
        paths = self.existing_paths(cid, found)
        old = self.manifest.components.get(cid)
        managed = old and old.source == "downloaded"
        models_ready = all(k in found for k in spec.models)
        if cid == "acemusic":
            models_ready = "gpu.acemusic_models_dir" in paths
        complete = cid in found and models_ready
        version, sha, source = "unknown", "", "existing"
        if managed and old.path != found.get(cid):
            # The operator may have switched back to a separately installed runtime.
            managed = False
        if managed or not complete:
            cached = self._releases.pop(cid, None)
            version, urls = (
                cached[1] if cached and cached[0] == spec else await self._metadata(cid, spec)
            )
            self._releases.pop(cid, None)
            if managed and old.installed_version == version and complete:
                return ComponentInstallResult(component_id=cid, paths=paths, skipped=True)
            source = "downloaded"

            with tempfile.TemporaryDirectory(dir=self.root) as tmp:
                staging = Path(tmp)
                bundles = {}
                if managed or cid not in found:
                    if cid not in urls:
                        msg = (
                            "Windows binary unavailable"
                            if cid == "rustxng"
                            else "Windows ZIP unavailable"
                        )
                        raise ValueError(msg)
                    if cid == "rustxng":
                        if "sha256" not in urls:
                            raise ValueError("missing checksum")
                        dest = staging / "rustxng"
                        dest.mkdir()
                        exe_path = dest / spec.executable
                        sha = await self.download_file(urls[cid], exe_path, progress=progress)
                        sidecar = dest / f"{spec.executable}.sha256"
                        await self.download_file(urls["sha256"], sidecar)
                        parts = sidecar.read_text(encoding="utf-8").strip().split()
                        expected = parts[0] if parts else ""
                        if (
                            not re.fullmatch(r"[0-9a-fA-F]{64}", expected)
                            or sha.lower() != expected.lower()
                        ):
                            raise ValueError("SHA-256 mismatch")
                        sidecar.unlink(missing_ok=True)
                        for extra_key, extra_name in (
                            ("license", "LICENSE"),
                            ("notice", "NOTICE"),
                        ):
                            if extra_key in urls:
                                await self.download_file(urls[extra_key], dest / extra_name)
                        paths[spec.field] = exe_path
                    else:
                        archive = staging / "release.zip"
                        if cid == "irodori_tts" and self.transport is None:
                            await asyncio.to_thread(
                                _source_archive, spec.github, version.split("+")[0], archive
                            )
                            with archive.open("rb") as data:
                                sha = hashlib.file_digest(data, "sha256").hexdigest()
                        else:
                            sha = await self.download_file(urls[cid], archive, progress=progress)
                        extracted = staging / "bundle"
                        safe_extract_zip(archive, extracted)
                        exe = next(
                            (p for p in extracted.rglob(spec.executable) if _exists(p)), None
                        )
                        if not exe:
                            raise ValueError("missing executable")
                        dest = exe.parent
                        if cid == "ffmpeg":
                            dest = staging / "ffmpeg"
                            dest.mkdir()
                            exe.rename(dest / exe.name)
                        if spec.folder == "polystrata":
                            if dest.name == "engine":
                                dest = dest.parent
                            else:
                                dest.rename(staging / "engine")
                                dest = staging / "polystrata"
                                dest.mkdir()
                                (staging / "engine").rename(dest / "engine")
                            paths[spec.field] = dest
                        else:
                            paths[spec.field] = dest / spec.executable
                    bundles[dest] = self.root / "engines" / spec.folder
                models = staging / "models"
                for key, (repo, name) in spec.models.items():
                    if (
                        not managed
                        and key in found
                        and (cid not in ("acemusic", "llm") or models_ready)
                    ):
                        continue
                    target = models / _filename(repo, name)
                    sha = await self.download_file(urls[key], target, progress=progress)
                    paths[key] = target
                if models.exists():
                    folder = {"irodori_tts": "tts", "acemusic": "ace"}.get(cid, cid)
                    bundles[models] = self.root / "models" / folder
                    if cid == "acemusic":
                        paths["gpu.acemusic_models_dir"] = models

                # Publish only complete trees. Never merge into an operator's directory.
                for staged, base in bundles.items():
                    final = _safe(base, self.root)
                    if final.exists():
                        final = final / ("release-" + uuid4().hex)
                    final.parent.mkdir(parents=True, exist_ok=True)
                    staged.rename(final)
                    for field, path in paths.items():
                        if path.is_relative_to(staged):
                            paths[field] = final / path.relative_to(staged)
        primary = paths[spec.field]
        if spec.folder == "polystrata":
            primary = primary / "engine" / spec.executable
        self.manifest.components[cid] = InstalledComponent(
            installed_version=version, source=source, path=primary, etag_or_sha=sha, paths=paths
        )
        _atomic(self.manifest_path, self.manifest.model_dump_json(indent=2).encode())
        return ComponentInstallResult(component_id=cid, paths=paths)


def current_plan(cfg: AppConfig) -> SetupPlan:
    plan = recommend_profile(probe_hardware(), cfg.discord.default_track_duration)
    plan.use_yue2 = cfg.gpu.yue2_enabled
    plan.enable_intel = cfg.intel.enabled
    plan.install_rustxng = cfg.intel.rustxng_bin is not None
    if cfg.llm.backend == "polystrata":
        plan.llm = _moe(cfg.llm.ram_experts_mib * 4)
    else:
        for size, tier in [(4, "low_vram"), (8, "mid_vram_dense"), (14, "high_vram")]:
            if f"Qwen3-{size}B" in cfg.llm.model:
                plan.llm = _dense(size, tier)
                break
        else:
            plan.llm = _dense(8, "mid_vram_dense")
    return plan
