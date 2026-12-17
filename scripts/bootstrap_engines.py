#!/usr/bin/env python3
"""
Engine Bootstrapper for sub_translator_rs (M13a).

Inspects, provisions, and verifies local Windows inference runtimes:
  - NVIDIA GPU (nvidia-smi + nvcuda.dll), ffmpeg, ffprobe
  - Python 3.12 packages (faster_whisper, ctranslate2, onnxruntime, playwright)
  - Silero VAD v6 ONNX -> runtime/models/silero_vad_v6.onnx
  - Prebuilt ggml-org/llama.cpp Windows CUDA 12.4 + cudart + CPU binaries ->
      runtime/llama_cuda/llama-server.exe
      runtime/llama_cpu/llama-server.exe
      runtime/cuda/{cublas64_12.dll, cublasLt64_12.dll, cudart64_12.dll, ...}
  - Pre-cached HuggingFace ASR & GGUF models + optional --fetch-abliterated-gguf
"""

from __future__ import annotations

import argparse
import html.parser
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

USER_AGENT = "sub-translator-rs-bootstrap/1.0"
GITHUB_RELEASES_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=20"
GITHUB_LATEST_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
GITHUB_RELEASES_HTML = "https://github.com/ggml-org/llama.cpp/releases"
FALLBACK_LLAMA_TAG = "b13378"

# Small abliterated / uncensored Qwen GGUF candidates for optional --fetch-abliterated-gguf
ABLITERATED_GGUF_CANDIDATES = [
    {
        "repo": "mradermacher/Huihui-Qwen3-4B-Instruct-2507-abliterated-GGUF",
        "preferred_files": [
            "Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M.gguf",
        ],
    },
    {
        "repo": "mradermacher/Qwen2.5-3B-Instruct-abliterated-GGUF",
        "preferred_files": [
            "Qwen2.5-3B-Instruct-abliterated.Q4_K_M.gguf",
        ],
    },
    {
        "repo": "bartowski/huihui-ai_Qwen2.5-3B-Instruct-abliterated-GGUF",
        "preferred_files": [
            "huihui-ai_Qwen2.5-3B-Instruct-abliterated-Q4_K_M.gguf",
        ],
    },
]

REQUIRED_CUDA_DLLS = ("cublas64_12.dll", "cudart64_12.dll")


def workspace_root() -> Path:
    return Path(__file__).resolve().parent.parent


def run_subprocess(cmd: list[str], timeout: int = 15, cwd: Path | None = None) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdin=subprocess.DEVNULL,
            timeout=timeout,
            cwd=str(cwd) if cwd else None,
        )
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except subprocess.TimeoutExpired:
        return -1, "", f"Timed out after {timeout}s"
    except FileNotFoundError as exc:
        return -1, "", f"Executable not found: {exc}"
    except Exception as exc:
        return -1, "", str(exc)


def probe_gpu() -> dict[str, Any]:
    nvcuda_path = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvcuda.dll"
    nvidia_smi = shutil.which("nvidia-smi")
    info: dict[str, Any] = {
        "nvidia_smi_path": nvidia_smi,
        "nvcuda_dll_exists": nvcuda_path.exists(),
        "available": False,
        "gpus": [],
        "error": None,
    }
    if not nvidia_smi:
        info["error"] = "nvidia-smi not found on PATH"
        return info

    rc, out, err = run_subprocess(
        [nvidia_smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
        timeout=10,
    )
    if rc != 0:
        info["error"] = err or f"nvidia-smi exited with code {rc}"
        return info

    gpus = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            try:
                vram_mb = int(float(parts[1]))
            except ValueError:
                vram_mb = None
            gpus.append(
                {
                    "name": parts[0],
                    "vram_mb": vram_mb,
                    "driver_version": parts[2],
                }
            )
    info["gpus"] = gpus
    info["available"] = len(gpus) > 0 and nvcuda_path.exists()
    return info


def probe_tool_version(name: str, args: list[str]) -> dict[str, Any]:
    path = shutil.which(name)
    if not path:
        return {"available": False, "path": None, "version": None, "error": f"{name} not found on PATH"}
    rc, out, err = run_subprocess([path, *args], timeout=10)
    first_line = (out or err).splitlines()[0] if (out or err) else ""
    return {
        "available": rc == 0,
        "path": path,
        "version": first_line,
        "error": None if rc == 0 else (err or f"exit code {rc}"),
    }


def probe_python_packages() -> dict[str, Any]:
    packages: dict[str, Any] = {
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "modules": {},
        "silero_vad_source": None,
    }
    for mod_name in ("faster_whisper", "ctranslate2", "onnxruntime", "playwright"):
        try:
            mod = __import__(mod_name)
            version = getattr(mod, "__version__", None)
            if version is None:
                try:
                    version = importlib.metadata.version(mod_name)
                except Exception:
                    version = None
            entry: dict[str, Any] = {
                "installed": True,
                "version": version,
                "path": getattr(mod, "__file__", None),
            }
            if mod_name == "onnxruntime":
                try:
                    entry["providers"] = mod.get_available_providers()
                except Exception as exc:
                    entry["providers_error"] = str(exc)
            if mod_name == "ctranslate2":
                ct2_dir = Path(mod.__file__).resolve().parent
                entry["bundled_dlls"] = sorted(p.name for p in ct2_dir.glob("*.dll"))
            packages["modules"][mod_name] = entry
        except Exception as exc:
            packages["modules"][mod_name] = {
                "installed": False,
                "version": None,
                "error": str(exc),
            }

    fw_info = packages["modules"].get("faster_whisper", {})
    if fw_info.get("installed") and fw_info.get("path"):
        vad_src = Path(fw_info["path"]).resolve().parent / "assets" / "silero_vad_v6.onnx"
        if vad_src.exists():
            packages["silero_vad_source"] = str(vad_src)
    return packages


def get_hf_hub_dir() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    home = os.environ.get("USERPROFILE") or os.path.expanduser("~")
    return Path(home) / ".cache" / "huggingface" / "hub"


def resolve_hf_snapshot_dir(repo_dir: Path) -> Path | None:
    snapshots_dir = repo_dir / "snapshots"
    if not snapshots_dir.exists():
        return None
    refs_main = repo_dir / "refs" / "main"
    if refs_main.exists():
        rev = refs_main.read_text(encoding="utf-8", errors="ignore").strip()
        cand = snapshots_dir / rev
        if cand.exists():
            return cand
    snaps = sorted([p for p in snapshots_dir.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime, reverse=True)
    return snaps[0] if snaps else None


def discover_models(root: Path) -> dict[str, Any]:
    hf_hub = get_hf_hub_dir()
    runtime_models = root / "runtime" / "models"

    known_asr = [
        ("kotoba-whisper-v2.0-faster", "kotoba-tech/kotoba-whisper-v2.0-faster", "models--kotoba-tech--kotoba-whisper-v2.0-faster"),
        ("faster-whisper-large-v3-turbo", "mobiuslabsgmbh/faster-whisper-large-v3-turbo", "models--mobiuslabsgmbh--faster-whisper-large-v3-turbo"),
        ("faster-whisper-small", "Systran/faster-whisper-small", "models--Systran--faster-whisper-small"),
    ]
    asr_models: dict[str, Any] = {}
    for key, repo_id, folder_name in known_asr:
        repo_dir = hf_hub / folder_name
        snap = resolve_hf_snapshot_dir(repo_dir)
        model_bin = (snap / "model.bin") if snap else None
        asr_models[key] = {
            "repo_id": repo_id,
            "present": bool(model_bin and model_bin.exists()),
            "snapshot_dir": str(snap) if snap else None,
            "size_bytes": model_bin.stat().st_size if (model_bin and model_bin.exists()) else None,
        }

    known_gguf = [
        ("Qwen3-4B-Instruct-2507-Q4_K_M.gguf", "unsloth/Qwen3-4B-Instruct-2507-GGUF", "models--unsloth--Qwen3-4B-Instruct-2507-GGUF"),
        ("Qwen3-8B-IQ4_XS.gguf", "unsloth/Qwen3-8B-GGUF", "models--unsloth--Qwen3-8B-GGUF"),
    ]
    gguf_models: dict[str, Any] = {}
    for filename, repo_id, folder_name in known_gguf:
        found_path: Path | None = None
        rt_cand = runtime_models / filename
        if rt_cand.exists():
            found_path = rt_cand
        else:
            snap = resolve_hf_snapshot_dir(hf_hub / folder_name)
            if snap and (snap / filename).exists():
                found_path = snap / filename
        gguf_models[filename] = {
            "repo_id": repo_id,
            "present": found_path is not None,
            "path": str(found_path) if found_path else None,
            "size_bytes": found_path.stat().st_size if found_path else None,
        }

    # Scan for any abliterated or uncensored GGUFs in runtime/models/ and HF cache
    abliterated_found: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    search_roots = [runtime_models]
    if hf_hub.exists():
        for repo_dir in hf_hub.iterdir():
            if repo_dir.is_dir() and repo_dir.name.startswith("models--"):
                if "abliterated" in repo_dir.name.lower() or "uncensored" in repo_dir.name.lower():
                    snap = resolve_hf_snapshot_dir(repo_dir)
                    if snap:
                        search_roots.append(snap)
    for sroot in search_roots:
        if not sroot.exists():
            continue
        for gguf in sroot.rglob("*.gguf"):
            low = gguf.name.lower()
            parent_low = str(gguf.parent).lower()
            if any(tok in low or tok in parent_low for tok in ("abliterated", "uncensored")):
                resolved = str(gguf.resolve())
                if resolved not in seen_paths:
                    seen_paths.add(resolved)
                    abliterated_found.append(
                        {
                            "name": gguf.name,
                            "path": resolved,
                            "size_bytes": gguf.stat().st_size,
                        }
                    )

    silero_dst = runtime_models / "silero_vad_v6.onnx"
    return {
        "hf_hub_dir": str(hf_hub),
        "runtime_models_dir": str(runtime_models),
        "silero_vad_v6": {
            "present": silero_dst.exists(),
            "path": str(silero_dst),
            "size_bytes": silero_dst.stat().st_size if silero_dst.exists() else None,
        },
        "asr": asr_models,
        "gguf": gguf_models,
        "abliterated_gguf": abliterated_found,
    }


def provision_silero_vad(root: Path, pkg_info: dict[str, Any], check_only: bool) -> dict[str, Any]:
    dst = root / "runtime" / "models" / "silero_vad_v6.onnx"
    src_str = pkg_info.get("silero_vad_source")
    src = Path(src_str) if src_str else None

    if dst.exists() and dst.stat().st_size > 0:
        return {
            "status": "present",
            "path": str(dst),
            "size_bytes": dst.stat().st_size,
            "source": str(src) if src else None,
        }
    if check_only:
        return {
            "status": "missing",
            "path": str(dst),
            "source": str(src) if src else None,
        }
    if not src or not src.exists():
        return {
            "status": "error",
            "path": str(dst),
            "error": "silero_vad_v6.onnx not found in faster_whisper/assets",
        }
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_suffix(".onnx.part")
    shutil.copy2(src, tmp_dst)
    tmp_dst.replace(dst)
    return {
        "status": "provisioned",
        "path": str(dst),
        "size_bytes": dst.stat().st_size,
        "source": str(src),
    }


def http_get_json(url: str, timeout: int = 20) -> Any:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/vnd.github+json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_get_text(url: str, timeout: int = 20) -> str:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


class _HrefCollector(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "a":
            for k, v in attrs:
                if k.lower() == "href" and v:
                    self.hrefs.append(v)


def _match_llama_assets_from_urls(urls: dict[str, str]) -> dict[str, dict[str, str]] | None:
    cuda_asset = None
    cudart_asset = None
    cpu_asset = None
    for name, dl_url in urls.items():
        low = name.lower()
        if not low.endswith(".zip"):
            continue
        if "cudart-llama-bin-win-cuda-12.4-x64" in low:
            cudart_asset = {"name": name, "url": dl_url}
        elif "bin-win-cuda-12.4-x64" in low and not low.startswith("cudart-"):
            cuda_asset = {"name": name, "url": dl_url}
        elif "bin-win-cpu-x64" in low:
            cpu_asset = {"name": name, "url": dl_url}
    if cuda_asset and cudart_asset and cpu_asset:
        return {"cuda": cuda_asset, "cudart": cudart_asset, "cpu": cpu_asset}
    return None


def resolve_llama_release_assets(log_fn) -> dict[str, Any]:
    # 1. Try GitHub Releases list API (handles cases where releases/latest is a non-binary tag like v1.2.0)
    for api_url in (GITHUB_RELEASES_API, GITHUB_LATEST_API):
        try:
            payload = http_get_json(api_url, timeout=20)
            releases = payload if isinstance(payload, list) else [payload]
            for rel in releases:
                tag = rel.get("tag_name") or ""
                url_map = {
                    a.get("name", ""): a.get("browser_download_url", "")
                    for a in rel.get("assets", [])
                    if a.get("name") and a.get("browser_download_url")
                }
                matched = _match_llama_assets_from_urls(url_map)
                if matched:
                    return {"source": "github_api", "tag": tag, "assets": matched}
        except urllib.error.HTTPError as exc:
            log_fn(f"GitHub API ({api_url}) returned HTTP {exc.code}; trying HTML fallback...")
        except Exception as exc:
            log_fn(f"GitHub API ({api_url}) failed ({exc}); trying HTML fallback...")

    # 2. Fallback to GitHub HTML release listing + expanded_assets (not subject to REST API rate limit)
    try:
        html_body = http_get_text(GITHUB_RELEASES_HTML, timeout=20)
        tags = re.findall(r"/ggml-org/llama\.cpp/releases/tag/(b\d+)", html_body)
        seen_tags: list[str] = []
        for t in tags:
            if t not in seen_tags:
                seen_tags.append(t)
        for tag in seen_tags[:5]:
            expanded_url = f"https://github.com/ggml-org/llama.cpp/releases/expanded_assets/{tag}"
            exp_html = http_get_text(expanded_url, timeout=20)
            parser = _HrefCollector()
            parser.feed(exp_html)
            url_map = {}
            for href in parser.hrefs:
                if "/releases/download/" in href and href.endswith(".zip"):
                    full = f"https://github.com{href}" if href.startswith("/") else href
                    url_map[Path(href).name] = full
            matched = _match_llama_assets_from_urls(url_map)
            if matched:
                return {"source": "github_html", "tag": tag, "assets": matched}
    except Exception as exc:
        log_fn(f"GitHub HTML fallback failed ({exc}); using pinned fallback tag {FALLBACK_LLAMA_TAG}.")

    # 3. Deterministic fallback tag
    tag = FALLBACK_LLAMA_TAG
    base = f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}"
    return {
        "source": "pinned_fallback",
        "tag": tag,
        "assets": {
            "cuda": {"name": f"llama-{tag}-bin-win-cuda-12.4-x64.zip", "url": f"{base}/llama-{tag}-bin-win-cuda-12.4-x64.zip"},
            "cudart": {"name": "cudart-llama-bin-win-cuda-12.4-x64.zip", "url": f"{base}/cudart-llama-bin-win-cuda-12.4-x64.zip"},
            "cpu": {"name": f"llama-{tag}-bin-win-cpu-x64.zip", "url": f"{base}/llama-{tag}-bin-win-cpu-x64.zip"},
        },
    }


def download_file(url: str, dst: Path, timeout: int = 180) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, part.open("wb") as out_f:
            shutil.copyfileobj(resp, out_f, length=1024 * 1024)
        part.replace(dst)
        return dst
    finally:
        if part.exists():
            part.unlink(missing_ok=True)


def safe_extract_zip_flat(zip_path: Path, target_dir: Path) -> list[str]:
    """
    Extract zip safely (preventing path traversal). If all archive members live
    under a single top-level directory, strip that prefix so binaries such as
    llama-server.exe land directly inside target_dir.
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[str] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [m for m in zf.infolist() if not m.is_dir()]
        top_dirs = {Path(m.filename).parts[0] for m in members if len(Path(m.filename).parts) > 1}
        has_single_top = len(top_dirs) == 1 and all(len(Path(m.filename).parts) > 1 for m in members)

        target_resolved = target_dir.resolve()
        for member in members:
            rel_parts = Path(member.filename).parts
            if has_single_top:
                rel_parts = rel_parts[1:]
            if not rel_parts:
                continue
            dest = (target_dir / Path(*rel_parts)).resolve()
            if not dest.is_relative_to(target_resolved):
                raise ValueError(f"Unsafe zip member path: {member.filename}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src_f, dest.open("wb") as dst_f:
                shutil.copyfileobj(src_f, dst_f, length=512 * 1024)
            extracted.append(str(Path(*rel_parts)))
    return extracted


def verify_llama_server(exe_path: Path) -> dict[str, Any]:
    if not exe_path.exists():
        return {"ok": False, "path": str(exe_path), "version": None, "error": "llama-server.exe missing"}
    rc, out, err = run_subprocess([str(exe_path), "--version"], timeout=15, cwd=exe_path.parent)
    version_text = out or err
    return {
        "ok": rc == 0,
        "path": str(exe_path),
        "version": version_text,
        "error": None if rc == 0 else (err or f"exit code {rc}"),
    }


def verify_cuda_dlls(cuda_dir: Path) -> dict[str, Any]:
    dlls = sorted(p.name for p in cuda_dir.glob("*.dll")) if cuda_dir.exists() else []
    missing = [name for name in REQUIRED_CUDA_DLLS if not (cuda_dir / name).exists()]
    return {
        "ok": len(missing) == 0,
        "dir": str(cuda_dir),
        "dlls": dlls,
        "missing": missing,
    }


def verify_ctranslate2_cuda(cuda_dir: Path) -> dict[str, Any]:
    if not cuda_dir.exists():
        return {"ok": False, "cuda_device_count": 0, "error": f"{cuda_dir} does not exist"}
    # Run in a fresh subprocess so os.add_dll_directory is tested cleanly exactly like asr_worker.py
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(
            "import json, os\n"
            f"os.add_dll_directory({repr(str(cuda_dir))})\n"
            "import ctranslate2, faster_whisper\n"
            "cnt = ctranslate2.get_cuda_device_count()\n"
            "print(json.dumps({'cuda_device_count': cnt, 'ctranslate2': ctranslate2.__version__, 'faster_whisper': faster_whisper.__version__}))\n"
        )
        tf_path = Path(tf.name)
    try:
        rc, out, err = run_subprocess([sys.executable, "-X", "utf8", str(tf_path)], timeout=15)
        if rc != 0:
            return {"ok": False, "cuda_device_count": 0, "error": err or out or f"exit code {rc}"}
        data = json.loads(out)
        return {
            "ok": data.get("cuda_device_count", 0) > 0,
            "cuda_device_count": data.get("cuda_device_count", 0),
            "ctranslate2": data.get("ctranslate2"),
            "faster_whisper": data.get("faster_whisper"),
            "error": None if data.get("cuda_device_count", 0) > 0 else "ctranslate2 reported 0 CUDA devices",
        }
    except Exception as exc:
        return {"ok": False, "cuda_device_count": 0, "error": str(exc)}
    finally:
        tf_path.unlink(missing_ok=True)


def _atomic_replace_dir(stage_dir: Path, target_dir: Path) -> None:
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    backup_dir: Path | None = None
    if target_dir.exists():
        backup_dir = target_dir.with_name(f".{target_dir.name}.bak.{os.getpid()}")
        if backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
        target_dir.rename(backup_dir)
    try:
        stage_dir.rename(target_dir)
    except Exception:
        if backup_dir and backup_dir.exists() and not target_dir.exists():
            backup_dir.rename(target_dir)
        raise
    else:
        if backup_dir and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)


def provision_llama_and_cuda(
    root: Path,
    want_cuda: bool,
    want_cpu: bool,
    check_only: bool,
    log_fn,
) -> dict[str, Any]:
    runtime_dir = root / "runtime"
    llama_cuda_dir = runtime_dir / "llama_cuda"
    llama_cpu_dir = runtime_dir / "llama_cpu"
    cuda_dll_dir = runtime_dir / "cuda"

    cuda_exe = llama_cuda_dir / "llama-server.exe"
    cpu_exe = llama_cpu_dir / "llama-server.exe"

    cuda_check = verify_llama_server(cuda_exe)
    cpu_check = verify_llama_server(cpu_exe)
    dll_check = verify_cuda_dlls(cuda_dll_dir)

    # Also ensure llama_cuda has cudart DLLs next to llama-server.exe
    cuda_dir_has_cudart = all((llama_cuda_dir / d).exists() for d in REQUIRED_CUDA_DLLS)

    result: dict[str, Any] = {
        "release": None,
        "llama_cuda": cuda_check,
        "llama_cpu": cpu_check,
        "cuda_dlls": dll_check,
    }

    if check_only:
        return result

    need_cuda_bin = want_cuda and not cuda_check["ok"]
    need_cudart = want_cuda and (not dll_check["ok"] or not cuda_dir_has_cudart)
    need_cpu_bin = want_cpu and not cpu_check["ok"]

    if not (need_cuda_bin or need_cudart or need_cpu_bin):
        log_fn("Existing llama-server binaries and CUDA DLLs verified; skipping download.")
        return result

    release_info = resolve_llama_release_assets(log_fn)
    result["release"] = {"tag": release_info["tag"], "source": release_info["source"]}
    assets = release_info["assets"]

    runtime_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".llama_stage_", dir=str(runtime_dir)) as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)

        if need_cuda_bin:
            asset = assets["cuda"]
            log_fn(f"Downloading {asset['name']} ({release_info['tag']})...")
            zip_path = download_file(asset["url"], tmp_dir / asset["name"])
            cuda_stage = tmp_dir / "llama_cuda_stage"
            safe_extract_zip_flat(zip_path, cuda_stage)
            if not (cuda_stage / "llama-server.exe").exists():
                raise RuntimeError(f"Extracted {asset['name']} did not contain llama-server.exe")
            _atomic_replace_dir(cuda_stage, llama_cuda_dir)

        if need_cudart:
            asset = assets["cudart"]
            log_fn(f"Downloading {asset['name']} ({release_info['tag']})...")
            zip_path = download_file(asset["url"], tmp_dir / asset["name"])
            cudart_stage = tmp_dir / "cudart_stage"
            safe_extract_zip_flat(zip_path, cudart_stage)
            cuda_dll_stage = tmp_dir / "cuda_dll_stage"
            cuda_dll_stage.mkdir(parents=True, exist_ok=True)
            llama_cuda_dir.mkdir(parents=True, exist_ok=True)
            staged_dlls = list(cudart_stage.rglob("*.dll"))
            if not staged_dlls:
                raise RuntimeError(f"Extracted {asset['name']} did not contain any DLLs")
            for item in staged_dlls:
                shutil.copy2(item, cuda_dll_stage / item.name)
                shutil.copy2(item, llama_cuda_dir / item.name)
            _atomic_replace_dir(cuda_dll_stage, cuda_dll_dir)

        if need_cpu_bin:
            asset = assets["cpu"]
            log_fn(f"Downloading {asset['name']} ({release_info['tag']})...")
            zip_path = download_file(asset["url"], tmp_dir / asset["name"])
            cpu_stage = tmp_dir / "llama_cpu_stage"
            safe_extract_zip_flat(zip_path, cpu_stage)
            if not (cpu_stage / "llama-server.exe").exists():
                raise RuntimeError(f"Extracted {asset['name']} did not contain llama-server.exe")
            _atomic_replace_dir(cpu_stage, llama_cpu_dir)

    result["llama_cuda"] = verify_llama_server(cuda_exe)
    result["llama_cpu"] = verify_llama_server(cpu_exe)
    result["cuda_dlls"] = verify_cuda_dlls(cuda_dll_dir)
    return result


def fetch_abliterated_gguf(root: Path, models_info: dict[str, Any], log_fn) -> dict[str, Any]:
    existing = models_info.get("abliterated_gguf") or []
    if existing:
        return {"status": "present", "path": existing[0]["path"], "size_bytes": existing[0]["size_bytes"]}

    runtime_models = root / "runtime" / "models"
    runtime_models.mkdir(parents=True, exist_ok=True)

    for candidate in ABLITERATED_GGUF_CANDIDATES:
        repo = candidate["repo"]
        try:
            tree = http_get_json(f"https://huggingface.co/api/models/{repo}/tree/main", timeout=15)
            available_files = {item.get("path"): item.get("size") for item in tree if isinstance(item, dict)}
            chosen = None
            for pref in candidate["preferred_files"]:
                if pref in available_files:
                    chosen = pref
                    break
            if not chosen:
                q4 = [p for p in available_files if p.lower().endswith(".gguf") and "q4_k_m" in p.lower()]
                if q4:
                    chosen = q4[0]
            if not chosen:
                continue
            dl_url = f"https://huggingface.co/{repo}/resolve/main/{chosen}"
            dst = runtime_models / Path(chosen).name
            log_fn(f"Downloading abliterated GGUF {repo}/{chosen}...")
            download_file(dl_url, dst, timeout=600)
            return {"status": "downloaded", "repo": repo, "path": str(dst), "size_bytes": dst.stat().st_size}
        except Exception as exc:
            log_fn(f"Candidate {repo} unavailable ({exc}); trying next...")

    return {
        "status": "unavailable",
        "error": "Could not download an abliterated GGUF (offline or candidates unavailable); cached Qwen3 GGUF remains available.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Bootstrap and verify local inference engines for sub_translator_rs.")
    parser.add_argument("--profile", choices=("auto", "cuda", "cpu"), default="auto", help="Target runtime profile.")
    parser.add_argument(
        "--fetch-abliterated-gguf",
        action="store_true",
        help="Optionally download a small uncensored/abliterated GGUF into runtime/models/ if none is cached.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Inspect and print JSON manifest of detected/installed engines, DLLs, and models without downloading.",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON output on stdout.")
    args = parser.parse_args()

    emit_json = args.json or args.check_only

    def log_fn(msg: str) -> None:
        if emit_json:
            print(f"[bootstrap] {msg}", file=sys.stderr, flush=True)
        else:
            print(f"[bootstrap] {msg}", flush=True)

    root = workspace_root()
    gpu_info = probe_gpu()
    ffmpeg_info = probe_tool_version("ffmpeg", ["-version"])
    ffprobe_info = probe_tool_version("ffprobe", ["-version"])
    py_info = probe_python_packages()

    if args.profile == "auto":
        want_cuda = bool(gpu_info["available"])
        want_cpu = True
    elif args.profile == "cuda":
        want_cuda = True
        want_cpu = False
    else:
        want_cuda = False
        want_cpu = True

    silero_info = provision_silero_vad(root, py_info, check_only=args.check_only)
    engines_info = provision_llama_and_cuda(
        root=root,
        want_cuda=want_cuda,
        want_cpu=want_cpu,
        check_only=args.check_only,
        log_fn=log_fn,
    )
    models_info = discover_models(root)

    abliterated_fetch = None
    if args.fetch_abliterated_gguf and not args.check_only:
        abliterated_fetch = fetch_abliterated_gguf(root, models_info, log_fn)
        models_info = discover_models(root)

    cuda_dll_dir = root / "runtime" / "cuda"
    ct2_cuda_info = (
        verify_ctranslate2_cuda(cuda_dll_dir)
        if (want_cuda and engines_info["cuda_dlls"]["ok"])
        else {"ok": False, "skipped": True, "reason": "CUDA not requested or CUDA DLLs missing"}
    )

    ready_cuda = (
        engines_info["llama_cuda"]["ok"]
        and engines_info["cuda_dlls"]["ok"]
        and ct2_cuda_info.get("ok", False)
    )
    ready_cpu = engines_info["llama_cpu"]["ok"]
    vad_ready = silero_info.get("status") in ("present", "provisioned")

    overall_ok = (
        ffmpeg_info["available"]
        and ffprobe_info["available"]
        and vad_ready
        and (ready_cuda if want_cuda else True)
        and (ready_cpu if want_cpu else True)
    )

    manifest: dict[str, Any] = {
        "workspace_root": str(root),
        "profile_requested": args.profile,
        "check_only": args.check_only,
        "resolved_targets": {"cuda": want_cuda, "cpu": want_cpu},
        "overall_ready": overall_ok,
        "gpu": gpu_info,
        "tools": {
            "ffmpeg": ffmpeg_info,
            "ffprobe": ffprobe_info,
        },
        "python": py_info,
        "silero_vad": silero_info,
        "engines": engines_info,
        "ctranslate2_cuda": ct2_cuda_info,
        "models": models_info,
    }
    if abliterated_fetch is not None:
        manifest["abliterated_gguf_fetch"] = abliterated_fetch

    if emit_json:
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
    else:
        print("\n=== sub_translator_rs Engine Bootstrap Summary ===")
        print(f"Workspace     : {root}")
        print(f"Profile       : {args.profile} (cuda={want_cuda}, cpu={want_cpu})")
        print(f"GPU           : {gpu_info['gpus'][0]['name'] if gpu_info['gpus'] else 'none'} (available={gpu_info['available']})")
        print(f"ffmpeg/ffprobe: {ffmpeg_info['available']} / {ffprobe_info['available']}")
        print(f"Silero VAD v6 : {silero_info['status']} -> {silero_info['path']}")
        print(f"llama_cuda    : ok={engines_info['llama_cuda']['ok']} ({engines_info['llama_cuda']['version'] or engines_info['llama_cuda']['error']})")
        print(f"llama_cpu     : ok={engines_info['llama_cpu']['ok']} ({engines_info['llama_cpu']['version'] or engines_info['llama_cpu']['error']})")
        print(f"CUDA DLLs     : ok={engines_info['cuda_dlls']['ok']} ({engines_info['cuda_dlls']['dlls']})")
        print(f"CT2 CUDA      : ok={ct2_cuda_info.get('ok')} (devices={ct2_cuda_info.get('cuda_device_count')})")
        print(f"Overall Ready : {overall_ok}")

    return 0 if (args.check_only or overall_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
