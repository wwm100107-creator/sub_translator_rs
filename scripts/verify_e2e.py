#!/usr/bin/env python3
"""
End-to-End Verification Suite for sub_translator_rs (M13b).

Single command:
  python -X utf8 scripts/verify_e2e.py

Covers all 4 acceptance gates:
  1. Hardware Detection (CUDA --device auto + forced CPU --device cpu fallback + clean shutdown)
  2. Real Local ASR (faster-whisper) + Real Local GGUF (llama-server) + Silence Anti-Hallucination
     + Mocked Tier 2 (User LLM API) & Tier 3 (Google / DeepL Traditional MT) + Canonical Warnings
  3. >= 4-Minute Video & HLS .m3u8 Progressive Lookahead Timing (<= 5.0s Tier A, >= T+180s Tier B)
     + SQLite Cache Hit on Re-Seek (cache_hit == true, scheduled_jobs == 0)
  4. Real Playwright Browser E2E:
     - Local Drag-and-Drop Web UI (upload, playback/seek overlay, buffer bar, glossary, 3 tiers + warnings, 0 errors)
     - Chromium MV3 Extension (Shadow DOM overlay on <video> & HLS .m3u8, popup/options, 3 tiers + warnings, 0 errors)
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

# Ensure sibling import works when invoked from any cwd
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from generate_test_media import ensure_test_media  # noqa: E402


def repo_root() -> Path:
    return SCRIPT_DIR.parent


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def is_port_open(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.4)
        return s.connect_ex((host, port)) == 0


def run_cmd(cmd: list[str], timeout: int = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdin=subprocess.DEVNULL,
        timeout=timeout,
    )


def has_nvidia_gpu() -> bool:
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return False
    try:
        res = run_cmd([nvidia_smi, "--query-gpu=name", "--format=csv,noheader"], timeout=10)
        return res.returncode == 0 and bool(res.stdout.strip())
    except Exception:
        return False


def count_child_processes(parent_pid: int) -> int:
    if os.name != "nt":
        return 0
    with tempfile.NamedTemporaryFile("w", suffix=".ps1", delete=False, encoding="utf-8") as tf:
        tf.write(
            f"$children = Get-CimInstance Win32_Process -Filter \"ParentProcessId = {int(parent_pid)}\" "
            "-ErrorAction SilentlyContinue | Select-Object -ExpandProperty ProcessId\n"
            "if ($null -eq $children) { Write-Output '0' } else { Write-Output (@($children).Count) }\n"
        )
        ps_path = Path(tf.name)
    try:
        res = run_cmd(
            [
                "powershell",
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(ps_path),
            ],
            timeout=15,
        )
        if res.returncode == 0 and res.stdout.strip().isdigit():
            return int(res.stdout.strip())
        return 0
    finally:
        ps_path.unlink(missing_ok=True)


def http_json(
    url: str,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 30.0,
) -> tuple[int, Any]:
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(raw) if raw else None
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw) if raw else None
        except Exception:
            body = raw
        return exc.code, body


def has_repetition_loop(text: str) -> bool:
    compact = re.sub(r"\s+", "", text)
    if len(compact) < 12:
        return False
    # Any substring of length >= 3 repeated >= 4 consecutive times
    return bool(re.search(r"(.{3,}?)\1{3,}", compact))


def coverage_spans_through(coverage: list[dict[str, Any]], start_ms: int, target_end_ms: int, tol_ms: int = 1500) -> bool:
    if not coverage:
        return False
    intervals = sorted(
        [(int(r["start_ms"]), int(r["end_ms"])) for r in coverage if int(r["end_ms"]) > int(r["start_ms"])],
        key=lambda x: (x[0], x[1]),
    )
    if not intervals:
        return False
    merged: list[list[int]] = [[intervals[0][0], intervals[0][1]]]
    for s, e in intervals[1:]:
        if s <= merged[-1][1] + tol_ms:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    for s, e in merged:
        if s <= start_ms + tol_ms and e >= target_end_ms:
            return True
    return False


class SubServerProcess:
    def __init__(
        self,
        exe_path: Path,
        data_dir: Path,
        device: str = "auto",
        warmup: bool = True,
        port: int | None = None,
    ) -> None:
        self.exe_path = exe_path
        self.data_dir = data_dir
        self.device = device
        self.warmup = warmup
        self.port = port or free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.proc: subprocess.Popen[str] | None = None
        self.log_path = self.data_dir / "sub_server.log"
        self._log_file: Any = None

    def start(self, ready_timeout_s: float = 90.0) -> dict[str, Any]:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._log_file = open(self.log_path, "w", encoding="utf-8")
        cmd = [
            str(self.exe_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--device",
            self.device,
            "--data-dir",
            str(self.data_dir),
        ]
        if not self.warmup:
            cmd.append("--no-warmup")

        env = os.environ.copy()
        env.setdefault("RUST_LOG", "info,sub_scheduler=debug,sub_asr=debug,sub_translate=debug")

        kwargs: dict[str, Any] = {
            "cwd": str(repo_root()),
            "env": env,
            "stdin": subprocess.DEVNULL,
            "stdout": self._log_file,
            "stderr": subprocess.STDOUT,
        }
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

        self.proc = subprocess.Popen(cmd, **kwargs)
        deadline = time.monotonic() + ready_timeout_s
        last_err = "not started"
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"sub-server exited prematurely (code={self.proc.returncode}); log={self.log_path}"
                )
            try:
                status, health = http_json(f"{self.base_url}/api/v1/health", timeout=2.0)
                if status == 200 and isinstance(health, dict) and health.get("status") == "ok":
                    if not self.warmup or health.get("warmed_up") is True:
                        return health
            except Exception as exc:
                last_err = str(exc)
            time.sleep(0.35)
        raise TimeoutError(f"sub-server did not become ready within {ready_timeout_s}s: {last_err}")

    def stop(self) -> dict[str, Any]:
        if self.proc is None:
            return {"already_stopped": True}
        pid = self.proc.pid
        try:
            if self.proc.poll() is None:
                if os.name == "nt":
                    # Kill process tree cleanly on Windows so llama-server/python workers never orphan
                    run_cmd(["taskkill", "/T", "/F", "/PID", str(pid)], timeout=15)
                else:
                    self.proc.terminate()
                try:
                    self.proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=5)
        finally:
            if self._log_file is not None:
                self._log_file.close()
                self._log_file = None

        # Verify port closed & zero child processes remain
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and is_port_open(self.port):
            time.sleep(0.15)
        return {
            "pid": pid,
            "exited": self.proc.poll() is not None,
            "port_closed": not is_port_open(self.port),
            "remaining_children": count_child_processes(pid),
        }

    def __enter__(self) -> "SubServerProcess":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


class MockTranslationServer:
    """In-process mock HTTP server for Tier 2 (OpenAI) & Tier 3 (Google + DeepL)."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.lock = threading.Lock()
        server_ref = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                pass

            def _send_json(self, code: int, obj: Any) -> None:
                body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlparse(self.path)
                if parsed.path == "/translate_a/single":
                    qs = urllib.parse.parse_qs(parsed.query)
                    q = qs.get("q", [""])[0]
                    with server_ref.lock:
                        server_ref.calls.append({"provider": "google_gtx", "q": q})
                    translated = f"Bản dịch máy Google: Tôi hiểu rồi ({len(q)} ký tự)."
                    self._send_json(200, [[[translated, q, None, None, 1]], None, "ja"])
                    return
                self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length).decode("utf-8", errors="replace") if length > 0 else "{}"
                try:
                    payload = json.loads(raw)
                except Exception:
                    payload = {}
                parsed = urllib.parse.urlparse(self.path)

                if parsed.path == "/v1/chat/completions":
                    messages = payload.get("messages") or []
                    user_text = "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "user")
                    m_count = re.search(r"Segments to Translate \((\d+) items\):", user_text)
                    if m_count:
                        idxs = list(range(int(m_count.group(1))))
                    else:
                        idxs = sorted({int(m.group(1)) for m in re.finditer(r'"idx"\s*:\s*(\d+)', user_text)})
                    if not idxs:
                        idxs = [0]
                    items = [
                        {
                            "idx": idx,
                            "vi": f"Tiền bối ơi, câu thoại thứ {idx + 1} từ API đã được dịch tự nhiên.",
                        }
                        for idx in idxs
                    ]
                    with server_ref.lock:
                        server_ref.calls.append({"provider": "openai_mock", "indices": idxs})
                    self._send_json(
                        200,
                        {
                            "choices": [
                                {
                                    "finish_reason": "stop",
                                    "message": {"content": json.dumps(items, ensure_ascii=False)},
                                }
                            ]
                        },
                    )
                    return

                if parsed.path == "/v2/translate":
                    texts = payload.get("text") or []
                    with server_ref.lock:
                        server_ref.calls.append({"provider": "deepl_mock", "count": len(texts)})
                    self._send_json(
                        200,
                        {
                            "translations": [
                                {"text": f"Bản dịch máy DeepL: {str(t)[:40]}."}
                                for t in texts
                            ]
                        },
                    )
                    return

                self._send_json(404, {"error": "not found"})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self.httpd.server_address[1])
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def __enter__(self) -> "MockTranslationServer":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


class MediaStaticHttpServer:
    """Serves test_artifacts/ with HTTP Range support, CORS, and extension test HTML pages."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir.resolve()
        server_ref = self

        ext_video_html = (
            "<!DOCTYPE html><html><head><meta charset='utf-8'>"
            "<link rel='icon' href='data:,'><title>Ext Video Test</title></head>"
            "<body style='margin:0;background:#111;color:#fff;font-family:sans-serif;'>"
            "<div id='wrap' style='position:relative;width:640px;height:360px;margin:24px auto;'>"
            "<video id='testVideo' src='/sample_ja_en.mp4' controls muted playsinline "
            "style='width:640px;height:360px;display:block;background:#000;'></video>"
            "</div></body></html>"
        ).encode("utf-8")

        ext_hls_html = (
            "<!DOCTYPE html><html><head><meta charset='utf-8'>"
            "<link rel='icon' href='data:,'><title>Ext HLS Test</title></head>"
            "<body style='margin:0;background:#111;color:#fff;font-family:sans-serif;'>"
            "<div id='wrap' style='position:relative;width:640px;height:360px;margin:24px auto;'>"
            "<video id='hlsVideo' src='/sample_silence_16s.mp4' controls muted playsinline "
            "style='width:640px;height:360px;display:block;background:#000;'></video>"
            "</div>"
            "<div style='text-align:center;'>"
            "<button id='loadHlsBtn' type='button'>Load HLS Stream</button>"
            "</div>"
            "<script>"
            "document.getElementById('loadHlsBtn').addEventListener('click', () => {"
            "  fetch('/hls/master.m3u8').then(r => r.text()).catch(() => {});"
            "});"
            "</script>"
            "</body></html>"
        ).encode("utf-8")

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                pass

            def _send_cors(self) -> None:
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "*")

            def do_OPTIONS(self) -> None:  # noqa: N802
                self.send_response(204)
                self._send_cors()
                self.end_headers()

            def do_GET(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlparse(self.path)
                req_path = urllib.parse.unquote(parsed.path)

                if req_path == "/ext_video_test.html":
                    self.send_response(200)
                    self._send_cors()
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(ext_video_html)))
                    self.end_headers()
                    self.wfile.write(ext_video_html)
                    return

                if req_path == "/ext_hls_test.html":
                    self.send_response(200)
                    self._send_cors()
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(ext_hls_html)))
                    self.end_headers()
                    self.wfile.write(ext_hls_html)
                    return

                rel = req_path.lstrip("/")
                target = (server_ref.root_dir / rel).resolve()
                if not target.is_relative_to(server_ref.root_dir) or not target.is_file():
                    self.send_response(404)
                    self._send_cors()
                    self.end_headers()
                    return

                ctype, _ = mimetypes.guess_type(str(target))
                if target.suffix == ".m3u8":
                    ctype = "application/vnd.apple.mpegurl"
                elif target.suffix == ".ts":
                    ctype = "video/mp2t"
                elif target.suffix == ".mp4":
                    ctype = "video/mp4"
                ctype = ctype or "application/octet-stream"

                size = target.stat().st_size
                range_hdr = self.headers.get("Range")
                if range_hdr and range_hdr.startswith("bytes="):
                    spec = range_hdr[6:].split(",")[0].strip()
                    parts = spec.split("-", 1)
                    try:
                        start = int(parts[0]) if parts[0] else 0
                        end = int(parts[1]) if parts[1] else size - 1
                        end = min(end, size - 1)
                        if start < 0 or start > end or start >= size:
                            self.send_response(416)
                            self._send_cors()
                            self.send_header("Content-Range", f"bytes */{size}")
                            self.end_headers()
                            return
                    except ValueError:
                        start, end = 0, size - 1

                    length = end - start + 1
                    self.send_response(206)
                    self._send_cors()
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                    self.send_header("Content-Length", str(length))
                    self.end_headers()
                    try:
                        with open(target, "rb") as f:
                            f.seek(start)
                            remaining = length
                            while remaining > 0:
                                chunk = f.read(min(65536, remaining))
                                if not chunk:
                                    break
                                self.wfile.write(chunk)
                                remaining -= len(chunk)
                    except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
                        pass
                    return

                self.send_response(200)
                self._send_cors()
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(size))
                self.end_headers()
                try:
                    with open(target, "rb") as f:
                        shutil.copyfileobj(f, self.wfile, length=65536)
                except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
                    pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self.httpd.server_address[1])
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def __enter__(self) -> "MediaStaticHttpServer":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


def check_1_hardware_detection(exe_path: Path, run_dir: Path) -> dict[str, Any]:
    print("[E2E] Check 1: Hardware Detection (CUDA auto + forced CPU fallback)...")
    gpu_expected = has_nvidia_gpu()

    # 1a. CUDA / auto warmed up
    srv_auto = SubServerProcess(exe_path, run_dir / "c1_auto", device="auto", warmup=True)
    with srv_auto:
        health_auto = srv_auto.start(ready_timeout_s=90.0)
        assert health_auto.get("status") == "ok", f"unexpected health: {health_auto}"
        assert health_auto.get("warmed_up") is True, f"expected warmed_up=True: {health_auto}"
        if gpu_expected:
            assert health_auto.get("active_device") == "cuda", f"expected cuda on GPU host: {health_auto}"
        engines = health_auto.get("engines") or {}
        assert engines.get("vad", {}).get("ready") is True, f"VAD not ready: {engines}"
        assert engines.get("asr", {}).get("ready") is True, f"ASR not ready: {engines}"
        assert engines.get("gguf", {}).get("ready") is True, f"GGUF not ready: {engines}"
    shutdown_auto = srv_auto.stop()
    assert shutdown_auto["exited"] and shutdown_auto["port_closed"], f"auto server did not exit cleanly: {shutdown_auto}"
    assert shutdown_auto["remaining_children"] == 0, f"orphan children left: {shutdown_auto}"

    # 1b. Forced CPU fallback
    srv_cpu = SubServerProcess(exe_path, run_dir / "c1_cpu", device="cpu", warmup=False)
    with srv_cpu:
        health_cpu = srv_cpu.start(ready_timeout_s=30.0)
        assert health_cpu.get("status") == "ok", f"unexpected CPU health: {health_cpu}"
        assert health_cpu.get("active_device") == "cpu", f"expected active_device='cpu': {health_cpu}"
        assert health_cpu.get("device_preference") == "cpu", f"expected device_preference='cpu': {health_cpu}"
    shutdown_cpu = srv_cpu.stop()
    assert shutdown_cpu["exited"] and shutdown_cpu["port_closed"], f"cpu server did not exit cleanly: {shutdown_cpu}"
    assert shutdown_cpu["remaining_children"] == 0, f"orphan children left: {shutdown_cpu}"

    print("[E2E] Check 1 PASSED.")
    return {
        "passed": True,
        "gpu_expected": gpu_expected,
        "cuda_auto": {"health": health_auto, "shutdown": shutdown_auto},
        "cpu_fallback": {"health": health_cpu, "shutdown": shutdown_cpu},
    }


def check_2_asr_and_three_tiers(
    srv: SubServerProcess,
    mock_api: MockTranslationServer,
    media_manifest: dict[str, Any],
) -> dict[str, Any]:
    print("[E2E] Check 2: Real ASR + Local GGUF + Silence Anti-Hallucination + Tier 2/3 Mocked APIs...")
    base = srv.base_url

    # Seed glossary with 先輩 -> tiền bối / anh
    g_status, g_body = http_json(
        f"{base}/api/v1/glossary/e2e_glossary",
        method="PUT",
        payload={
            "id": "e2e_glossary",
            "entries": [
                {
                    "speaker": "後輩",
                    "source_term": "先輩",
                    "target_pronoun_or_term": "tiền bối / anh",
                    "relationship_note": "junior->senior male, warm polite",
                }
            ],
        },
    )
    assert g_status == 200, f"glossary PUT failed: {g_status} {g_body}"

    # Register sample_ja_en.mp4
    st, reg_ja_en = http_json(
        f"{base}/api/v1/media/register",
        method="POST",
        payload={"source_type": "local_path", "path_or_url": media_manifest["sample_ja_en_mp4"]},
    )
    assert st == 200, f"register sample_ja_en failed: {st} {reg_ja_en}"
    mid_ja_en = reg_ja_en["media_id"]

    # 2a. Tier 1 LocalGguf (ja)
    print("[E2E]   2a: Tier 1 LocalGguf (ja)...", flush=True)
    st, sync_t1_ja = http_json(
        f"{base}/api/v1/subtitles/sync",
        method="POST",
        payload={
            "media_id": mid_ja_en,
            "position_ms": 0,
            "language": "ja",
            "tier": "local_gguf",
            "glossary_id": "e2e_glossary",
        },
        timeout=60.0,
    )
    assert st == 200, f"Tier 1 sync failed: {st} {sync_t1_ja}"
    cues_t1 = sync_t1_ja.get("cues") or []
    assert len(cues_t1) >= 1, f"expected >= 1 cues for sample_ja_en, got {sync_t1_ja}"
    for c in cues_t1:
        assert c.get("translated_text", "").strip(), f"empty translated_text: {c}"
        assert c.get("is_partial") is False, f"expected full-sentence cue (is_partial=False): {c}"
        assert not has_repetition_loop(c.get("source_text", "")), f"ASR repetition loop: {c}"
        assert not has_repetition_loop(c.get("translated_text", "")), f"Translation repetition loop: {c}"
    w1 = sync_t1_ja["tier_warning"]
    assert w1["code"] == "LOCAL_GGUF_PRIVATE_UNCENSORED" and w1["blocks_selection"] is False, w1

    # 2c. Pure silence anti-hallucination
    print("[E2E]   2c: Pure silence anti-hallucination...", flush=True)
    st, reg_sil = http_json(
        f"{base}/api/v1/media/register",
        method="POST",
        payload={"source_type": "local_path", "path_or_url": media_manifest["sample_silence_mp4"]},
    )
    assert st == 200, f"register sample_silence failed: {st} {reg_sil}"
    st, sync_sil = http_json(
        f"{base}/api/v1/subtitles/sync",
        method="POST",
        payload={
            "media_id": reg_sil["media_id"],
            "position_ms": 0,
            "language": "ja",
            "tier": "local_gguf",
            "glossary_id": "e2e_glossary",
        },
        timeout=30.0,
    )
    assert st == 200, f"silence sync failed: {st} {sync_sil}"
    assert len(sync_sil.get("cues") or []) == 0, f"silence must produce 0 cues, got {sync_sil}"

    # 2d. Tier 2 UserLlmApi (OpenAI-compatible mock)
    print("[E2E]   2d: Tier 2 UserLlmApi mock...", flush=True)
    st, sync_t2 = http_json(
        f"{base}/api/v1/subtitles/sync",
        method="POST",
        payload={
            "media_id": mid_ja_en,
            "position_ms": 0,
            "language": "ja",
            "tier": "user_llm_api",
            "glossary_id": "e2e_glossary",
            "tier_config": {
                "tier": "user_llm_api",
                "provider": "open_ai",
                "model": "mock-gpt-4o-mini",
                "api_key": "sk-mock-e2e",
                "base_url": mock_api.base_url,
            },
        },
        timeout=30.0,
    )
    assert st == 200, f"Tier 2 sync failed: {st} {sync_t2}"
    assert len(sync_t2.get("cues") or []) >= 1, f"Tier 2 produced no cues: {sync_t2}"
    w2 = sync_t2["tier_warning"]
    assert w2["code"] == "USER_LLM_API_CENSORSHIP_RATE_PRIVACY" and w2["blocks_selection"] is False, w2
    assert "privacy" in w2["message_en"].lower() and "rate limit" in w2["message_en"].lower(), w2
    assert "safety" in w2["message_en"].lower() or "censorship" in w2["message_en"].lower(), w2

    # 2e. Tier 3 TraditionalMt (Google keyless mock - NOT blocked!)
    print("[E2E]   2e: Tier 3 TraditionalMt Google mock...", flush=True)
    st, sync_t3_google = http_json(
        f"{base}/api/v1/subtitles/sync",
        method="POST",
        payload={
            "media_id": mid_ja_en,
            "position_ms": 0,
            "language": "ja",
            "tier": "traditional_mt",
            "glossary_id": "e2e_glossary",
            "tier_config": {
                "tier": "traditional_mt",
                "provider": "google",
                "api_key": None,
                "base_url": mock_api.base_url,
            },
        },
        timeout=30.0,
    )
    assert st == 200, f"Tier 3 Google sync failed: {st} {sync_t3_google}"
    assert len(sync_t3_google.get("cues") or []) >= 1, f"Tier 3 Google produced no cues: {sync_t3_google}"
    w3 = sync_t3_google["tier_warning"]
    assert w3["code"] == "TRADITIONAL_MT_LITERAL_SOULLESS" and w3["blocks_selection"] is False, w3
    assert "word-by-word" in w3["message_en"].lower() and "not blocked" in w3["message_en"].lower(), w3

    # 2f. Tier 3 TraditionalMt (DeepL mock - NOT blocked!)
    print("[E2E]   2f: Tier 3 TraditionalMt DeepL mock...", flush=True)
    st, sync_t3_deepl = http_json(
        f"{base}/api/v1/subtitles/sync",
        method="POST",
        payload={
            "media_id": mid_ja_en,
            "position_ms": 0,
            "language": "ja",
            "tier": "traditional_mt",
            "glossary_id": "e2e_glossary",
            "tier_config": {
                "tier": "traditional_mt",
                "provider": "deepl",
                "api_key": "deepl-mock:fx",
                "base_url": mock_api.base_url,
            },
        },
        timeout=30.0,
    )
    assert st == 200, f"Tier 3 DeepL sync failed: {st} {sync_t3_deepl}"
    assert len(sync_t3_deepl.get("cues") or []) >= 1, f"Tier 3 DeepL produced no cues: {sync_t3_deepl}"

    print("[E2E] Check 2 PASSED.")
    return {
        "passed": True,
        "local_gguf_ja": {"cue_count": len(cues_t1), "cues": cues_t1, "warning_code": w1["code"]},
        "silence_anti_hallucination": {"cue_count": 0},
        "tier2_user_llm_api": {"cue_count": len(sync_t2["cues"]), "warning_code": w2["code"]},
        "tier3_traditional_mt_google": {"cue_count": len(sync_t3_google["cues"]), "warning_code": w3["code"]},
        "tier3_traditional_mt_deepl": {"cue_count": len(sync_t3_deepl["cues"]), "warning_code": sync_t3_deepl["tier_warning"]["code"]},
    }


def check_2b_multilang_auto(
    exe_path: Path,
    run_dir: Path,
    media_manifest: dict[str, Any],
) -> dict[str, Any]:
    print("[E2E] Check 2b: Multi-language auto-detect (faster-whisper-large-v3-turbo + LocalGguf)...", flush=True)
    srv_multi = SubServerProcess(exe_path, run_dir / "c2b_multi", device="auto", warmup=False)
    with srv_multi:
        srv_multi.start(ready_timeout_s=30.0)
        base = srv_multi.base_url
        st, reg_ja_en = http_json(
            f"{base}/api/v1/media/register",
            method="POST",
            payload={"source_type": "local_path", "path_or_url": media_manifest["sample_ja_en_mp4"]},
        )
        assert st == 200, f"register sample_ja_en failed: {st} {reg_ja_en}"
        st, sync_t1_auto = http_json(
            f"{base}/api/v1/subtitles/sync",
            method="POST",
            payload={
                "media_id": reg_ja_en["media_id"],
                "position_ms": 0,
                "language": "auto",
                "tier": "local_gguf",
                "glossary_id": None,
            },
            timeout=90.0,
        )
        assert st == 200, f"Tier 1 auto sync failed: {st} {sync_t1_auto}"
        cues = sync_t1_auto.get("cues") or []
        assert len(cues) >= 2, f"expected >= 2 cues on language=auto: {sync_t1_auto}"
        for c in cues:
            assert c.get("is_partial") is False, f"expected full-sentence cue (is_partial=False): {c}"
            assert c.get("translated_text", "").strip(), f"empty translated_text in auto cue: {c}"
        detected_langs = {c.get("source_lang") for c in cues}
        assert {"ja", "en"}.issubset(detected_langs), (
            f"expected both 'ja' and 'en' in auto-detected cues, got {detected_langs}: {cues}"
        )
    srv_multi.stop()
    print("[E2E] Check 2b PASSED.", flush=True)
    return {
        "passed": True,
        "cue_count": len(cues),
        "detected_languages": sorted(x for x in detected_langs if x),
        "cues": cues,
    }


def run_lookahead_sequence(
    base_url: str,
    media_id: str,
    label: str,
    glossary_id: str,
    tier_a_budget_s: float = 5.0,
    lookahead_poll_timeout_s: float = 75.0,
) -> dict[str, Any]:
    # 1. Seek to T = 10_000ms and time Tier A response
    t0 = time.perf_counter()
    st, sync_res = http_json(
        f"{base_url}/api/v1/subtitles/sync",
        method="POST",
        payload={
            "media_id": media_id,
            "position_ms": 10_000,
            "language": "ja",
            "tier": "local_gguf",
            "glossary_id": glossary_id,
        },
        timeout=30.0,
    )
    tier_a_elapsed_s = round(time.perf_counter() - t0, 3)
    assert st == 200, f"{label} T=10s sync failed: {st} {sync_res}"
    cues_a = sync_res.get("cues") or []
    assert len(cues_a) >= 1, f"{label} expected >= 1 Tier A cues in [10s, 30s], got {sync_res}"
    assert all(c.get("is_partial") is False and c.get("translated_text", "").strip() for c in cues_a), cues_a
    assert tier_a_elapsed_s <= tier_a_budget_s, (
        f"{label} Tier A exceeded {tier_a_budget_s}s budget: took {tier_a_elapsed_s}s"
    )

    # 2. Poll /api/v1/subtitles/query until coverage spans 10_000ms through >= 190_000ms (T+180s)
    poll_deadline = time.monotonic() + lookahead_poll_timeout_s
    final_query = None
    while time.monotonic() < poll_deadline:
        q_st, q_body = http_json(
            f"{base_url}/api/v1/subtitles/query?media_id={urllib.parse.quote(media_id)}&language=ja&tier=local_gguf",
            timeout=10.0,
        )
        assert q_st == 200, f"{label} query failed: {q_st} {q_body}"
        final_query = q_body
        if coverage_spans_through(q_body.get("coverage") or [], 10_000, 190_000):
            break
        time.sleep(0.8)

    assert final_query is not None and coverage_spans_through(
        final_query.get("coverage") or [], 10_000, 190_000
    ), f"{label} lookahead did not reach >= 190_000ms within {lookahead_poll_timeout_s}s: {final_query}"

    # 3. Re-seek to T = 60_000ms (inside cached [10_000, 190_000]) -> must hit SQLite cache for Tier A immediately
    t_re0 = time.perf_counter()
    st_re, res_re = http_json(
        f"{base_url}/api/v1/subtitles/sync",
        method="POST",
        payload={
            "media_id": media_id,
            "position_ms": 60_000,
            "language": "ja",
            "tier": "local_gguf",
            "glossary_id": glossary_id,
        },
        timeout=15.0,
    )
    reseek_elapsed_s = round(time.perf_counter() - t_re0, 3)
    assert st_re == 200, f"{label} re-seek T=60_000 failed: {st_re} {res_re}"
    assert res_re.get("cache_hit") is True, f"{label} expected cache_hit=True at T=60_000: {res_re}"
    assert len(res_re.get("cues") or []) >= 1, f"{label} expected cached cues at T=60_000: {res_re}"
    assert reseek_elapsed_s < 1.0, f"{label} cached T=60_000 took too long: {reseek_elapsed_s}s"

    # 4. Re-seek to T = 10_000ms (entire [10_000, 190_000] window already cached) -> cache_hit == True AND scheduled_jobs == 0
    t_re10_0 = time.perf_counter()
    st_re10, res_re10 = http_json(
        f"{base_url}/api/v1/subtitles/sync",
        method="POST",
        payload={
            "media_id": media_id,
            "position_ms": 10_000,
            "language": "ja",
            "tier": "local_gguf",
            "glossary_id": glossary_id,
        },
        timeout=15.0,
    )
    reseek10_elapsed_s = round(time.perf_counter() - t_re10_0, 3)
    assert st_re10 == 200, f"{label} re-seek T=10_000 failed: {st_re10} {res_re10}"
    assert res_re10.get("cache_hit") is True, f"{label} expected cache_hit=True at T=10_000: {res_re10}"
    assert res_re10.get("scheduled_jobs") == 0, f"{label} expected scheduled_jobs=0 at T=10_000: {res_re10}"
    assert len(res_re10.get("cues") or []) >= 1, f"{label} expected cached cues at T=10_000: {res_re10}"

    return {
        "media_id": media_id,
        "tier_a_elapsed_s": tier_a_elapsed_s,
        "tier_a_cues": len(cues_a),
        "coverage": final_query.get("coverage"),
        "total_cached_cues": len(final_query.get("cues") or []),
        "reseek_t60s_elapsed_s": reseek_elapsed_s,
        "reseek_t60s_cache_hit": res_re.get("cache_hit"),
        "reseek_t60s_scheduled_jobs": res_re.get("scheduled_jobs"),
        "reseek_t60s_cues": len(res_re.get("cues") or []),
        "reseek_t10s_elapsed_s": reseek10_elapsed_s,
        "reseek_t10s_cache_hit": res_re10.get("cache_hit"),
        "reseek_t10s_scheduled_jobs": res_re10.get("scheduled_jobs"),
        "reseek_t10s_cues": len(res_re10.get("cues") or []),
    }


def check_3_lookahead_and_hls_timing(
    srv: SubServerProcess,
    media_http: MediaStaticHttpServer,
    media_manifest: dict[str, Any],
) -> dict[str, Any]:
    print("[E2E] Check 3: >= 4m Video & HLS .m3u8 Lookahead Timing (<=5s Tier A, >=190s Tier B, Cache Hit)...")
    base = srv.base_url

    # 3a. HLS master.m3u8
    hls_url = f"{media_http.base_url}/hls/master.m3u8"
    st, reg_hls = http_json(
        f"{base}/api/v1/media/register",
        method="POST",
        payload={"source_type": "hls_url", "path_or_url": hls_url, "title": "Synthetic 4m12s HLS"},
        timeout=20.0,
    )
    assert st == 200, f"HLS register failed: {st} {reg_hls}"
    assert reg_hls.get("is_hls") is True, reg_hls
    assert (reg_hls.get("duration_ms") or 0) >= 250_000, f"HLS duration < 250s: {reg_hls}"
    hls_res = run_lookahead_sequence(base, reg_hls["media_id"], "HLS .m3u8", "e2e_glossary")

    # 3b. Local 4m12s MP4
    st, reg_mp4 = http_json(
        f"{base}/api/v1/media/register",
        method="POST",
        payload={
            "source_type": "local_path",
            "path_or_url": media_manifest["sample_4m10s_mp4"],
            "title": "Synthetic 4m12s MP4",
        },
        timeout=20.0,
    )
    assert st == 200, f"4m10s MP4 register failed: {st} {reg_mp4}"
    assert (reg_mp4.get("duration_ms") or 0) >= 250_000, f"MP4 duration < 250s: {reg_mp4}"
    mp4_res = run_lookahead_sequence(base, reg_mp4["media_id"], "Local 4m12s MP4", "e2e_glossary")

    print(
        f"[E2E] Check 3 PASSED (HLS Tier A={hls_res['tier_a_elapsed_s']}s, "
        f"MP4 Tier A={mp4_res['tier_a_elapsed_s']}s)."
    )
    return {"passed": True, "hls_m3u8": hls_res, "local_mp4_4m10s": mp4_res}


def check_4_playwright_browser_e2e(
    srv: SubServerProcess,
    mock_api: MockTranslationServer,
    media_http: MediaStaticHttpServer,
    media_manifest: dict[str, Any],
    run_dir: Path,
) -> dict[str, Any]:
    print("[E2E] Check 4: Playwright Browser E2E (Local Drag-and-Drop Web UI + Chromium MV3 Extension)...")
    from playwright.sync_api import sync_playwright

    base = srv.base_url
    # Ensure "default" glossary exists so Web UI / Extension initial GET /api/v1/glossary/default returns 200
    g_st, g_body = http_json(
        f"{base}/api/v1/glossary/default",
        method="PUT",
        payload={
            "id": "default",
            "entries": [
                {
                    "speaker": "後輩",
                    "source_term": "先輩",
                    "target_pronoun_or_term": "tiền bối / anh",
                    "relationship_note": "junior->senior male, warm polite",
                }
            ],
        },
    )
    assert g_st == 200, f"failed seeding default glossary: {g_st} {g_body}"

    web_ui_report: dict[str, Any] = {}
    ext_report: dict[str, Any] = {}

    with sync_playwright() as p:
        # -----------------------------------------------------------------
        # 4a. Local Drag-and-Drop Web UI
        # -----------------------------------------------------------------
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_page(viewport={"width": 1400, "height": 900})
            web_console_errors: list[str] = []
            web_page_errors: list[str] = []
            page.on(
                "console",
                lambda msg: web_console_errors.append(msg.text) if msg.type == "error" else None,
            )
            page.on("pageerror", lambda err: web_page_errors.append(str(err)))

            print("[E2E]   4a.1: Open Web UI & verify device/tiers...", flush=True)
            page.goto(base, wait_until="networkidle")
            page.wait_for_function(
                "() => document.getElementById('serverStatusBadge')?.textContent?.includes('Ready')",
                timeout=15_000,
            )
            device_badge_text = page.locator("#deviceBadge").inner_text().strip()

            # Verify all 3 tier buttons & canonical warnings BEFORE upload (and pre-fill Tier 2/3 mock configs)
            page.click('[data-testid="tier-btn-user_llm_api"]')
            assert page.locator('[data-testid="tier-warning-code"]').inner_text().strip() == "USER_LLM_API_CENSORSHIP_RATE_PRIVACY"
            page.fill("#llmModelInput", "mock-gpt-web")
            page.fill("#llmApiKeyInput", "sk-web-mock")
            page.fill("#llmBaseUrlInput", mock_api.base_url)
            page.click("#applyTierConfigBtn")

            t3_btn = page.locator('[data-testid="tier-btn-traditional_mt"]')
            assert t3_btn.is_enabled(), "Tier 3 button must never be disabled/blocked"
            t3_btn.click()
            assert page.locator('[data-testid="tier-warning-code"]').inner_text().strip() == "TRADITIONAL_MT_LITERAL_SOULLESS"
            page.select_option("#mtProviderSelect", "google")
            page.fill("#mtBaseUrlInput", mock_api.base_url)
            page.click("#applyTierConfigBtn")

            page.click('[data-testid="tier-btn-local_gguf"]')
            assert page.locator('[data-testid="tier-warning-code"]').inner_text().strip() == "LOCAL_GGUF_PRIVATE_UNCENSORED"

            # Upload sample_ja_en.mp4 via file input (triggers multipart upload + sync)
            print("[E2E]   4a.2: Upload sample_ja_en.mp4 & verify playback/seek overlay...", flush=True)
            page.set_input_files("#fileInput", media_manifest["sample_ja_en_mp4"])
            page.wait_for_selector("#playerShell:not(.is-hidden)", timeout=20_000)
            page.wait_for_function(
                "() => document.querySelectorAll('#cueList .cue-item').length >= 1",
                timeout=30_000,
            )

            # Seek and play briefly to confirm synchronized live overlay subtitle text
            page.evaluate(
                """() => {
                    const v = document.getElementById('videoPlayer');
                    v.muted = true;
                    v.currentTime = 2.0;
                    return v.play().catch(() => {});
                }"""
            )
            page.wait_for_function(
                """() => {
                    const el = document.getElementById('subtitlePrimary');
                    const ov = document.getElementById('subtitleOverlay');
                    return el && el.textContent.trim().length > 0 && ov && !ov.classList.contains('is-empty');
                }""",
                timeout=15_000,
            )
            page.evaluate(
                """() => {
                    const v = document.getElementById('videoPlayer');
                    v.pause();
                    v.currentTime = 2.0;
                }"""
            )
            page.wait_for_function(
                "() => (document.getElementById('subtitlePrimary')?.textContent || '').trim().length > 0",
                timeout=10_000,
            )
            sub_t2 = page.locator("#subtitlePrimary").inner_text().strip()

            # Seek to second cue (~7.5s) and verify live overlay updates
            print("[E2E]   4a.3: Seek to 7.5s & verify overlay update...", flush=True)
            page.evaluate(
                """() => {
                    const v = document.getElementById('videoPlayer');
                    v.pause();
                    v.currentTime = 7.5;
                }"""
            )
            page.wait_for_function(
                """(prevText) => {
                    const el = document.getElementById('subtitlePrimary');
                    return el && el.textContent.trim().length > 0 && el.textContent.trim() !== prevText;
                }""",
                arg=sub_t2,
                timeout=15_000,
            )
            sub_t7 = page.locator("#subtitlePrimary").inner_text().strip()

            # Verify lookahead buffer indicator
            buffer_summary = page.locator("#bufferSummary").inner_text().strip()
            buffer_segments = page.locator("#bufferTrack .buffer-coverage-segment").count()
            assert buffer_segments >= 1, f"expected buffer coverage segments, got {buffer_segments}"

            # Switch live across all 3 tiers while video is loaded (zero 400s!)
            print("[E2E]   4a.4: Live tier switching (Tier 2 -> Tier 3 -> Tier 1)...", flush=True)
            page.click('[data-testid="tier-btn-user_llm_api"]')
            assert page.locator('[data-testid="tier-warning-code"]').inner_text().strip() == "USER_LLM_API_CENSORSHIP_RATE_PRIVACY"
            page.wait_for_function(
                "() => (document.getElementById('subtitlePrimary')?.textContent || '').includes('API')",
                timeout=20_000,
            )
            sub_tier2 = page.locator("#subtitlePrimary").inner_text().strip()

            assert t3_btn.is_enabled(), "Tier 3 button must never be disabled/blocked"
            t3_btn.click()
            assert page.locator('[data-testid="tier-warning-code"]').inner_text().strip() == "TRADITIONAL_MT_LITERAL_SOULLESS"
            page.wait_for_function(
                "() => (document.getElementById('subtitlePrimary')?.textContent || '').includes('Google')",
                timeout=20_000,
            )
            sub_tier3 = page.locator("#subtitlePrimary").inner_text().strip()

            # Back to Tier 1: Local GGUF
            page.click('[data-testid="tier-btn-local_gguf"]')
            assert page.locator('[data-testid="tier-warning-code"]').inner_text().strip() == "LOCAL_GGUF_PRIVATE_UNCENSORED"
            page.wait_for_function(
                "() => document.querySelectorAll('#cueList .cue-item').length >= 1",
                timeout=15_000,
            )

            # Test Glossary tab add + save
            print("[E2E]   4a.5: Glossary save...", flush=True)
            page.click('[data-tab-target="glossary"]')
            page.fill("#glossarySpeakerInput", "Yuki")
            page.fill("#glossarySourceInput", "先生")
            page.fill("#glossaryTargetInput", "thầy / cô")
            page.fill("#glossaryNoteInput", "student->teacher")
            page.click("#glossaryAddBtn")
            page.wait_for_function(
                "() => (document.getElementById('glossaryStatus')?.textContent || '').includes('Saved')",
                timeout=10_000,
            )

            assert len(web_console_errors) == 0, f"Web UI console errors: {web_console_errors}"
            assert len(web_page_errors) == 0, f"Web UI page errors: {web_page_errors}"

            web_ui_report = {
                "passed": True,
                "device_badge": device_badge_text,
                "subtitle_at_2s": sub_t2,
                "subtitle_at_7_5s": sub_t7,
                "subtitle_tier2": sub_tier2,
                "subtitle_tier3": sub_tier3,
                "buffer_summary": buffer_summary,
                "buffer_segments": buffer_segments,
                "console_errors": web_console_errors,
                "page_errors": web_page_errors,
            }
        finally:
            browser.close()

        # -----------------------------------------------------------------
        # 4b. Chromium MV3 Extension
        # -----------------------------------------------------------------
        ext_dir = str(repo_root() / "extension")
        profile_dir = run_dir / "pw_ext_profile"
        if profile_dir.exists():
            shutil.rmtree(profile_dir, ignore_errors=True)
        profile_dir.mkdir(parents=True, exist_ok=True)

        ctx = p.chromium.launch_persistent_context(
            user_data_dir=str(profile_dir),
            channel="chromium",
            headless=True,
            args=[
                f"--disable-extensions-except={ext_dir}",
                f"--load-extension={ext_dir}",
                "--no-sandbox",
            ],
        )
        ext_console_errors: list[str] = []
        ext_page_errors: list[str] = []

        def attach_error_listeners(pg: Any) -> None:
            pg.on(
                "console",
                lambda msg: ext_console_errors.append(f"[{pg.url}] {msg.text}")
                if msg.type == "error"
                else None,
            )
            pg.on("pageerror", lambda err: ext_page_errors.append(f"[{pg.url}] {err}"))

        try:
            workers = ctx.service_workers
            if not workers:
                workers = [ctx.wait_for_event("serviceworker", timeout=10_000)]
            sw_url = workers[0].url
            ext_id = sw_url.split("/")[2]

            # 1. Configure extension serverUrl via options.html & verify all 3 canonical warnings
            print("[E2E]   4b.1: MV3 options.html...", flush=True)
            opt_page = ctx.new_page()
            attach_error_listeners(opt_page)
            opt_page.goto(f"chrome-extension://{ext_id}/options.html", wait_until="networkidle")
            opt_page.fill("#opt-server-url", base)
            opt_page.click("#btn-save-options")
            opt_page.wait_for_function(
                "() => (document.getElementById('opt-health-badge')?.textContent || '').includes('Online')",
                timeout=10_000,
            )
            opt_device = opt_page.locator("#opt-device-badge").inner_text().strip()
            assert "LOCAL_GGUF_PRIVATE_UNCENSORED" in opt_page.locator("#warn-local_gguf").inner_text()
            assert "USER_LLM_API_CENSORSHIP_RATE_PRIVACY" in opt_page.locator("#warn-user_llm_api").inner_text()
            assert "TRADITIONAL_MT_LITERAL_SOULLESS" in opt_page.locator("#warn-traditional_mt").inner_text()

            # 2. Verify popup.html health, device badge, tier switching, and warning banners
            print("[E2E]   4b.2: MV3 popup.html...", flush=True)
            pop_page = ctx.new_page()
            attach_error_listeners(pop_page)
            pop_page.goto(f"chrome-extension://{ext_id}/popup.html", wait_until="networkidle")
            pop_page.wait_for_function(
                "() => (document.getElementById('health-badge')?.textContent || '').includes('Online')",
                timeout=10_000,
            )
            pop_device = pop_page.locator("#device-badge").inner_text().strip()
            pop_page.click("#tier-user_llm_api")
            assert pop_page.locator("#tier-warning-code").inner_text().strip() == "USER_LLM_API_CENSORSHIP_RATE_PRIVACY"
            assert pop_page.locator("#tier-traditional_mt").is_enabled()
            pop_page.click("#tier-traditional_mt")
            assert pop_page.locator("#tier-warning-code").inner_text().strip() == "TRADITIONAL_MT_LITERAL_SOULLESS"
            pop_page.click("#tier-local_gguf")
            assert pop_page.locator("#tier-warning-code").inner_text().strip() == "LOCAL_GGUF_PRIVATE_UNCENSORED"
            pop_page.close()

            # 3. HTML5 <video> test page: Shadow DOM overlay + live playback/seek sync
            print("[E2E]   4b.3: MV3 HTML5 <video> overlay...", flush=True)
            vid_page = ctx.new_page()
            attach_error_listeners(vid_page)
            vid_page.goto(f"{media_http.base_url}/ext_video_test.html", wait_until="networkidle")
            vid_page.wait_for_selector('[data-sub-translator-host="true"]', timeout=15_000)
            vid_page.evaluate(
                """() => {
                    const v = document.getElementById('testVideo');
                    v.muted = true;
                    v.currentTime = 2.0;
                    return v.play().catch(() => {});
                }"""
            )
            vid_page.wait_for_function(
                """() => {
                    const host = document.querySelector('[data-sub-translator-host="true"]');
                    if (!host || !host.shadowRoot) return false;
                    const box = host.shadowRoot.getElementById('sub-translator-overlay');
                    const txt = host.shadowRoot.getElementById('sub-translator-text');
                    return box && box.classList.contains('visible') && txt && txt.textContent.trim().length > 0;
                }""",
                timeout=25_000,
            )
            # Pin back to t=2.0s paused so playback drift during cold sync never skips Cue 0
            vid_page.evaluate(
                """() => {
                    const v = document.getElementById('testVideo');
                    v.pause();
                    v.currentTime = 2.0;
                }"""
            )
            vid_page.wait_for_function(
                """() => {
                    const host = document.querySelector('[data-sub-translator-host="true"]');
                    if (!host || !host.shadowRoot) return false;
                    const txt = host.shadowRoot.getElementById('sub-translator-text');
                    return txt && txt.textContent.trim().length > 0;
                }""",
                timeout=10_000,
            )
            ext_sub_t2 = vid_page.evaluate(
                """() => document.querySelector('[data-sub-translator-host="true"]')
                    .shadowRoot.getElementById('sub-translator-text').textContent.trim()"""
            )

            # Seek to 7.5s and verify overlay updates
            print("[E2E]   4b.4: MV3 HTML5 <video> seek 7.5s...", flush=True)
            vid_page.evaluate(
                """() => {
                    const v = document.getElementById('testVideo');
                    v.pause();
                    v.currentTime = 7.5;
                }"""
            )
            vid_page.wait_for_function(
                """(prev) => {
                    const host = document.querySelector('[data-sub-translator-host="true"]');
                    if (!host || !host.shadowRoot) return false;
                    const txt = host.shadowRoot.getElementById('sub-translator-text');
                    return txt && txt.textContent.trim().length > 0 && txt.textContent.trim() !== prev;
                }""",
                arg=ext_sub_t2,
                timeout=15_000,
            )
            ext_sub_t7 = vid_page.evaluate(
                """() => document.querySelector('[data-sub-translator-host="true"]')
                    .shadowRoot.getElementById('sub-translator-text').textContent.trim()"""
            )
            vid_page.close()

            # 4. HLS .m3u8 interception test page: silent <video> initially produces 0 cues,
            #    then clicking #loadHlsBtn triggers fetch('/hls/master.m3u8') AFTER content.js
            #    is attached -> hls_hook.js -> background -> registers hls_url -> Shadow DOM overlay
            print("[E2E]   4b.5: MV3 HLS .m3u8 hook + overlay (discriminating silent baseline)...", flush=True)
            hls_page = ctx.new_page()
            attach_error_listeners(hls_page)
            hls_page.goto(f"{media_http.base_url}/ext_hls_test.html", wait_until="networkidle")
            hls_page.wait_for_selector('[data-sub-translator-host="true"]', timeout=15_000)

            # Confirm silent video baseline at t=11.5s produces NO subtitle overlay before HLS fetch
            hls_page.evaluate(
                """() => {
                    const v = document.getElementById('hlsVideo');
                    v.muted = true;
                    v.currentTime = 11.5;
                }"""
            )
            hls_page.wait_for_timeout(1200)
            baseline_visible = hls_page.evaluate(
                """() => {
                    const host = document.querySelector('[data-sub-translator-host="true"]');
                    const box = host && host.shadowRoot && host.shadowRoot.getElementById('sub-translator-overlay');
                    const txt = host && host.shadowRoot && host.shadowRoot.getElementById('sub-translator-text');
                    return Boolean(box && box.classList.contains('visible') && txt && txt.textContent.trim().length > 0);
                }"""
            )
            assert baseline_visible is False, "silent video baseline must not render subtitles before HLS hook"

            # Trigger fetch('/hls/master.m3u8') while hls_hook.js + content.js are active
            hls_page.click("#loadHlsBtn")
            hls_page.wait_for_function(
                """() => {
                    const host = document.querySelector('[data-sub-translator-host="true"]');
                    if (!host || !host.shadowRoot) return false;
                    const box = host.shadowRoot.getElementById('sub-translator-overlay');
                    const txt = host.shadowRoot.getElementById('sub-translator-text');
                    return box && box.classList.contains('visible') && txt && txt.textContent.trim().length > 0;
                }""",
                timeout=25_000,
            )
            ext_hls_sub = hls_page.evaluate(
                """() => document.querySelector('[data-sub-translator-host="true"]')
                    .shadowRoot.getElementById('sub-translator-text').textContent.trim()"""
            )

            # Verify background tab state recorded HLS source_type/isHls/primaryHlsUrl
            hls_tab_state = opt_page.evaluate(
                """async () => {
                    const tabs = await chrome.tabs.query({});
                    const target = tabs.find(t => t.url && t.url.includes('ext_hls_test.html'));
                    if (!target) return null;
                    return await chrome.runtime.sendMessage({ type: 'GET_TAB_STATE', tabId: target.id });
                }"""
            )
            assert hls_tab_state and hls_tab_state.get("ok") and hls_tab_state.get("data"), (
                f"missing GET_TAB_STATE for ext_hls_test.html: {hls_tab_state}"
            )
            ts_data = hls_tab_state["data"]
            assert ts_data.get("sourceType") == "hls_url", f"expected sourceType='hls_url': {ts_data}"
            assert ts_data.get("isHls") is True, f"expected isHls=True: {ts_data}"
            assert str(ts_data.get("primaryHlsUrl") or "").endswith("/hls/master.m3u8"), (
                f"expected primaryHlsUrl ending with /hls/master.m3u8: {ts_data}"
            )

            hls_page.close()
            opt_page.close()

            assert len(ext_console_errors) == 0, f"Extension console errors: {ext_console_errors}"
            assert len(ext_page_errors) == 0, f"Extension page errors: {ext_page_errors}"

            ext_report = {
                "passed": True,
                "extension_id": ext_id,
                "options_device_badge": opt_device,
                "popup_device_badge": pop_device,
                "html5_video_sub_2s": ext_sub_t2,
                "html5_video_sub_7_5s": ext_sub_t7,
                "hls_m3u8_baseline_silent_visible": baseline_visible,
                "hls_m3u8_tab_state": {
                    "sourceType": ts_data.get("sourceType"),
                    "isHls": ts_data.get("isHls"),
                    "primaryHlsUrl": ts_data.get("primaryHlsUrl"),
                },
                "hls_m3u8_sub_11_5s": ext_hls_sub,
                "console_errors": ext_console_errors,
                "page_errors": ext_page_errors,
            }
        finally:
            ctx.close()

    print("[E2E] Check 4 PASSED.")
    return {"passed": True, "web_ui": web_ui_report, "mv3_extension": ext_report}


def main() -> int:
    parser = argparse.ArgumentParser(description="Full End-to-End Verification Suite for sub_translator_rs.")
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=repo_root() / "test_artifacts",
        help="Directory for synthetic media and JSON report (default: test_artifacts/).",
    )
    parser.add_argument("--force-regen-media", action="store_true", help="Force regeneration of synthetic test media.")
    parser.add_argument(
        "--report-path",
        type=Path,
        default=None,
        help="Path to write JSON E2E report (default: <artifacts-dir>/e2e_report.json).",
    )
    args = parser.parse_args()

    root = repo_root()
    exe_path = root / "target" / "release" / "sub-server.exe"
    if not exe_path.is_file():
        raise FileNotFoundError(
            f"Release binary not found at {exe_path}. Run `cargo build --release` first."
        )

    artifacts_dir = args.artifacts_dir.resolve()
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    report_path = (args.report_path or (artifacts_dir / "e2e_report.json")).resolve()

    started_at = datetime.now(timezone.utc).isoformat()
    print("[E2E] Preparing synthetic test media & HLS stream...")
    media_manifest = ensure_test_media(artifacts_dir, force=args.force_regen_media)

    run_dir = artifacts_dir / "e2e_run_tmp"
    if run_dir.exists():
        shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "started_at": started_at,
        "finished_at": None,
        "overall_passed": False,
        "media_manifest": media_manifest,
        "checks": {},
    }

    try:
        try:
            report["checks"]["check_1_hardware_detection"] = check_1_hardware_detection(exe_path, run_dir)

            with MockTranslationServer() as mock_api, MediaStaticHttpServer(artifacts_dir) as media_http:
                srv = SubServerProcess(exe_path, run_dir / "c234_auto", device="auto", warmup=True)
                with srv:
                    srv.start(ready_timeout_s=90.0)
                    report["checks"]["check_2_asr_and_three_tiers"] = check_2_asr_and_three_tiers(
                        srv, mock_api, media_manifest
                    )
                    report["checks"]["check_3_lookahead_and_hls_timing"] = check_3_lookahead_and_hls_timing(
                        srv, media_http, media_manifest
                    )
                    report["checks"]["check_4_playwright_browser_e2e"] = check_4_playwright_browser_e2e(
                        srv, mock_api, media_http, media_manifest, run_dir
                    )

            report["checks"]["check_2_asr_and_three_tiers"]["local_gguf_auto"] = check_2b_multilang_auto(
                exe_path, run_dir, media_manifest
            )

            report["overall_passed"] = all(
                bool(v.get("passed")) for v in report["checks"].values()
            )
        except Exception as exc:
            report["error"] = f"{type(exc).__name__}: {exc}"
            report["finished_at"] = datetime.now(timezone.utc).isoformat()
            report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            print(json.dumps(report, indent=2, ensure_ascii=False))
            print(f"[E2E] FAILED: {exc}", file=sys.stderr)
            return 1
    finally:
        if run_dir.exists():
            shutil.rmtree(run_dir, ignore_errors=True)

    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[E2E] ALL CHECKS PASSED. Report saved to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
