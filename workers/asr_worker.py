#!/usr/bin/env python3
"""Persistent Faster-Whisper (CTranslate2) JSONL ASR worker.

Protocol (one JSON object per line on stdin, one JSON object per line on stdout):
  {"id": 1, "cmd": "ping"}
    -> {"id": 1, "ok": true, "pong": true, "cuda_device_count": 1, "default_device": "cuda"}
  {"id": 2, "cmd": "warmup", "model": "...", "device": "cuda", "compute_type": "float16"}
    -> {"id": 2, "ok": true, "model": "...", "active_device": "cuda", "compute_type": "float16", "fallback_reason": null}
  {"id": 3, "cmd": "transcribe", "model": "...", "device": "cuda", "compute_type": "float16",
   "language": "ja", "sample_rate": 16000, "pcm_f32_b64": "..."}
    -> {"id": 3, "ok": true, "language": "ja", "active_device": "cuda", "compute_type": "float16",
        "fallback_reason": null, "segments": [...]}
  {"id": 4, "cmd": "shutdown"}
    -> {"id": 4, "ok": true, "shutdown": true}

CRITICAL Windows Python 3.12 CUDA Rule:
  Calls os.add_dll_directory(<cuda_dll_dir>) and retains the returned handle BEFORE
  importing ctranslate2 / faster_whisper so cublas64_12.dll and cudart64_12.dll resolve.

All diagnostic logging goes strictly to stderr so stdout remains clean JSONL.
"""

from __future__ import annotations

import argparse
import base64
import gc
import json
import os
import sys
import traceback
from typing import Any, Dict, List, Optional, Tuple

# Keep DLL directory handles alive for the entire process lifetime on Windows.
_DLL_HANDLES: List[Any] = []


def log_err(msg: str) -> None:
    sys.stderr.write(f"[asr_worker] {msg}\n")
    sys.stderr.flush()


def _configure_stdio_utf8() -> None:
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        try:
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8")
        except Exception:
            pass


def _register_cuda_dll_dir(explicit_dir: Optional[str]) -> Optional[str]:
    candidates: List[str] = []
    if explicit_dir and explicit_dir.strip():
        candidates.append(explicit_dir.strip())
    else:
        repo_cuda = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "runtime",
            "cuda",
        )
        if os.path.isdir(repo_cuda):
            candidates.append(repo_cuda)

    registered: Optional[str] = None
    for cand in candidates:
        abs_dir = os.path.abspath(cand)
        if not os.path.isdir(abs_dir):
            log_err(f"Requested CUDA DLL dir does not exist: {abs_dir}")
            continue
        if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
            try:
                handle = os.add_dll_directory(abs_dir)
                _DLL_HANDLES.append(handle)
                registered = abs_dir
                log_err(f"Registered CUDA DLL directory via os.add_dll_directory: {abs_dir}")
            except Exception as exc:
                log_err(f"os.add_dll_directory({abs_dir}) failed: {exc}")
        current_path = os.environ.get("PATH", "")
        if abs_dir.lower() not in current_path.lower():
            os.environ["PATH"] = abs_dir + os.pathsep + current_path
        if registered is None:
            registered = abs_dir
    return registered


def _is_cuda_failure(exc: Exception) -> bool:
    msg = str(exc).lower()
    keywords = (
        "cuda",
        "cublas",
        "cudnn",
        "cudart",
        "out of memory",
        "oom",
        "alloc",
        "nvrtc",
        "driver",
        "gpu",
        "device",
        "unsupported",
        "cublas64",
        "cudart64",
        "library",
        "dll",
    )
    return any(k in msg for k in keywords)


def _normalize_language(lang: Optional[str]) -> Optional[str]:
    if not lang:
        return None
    cleaned = lang.strip().lower()
    if not cleaned or cleaned == "auto":
        return None
    aliases = {
        "jp": "ja",
        "jpn": "ja",
        "japanese": "ja",
        "english": "en",
        "vietnamese": "vi",
        "chinese": "zh",
    }
    return aliases.get(cleaned, cleaned)


def _default_compute_type(device: str) -> str:
    return "float16" if device == "cuda" else "int8"


def _write_response(payload: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
    sys.stdout.flush()


class ModelPool:
    def __init__(self, whisper_cls: Any) -> None:
        self._whisper_cls = whisper_cls
        self._cache: Dict[Tuple[str, str, str], Any] = {}

    def _evict_cuda(self, model_key: str) -> None:
        stale_keys = [k for k in self._cache if k[0] == model_key and k[1] == "cuda"]
        for k in stale_keys:
            try:
                del self._cache[k]
            except Exception:
                pass
        if stale_keys:
            gc.collect()

    def get_or_load(
        self, model_key: str, device: str, compute_type: str
    ) -> Tuple[Any, str, str, Optional[str]]:
        norm_device = "cuda" if str(device).strip().lower() == "cuda" else "cpu"
        norm_compute = (
            compute_type.strip()
            if compute_type and compute_type.strip()
            else _default_compute_type(norm_device)
        )
        cache_key = (model_key, norm_device, norm_compute)
        if cache_key in self._cache:
            return self._cache[cache_key], norm_device, norm_compute, None

        local_only = os.path.isdir(model_key)
        try:
            log_err(
                f"Loading WhisperModel model={model_key!r} device={norm_device} "
                f"compute_type={norm_compute} local_files_only={local_only}"
            )
            model = self._whisper_cls(
                model_key,
                device=norm_device,
                compute_type=norm_compute,
                local_files_only=local_only,
            )
            self._cache[cache_key] = model
            return model, norm_device, norm_compute, None
        except Exception as exc:
            if norm_device == "cuda" and _is_cuda_failure(exc):
                reason = f"CUDA model load failed ({exc}); falling back to CPU int8"
                log_err(reason)
                self._evict_cuda(model_key)
                cpu_key = (model_key, "cpu", "int8")
                if cpu_key not in self._cache:
                    cpu_model = self._whisper_cls(
                        model_key,
                        device="cpu",
                        compute_type="int8",
                        local_files_only=local_only,
                    )
                    self._cache[cpu_key] = cpu_model
                return self._cache[cpu_key], "cpu", "int8", reason
            raise

    def transcribe(
        self,
        model_key: str,
        device: str,
        compute_type: str,
        audio: Any,
        language: Optional[str],
    ) -> Dict[str, Any]:
        model, active_dev, active_ct, load_fallback = self.get_or_load(
            model_key, device, compute_type
        )
        lang_arg = _normalize_language(language)

        def _run(target_model: Any) -> Tuple[List[Dict[str, Any]], str]:
            # Hard anti-hallucination Whisper settings required by SPEC.md §5.2
            segments_iter, info = target_model.transcribe(
                audio,
                language=lang_arg,
                condition_on_previous_text=False,
                no_speech_threshold=0.6,
                compression_ratio_threshold=2.4,
                log_prob_threshold=-1.0,
                vad_filter=False,
            )
            detected_lang = getattr(info, "language", None) or lang_arg or "unknown"
            out_segments: List[Dict[str, Any]] = []
            for seg in segments_iter:
                start_ms = max(0, int(round(float(seg.start) * 1000.0)))
                end_ms = max(start_ms, int(round(float(seg.end) * 1000.0)))
                out_segments.append(
                    {
                        "start_ms": start_ms,
                        "end_ms": end_ms,
                        "language": detected_lang,
                        "text": str(seg.text or "").strip(),
                        "avg_logprob": float(seg.avg_logprob)
                        if seg.avg_logprob is not None
                        else None,
                        "no_speech_prob": float(seg.no_speech_prob)
                        if seg.no_speech_prob is not None
                        else None,
                        "compression_ratio": float(seg.compression_ratio)
                        if seg.compression_ratio is not None
                        else None,
                    }
                )
            return out_segments, detected_lang

        try:
            segments, detected_lang = _run(model)
            return {
                "segments": segments,
                "language": detected_lang,
                "active_device": active_dev,
                "compute_type": active_ct,
                "fallback_reason": load_fallback,
            }
        except Exception as exc:
            if active_dev == "cuda" and _is_cuda_failure(exc):
                reason = f"CUDA transcription failed ({exc}); falling back to CPU int8"
                log_err(reason)
                self._evict_cuda(model_key)
                cpu_model, _, _, _ = self.get_or_load(model_key, "cpu", "int8")
                segments, detected_lang = _run(cpu_model)
                return {
                    "segments": segments,
                    "language": detected_lang,
                    "active_device": "cpu",
                    "compute_type": "int8",
                    "fallback_reason": reason,
                }
            raise


def main() -> int:
    _configure_stdio_utf8()

    parser = argparse.ArgumentParser(description="Persistent Faster-Whisper JSONL ASR worker")
    parser.add_argument(
        "--cuda-dll-dir",
        type=str,
        default=None,
        help="Directory containing cublas64_12.dll / cudart64_12.dll for os.add_dll_directory",
    )
    parser.add_argument(
        "--default-device",
        type=str,
        default="auto",
        help="Default compute device hint (auto|cuda|cpu)",
    )
    args = parser.parse_args()

    # Register CUDA DLL directory BEFORE importing ctranslate2 / faster_whisper!
    registered_cuda_dir = None
    if args.default_device.strip().lower() != "cpu":
        registered_cuda_dir = _register_cuda_dll_dir(args.cuda_dll_dir)

    try:
        import numpy as np
        import ctranslate2
        from faster_whisper import WhisperModel
    except Exception as exc:
        log_err(f"Failed to import faster_whisper/ctranslate2/numpy: {exc}")
        traceback.print_exc(file=sys.stderr)
        return 3

    try:
        cuda_count = int(ctranslate2.get_cuda_device_count())
    except Exception:
        cuda_count = 0

    default_device = (
        "cuda"
        if args.default_device.strip().lower() != "cpu" and cuda_count > 0
        else "cpu"
    )
    log_err(
        f"Initialized asr_worker (ctranslate2={ctranslate2.__version__}, "
        f"cuda_count={cuda_count}, default_device={default_device}, "
        f"cuda_dll_dir={registered_cuda_dir!r})"
    )

    pool = ModelPool(WhisperModel)

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue

        req_id: Any = None
        try:
            req = json.loads(line)
            if not isinstance(req, dict):
                _write_response(
                    {"id": None, "ok": False, "error": "request must be a JSON object"}
                )
                continue

            req_id = req.get("id")
            cmd = req.get("cmd")

            if cmd == "ping":
                _write_response(
                    {
                        "id": req_id,
                        "ok": True,
                        "pong": True,
                        "cuda_device_count": cuda_count,
                        "default_device": default_device,
                        "cuda_dll_dir": registered_cuda_dir,
                    }
                )
            elif cmd == "shutdown":
                _write_response({"id": req_id, "ok": True, "shutdown": True})
                return 0
            elif cmd == "warmup":
                model_key = str(req.get("model") or "").strip()
                if not model_key:
                    _write_response(
                        {"id": req_id, "ok": False, "error": "missing 'model' field"}
                    )
                    continue
                req_dev = str(req.get("device") or default_device)
                req_ct = str(req.get("compute_type") or "")
                _, active_dev, active_ct, fallback_reason = pool.get_or_load(
                    model_key, req_dev, req_ct
                )
                _write_response(
                    {
                        "id": req_id,
                        "ok": True,
                        "model": model_key,
                        "active_device": active_dev,
                        "compute_type": active_ct,
                        "fallback_reason": fallback_reason,
                    }
                )
            elif cmd == "transcribe":
                model_key = str(req.get("model") or "").strip()
                if not model_key:
                    _write_response(
                        {"id": req_id, "ok": False, "error": "missing 'model' field"}
                    )
                    continue
                sample_rate = int(req.get("sample_rate", 16000))
                if sample_rate != 16000:
                    _write_response(
                        {
                            "id": req_id,
                            "ok": False,
                            "error": f"expected sample_rate=16000, got {sample_rate}",
                        }
                    )
                    continue
                b64_data = req.get("pcm_f32_b64", "")
                if not isinstance(b64_data, str):
                    _write_response(
                        {
                            "id": req_id,
                            "ok": False,
                            "error": "pcm_f32_b64 must be a base64 string",
                        }
                    )
                    continue
                if not b64_data:
                    req_dev = str(req.get("device") or default_device)
                    req_ct = str(req.get("compute_type") or _default_compute_type(req_dev))
                    _write_response(
                        {
                            "id": req_id,
                            "ok": True,
                            "language": _normalize_language(req.get("language")) or "unknown",
                            "active_device": req_dev,
                            "compute_type": req_ct,
                            "fallback_reason": None,
                            "segments": [],
                        }
                    )
                    continue

                raw_bytes = base64.b64decode(b64_data)
                usable_len = len(raw_bytes) - (len(raw_bytes) % 4)
                if usable_len == 0:
                    req_dev = str(req.get("device") or default_device)
                    req_ct = str(req.get("compute_type") or _default_compute_type(req_dev))
                    _write_response(
                        {
                            "id": req_id,
                            "ok": True,
                            "language": _normalize_language(req.get("language")) or "unknown",
                            "active_device": req_dev,
                            "compute_type": req_ct,
                            "fallback_reason": None,
                            "segments": [],
                        }
                    )
                    continue

                audio = np.frombuffer(raw_bytes[:usable_len], dtype=np.dtype("<f4")).copy()
                audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0).astype(
                    np.float32, copy=False
                )
                req_dev = str(req.get("device") or default_device)
                req_ct = str(req.get("compute_type") or "")
                result = pool.transcribe(
                    model_key=model_key,
                    device=req_dev,
                    compute_type=req_ct,
                    audio=audio,
                    language=req.get("language"),
                )
                _write_response(
                    {
                        "id": req_id,
                        "ok": True,
                        "language": result["language"],
                        "active_device": result["active_device"],
                        "compute_type": result["compute_type"],
                        "fallback_reason": result["fallback_reason"],
                        "segments": result["segments"],
                    }
                )
            else:
                _write_response(
                    {"id": req_id, "ok": False, "error": f"unknown cmd: {cmd!r}"}
                )
        except Exception as exc:
            log_err(f"Error handling request id={req_id}: {exc}")
            traceback.print_exc(file=sys.stderr)
            _write_response({"id": req_id, "ok": False, "error": str(exc)})

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
