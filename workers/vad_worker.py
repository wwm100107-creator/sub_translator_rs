#!/usr/bin/env python3
"""Persistent Silero VAD v6 ONNX JSONL worker pinned to CPUExecutionProvider.

Protocol (one JSON object per line on stdin, one JSON object per line on stdout):
  {"id": 1, "cmd": "ping"}
    -> {"id": 1, "ok": true, "pong": true, "provider": "CPUExecutionProvider", "model_path": "..."}
  {"id": 2, "cmd": "detect", "sample_rate": 16000, "pcm_f32_b64": "..."}
    -> {"id": 2, "ok": true, "ranges": [{"start_ms": 120, "end_ms": 1480}]}
  {"id": 3, "cmd": "shutdown"}
    -> {"id": 3, "ok": true, "shutdown": true}

All diagnostic logging is written strictly to stderr so stdout remains clean JSONL.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import traceback
from typing import Any, Dict, List, Optional

import numpy as np
import onnxruntime as ort


WINDOW_SIZE_SAMPLES = 512
CONTEXT_SIZE_SAMPLES = 64
EXPECTED_SAMPLE_RATE = 16000


def log_err(msg: str) -> None:
    sys.stderr.write(f"[vad_worker] {msg}\n")
    sys.stderr.flush()


def discover_default_model_path() -> Optional[str]:
    candidates = [
        os.path.join(os.getcwd(), "runtime", "models", "silero_vad_v6.onnx"),
        os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "runtime",
            "models",
            "silero_vad_v6.onnx",
        ),
    ]
    for path in candidates:
        if os.path.isfile(path) and os.path.getsize(path) > 0:
            return path
    try:
        import faster_whisper

        asset_path = os.path.join(
            os.path.dirname(faster_whisper.__file__), "assets", "silero_vad_v6.onnx"
        )
        if os.path.isfile(asset_path) and os.path.getsize(asset_path) > 0:
            return asset_path
    except Exception:
        pass
    return None


class SileroOnnxRunner:
    def __init__(self, model_path: str) -> None:
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"Silero VAD ONNX model not found: {model_path}")

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.log_severity_level = 3

        self.model_path = os.path.abspath(model_path)
        self.session = ort.InferenceSession(
            self.model_path,
            providers=["CPUExecutionProvider"],
            sess_options=opts,
        )
        providers = self.session.get_providers()
        if "CPUExecutionProvider" not in providers:
            raise RuntimeError(
                f"Expected CPUExecutionProvider, active providers={providers}"
            )

        self.input_names = [inp.name for inp in self.session.get_inputs()]
        self.is_v6 = "h" in self.input_names and "c" in self.input_names
        log_err(
            f"Loaded model={self.model_path} providers={providers} "
            f"inputs={self.input_names} mode={'v6' if self.is_v6 else 'v5'}"
        )

    def infer_probs(self, audio: np.ndarray) -> np.ndarray:
        if audio.ndim != 1:
            audio = audio.reshape(-1)
        if audio.size == 0:
            return np.zeros((0,), dtype=np.float32)

        audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32, copy=False
        )
        rem = audio.shape[0] % WINDOW_SIZE_SAMPLES
        if rem != 0:
            audio = np.pad(audio, (0, WINDOW_SIZE_SAMPLES - rem))

        if self.is_v6:
            return self._infer_v6(audio)
        return self._infer_v5(audio)

    def _infer_v6(self, padded_audio: np.ndarray) -> np.ndarray:
        h = np.zeros((1, 1, 128), dtype=np.float32)
        c = np.zeros((1, 1, 128), dtype=np.float32)

        batched_audio = padded_audio.reshape(-1, WINDOW_SIZE_SAMPLES)
        context = batched_audio[:, -CONTEXT_SIZE_SAMPLES:].copy()
        context[-1] = 0.0
        context = np.roll(context, 1, axis=0)
        batched_input = np.concatenate([context, batched_audio], axis=1).astype(
            np.float32, copy=False
        )

        encoder_batch_size = 10000
        num_segments = batched_input.shape[0]
        outputs: List[np.ndarray] = []
        for idx in range(0, num_segments, encoder_batch_size):
            probs, h, c = self.session.run(
                None,
                {
                    "input": batched_input[idx : idx + encoder_batch_size],
                    "h": h,
                    "c": c,
                },
            )
            outputs.append(np.asarray(probs, dtype=np.float32).reshape(-1))

        if not outputs:
            return np.zeros((0,), dtype=np.float32)
        return np.concatenate(outputs, axis=0)

    def _infer_v5(self, padded_audio: np.ndarray) -> np.ndarray:
        state = np.zeros((2, 1, 128), dtype=np.float32)
        context = np.zeros((1, CONTEXT_SIZE_SAMPLES), dtype=np.float32)
        sr = np.array(EXPECTED_SAMPLE_RATE, dtype=np.int64)
        chunks = padded_audio.reshape(-1, WINDOW_SIZE_SAMPLES)
        probs: List[float] = []
        for chunk in chunks:
            chunk_2d = chunk.reshape(1, WINDOW_SIZE_SAMPLES)
            inp = np.concatenate([context, chunk_2d], axis=1)
            context = chunk_2d[:, -CONTEXT_SIZE_SAMPLES:]
            out, state = self.session.run(
                None, {"input": inp, "state": state, "sr": sr}
            )
            probs.append(float(np.asarray(out).reshape(-1)[0]))
        return np.asarray(probs, dtype=np.float32)

    def detect_ranges_ms(
        self,
        audio: np.ndarray,
        sample_rate: int = EXPECTED_SAMPLE_RATE,
        threshold: float = 0.5,
        neg_threshold: float = 0.35,
        min_speech_duration_ms: int = 120,
        min_silence_duration_ms: int = 300,
    ) -> List[Dict[str, int]]:
        if sample_rate != EXPECTED_SAMPLE_RATE:
            raise ValueError(
                f"Expected sample_rate={EXPECTED_SAMPLE_RATE}, got {sample_rate}"
            )
        audio_len = int(audio.shape[0])
        if audio_len == 0:
            return []

        # Quick low-energy short-circuit for pure silence / numerical zero
        if float(np.max(np.abs(audio))) < 1e-6:
            return []

        speech_probs = self.infer_probs(audio)
        if speech_probs.size == 0:
            return []

        min_speech_samples = int(sample_rate * min_speech_duration_ms / 1000)
        min_silence_samples = int(sample_rate * min_silence_duration_ms / 1000)

        triggered = False
        speeches: List[Dict[str, int]] = []
        current_start = 0
        temp_end = 0

        for i, prob_val in enumerate(speech_probs):
            prob = float(prob_val)
            sample_pos = i * WINDOW_SIZE_SAMPLES

            if prob >= threshold and temp_end:
                temp_end = 0

            if prob >= threshold and not triggered:
                triggered = True
                current_start = sample_pos
                continue

            if prob < neg_threshold and triggered:
                if not temp_end:
                    temp_end = sample_pos
                if sample_pos - temp_end < min_silence_samples:
                    continue
                if temp_end - current_start >= min_speech_samples:
                    speeches.append({"start": current_start, "end": temp_end})
                triggered = False
                temp_end = 0

        if triggered and (audio_len - current_start) >= min_speech_samples:
            end_sample = temp_end if temp_end and (audio_len - temp_end) >= min_silence_samples else audio_len
            if end_sample > current_start:
                speeches.append({"start": current_start, "end": min(end_sample, audio_len)})

        ranges_ms: List[Dict[str, int]] = []
        for seg in speeches:
            start_s = max(0, min(seg["start"], audio_len))
            end_s = max(start_s, min(seg["end"], audio_len))
            start_ms = int((start_s * 1000) // sample_rate)
            end_ms = int((end_s * 1000 + sample_rate - 1) // sample_rate)
            if end_ms > start_ms:
                ranges_ms.append({"start_ms": start_ms, "end_ms": end_ms})

        return ranges_ms


def write_response(payload: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def main() -> int:
    parser = argparse.ArgumentParser(description="Persistent Silero VAD ONNX worker")
    parser.add_argument("--model", type=str, default=None, help="Path to silero_vad_v6.onnx")
    args = parser.parse_args()

    model_path = args.model or discover_default_model_path()
    if not model_path:
        log_err("No silero_vad_v6.onnx model path provided or discovered")
        return 2

    try:
        runner = SileroOnnxRunner(model_path)
    except Exception as exc:
        log_err(f"Failed to initialize SileroOnnxRunner: {exc}")
        traceback.print_exc(file=sys.stderr)
        return 3

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue

        req_id: Any = None
        try:
            req = json.loads(line)
            if not isinstance(req, dict):
                write_response({"id": None, "ok": False, "error": "request must be a JSON object"})
                continue

            req_id = req.get("id")
            cmd = req.get("cmd")

            if cmd == "ping":
                write_response(
                    {
                        "id": req_id,
                        "ok": True,
                        "pong": True,
                        "provider": "CPUExecutionProvider",
                        "model_path": runner.model_path,
                    }
                )
            elif cmd == "shutdown":
                write_response({"id": req_id, "ok": True, "shutdown": True})
                return 0
            elif cmd == "detect":
                sample_rate = int(req.get("sample_rate", EXPECTED_SAMPLE_RATE))
                b64_data = req.get("pcm_f32_b64", "")
                if not isinstance(b64_data, str):
                    write_response(
                        {
                            "id": req_id,
                            "ok": False,
                            "error": "pcm_f32_b64 must be a base64 string",
                        }
                    )
                    continue
                if not b64_data:
                    write_response({"id": req_id, "ok": True, "ranges": []})
                    continue

                raw_bytes = base64.b64decode(b64_data)
                usable_len = len(raw_bytes) - (len(raw_bytes) % 4)
                if usable_len == 0:
                    write_response({"id": req_id, "ok": True, "ranges": []})
                    continue

                audio = np.frombuffer(raw_bytes[:usable_len], dtype=np.dtype("<f4")).copy()
                ranges = runner.detect_ranges_ms(audio, sample_rate=sample_rate)
                write_response({"id": req_id, "ok": True, "ranges": ranges})
            else:
                write_response(
                    {"id": req_id, "ok": False, "error": f"unknown cmd: {cmd!r}"}
                )
        except Exception as exc:
            log_err(f"Error handling request id={req_id}: {exc}")
            traceback.print_exc(file=sys.stderr)
            write_response({"id": req_id, "ok": False, "error": str(exc)})

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
