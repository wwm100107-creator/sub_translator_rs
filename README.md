# `sub_translator_rs`

Hybrid Rust local video & HLS subtitle translation core (**Method C**) with Japanese-first multi-language ASR, speech isolation + Silero VAD, three-tier Vietnamese emotional translation with canonical user warnings, **two-phase Full-Movie background translation** (full ASR → automatic plot & pronoun analysis → 100% cached Vietnamese subtitles for zero-latency seeking) + **two-tier `>= 3`-minute progressive lookahead buffering**, a Chromium Manifest V3 extension, and a local drag-and-drop Web UI.

---

## Architecture Overview

`sub_translator_rs` runs a single local Windows server binary (`sub-server.exe`) serving unified REST, SSE, and WebSocket APIs (`/api/v1/*`) alongside static drag-and-drop Web UI assets (`web_ui/`), paired with a Chromium MV3 browser extension (`extension/`).

### Workspace Crates

| Crate | Responsibility |
|---|---|
| `crates/sub-types` | Shared DTOs, device/tier enums, canonical `TierWarning` contracts, glossary/cue/HLS/error types |
| `crates/sub-config` | CLI (`clap`), env vars, runtime/HuggingFace cache discovery, URL/path validation |
| `crates/sub-device` | NVIDIA GPU probing (`nvidia-smi` + `nvcuda.dll` + CUDA 12.4 DLLs) and `--device auto\|cuda\|cpu` fallback |
| `crates/sub-cache` | Bundled SQLite (`rusqlite`) WAL cache for media registry, ASR segments, translated cues, coverage intervals, and glossaries |
| `crates/sub-media` | Local media registration, incremental BLAKE3 upload hashing, HTTP `206` `Range` serving, `.m3u8`/`.ts`/`.m4s`/disguised-extension HLS resolution with playback headers (`Referer`/`Origin`/`User-Agent`), lowest-bandwidth audio variant selection, and `ffmpeg`/`ffprobe` windowed 16 kHz audio extraction |
| `crates/sub-audio` | Speech-band DSP isolation (85 Hz HPF, 7600 Hz LPF, harmonic emphasis, normalization), Silero VAD ONNX worker (`workers/vad_worker.py`), and deterministic Rust energy VAD fallback |
| `crates/sub-asr` | Japanese-first ASR (`kotoba-tech/kotoba-whisper-v2.0-faster` default for `ja`; `faster-whisper-large-v3-turbo` / `small` for `auto`/multi-lang) via persistent `workers/asr_worker.py`, VAD-gated execution, and anti-hallucination / repetition-loop filtering |
| `crates/sub-translate` | Three-tier Vietnamese translation (`LocalGgufTranslator` via `llama-server.exe`, `UserLlmApiTranslator` for OpenAI/Anthropic/Gemini, `TraditionalMtTranslator` for Google/DeepL), whole-movie context/pronoun analyzer (`context.rs`), sentence coalescing, 4-line sliding-window context, character/pronoun glossary, and canonical tier warnings |
| `crates/sub-scheduler` | Two-tier progressive lookahead priority scheduler (`Tier A [T, T+20s]` + `Tier B [T+20s, T+180s+]`) + **two-phase Full-Movie background worker** (`full_movie.rs`: 60s chunked ASR → auto context/pronoun extraction → sequential 100% SQLite-cached translation with high-priority seek preemption) |
| `crates/sub-server` | Axum HTTP/SSE/WS server entrypoint (`sub-server.exe`), multipart uploads, full-movie control endpoints (`/api/v1/subtitles/full-movie/*`), CORS, and static `web_ui/` hosting |

### Three-Tier Translation & Canonical Warnings

All three tiers remain selectable at all times (`blocks_selection: false`):

1. **Tier 1 (`local_gguf`) — `LOCAL_GGUF_PRIVATE_UNCENSORED`**: Local uncensored/abliterated GGUF model via `llama-server.exe` using a character/pronoun glossary and 4-line sliding-window context for polished, emotionally faithful Vietnamese full sentences.
2. **Tier 2 (`user_llm_api`) — `USER_LLM_API_CENSORSHIP_RATE_PRIVACY`**: User-supplied OpenAI-compatible / Anthropic / Gemini API with explicit warnings about provider safety filters/censorship, API rate limits/latency, and external data privacy.
3. **Tier 3 (`traditional_mt`) — `TRADITIONAL_MT_LITERAL_SOULLESS`**: Google Translate / DeepL fallback (never blocked), with explicit warnings that word-by-word / isolated-sentence MT may produce literal, stiff, soulless, or pronoun-incorrect Vietnamese.

---

## Windows Prerequisites

- **Rust toolchain**: `rustc` / `cargo` (`x86_64-pc-windows-msvc`) + MSVC Build Tools (`cl.exe`).
  - *No `nvcc`, CUDA Toolkit, CMake, or OpenSSL installation is required to compile.* (`rusqlite` uses `bundled`; `reqwest` uses `rustls-tls`.)
- **Media tools on `PATH`**: `ffmpeg` and `ffprobe`.
- **Python 3.12**: `faster-whisper`, `ctranslate2`, `onnxruntime`, and `playwright` (for E2E browser checks).
- **Optional NVIDIA GPU**: NVIDIA driver (`nvcuda.dll` + `nvidia-smi`) for automatic CUDA acceleration; falls back cleanly to CPU when unavailable or when `--device cpu` is set.

---

## Quick Start

### 1. Bootstrap Local Inference Engines & Uncensored GGUF

Downloads/verifies `llama-server.exe` (CUDA 12.4 + CPU), `cudart`/`cublas64_12.dll` into `runtime/`, copies `silero_vad_v6.onnx` into `runtime/models/`, and fetches the recommended uncensored/abliterated GGUF (`Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M.gguf`):

```powershell
python -X utf8 scripts/bootstrap_engines.py --profile auto --fetch-abliterated-gguf
```

Optional flags:
- `--check-only` — inspect environment and emit JSON status without downloading.
- Omit `--fetch-abliterated-gguf` if you already placed a custom `.gguf` in `runtime/models/` or HuggingFace cache.

### 2. Build & Run Unit/Crate Tests

```powershell
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --release
```

### 3. Run `sub-server`

Double-click `Start-SubTranslator.bat` (or run from PowerShell with automatic CUDA detection and clean CPU fallback):

```powershell
target\release\sub-server.exe --host 127.0.0.1 --port 8765 --device auto
```

Forced CPU mode:

```powershell
target\release\sub-server.exe --host 127.0.0.1 --port 8765 --device cpu
```

Open the local drag-and-drop Web UI at **`http://127.0.0.1:8765/`** (Vietnamese-only subtitle overlay by default; toggle **Dual Line** / **Show Source** if you want original text above).

### 4. Load the Chromium MV3 Extension

1. Open `chrome://extensions` (or `edge://extensions`) and enable **Developer mode**.
2. Click **Load unpacked** and select the `extension/` folder.
3. Open any page with an HTML5 `<video>` or HLS `.m3u8` stream, click the **SubTranslator RS** toolbar icon to select source language, translation tier (with explicit tier warnings), glossary, or click **Dịch trọn bộ phim** to run the 2-phase full-movie background translation for instant `0ms` seeking across the entire video.

---

## End-to-End Verification Suite

Generate synthetic test media (`sample_ja_en.mp4`, `sample_silence.mp4`, `sample_4m10s.mp4`, and HLS `hls/master.m3u8` + `.ts` segments in `test_artifacts/`):

```powershell
python -X utf8 scripts/generate_test_media.py
```

Run the full automated E2E suite (hardware detection + CPU fallback, real `faster-whisper` + `llama-server` GGUF + silence anti-hallucination, mocked Tier 2/3 APIs & warnings, `>= 4m` MP4/HLS lookahead timing & cache hit, and Playwright Web UI + Chromium MV3 extension verification):

```powershell
python -X utf8 scripts/verify_e2e.py
```

The structured JSON verification report is written to `test_artifacts/e2e_report.json` (see `tests/e2e_report_schema.md`).
