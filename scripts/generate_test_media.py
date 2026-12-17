#!/usr/bin/env python3
"""
Synthetic Test Media & HLS (.m3u8 + .ts) Generator for sub_translator_rs (M13b).

Generates deterministic test media artifacts in `test_artifacts/` (gitignored):
  1. sample_ja_en.mp4   (~14s: real Japanese speech + SAPI English speech + silence gaps)
  2. sample_silence.mp4 (6s: pure digital silence for anti-hallucination verification)
  3. sample_4m10s.mp4   (252s >= 4m10s: Japanese + English speech intervals at
                         t=10..28s, 45..70s, 100..130s, 150..185s, 200..235s with
                         silence and low-level ambient tone gaps)
  4. hls/master.m3u8 + hls/stream.m3u8 + hls/seg_*.ts (4s VOD HLS segments)

Follows Windows reliability rules:
  - Uses temporary .ps1 script file for Windows SAPI WAV synthesis (never powershell -Command)
  - Passes stdin=subprocess.DEVNULL and explicit timeouts on every subprocess call
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any

TARGET_SAMPLE_RATE = 16000


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def run_cmd(cmd: list[str], timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdin=subprocess.DEVNULL,
        timeout=timeout,
    )


def probe_duration_ms(path: Path) -> int | None:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not path.exists():
        return None
    res = run_cmd(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        timeout=20,
    )
    if res.returncode != 0:
        return None
    try:
        sec = float(res.stdout.strip())
        return int(round(sec * 1000.0))
    except ValueError:
        return None


def decode_to_pcm16_16k(src: Path, tmp_dir: Path, name: str) -> list[int]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg executable not found on PATH")
    wav_path = tmp_dir / f"{name}.wav"
    res = run_cmd(
        [
            ffmpeg,
            "-y",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-ac",
            "1",
            "-ar",
            str(TARGET_SAMPLE_RATE),
            "-sample_fmt",
            "s16",
            str(wav_path),
        ],
        timeout=30,
    )
    if res.returncode != 0 or not wav_path.is_file():
        raise RuntimeError(f"ffmpeg failed decoding {src}: {res.stderr}")
    with wave.open(str(wav_path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    count = len(raw) // 2
    return list(struct.unpack(f"<{count}h", raw))


def synthesize_sapi_wav(text: str, out_wav: Path, tmp_dir: Path) -> bool:
    ps_script = tmp_dir / f"sapi_{out_wav.stem}.ps1"
    escaped_wav = str(out_wav).replace('"', '`"')
    escaped_text = text.replace('"', '`"')
    ps_script.write_text(
        "Add-Type -AssemblyName System.Speech\r\n"
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer\r\n"
        "$s.Rate = 0\r\n"
        f'$s.SetOutputToWaveFile("{escaped_wav}")\r\n'
        f'$s.Speak("{escaped_text}")\r\n'
        "$s.Dispose()\r\n",
        encoding="utf-8",
    )
    try:
        res = run_cmd(
            [
                "powershell",
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(ps_script),
            ],
            timeout=25,
        )
        return res.returncode == 0 and out_wav.is_file() and out_wav.stat().st_size > 1000
    finally:
        ps_script.unlink(missing_ok=True)


def synthesize_formant_fallback(duration_s: float = 3.0) -> list[int]:
    """Deterministic speech-like formant pulse fallback if SAPI/fixture were unavailable."""
    n = int(duration_s * TARGET_SAMPLE_RATE)
    samples: list[int] = [0] * n
    for i in range(n):
        t = i / TARGET_SAMPLE_RATE
        env = 0.5 * (1.0 - math.cos(2.0 * math.pi * (t % 0.45) / 0.45))
        f0 = 155.0 + 25.0 * math.sin(2.0 * math.pi * 2.2 * t)
        val = (
            0.55 * math.sin(2.0 * math.pi * f0 * t)
            + 0.30 * math.sin(2.0 * math.pi * 620.0 * t)
            + 0.15 * math.sin(2.0 * math.pi * 1450.0 * t)
        )
        samples[i] = max(-32767, min(32767, int(val * env * 12000.0)))
    return samples


def build_low_tone_samples(duration_s: float, amp: float = 0.012, freq_hz: float = 330.0) -> list[int]:
    """Quiet ambient tone for non-speech background gap testing (below speech VAD)."""
    n = int(round(duration_s * TARGET_SAMPLE_RATE))
    fade = min(int(0.25 * TARGET_SAMPLE_RATE), max(1, n // 4))
    out: list[int] = [0] * n
    for i in range(n):
        env = 1.0
        if i < fade:
            env = i / fade
        elif i >= n - fade:
            env = (n - 1 - i) / fade
        val = amp * env * math.sin(2.0 * math.pi * freq_hz * (i / TARGET_SAMPLE_RATE))
        out[i] = max(-32767, min(32767, int(val * 32767.0)))
    return out


def place_samples(canvas: list[int], start_s: float, clip: list[int]) -> None:
    idx = int(round(start_s * TARGET_SAMPLE_RATE))
    end = min(len(canvas), idx + len(clip))
    for i in range(max(0, idx), end):
        mixed = canvas[i] + clip[i - idx]
        canvas[i] = max(-32767, min(32767, mixed))


def write_pcm16_wav(path: Path, samples: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = struct.pack(f"<{len(samples)}h", *samples)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(TARGET_SAMPLE_RATE)
        wf.writeframes(raw)


def render_mp4_from_wav(wav_path: Path, mp4_path: Path, duration_s: float, label: str) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg executable not found on PATH")
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    safe_label = label.replace(":", r"\:").replace("'", "")
    vf = (
        f"drawtext=text='{safe_label}  t=%{{pts\\:hms}}':"
        "fontcolor=white:fontsize=24:box=1:boxcolor=black@0.65:boxborderw=8:x=24:y=24"
    )
    cmd = [
        ffmpeg,
        "-y",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=s=640x360:r=24:d={duration_s:.3f}",
        "-i",
        str(wav_path),
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-tune",
        "zerolatency",
        "-pix_fmt",
        "yuv420p",
        "-g",
        "48",
        "-keyint_min",
        "48",
        "-sc_threshold",
        "0",
        "-c:a",
        "aac",
        "-b:a",
        "96k",
        "-ar",
        str(TARGET_SAMPLE_RATE),
        "-ac",
        "1",
        "-shortest",
        "-movflags",
        "+faststart",
        str(mp4_path),
    ]
    res = run_cmd(cmd, timeout=180)
    if res.returncode != 0 or not mp4_path.is_file():
        raise RuntimeError(f"ffmpeg failed rendering {mp4_path}: {res.stderr}")


def segment_mp4_to_hls(mp4_path: Path, hls_dir: Path) -> tuple[Path, Path, int]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg executable not found on PATH")
    if hls_dir.exists():
        shutil.rmtree(hls_dir)
    hls_dir.mkdir(parents=True, exist_ok=True)

    stream_m3u8 = hls_dir / "stream.m3u8"
    seg_pattern = hls_dir / "seg_%03d.ts"
    res = run_cmd(
        [
            ffmpeg,
            "-y",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(mp4_path),
            "-c",
            "copy",
            "-f",
            "hls",
            "-hls_time",
            "4",
            "-hls_list_size",
            "0",
            "-hls_playlist_type",
            "vod",
            "-hls_segment_filename",
            str(seg_pattern),
            str(stream_m3u8),
        ],
        timeout=90,
    )
    if res.returncode != 0 or not stream_m3u8.is_file():
        raise RuntimeError(f"ffmpeg HLS segmentation failed: {res.stderr}")

    master_m3u8 = hls_dir / "master.m3u8"
    master_m3u8.write_text(
        "#EXTM3U\n"
        "#EXT-X-VERSION:3\n"
        '#EXT-X-STREAM-INF:BANDWIDTH=800000,RESOLUTION=640x360,CODECS="avc1.42e01e,mp4a.40.2"\n'
        "stream.m3u8\n",
        encoding="utf-8",
    )
    seg_count = len(list(hls_dir.glob("seg_*.ts")))
    return master_m3u8, stream_m3u8, seg_count


def ensure_test_media(out_dir: Path, force: bool = False) -> dict[str, Any]:
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ja_en_mp4 = out_dir / "sample_ja_en.mp4"
    silence_mp4 = out_dir / "sample_silence.mp4"
    silence_16s_mp4 = out_dir / "sample_silence_16s.mp4"
    long_mp4 = out_dir / "sample_4m10s.mp4"
    hls_dir = out_dir / "hls"
    master_m3u8 = hls_dir / "master.m3u8"
    stream_m3u8 = hls_dir / "stream.m3u8"

    if (
        not force
        and ja_en_mp4.is_file()
        and silence_mp4.is_file()
        and silence_16s_mp4.is_file()
        and long_mp4.is_file()
        and master_m3u8.is_file()
        and stream_m3u8.is_file()
        and len(list(hls_dir.glob("seg_*.ts"))) >= 50
    ):
        long_dur = probe_duration_ms(long_mp4) or 0
        if long_dur >= 250_000:
            return {
                "out_dir": str(out_dir),
                "regenerated": False,
                "sample_ja_en_mp4": str(ja_en_mp4),
                "sample_ja_en_duration_ms": probe_duration_ms(ja_en_mp4),
                "sample_silence_mp4": str(silence_mp4),
                "sample_silence_duration_ms": probe_duration_ms(silence_mp4),
                "sample_silence_16s_mp4": str(silence_16s_mp4),
                "sample_silence_16s_duration_ms": probe_duration_ms(silence_16s_mp4),
                "sample_4m10s_mp4": str(long_mp4),
                "sample_4m10s_duration_ms": long_dur,
                "hls_master_m3u8": str(master_m3u8),
                "hls_stream_m3u8": str(stream_m3u8),
                "hls_segment_count": len(list(hls_dir.glob("seg_*.ts"))),
            }

    root = repo_root()
    ja_fixture = root / "crates" / "sub-asr" / "tests" / "fixtures" / "ja_speech.mp3"

    with tempfile.TemporaryDirectory(prefix="sub_gen_media_") as tmp_str:
        tmp_dir = Path(tmp_str)

        if ja_fixture.is_file():
            ja_pcm = decode_to_pcm16_16k(ja_fixture, tmp_dir, "ja_fixture")
        else:
            ja_pcm = synthesize_formant_fallback(3.8)

        en_wav_1 = tmp_dir / "en_1.wav"
        if synthesize_sapi_wav(
            "Wait a second, senpai, we need to talk right now.",
            en_wav_1,
            tmp_dir,
        ):
            en_pcm_1 = decode_to_pcm16_16k(en_wav_1, tmp_dir, "en_1_16k")
        else:
            en_pcm_1 = synthesize_formant_fallback(3.2)

        en_wav_2 = tmp_dir / "en_2.wav"
        if synthesize_sapi_wav(
            "Everything is going to be alright if we stay together.",
            en_wav_2,
            tmp_dir,
        ):
            en_pcm_2 = decode_to_pcm16_16k(en_wav_2, tmp_dir, "en_2_16k")
        else:
            en_pcm_2 = synthesize_formant_fallback(3.2)

        # 1. sample_ja_en.mp4 (14.5s)
        ja_en_dur = 14.5
        ja_en_canvas = [0] * int(round(ja_en_dur * TARGET_SAMPLE_RATE))
        place_samples(ja_en_canvas, 0.8, ja_pcm)
        place_samples(ja_en_canvas, 5.4, en_pcm_1)
        place_samples(ja_en_canvas, 9.8, ja_pcm)
        ja_en_wav = tmp_dir / "sample_ja_en.wav"
        write_pcm16_wav(ja_en_wav, ja_en_canvas)
        render_mp4_from_wav(ja_en_wav, ja_en_mp4, ja_en_dur, "SubTranslator JA+EN")

        # 2. sample_silence.mp4 (6.0s pure silence) + sample_silence_16s.mp4 (16.0s pure silence for HLS hook test)
        sil_dur = 6.0
        sil_canvas = [0] * int(round(sil_dur * TARGET_SAMPLE_RATE))
        sil_wav = tmp_dir / "sample_silence.wav"
        write_pcm16_wav(sil_wav, sil_canvas)
        render_mp4_from_wav(sil_wav, silence_mp4, sil_dur, "SubTranslator SILENCE")

        sil16_dur = 16.0
        sil16_canvas = [0] * int(round(sil16_dur * TARGET_SAMPLE_RATE))
        sil16_wav = tmp_dir / "sample_silence_16s.wav"
        write_pcm16_wav(sil16_wav, sil16_canvas)
        render_mp4_from_wav(sil16_wav, silence_16s_mp4, sil16_dur, "SubTranslator SILENCE 16s")

        # 3. sample_4m10s.mp4 (252.0s >= 4m10s)
        # Speech windows: t=10..28s, 45..70s, 100..130s, 150..185s, 200..235s
        # Silence / soft tone gaps: 0..10s, 28..45s, 70..100s, 130..150s, 185..200s, 235..252s
        long_dur = 252.0
        long_canvas = [0] * int(round(long_dur * TARGET_SAMPLE_RATE))

        # Quiet ambient non-speech tones in two gaps to verify VAD + anti-hallucination
        place_samples(long_canvas, 32.0, build_low_tone_samples(8.0, amp=0.008, freq_hz=310.0))
        place_samples(long_canvas, 136.0, build_low_tone_samples(6.0, amp=0.008, freq_hz=260.0))

        # t=10..28s (Tier A [10_000, 30_000]: 2 crisp dialogue turns so Tier A completes <= 5.0s)
        place_samples(long_canvas, 10.5, ja_pcm)
        place_samples(long_canvas, 19.0, en_pcm_1)

        # t=45..70s (covers Tier B [20..50], [50..80] and re-seek T=60_000)
        place_samples(long_canvas, 45.2, ja_pcm)
        place_samples(long_canvas, 55.0, en_pcm_2)
        place_samples(long_canvas, 62.0, ja_pcm)

        # t=100..130s (covers [80..110] and [110..140])
        place_samples(long_canvas, 100.5, ja_pcm)
        place_samples(long_canvas, 112.0, en_pcm_1)
        place_samples(long_canvas, 122.0, ja_pcm)

        # t=150..185s (covers [140..170] and [170..190])
        place_samples(long_canvas, 150.5, ja_pcm)
        place_samples(long_canvas, 161.5, en_pcm_2)
        place_samples(long_canvas, 173.0, ja_pcm)

        # t=200..235s (covers [190..220] and [220..250])
        place_samples(long_canvas, 200.5, ja_pcm)
        place_samples(long_canvas, 212.0, en_pcm_1)
        place_samples(long_canvas, 224.0, ja_pcm)

        long_wav = tmp_dir / "sample_4m10s.wav"
        write_pcm16_wav(long_wav, long_canvas)
        render_mp4_from_wav(long_wav, long_mp4, long_dur, "SubTranslator 4m12s")

        # 4. Segment into HLS .m3u8 + .ts
        master_m3u8, stream_m3u8, seg_count = segment_mp4_to_hls(long_mp4, hls_dir)

    return {
        "out_dir": str(out_dir),
        "regenerated": True,
        "sample_ja_en_mp4": str(ja_en_mp4),
        "sample_ja_en_duration_ms": probe_duration_ms(ja_en_mp4),
        "sample_silence_mp4": str(silence_mp4),
        "sample_silence_duration_ms": probe_duration_ms(silence_mp4),
        "sample_silence_16s_mp4": str(silence_16s_mp4),
        "sample_silence_16s_duration_ms": probe_duration_ms(silence_16s_mp4),
        "sample_4m10s_mp4": str(long_mp4),
        "sample_4m10s_duration_ms": probe_duration_ms(long_mp4),
        "hls_master_m3u8": str(master_m3u8),
        "hls_stream_m3u8": str(stream_m3u8),
        "hls_segment_count": seg_count,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic test video and HLS media for sub_translator_rs.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root() / "test_artifacts",
        help="Target output directory (default: test_artifacts/).",
    )
    parser.add_argument("--force", action="store_true", help="Force regeneration even if files exist.")
    parser.add_argument("--json", action="store_true", help="Output JSON manifest.")
    args = parser.parse_args()

    manifest = ensure_test_media(args.out_dir, force=args.force)
    if args.json:
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
    else:
        print(f"Generated synthetic media in: {manifest['out_dir']}")
        print(f"  sample_ja_en.mp4  : {manifest['sample_ja_en_duration_ms']} ms")
        print(f"  sample_silence.mp4: {manifest['sample_silence_duration_ms']} ms")
        print(f"  sample_4m10s.mp4  : {manifest['sample_4m10s_duration_ms']} ms")
        print(f"  HLS stream        : {manifest['hls_master_m3u8']} ({manifest['hls_segment_count']} segments)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
