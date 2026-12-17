use std::f32::consts::PI;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use sub_audio::{
    frame_rms, isolate_and_detect_speech, postprocess_vad_ranges, preprocess_speech_pcm,
    samples_to_duration_ms, ActiveVadBackend, HybridVadDetector, SileroVadConfig, SileroVadWorker,
    VadDetector, MAX_SAFE_PEAK,
};
use sub_config::AppConfig;
use sub_types::TimeRangeMs;

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "sub_audio_emp_{prefix}_{}_{}",
            std::process::id(),
            seq
        ));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn sine_wave(freq_hz: f32, amp: f32, len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let t = i as f32 / 16_000.0;
            amp * (2.0 * PI * freq_hz * t).sin()
        })
        .collect()
}

fn white_noise(len: usize, amp: f32, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let val = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        let unit = ((val >> 40) as f32 / ((1_u32 << 24) as f32)) * 2.0 - 1.0;
        out.push(unit * amp);
    }
    out
}

/// Computes single-frequency DFT magnitude using Goertzel's algorithm (normalized by N/2).
fn goertzel_amp(samples: &[f32], freq_hz: f64, sample_rate_hz: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let omega = 2.0 * std::f64::consts::PI * freq_hz / sample_rate_hz;
    let coeff = 2.0 * omega.cos();
    let mut q1 = 0.0_f64;
    let mut q2 = 0.0_f64;
    for &s in samples {
        let q0 = coeff * q1 - q2 + (s as f64);
        q2 = q1;
        q1 = q0;
    }
    let real = q1 - q2 * omega.cos();
    let imag = q2 * omega.sin();
    let mag = (real * real + imag * imag).sqrt();
    2.0 * mag / (samples.len() as f64)
}

fn assert_valid_non_overlapping_ranges(ranges: &[TimeRangeMs], total_ms: u64) {
    for (idx, r) in ranges.iter().enumerate() {
        assert!(
            r.start_ms < r.end_ms,
            "range[{idx}] must be non-empty: {r:?}"
        );
        assert!(
            r.end_ms <= total_ms,
            "range[{idx}] exceeds total_ms={total_ms}: {r:?}"
        );
        assert!(
            r.duration_ms() <= 25_000,
            "range[{idx}] exceeds 25_000ms: {r:?}"
        );
        if idx > 0 {
            assert!(
                ranges[idx - 1].end_ms <= r.start_ms,
                "ranges overlap or out of order: {:?} vs {:?}",
                ranges[idx - 1],
                r
            );
        }
    }
}

async fn synthesize_sapi_pcm(temp_dir: &Path, text: &str, tag: &str) -> Vec<f32> {
    let wav_path = temp_dir.join(format!("{tag}.wav"));
    let ps_path = temp_dir.join(format!("{tag}.ps1"));
    let escaped_text = text.replace('"', "`\"");
    let ps_script = format!(
        "Add-Type -AssemblyName System.Speech\r\n\
         $s = New-Object System.Speech.Synthesis.SpeechSynthesizer\r\n\
         $s.SetOutputToWaveFile(\"{}\")\r\n\
         $s.Speak(\"{}\")\r\n\
         $s.Dispose()\r\n",
        wav_path.display(),
        escaped_text
    );
    std::fs::write(&ps_path, ps_script).expect("write ps1");

    let mut ps_cmd = tokio::process::Command::new("powershell");
    ps_cmd
        .args([
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            ps_path.to_str().unwrap(),
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(windows)]
    ps_cmd.creation_flags(0x0800_0000);

    let ps_out = tokio::time::timeout(Duration::from_secs(15), ps_cmd.output())
        .await
        .expect("SAPI timeout")
        .expect("SAPI run");
    assert!(ps_out.status.success(), "SAPI synthesis failed");

    let config = AppConfig::default();
    let mut ff_cmd = tokio::process::Command::new(&config.ffmpeg_exe);
    ff_cmd
        .args([
            "-y",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            wav_path.to_str().unwrap(),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(windows)]
    ff_cmd.creation_flags(0x0800_0000);

    let ff_out = tokio::time::timeout(Duration::from_secs(15), ff_cmd.output())
        .await
        .expect("ffmpeg timeout")
        .expect("ffmpeg run");
    assert!(ff_out.status.success(), "ffmpeg decode failed");

    let samples: Vec<f32> = ff_out
        .stdout
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    assert!(!samples.is_empty(), "synthesized PCM must be non-empty");
    samples
}

#[tokio::test]
async fn silero_real_model_5s_silence_5s_noise_multiburst_and_unaligned_buffers() {
    let root = workspace_root();
    let model_path = root
        .join("runtime")
        .join("models")
        .join("silero_vad_v6.onnx");
    let worker_script = root.join("workers").join("vad_worker.py");
    assert!(
        model_path.is_file(),
        "expected runtime/models/silero_vad_v6.onnx at {}",
        model_path.display()
    );
    assert!(
        worker_script.is_file(),
        "expected workers/vad_worker.py at {}",
        worker_script.display()
    );

    let app_cfg = AppConfig::default();
    let silero_cfg = SileroVadConfig {
        python_exe: app_cfg.python_exe.clone(),
        worker_script,
        model_path,
        request_timeout: Duration::from_secs(15),
        max_restart_attempts: 2,
    };
    let worker = SileroVadWorker::new(silero_cfg);

    // 1. Warmup reports CPUExecutionProvider
    let provider = worker.warmup().await.expect("warmup");
    assert_eq!(provider, "CPUExecutionProvider");
    assert!(worker.is_healthy());

    // 2. 5 seconds (80_000 samples) pure silence -> []
    let silence_5s = vec![0.0_f32; 80_000];
    let sil_ranges = worker
        .detect_speech(&silence_5s)
        .await
        .expect("5s silence detect");
    assert!(
        sil_ranges.is_empty(),
        "expected 5s pure silence -> [], got {sil_ranges:?}"
    );

    // 3. 5 seconds (80_000 samples) white noise (raw + DSP preprocessed) -> []
    let noise_5s = white_noise(80_000, 0.25, 0xCAFE_BABE_1234_5678);
    let noise_ranges = worker
        .detect_speech(&noise_5s)
        .await
        .expect("5s raw noise detect");
    assert!(
        noise_ranges.is_empty(),
        "expected 5s raw white noise -> [], got {noise_ranges:?}"
    );
    let clean_noise_5s = preprocess_speech_pcm(&noise_5s);
    let clean_noise_ranges = worker
        .detect_speech(&clean_noise_5s)
        .await
        .expect("5s preprocessed noise detect");
    assert!(
        clean_noise_ranges.is_empty(),
        "expected 5s preprocessed white noise -> [], got {clean_noise_ranges:?}"
    );

    // 4. Short < 0.5s & non-multiple of 512 samples (e.g. 1, 377, 511, 4_800, 6_377) -> no crash
    assert!(worker.detect_speech(&[]).await.unwrap().is_empty());
    assert!(worker.detect_speech(&[0.2_f32]).await.unwrap().is_empty());
    for len in [377_usize, 511, 513, 4_800, 6_377] {
        let buf = sine_wave(520.0, 0.35, len);
        let res = worker
            .detect_speech(&buf)
            .await
            .unwrap_or_else(|e| panic!("unaligned len={len} crashed: {e}"));
        assert_valid_non_overlapping_ranges(&res, samples_to_duration_ms(len));
    }

    // 5. Multi-burst real TTS speech separated by 3.0s silence + non-multiple of 512 tail (377 samples)
    let temp = TempDirGuard::new("multiburst");
    let burst1 = synthesize_sapi_pcm(temp.path(), "First spoken sentence.", "b1").await;
    let burst2 = synthesize_sapi_pcm(temp.path(), "Second spoken sentence.", "b2").await;

    let mut multi = vec![0.0_f32; 16_000]; // 1.0s lead silence
    let b1_start_ms = samples_to_duration_ms(multi.len());
    multi.extend_from_slice(&burst1);
    let b1_end_ms = samples_to_duration_ms(multi.len());
    multi.extend_from_slice(&vec![0.0_f32; 48_000]); // 3.0s middle silence
    let b2_start_ms = samples_to_duration_ms(multi.len());
    multi.extend_from_slice(&burst2);
    let b2_end_ms = samples_to_duration_ms(multi.len());
    // Pad trailing silence to an exact non-multiple of 512 samples (+377)
    let rem = multi.len() % 512;
    let pad_len = 16_000 + ((512 - rem) % 512) + 377;
    multi.extend_from_slice(&vec![0.0_f32; pad_len]);
    assert_ne!(multi.len() % 512, 0);

    let total_ms = samples_to_duration_ms(multi.len());
    let (_clean, ranges) = isolate_and_detect_speech(&worker, &multi)
        .await
        .expect("multi-burst detect");
    assert_valid_non_overlapping_ranges(&ranges, total_ms);
    assert!(
        ranges.len() >= 2,
        "expected >= 2 distinct speech ranges around 3s silence, got {ranges:?}"
    );

    let has_burst1 = ranges
        .iter()
        .any(|r| r.start_ms <= b1_end_ms && r.end_ms >= b1_start_ms);
    let has_burst2 = ranges
        .iter()
        .any(|r| r.start_ms <= b2_end_ms && r.end_ms >= b2_start_ms);
    assert!(
        has_burst1 && has_burst2,
        "expected detections inside burst1 [{b1_start_ms}..{b1_end_ms}] and burst2 [{b2_start_ms}..{b2_end_ms}], got {ranges:?}"
    );

    // Ensure the 3.0s silence gap between bursts is preserved (not merged across)
    let max_gap = ranges
        .windows(2)
        .map(|w| w[1].start_ms.saturating_sub(w[0].end_ms))
        .max()
        .unwrap_or(0);
    assert!(
        max_gap >= 2_000,
        "expected >= 2000ms gap across 3s silence, got {max_gap}ms in {ranges:?}"
    );

    worker.shutdown().await;
}

#[test]
fn dsp_adversarial_nan_inf_clipping_dc_and_stopband_attenuation() {
    // 2.0 seconds at 16 kHz = 32_000 samples
    let len = 32_000;
    let mut mixed = Vec::with_capacity(len);
    for i in 0..len {
        let t = i as f32 / 16_000.0;
        let dc = 1.0_f32;
        let rumble_20hz = 0.6_f32 * (2.0 * PI * 20.0 * t).sin();
        let ultrasonic_7900hz = 0.6_f32 * (2.0 * PI * 7_900.0 * t).sin();
        let speech_1khz = 0.35_f32 * (2.0 * PI * 1_000.0 * t).sin();
        let clip_spike = if i % 4000 == 500 { 2.75_f32 } else { 0.0 };
        mixed.push(dc + rumble_20hz + ultrasonic_7900hz + speech_1khz + clip_spike);
    }
    // Inject NaN, +Inf, -Inf in both transient and steady-state regions
    mixed[5] = f32::NAN;
    mixed[6] = f32::INFINITY;
    mixed[7] = f32::NEG_INFINITY;
    mixed[20_000] = f32::NAN;
    mixed[20_001] = f32::INFINITY;
    mixed[20_002] = f32::NEG_INFINITY;

    let out = preprocess_speech_pcm(&mixed);
    assert_eq!(out.len(), mixed.len());
    assert!(
        out.iter()
            .all(|&x| x.is_finite() && (-MAX_SAFE_PEAK..=MAX_SAFE_PEAK).contains(&x)),
        "all outputs must be finite and within [-0.98, 0.98]"
    );

    // Steady-state window [16_000..32_000] (away from the 4000-sample spike & NaN glitches: check [16_500..19_900])
    let steady = &out[16_500..19_900];
    let dc_mean = steady.iter().map(|&x| x as f64).sum::<f64>() / steady.len() as f64;
    assert!(
        dc_mean.abs() < 0.01,
        "DC offset +1.0 must be attenuated near zero, got mean={dc_mean}"
    );

    let amp_20hz = goertzel_amp(steady, 20.0, 16_000.0);
    let amp_1khz = goertzel_amp(steady, 1_000.0, 16_000.0);
    let amp_7900hz = goertzel_amp(steady, 7_900.0, 16_000.0);

    // Note: the periodic 2.75 clipping spikes cause global peak-limiting to scale the whole buffer
    // into [-0.98, 0.98], so the 0.35 speech tone settles around ~0.15 while stopbands stay < 15% of 1 kHz.
    assert!(
        amp_1khz > 0.10,
        "1000 Hz speech component should be preserved relative to stopbands, got amp={amp_1khz}"
    );
    assert!(
        amp_20hz < amp_1khz * 0.15,
        "20 Hz interference should be attenuated (<15% of 1kHz), got 20Hz={amp_20hz}, 1kHz={amp_1khz}"
    );
    assert!(
        amp_7900hz < amp_1khz * 0.15,
        "7900 Hz interference should be attenuated (<15% of 1kHz), got 7900Hz={amp_7900hz}, 1kHz={amp_1khz}"
    );

    // Pure DC +1.0 alone must decay near 0
    let pure_dc = vec![1.0_f32; 32_000];
    let clean_dc = preprocess_speech_pcm(&pure_dc);
    assert!(clean_dc.iter().all(|&x| x.is_finite() && x.abs() <= 0.98));
    assert!(
        frame_rms(&clean_dc[16_000..]) < 0.01,
        "pure DC +1.0 steady RMS must be < 0.01"
    );

    // Extreme clipping > 1.0 on 1000 Hz speech + DC +1.0 + 20 Hz + 7900 Hz
    let mut clipped_combo = Vec::with_capacity(32_000);
    for i in 0..32_000 {
        let t = i as f32 / 16_000.0;
        clipped_combo.push(
            1.0_f32
                + 0.4 * (2.0 * PI * 20.0 * t).sin()
                + 0.4 * (2.0 * PI * 7_900.0 * t).sin()
                + 1.6 * (2.0 * PI * 1_000.0 * t).sin(),
        );
    }
    let clean_clipped = preprocess_speech_pcm(&clipped_combo);
    let peak = clean_clipped.iter().fold(0.0_f32, |m, &x| m.max(x.abs()));
    assert!(
        peak <= MAX_SAFE_PEAK + 1e-6 && peak > 0.5,
        "clipped 1kHz must limit to [-0.98, 0.98] without collapsing, got peak={peak}"
    );
    let steady_clipped = &clean_clipped[16_000..];
    let clipped_1khz = goertzel_amp(steady_clipped, 1_000.0, 16_000.0);
    let clipped_20hz = goertzel_amp(steady_clipped, 20.0, 16_000.0);
    let clipped_7900hz = goertzel_amp(steady_clipped, 7_900.0, 16_000.0);
    assert!(
        clipped_1khz > 0.70,
        "clipped 1kHz preserved: {clipped_1khz}"
    );
    assert!(clipped_20hz < clipped_1khz * 0.05);
    assert!(clipped_7900hz < clipped_1khz * 0.05);
}

#[test]
fn postprocess_vad_ranges_boundaries_inverted_gap_clamp_and_55s_split() {
    // 1. Inverted & out-of-bounds ranges dropped, valid ranges clamped
    let inverted_and_oob = vec![
        TimeRangeMs::new(2_000, 1_000),   // inverted -> dropped
        TimeRangeMs::new(500, 500),       // empty -> dropped
        TimeRangeMs::new(10_000, 15_000), // beyond total_ms=5_000 -> dropped
        TimeRangeMs::new(50, 4_950),      // padded & clamped to [0, 5_000]
    ];
    assert_eq!(
        postprocess_vad_ranges(inverted_and_oob, 5_000),
        vec![TimeRangeMs::new(0, 5_000)]
    );

    // 2. Gap == 350ms merges; Gap == 351ms stays separate
    let gap_350 = postprocess_vad_ranges(
        vec![
            TimeRangeMs::new(1_000, 2_000),
            TimeRangeMs::new(2_350, 3_000),
        ],
        5_000,
    );
    assert_eq!(gap_350, vec![TimeRangeMs::new(850, 3_150)]);

    let gap_351 = postprocess_vad_ranges(
        vec![
            TimeRangeMs::new(1_000, 2_000),
            TimeRangeMs::new(2_351, 3_000),
        ],
        5_000,
    );
    assert_eq!(
        gap_351,
        vec![TimeRangeMs::new(850, 2_150), TimeRangeMs::new(2_201, 3_150),]
    );

    // 3. Clamping at 0 and total_ms when input exceeds total_ms
    let clamped = postprocess_vad_ranges(vec![TimeRangeMs::new(10, 9_999)], 4_000);
    assert_eq!(clamped, vec![TimeRangeMs::new(0, 4_000)]);

    // 4. > 25_000ms splitting: 55_000ms -> 3 valid slices <= 25s
    let split_55s = postprocess_vad_ranges(vec![TimeRangeMs::new(0, 55_000)], 55_000);
    assert_eq!(
        split_55s,
        vec![
            TimeRangeMs::new(0, 25_000),
            TimeRangeMs::new(25_000, 50_000),
            TimeRangeMs::new(50_000, 55_000),
        ]
    );
    assert!(split_55s.iter().all(|r| r.duration_ms() <= 25_000));
}

#[tokio::test]
async fn silero_worker_shutdown_malformed_recovery_and_hybrid_invalid_script_fallback() {
    let root = workspace_root();
    let model_path = root
        .join("runtime")
        .join("models")
        .join("silero_vad_v6.onnx");
    let worker_script = root.join("workers").join("vad_worker.py");
    let app_cfg = AppConfig::default();

    // 1. Clean shutdown followed by automatic respawn on next detect_speech call
    let worker = SileroVadWorker::new(SileroVadConfig {
        python_exe: app_cfg.python_exe.clone(),
        worker_script,
        model_path: model_path.clone(),
        request_timeout: Duration::from_secs(15),
        max_restart_attempts: 2,
    });
    assert_eq!(worker.warmup().await.unwrap(), "CPUExecutionProvider");
    worker.shutdown().await;
    assert!(!worker.is_healthy());
    let after_shutdown = worker.detect_speech(&vec![0.0_f32; 32_000]).await;
    assert_eq!(after_shutdown.unwrap(), Vec::<TimeRangeMs>::new());
    assert!(worker.is_healthy());
    worker.shutdown().await;

    // 2. Malformed JSON / corrupt worker recovery: first spawn emits garbage JSON, second spawn succeeds
    let temp = TempDirGuard::new("malformed_worker");
    let marker_file = temp.path().join("first_run.marker");
    let flaky_script = temp.path().join("flaky_vad_worker.py");
    let py_code = format!(
        r#"import json, sys, os
marker = r"{}"
if not os.path.exists(marker):
    with open(marker, "w") as f:
        f.write("1")
    sys.stdin.readline()
    sys.stdout.write("{{MALFORMED_NOT_JSON\n")
    sys.stdout.flush()
    sys.exit(1)
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    cmd = req.get("cmd")
    if cmd == "ping":
        print(json.dumps({{"id": req["id"], "ok": True, "pong": True, "provider": "CPUExecutionProvider"}}), flush=True)
    elif cmd == "detect":
        print(json.dumps({{"id": req["id"], "ok": True, "ranges": []}}), flush=True)
    elif cmd == "shutdown":
        print(json.dumps({{"id": req["id"], "ok": True, "shutdown": True}}), flush=True)
        break
"#,
        marker_file.display()
    );
    std::fs::write(&flaky_script, py_code).expect("write flaky worker");

    let flaky_worker = SileroVadWorker::new(SileroVadConfig {
        python_exe: app_cfg.python_exe.clone(),
        worker_script: flaky_script,
        model_path,
        request_timeout: Duration::from_secs(5),
        max_restart_attempts: 3,
    });
    let recovered_provider = flaky_worker
        .warmup()
        .await
        .expect("worker must recover after malformed JSON response");
    assert_eq!(recovered_provider, "CPUExecutionProvider");
    assert!(flaky_worker.is_healthy());
    flaky_worker.shutdown().await;

    // 3. HybridVadDetector fallback when vad_worker.py path is invalid
    let bad_script_cfg = SileroVadConfig {
        python_exe: app_cfg.python_exe,
        worker_script: temp.path().join("does_not_exist_vad_worker.py"),
        model_path: temp.path().join("does_not_exist.onnx"),
        request_timeout: Duration::from_secs(3),
        max_restart_attempts: 3,
    };
    let bad_worker = Arc::new(SileroVadWorker::new(bad_script_cfg));
    let t0 = std::time::Instant::now();
    assert!(bad_worker.warmup().await.is_err());
    // Permanent NotFound must short-circuit without 100ms+200ms retry sleep backoff
    assert!(
        t0.elapsed() < Duration::from_millis(250),
        "permanent NotFound should not sleep for retry backoff: {:?}",
        t0.elapsed()
    );

    let hybrid = HybridVadDetector::with_silero(Some(bad_worker));
    assert_eq!(hybrid.active_backend(), ActiveVadBackend::EnergyFallback);
    assert_eq!(hybrid.warmup().await, ActiveVadBackend::EnergyFallback);
    assert_eq!(hybrid.active_backend(), ActiveVadBackend::EnergyFallback);
    assert_eq!(hybrid.name(), "energy_zcr_vad");

    // Empty and sub-1ms (<16 samples) inputs must not flip silero_available back to SileroOnnx
    assert!(hybrid.detect_speech(&[]).await.unwrap().is_empty());
    assert!(hybrid
        .detect_speech(&[0.2_f32; 15])
        .await
        .unwrap()
        .is_empty());
    assert_eq!(hybrid.active_backend(), ActiveVadBackend::EnergyFallback);
    assert_eq!(hybrid.name(), "energy_zcr_vad");

    // Modulated speech-band burst surrounded by silence
    let mut speech = vec![0.0_f32; 32_000];
    for (idx, sample) in speech.iter_mut().enumerate().take(28_000).skip(8_000) {
        let t = idx as f32 / 16_000.0;
        let env = 0.5 * (1.0 - (2.0 * PI * 4.0 * t).cos());
        *sample = 0.35 * env * (2.0 * PI * 520.0 * t).sin();
    }
    let detected = hybrid
        .detect_speech(&preprocess_speech_pcm(&speech))
        .await
        .expect("hybrid fallback must detect speech cleanly");
    assert!(!detected.is_empty());
    assert_eq!(hybrid.active_backend(), ActiveVadBackend::EnergyFallback);
    assert_eq!(hybrid.name(), "energy_zcr_vad");
}
