use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use sub_asr::{
    filter_hallucinations, has_repetition_loop, AsrEngine, FasterWhisperConfig,
    FasterWhisperWorkerAdapter, WhisperCppAdapter, WhisperCppConfig,
};
use sub_audio::{isolate_and_detect_speech, EnergyVadDetector};
use sub_config::{AppConfig, DEFAULT_ASR_MODEL_FAST};
use sub_device::{DeviceManager, EngineKind};
use sub_types::{ActiveDevice, AsrSegment, DevicePreference, SubError, TimeRangeMs};

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "sub_asr_empirical_{prefix}_{}_{}",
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

fn workspace_config(device: DevicePreference) -> AppConfig {
    let mut cfg = AppConfig {
        device,
        ..AppConfig::default()
    };
    if !cfg.runtime_dir.is_dir() {
        let ws_runtime = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("runtime");
        if ws_runtime.is_dir() {
            cfg.runtime_dir = ws_runtime;
        }
    }
    cfg
}

fn make_seg(
    start_ms: u64,
    end_ms: u64,
    language: &str,
    text: &str,
    no_speech_prob: Option<f32>,
    compression_ratio: Option<f32>,
) -> AsrSegment {
    AsrSegment {
        start_ms,
        end_ms,
        language: language.to_string(),
        text: text.to_string(),
        avg_logprob: Some(-0.2),
        no_speech_prob,
        compression_ratio,
    }
}

fn deterministic_white_noise(len: usize, amp: f32) -> Vec<f32> {
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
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

async fn decode_audio_16k(path: &Path, cfg: &AppConfig) -> Option<Vec<f32>> {
    let mut cmd = tokio::process::Command::new(&cfg.ffmpeg_exe);
    cmd.args([
        "-y",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        path.to_str()?,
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
    cmd.creation_flags(0x0800_0000);

    let out = tokio::time::timeout(Duration::from_secs(15), cmd.output())
        .await
        .ok()?
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let samples: Vec<f32> = out
        .stdout
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    (!samples.is_empty()).then_some(samples)
}

async fn generate_sapi_english_pcm(temp_dir: &Path, cfg: &AppConfig) -> Option<Vec<f32>> {
    let wav_path = temp_dir.join("sapi_en_empirical.wav");
    let ps_path = temp_dir.join("make_sapi_en.ps1");
    let ps_script = format!(
        "Add-Type -AssemblyName System.Speech\r\n\
         $s = New-Object System.Speech.Synthesis.SpeechSynthesizer\r\n\
         $s.SetOutputToWaveFile(\"{}\")\r\n\
         $s.Speak(\"Hello world, this is a multi language subtitle test.\")\r\n\
         $s.Dispose()\r\n",
        wav_path.display()
    );
    std::fs::write(&ps_path, ps_script).ok()?;

    let mut cmd = tokio::process::Command::new("powershell");
    cmd.args([
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        ps_path.to_str()?,
    ])
    .stdin(Stdio::null())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .kill_on_drop(true);
    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000);

    let out = tokio::time::timeout(Duration::from_secs(15), cmd.output())
        .await
        .ok()?
        .ok()?;
    if !out.status.success() || !wav_path.is_file() {
        return None;
    }
    decode_audio_16k(&wav_path, cfg).await
}

#[tokio::test]
async fn empirical_vad_gating_never_spawns_missing_worker() {
    let cfg = workspace_config(DevicePreference::Cpu);
    let dm = DeviceManager::new(&cfg);
    let mut fw_cfg =
        FasterWhisperConfig::with_single_model(&cfg, DEFAULT_ASR_MODEL_FAST).expect("config");
    fw_cfg.python_exe = PathBuf::from("nonexistent_python_binary_for_vad_gate.exe");
    fw_cfg.worker_script = PathBuf::from("nonexistent_dir/missing_asr_worker.py");
    let adapter = FasterWhisperWorkerAdapter::new(fw_cfg, dm);

    let pcm = vec![0.2_f32; 32_000];
    // 1. Empty speech_ranges -> returns Ok(vec![]) without spawning
    let empty_res = adapter
        .transcribe_chunk(&pcm, &[], 12_000, "ja")
        .await
        .expect("empty speech_ranges must short-circuit");
    assert!(empty_res.is_empty());
    assert!(!adapter.is_healthy());

    // 2. Inverted / out-of-bounds / zero-energy ranges -> also short-circuits without spawning
    let invalid_ranges = [
        TimeRangeMs::new(1_500, 1_000),
        TimeRangeMs::new(5_000, 6_000),
    ];
    let invalid_res = adapter
        .transcribe_chunk(&pcm, &invalid_ranges, 12_000, "ja")
        .await
        .expect("invalid/out-of-bounds ranges must short-circuit");
    assert!(invalid_res.is_empty());

    let zero_pcm = vec![0.0_f32; 32_000];
    let zero_res = adapter
        .transcribe_chunk(&zero_pcm, &[TimeRangeMs::new(0, 2_000)], 12_000, "ja")
        .await
        .expect("zero-energy slice must short-circuit");
    assert!(zero_res.is_empty());
}

#[test]
fn empirical_filter_hallucinations_adversarial_inputs() {
    let inputs = vec![
        make_seg(0, 1000, "ja", "ええええええええ", Some(0.05), Some(1.1)),
        make_seg(
            0,
            2000,
            "ja",
            "ありがとうございますありがとうございますありがとうございますありがとうございます",
            Some(0.05),
            Some(1.4),
        ),
        make_seg(
            0,
            1500,
            "en",
            "hahaha haha haha haha haha",
            Some(0.05),
            Some(1.3),
        ),
        make_seg(0, 1200, "ja", "大丈夫ですか？", Some(0.05), Some(1.0)),
        make_seg(0, 1200, "vi", "Không sao đâu.", Some(0.05), Some(1.0)),
        make_seg(0, 1200, "en", "Hello world", Some(0.05), Some(1.0)),
        // Edge cases: NaN/Inf metadata should not panic or falsely keep/drop valid text
        AsrSegment {
            start_ms: 1200,
            end_ms: 2000,
            language: "ja".to_string(),
            text: "大丈夫ですか？".to_string(),
            avg_logprob: Some(f32::NAN),
            no_speech_prob: Some(f32::NAN),
            compression_ratio: Some(f32::INFINITY),
        },
    ];

    let filtered = filter_hallucinations(inputs, 0.15);
    let kept: Vec<&str> = filtered.iter().map(|s| s.text.as_str()).collect();
    assert_eq!(
        kept,
        vec![
            "大丈夫ですか？",
            "Không sao đâu.",
            "Hello world",
            "大丈夫ですか？"
        ]
    );
    assert!(has_repetition_loop("hahaha haha haha haha haha"));
    assert!(has_repetition_loop("ええええええええ"));
    assert!(has_repetition_loop(
        "ありがとうございますありがとうございますありがとうございますありがとうございます"
    ));
    assert!(!has_repetition_loop("大丈夫ですか？"));
    assert!(!has_repetition_loop("Không sao đâu."));
    assert!(!has_repetition_loop("Hello world"));
}

#[tokio::test]
async fn empirical_eof_crash_recovery_and_persistent_failure() {
    let temp = TempDirGuard::new("eof_recovery");
    let root = temp.path();
    let marker = root.join("first_crash_done.flag");
    let worker_py = root.join("flaky_eof_worker.py");
    let script = format!(
        r#"import json, os, sys
marker = {marker_repr}
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    req = json.loads(line)
    rid = req.get("id")
    cmd = req.get("cmd")
    if cmd == "transcribe" and not os.path.exists(marker):
        with open(marker, "w", encoding="utf-8") as f:
            f.write("crashed")
        # Simulate sudden EOF / crash without writing response
        sys.exit(1)
    if cmd == "ping":
        sys.stdout.write(json.dumps({{"id": rid, "ok": True, "pong": True, "cuda_device_count": 0, "default_device": "cpu"}}) + "\n")
    elif cmd == "transcribe":
        sys.stdout.write(json.dumps({{
            "id": rid, "ok": True, "language": "ja",
            "active_device": "cpu", "compute_type": "int8", "fallback_reason": None,
            "segments": [{{"start_ms": 100, "end_ms": 900, "language": "ja", "text": "再起動後に成功しました。", "avg_logprob": -0.1, "no_speech_prob": 0.02, "compression_ratio": 1.0}}]
        }}) + "\n")
    elif cmd == "shutdown":
        sys.stdout.write(json.dumps({{"id": rid, "ok": True, "shutdown": True}}) + "\n")
        sys.stdout.flush()
        break
    sys.stdout.flush()
"#,
        marker_repr = serde_json::to_string(marker.to_str().unwrap()).unwrap()
    );
    std::fs::write(&worker_py, script).unwrap();

    let cfg = workspace_config(DevicePreference::Cpu);
    let dm = DeviceManager::new(&cfg);
    let mut fw_cfg = FasterWhisperConfig::with_single_model(&cfg, DEFAULT_ASR_MODEL_FAST).unwrap();
    fw_cfg.worker_script = worker_py;
    fw_cfg.max_restart_attempts = 3;
    let adapter = FasterWhisperWorkerAdapter::new(fw_cfg, dm);

    let pcm = vec![0.2_f32; 32_000];
    let segs = adapter
        .transcribe_chunk(&pcm, &[TimeRangeMs::new(0, 1_500)], 12_000, "ja")
        .await
        .expect("worker should auto-restart after EOF crash");
    assert_eq!(segs.len(), 1);
    assert_eq!(segs[0].start_ms, 12_100);
    assert_eq!(segs[0].end_ms, 12_900);
    assert_eq!(segs[0].text, "再起動後に成功しました。");
    assert!(adapter.is_healthy());
    adapter.shutdown().await;

    // Persistent EOF worker exhausts retries cleanly without hanging
    let always_eof = root.join("always_eof_worker.py");
    std::fs::write(&always_eof, "import sys\nsys.exit(2)\n").unwrap();
    let dm2 = DeviceManager::new(&cfg);
    let mut fw_cfg2 = FasterWhisperConfig::with_single_model(&cfg, DEFAULT_ASR_MODEL_FAST).unwrap();
    fw_cfg2.worker_script = always_eof;
    fw_cfg2.max_restart_attempts = 2;
    let adapter2 = FasterWhisperWorkerAdapter::new(fw_cfg2, dm2);
    let err = adapter2
        .ping()
        .await
        .expect_err("persistent EOF must return error after retries");
    assert!(matches!(err, SubError::UpstreamFailure { .. }));
    assert!(!adapter2.is_healthy());
}

#[tokio::test]
async fn empirical_whisper_cpp_mock_cli_edge_cases() {
    let temp = TempDirGuard::new("wcpp_edge");
    let root = temp.path();
    let mock_cli = root.join("mock_wcpp.py");
    let model = root.join("ggml-tiny.bin");
    std::fs::write(&model, b"dummy").unwrap();

    let py = r#"import json, sys
args = sys.argv[1:]
assert "--no-context" in args, f"missing --no-context: {args}"
mode = "ok"
if "-l" in args:
    lang = args[args.index("-l") + 1]
else:
    lang = "auto"
sys.stdout.write(json.dumps({
    "result": {"language": "ja" if lang == "auto" else lang},
    "transcription": [
        {"offsets": {"from": 200, "to": 1000}, "text": " 大丈夫ですか？ "}
    ]
}, ensure_ascii=False))
"#;
    std::fs::write(&mock_cli, py).unwrap();

    let cfg = workspace_config(DevicePreference::Cpu);
    let mut wcfg = WhisperCppConfig::new(cfg.python_exe.clone(), model.clone(), root.join("tmp"));
    wcfg.extra_prefix_args = vec![mock_cli.to_string_lossy().into_owned()];
    let adapter = WhisperCppAdapter::new(wcfg);

    let pcm = vec![0.15_f32; 32_000];
    let segs = adapter
        .transcribe_chunk(&pcm, &[TimeRangeMs::new(250, 1_500)], 12_000, "")
        .await
        .expect("whisper.cpp mock empty lang -> auto");
    assert_eq!(segs.len(), 1);
    assert_eq!(segs[0].start_ms, 12_450);
    assert_eq!(segs[0].end_ms, 13_250);
    assert_eq!(segs[0].text, "大丈夫ですか？");

    // Non-zero exit code -> WHISPER_CPP_FAILED
    let fail_cli = root.join("fail_wcpp.py");
    std::fs::write(
        &fail_cli,
        "import sys\nsys.stderr.write('boom')\nsys.exit(1)\n",
    )
    .unwrap();
    let mut fail_cfg = WhisperCppConfig::new(cfg.python_exe, model, root.join("tmp2"));
    fail_cfg.extra_prefix_args = vec![fail_cli.to_string_lossy().into_owned()];
    let fail_adapter = WhisperCppAdapter::new(fail_cfg);
    let err = fail_adapter
        .transcribe_chunk(&pcm, &[TimeRangeMs::new(0, 1_000)], 0, "ja")
        .await
        .expect_err("non-zero whisper-cli exit should fail");
    assert!(matches!(err, SubError::UpstreamFailure { .. }));
}

#[tokio::test]
async fn empirical_real_cuda_and_cpu_ja_en_auto_noise_and_runtime_switch() {
    let cfg_auto = workspace_config(DevicePreference::Auto);
    let base_fw_cfg =
        FasterWhisperConfig::from_app_config(&cfg_auto).expect("discover asr_worker.py");

    let fixture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("ja_speech.mp3");
    let ja_core = decode_audio_16k(&fixture_path, &cfg_auto)
        .await
        .expect("decode ja_speech.mp3");
    let mut ja_padded = vec![0.0_f32; 16_000];
    ja_padded.extend_from_slice(&ja_core);
    ja_padded.extend_from_slice(&vec![0.0_f32; 16_000]);

    let temp = TempDirGuard::new("real_cuda_cpu");
    let en_core = generate_sapi_english_pcm(temp.path(), &cfg_auto)
        .await
        .expect("generate SAPI English PCM");
    let mut en_padded = vec![0.0_f32; 16_000];
    en_padded.extend_from_slice(&en_core);
    en_padded.extend_from_slice(&vec![0.0_f32; 16_000]);

    let vad = EnergyVadDetector::default();
    let (ja_clean, ja_ranges) = isolate_and_detect_speech(&vad, &ja_padded)
        .await
        .expect("VAD ja");
    let (en_clean, en_ranges) = isolate_and_detect_speech(&vad, &en_padded)
        .await
        .expect("VAD en");
    assert!(!ja_ranges.is_empty());
    assert!(!en_ranges.is_empty());

    // Low-energy white noise (RMS ~ 0.0023 > ZERO_ENERGY_RMS_THRESHOLD, so it actually reaches Whisper!)
    let low_noise = deterministic_white_noise(32_000, 0.004);
    let explicit_noise_range = [TimeRangeMs::new(0, 2_000)];
    let pure_silence = vec![0.0_f32; 32_000];

    // --- Part A: CUDA (Auto) with kotoba-whisper-v2.0-faster + faster-whisper-small + runtime CUDA <-> CPU switch ---
    let dm_runtime = DeviceManager::new(&cfg_auto);
    let mut dual_cfg = base_fw_cfg.clone();
    dual_cfg.model_multi = DEFAULT_ASR_MODEL_FAST.to_string(); // Systran/faster-whisper-small
    let adapter = FasterWhisperWorkerAdapter::new(dual_cfg.clone(), dm_runtime.clone());

    let ping = adapter.ping().await.expect("ping real worker");
    assert!(ping.default_device == "cuda" || ping.default_device == "cpu");

    // A1. Japanese clip on CUDA with chunk_offset_ms = 12_000
    let ja_dev = adapter.warmup_language("ja").await.expect("warmup ja");
    let ja_cuda_segs = adapter
        .transcribe_chunk(&ja_clean, &ja_ranges, 12_000, "ja")
        .await
        .expect("ja transcribe on active device");
    assert!(!ja_cuda_segs.is_empty());
    assert!(
        ja_cuda_segs.iter().all(|s| s.start_ms >= 12_000),
        "all ja segments must align >= 12_000, got {ja_cuda_segs:?}"
    );
    assert!(ja_cuda_segs.iter().all(|s| !has_repetition_loop(&s.text)));

    // A2. English clip with language = "auto" (multi-language extensibility check!)
    let en_auto_segs = adapter
        .transcribe_chunk(&en_clean, &en_ranges, 12_000, "auto")
        .await
        .expect("en transcribe with language=auto");
    assert!(!en_auto_segs.is_empty());
    assert!(en_auto_segs.iter().all(|s| s.start_ms >= 12_000));
    assert!(en_auto_segs.iter().any(|s| s.language == "en"));
    let en_auto_text: String = en_auto_segs
        .iter()
        .map(|s| s.text.as_str())
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase();
    assert!(
        en_auto_text.contains("hello")
            || en_auto_text.contains("world")
            || en_auto_text.contains("subtitle")
            || en_auto_text.contains("language"),
        "unexpected auto-detected English text: {en_auto_text:?}"
    );

    // A3. Explicit low-energy white-noise & silence slices passed directly in speech_ranges -> 0 repetition loops
    // Also verify VAD gates out low-energy white noise completely.
    let (_noise_clean, noise_vad_ranges) = isolate_and_detect_speech(&vad, &low_noise)
        .await
        .expect("VAD on low-energy white noise");
    assert!(
        noise_vad_ranges.is_empty(),
        "VAD should gate out low-energy white noise, got {noise_vad_ranges:?}"
    );
    let ja_noise_segs = adapter
        .transcribe_chunk(&low_noise, &explicit_noise_range, 0, "ja")
        .await
        .expect("white noise ja");
    assert!(
        ja_noise_segs.iter().all(|s| !has_repetition_loop(&s.text)),
        "expected 0 hallucinated repetition loops on low-energy white noise (ja), got {ja_noise_segs:?}"
    );
    let very_quiet_noise = deterministic_white_noise(32_000, 0.0005);
    let ja_quiet_noise_segs = adapter
        .transcribe_chunk(&very_quiet_noise, &explicit_noise_range, 0, "ja")
        .await
        .expect("very quiet white noise ja");
    assert!(
        ja_quiet_noise_segs
            .iter()
            .all(|s| !has_repetition_loop(&s.text)),
        "expected 0 hallucinated repetition loops on very quiet white noise (ja), got {ja_quiet_noise_segs:?}"
    );
    let sil_explicit_segs = adapter
        .transcribe_chunk(&pure_silence, &explicit_noise_range, 0, "en")
        .await
        .expect("explicit silence range");
    assert!(sil_explicit_segs.is_empty());

    // A4. Runtime DeviceManager::set_preference switching CUDA <-> CPU
    let cpu_status = dm_runtime.set_preference(DevicePreference::Cpu);
    assert_eq!(cpu_status.active_device, ActiveDevice::Cpu);

    let ja_cpu_switched = adapter
        .transcribe_chunk(&ja_clean, &ja_ranges, 12_000, "ja")
        .await
        .expect("ja transcribe after runtime switch to Cpu");
    assert!(!ja_cpu_switched.is_empty());
    assert!(ja_cpu_switched.iter().all(|s| s.start_ms >= 12_000));
    assert_eq!(
        dm_runtime.engine_health(EngineKind::Asr).active_device,
        ActiveDevice::Cpu
    );

    let en_cpu_switched = adapter
        .transcribe_chunk(&en_clean, &en_ranges, 0, "en")
        .await
        .expect("en transcribe after runtime switch to Cpu");
    assert!(!en_cpu_switched.is_empty());
    assert_eq!(
        dm_runtime.engine_health(EngineKind::Asr).active_device,
        ActiveDevice::Cpu
    );

    // Switch back to Auto (CUDA if available on host)
    let restored_status = dm_runtime.set_preference(DevicePreference::Auto);
    let ja_restored = adapter
        .transcribe_chunk(&ja_clean, &ja_ranges, 12_000, "ja")
        .await
        .expect("ja transcribe after switching back to Auto");
    assert!(!ja_restored.is_empty());
    assert!(ja_restored.iter().all(|s| s.start_ms >= 12_000));
    assert_eq!(
        dm_runtime.engine_health(EngineKind::Asr).active_device,
        restored_status.active_device
    );
    assert_eq!(
        restored_status.active_device, ja_dev,
        "restored Auto device should match initial Auto device"
    );

    adapter.shutdown().await;

    // --- Part B: Start directly in forced DevicePreference::Cpu, then switch Cpu -> Auto (respawn with --cuda-dll-dir) ---
    let cfg_cpu = workspace_config(DevicePreference::Cpu);
    let dm_cpu_first = DeviceManager::new(&cfg_cpu);
    assert_eq!(dm_cpu_first.active_device(), ActiveDevice::Cpu);
    let cpu_first_adapter = FasterWhisperWorkerAdapter::new(dual_cfg, dm_cpu_first.clone());

    let kotoba_cpu_dev = cpu_first_adapter
        .warmup_language("ja")
        .await
        .expect("kotoba-whisper forced CPU warmup");
    assert_eq!(kotoba_cpu_dev, ActiveDevice::Cpu);

    let kotoba_cpu_segs = cpu_first_adapter
        .transcribe_chunk(&ja_clean, &ja_ranges, 12_000, "ja")
        .await
        .expect("kotoba-whisper forced CPU ja transcribe");
    assert!(!kotoba_cpu_segs.is_empty());
    assert!(kotoba_cpu_segs.iter().all(|s| s.start_ms >= 12_000));
    assert!(kotoba_cpu_segs
        .iter()
        .all(|s| !has_repetition_loop(&s.text)));

    let noise_cpu_segs = cpu_first_adapter
        .transcribe_chunk(&low_noise, &explicit_noise_range, 0, "en")
        .await
        .expect("white noise forced CPU en");
    assert!(
        noise_cpu_segs.iter().all(|s| !has_repetition_loop(&s.text)),
        "expected 0 hallucinated repetition loops on low-energy white noise (CPU en), got {noise_cpu_segs:?}"
    );

    // Switch Cpu -> Auto at runtime (triggers worker respawn with --cuda-dll-dir when CUDA is available)
    let auto_after_cpu = dm_cpu_first.set_preference(DevicePreference::Auto);
    let en_after_respawn = cpu_first_adapter
        .transcribe_chunk(&en_clean, &en_ranges, 12_000, "auto")
        .await
        .expect("en auto transcribe after Cpu -> Auto respawn");
    assert!(!en_after_respawn.is_empty());
    assert!(en_after_respawn.iter().all(|s| s.start_ms >= 12_000));
    assert_eq!(
        dm_cpu_first.engine_health(EngineKind::Asr).active_device,
        auto_after_cpu.active_device
    );

    cpu_first_adapter.shutdown().await;
}
