pub mod engine;
pub mod faster_whisper;
pub mod filter;
pub mod mock;
pub mod whisper_cpp;

pub use engine::{
    align_and_filter_segments, slice_vad_speech_ranges, AsrEngine, SpeechSlice,
    ZERO_ENERGY_RMS_THRESHOLD,
};
pub use faster_whisper::{
    discover_asr_worker_script, FasterWhisperConfig, FasterWhisperWorkerAdapter, PingResult,
    DEFAULT_ASR_REQUEST_TIMEOUT, DEFAULT_ASR_WARMUP_TIMEOUT, DEFAULT_MAX_RESTART_ATTEMPTS,
};
pub use filter::{
    filter_hallucinations, has_repetition_loop, should_drop_segment, HIGH_NO_SPEECH_PROB_THRESHOLD,
    LOW_ENERGY_NO_SPEECH_PROB_THRESHOLD, LOW_ENERGY_RMS_THRESHOLD, MAX_COMPRESSION_RATIO,
};
pub use mock::MockAsrAdapter;
pub use whisper_cpp::{
    parse_whisper_cpp_json, WhisperCppAdapter, WhisperCppConfig, DEFAULT_WHISPER_CPP_TIMEOUT,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};
    use std::process::Stdio;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;
    use std::time::Duration;
    use sub_audio::{isolate_and_detect_speech, EnergyVadDetector};
    use sub_config::{
        AppConfig, DiscoveryRoots, ModelDiscovery, DEFAULT_ASR_MODEL_FAST, DEFAULT_ASR_MODEL_JA,
        DEFAULT_ASR_MODEL_MULTI,
    };
    use sub_device::{
        CudaRuntimeProbe, DeviceManager, DeviceProbeBackend, EngineKind, GpuInfo,
        HardwareProbeReport,
    };
    use sub_types::{ActiveDevice, AsrSegment, DevicePreference, SubError, TimeRangeMs};

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

    struct TempTestDir {
        path: PathBuf,
    }

    impl TempTestDir {
        fn new(prefix: &str) -> Self {
            let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "sub_asr_{prefix}_{}_{}",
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

    impl Drop for TempTestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    struct MockProbeBackend {
        report: HardwareProbeReport,
    }

    impl DeviceProbeBackend for MockProbeBackend {
        fn probe(&self, _runtime_dir: &Path) -> HardwareProbeReport {
            self.report.clone()
        }
    }

    fn full_cuda_report(runtime_dir: &Path) -> HardwareProbeReport {
        HardwareProbeReport {
            gpu: Some(GpuInfo {
                name: "NVIDIA RTX 2000 Ada Generation Laptop GPU".to_string(),
                vram_mb: Some(8188),
                driver_version: Some("621.47".to_string()),
            }),
            nvidia_smi_detail: None,
            nvcuda_loadable: true,
            nvcuda_detail: None,
            cuda_runtime: CudaRuntimeProbe {
                cuda_dll_dir: Some(runtime_dir.join("cuda")),
                cublas_loadable: true,
                cudart_loadable: true,
                detail: None,
            },
            llama_cuda_exe: Some(runtime_dir.join("llama_cuda").join("llama-server.exe")),
            llama_cpu_exe: Some(runtime_dir.join("llama_cpu").join("llama-server.exe")),
        }
    }

    fn make_segment(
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

    #[tokio::test]
    async fn vad_gating_empty_speech_ranges_and_zero_energy_skip_engine() {
        let mock = MockAsrAdapter::new("mock-whisper", "ja");
        let speech_pcm = vec![0.25_f32; 32_000];

        // 1. Empty speech_ranges -> returns Ok(vec![]) immediately with 0 calls
        let res = mock
            .transcribe_chunk(&speech_pcm, &[], 5_000, "ja")
            .await
            .expect("empty VAD ranges should succeed");
        assert!(res.is_empty());
        assert_eq!(mock.call_count(), 0);

        // 2. Non-empty speech_ranges over pure zero-energy PCM -> skipped cleanly with 0 calls
        let zero_pcm = vec![0.0_f32; 32_000];
        let res_zero = mock
            .transcribe_chunk(&zero_pcm, &[TimeRangeMs::new(0, 2_000)], 0, "ja")
            .await
            .expect("zero energy slice should succeed");
        assert!(res_zero.is_empty());
        assert_eq!(mock.call_count(), 0);

        // 3. FasterWhisperWorkerAdapter with broken worker path still short-circuits on empty VAD
        let temp = TempTestDir::new("vad_gate_fw");
        let cfg = AppConfig {
            device: DevicePreference::Cpu,
            runtime_dir: temp.path().join("runtime"),
            ..AppConfig::default()
        };
        let dm = DeviceManager::with_backend(
            &cfg,
            Arc::new(MockProbeBackend {
                report: HardwareProbeReport::default(),
            }),
        );
        let fw = FasterWhisperWorkerAdapter::new(
            FasterWhisperConfig {
                python_exe: PathBuf::from("missing_python_never_invoked"),
                worker_script: PathBuf::from("missing_worker_never_invoked.py"),
                model_ja: DEFAULT_ASR_MODEL_JA.to_string(),
                model_multi: DEFAULT_ASR_MODEL_MULTI.to_string(),
                model_fast: DEFAULT_ASR_MODEL_FAST.to_string(),
                use_fast_for_multi: false,
                model_discovery: ModelDiscovery::default(),
                request_timeout: Duration::from_secs(5),
                warmup_timeout: Duration::from_secs(5),
                max_restart_attempts: 1,
            },
            dm,
        );
        let fw_empty = fw
            .transcribe_chunk(&speech_pcm, &[], 0, "ja")
            .await
            .expect("empty VAD must not spawn worker");
        assert!(fw_empty.is_empty());

        // 4. WhisperCppAdapter with missing CLI still short-circuits on empty VAD
        let wcpp = WhisperCppAdapter::new(WhisperCppConfig::new(
            PathBuf::from("missing_whisper_cli.exe"),
            PathBuf::from("missing_model.bin"),
            temp.path().join("tmp"),
        ));
        let wcpp_empty = wcpp
            .transcribe_chunk(&speech_pcm, &[], 0, "ja")
            .await
            .expect("empty VAD must not invoke whisper-cli");
        assert!(wcpp_empty.is_empty());
    }

    #[tokio::test]
    async fn vad_slicing_bounds_clamping_and_timestamp_alignment() {
        let pcm = vec![0.15_f32; 48_000]; // 3_000 ms @ 16 kHz

        // Unsorted + inverted + out-of-bounds end_ms
        let slices = slice_vad_speech_ranges(
            &pcm,
            &[
                TimeRangeMs::new(2_500, 9_999), // clamped to [2_500, 3_000]
                TimeRangeMs::new(1_200, 1_000), // inverted -> skipped
                TimeRangeMs::new(500, 1_500),
            ],
        );
        assert_eq!(slices.len(), 2);
        assert_eq!(slices[0].range, TimeRangeMs::new(500, 1_500));
        assert_eq!(slices[0].pcm.len(), 16_000);
        assert_eq!(slices[1].range, TimeRangeMs::new(2_500, 3_000));
        assert_eq!(slices[1].pcm.len(), 8_000);

        let mock = MockAsrAdapter::new("mock-ja", "ja");
        mock.push_response(Ok(vec![make_segment(
            120,
            880,
            "ja",
            "最初のセリフです。",
            Some(0.05),
            Some(1.0),
        )]));
        mock.push_response(Ok(vec![make_segment(
            50,
            900, // exceeds 500ms slice duration -> clamped to 500
            "ja",
            "次のセリフです。",
            Some(0.04),
            Some(1.1),
        )]));

        let out = mock
            .transcribe_chunk(
                &pcm,
                &[TimeRangeMs::new(2_500, 9_999), TimeRangeMs::new(500, 1_500)],
                60_000,
                "ja",
            )
            .await
            .expect("aligned transcription");

        assert_eq!(mock.call_count(), 2);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].start_ms, 60_620);
        assert_eq!(out[0].end_ms, 61_380);
        assert_eq!(out[0].text, "最初のセリフです。");

        assert_eq!(out[1].start_ms, 62_550);
        assert_eq!(out[1].end_ms, 63_000);
        assert_eq!(out[1].text, "次のセリフです。");
    }

    #[test]
    fn anti_hallucination_and_repetition_loop_filter_cases() {
        let mut candidates = vec![
            // Dropped cases:
            make_segment(0, 500, "ja", "", Some(0.1), Some(1.0)),
            make_segment(0, 500, "ja", "   \t\n ", Some(0.1), Some(1.0)),
            make_segment(0, 500, "ja", "。。。！？…♪", Some(0.1), Some(1.0)),
            make_segment(0, 1000, "ja", "ええええええええ", Some(0.1), Some(1.2)),
            make_segment(0, 1000, "ja", "はははははははははは", Some(0.1), Some(1.2)),
            make_segment(
                0,
                2000,
                "ja",
                "ありがとうございますありがとうございますありがとうございますありがとうございます",
                Some(0.1),
                Some(1.5),
            ),
            make_segment(
                0,
                2000,
                "ja",
                "ありがとう、ありがとう、ありがとう、ありがとう",
                Some(0.1),
                Some(1.5),
            ),
            make_segment(0, 1500, "en", "hahahahaha", Some(0.1), Some(1.2)),
            make_segment(0, 1500, "en", "blahblahblahblah", Some(0.1), Some(1.2)),
            make_segment(
                0,
                1500,
                "en",
                "Normal sentence with bad compression ratio",
                Some(0.1),
                Some(2.45),
            ),
            make_segment(0, 1500, "ja", "高無音確率セグメント", Some(0.88), Some(1.1)),
            // Kept cases:
            make_segment(
                0,
                2000,
                "ja",
                "おはようございます。今日はいい天気ですね。",
                Some(0.05),
                Some(1.05),
            ),
            make_segment(
                2000,
                3500,
                "ja",
                "ええ、そうですね。ありがとうございます！",
                Some(0.08),
                Some(1.1),
            ),
            make_segment(
                3500,
                5000,
                "vi",
                "Cảm ơn anh nhiều lắm, hôm nay trời đẹp quá.",
                Some(0.04),
                Some(1.1),
            ),
            make_segment(
                5000,
                6500,
                "en",
                "Hello, welcome to the subtitle translation pipeline.",
                Some(0.03),
                Some(1.15),
            ),
        ];

        // At normal speech RMS (0.15):
        let kept_normal = filter_hallucinations(candidates.clone(), 0.15);
        let texts: Vec<&str> = kept_normal.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(
            texts,
            vec![
                "おはようございます。今日はいい天気ですね。",
                "ええ、そうですね。ありがとうございます！",
                "Cảm ơn anh nhiều lắm, hôm nay trời đẹp quá.",
                "Hello, welcome to the subtitle translation pipeline.",
            ]
        );

        // Low-energy silence artifact & low-energy no_speech_prob > 0.65:
        candidates.push(make_segment(
            0,
            1000,
            "ja",
            "ご視聴ありがとうございました。",
            Some(0.55),
            Some(1.0),
        ));
        let low_energy_seg =
            make_segment(1000, 2000, "ja", "かすかなノイズ", Some(0.70), Some(1.0));
        let filtered_near_silence = filter_hallucinations(
            vec![
                make_segment(
                    0,
                    1000,
                    "ja",
                    "ご視聴ありがとうございました。",
                    Some(0.55),
                    Some(1.0),
                ),
                low_energy_seg,
            ],
            0.004,
        );
        assert!(
            filtered_near_silence.is_empty(),
            "near-silence hallucination artifacts must be dropped, got {filtered_near_silence:?}"
        );

        // Spoken "ご視聴ありがとうございました。" with genuine speech energy & low no_speech_prob is kept!
        let spoken_outro = filter_hallucinations(
            vec![make_segment(
                0,
                1500,
                "ja",
                "ご視聴ありがとうございました。",
                Some(0.05),
                Some(1.0),
            )],
            0.12,
        );
        assert_eq!(spoken_outro.len(), 1);
    }

    #[tokio::test]
    async fn whisper_cpp_adapter_mock_cli_verifies_no_context_and_json_parsing() {
        let temp = TempTestDir::new("whisper_cpp");
        let root = temp.path();
        let mock_cli = root.join("mock_whisper_cli.py");
        let model_file = root.join("ggml-small.bin");
        let args_log = root.join("captured_args.json");
        std::fs::write(&model_file, b"ggml-dummy").expect("write dummy model");

        let py_script = format!(
            r#"import json, sys, wave
args = sys.argv[1:]
with open({args_log_repr}, "w", encoding="utf-8") as f:
    json.dump(args, f)
assert "--no-context" in args, f"missing --no-context in {{args}}"
assert "-oj" in args, f"missing -oj in {{args}}"
wav_idx = args.index("-f") + 1
wav_path = args[wav_idx]
with wave.open(wav_path, "rb") as wf:
    assert wf.getnchannels() == 1
    assert wf.getframerate() == 16000
    assert wf.getsampwidth() == 2
    assert wf.getnframes() > 0
out = {{
    "result": {{"language": "ja"}},
    "transcription": [
        {{"offsets": {{"from": 100, "to": 900}}, "text": " テスト音声です。 "}},
        {{"offsets": {{"from": 900, "to": 1400}}, "text": "ええええええええ"}}
    ]
}}
sys.stdout.write(json.dumps(out, ensure_ascii=False))
"#,
            args_log_repr = serde_json::to_string(args_log.to_str().unwrap()).unwrap()
        );
        std::fs::write(&mock_cli, py_script).expect("write mock whisper-cli script");

        let app_cfg = AppConfig::default();
        let mut cfg =
            WhisperCppConfig::new(app_cfg.python_exe.clone(), model_file, root.join("tmp"));
        cfg.extra_prefix_args = vec![mock_cli.to_string_lossy().into_owned()];
        let adapter = WhisperCppAdapter::new(cfg);
        adapter.warmup().await.expect("mock whisper-cli warmup");

        let pcm = vec![0.2_f32; 32_000];
        let segs = adapter
            .transcribe_chunk(&pcm, &[TimeRangeMs::new(500, 1_800)], 10_000, "ja")
            .await
            .expect("mock whisper-cli transcribe");

        assert_eq!(segs.len(), 1, "repetition loop segment should be filtered");
        assert_eq!(segs[0].start_ms, 10_600);
        assert_eq!(segs[0].end_ms, 11_400);
        assert_eq!(segs[0].language, "ja");
        assert_eq!(segs[0].text, "テスト音声です。");

        let captured: Vec<String> =
            serde_json::from_str(&std::fs::read_to_string(&args_log).expect("read captured args"))
                .expect("parse args json");
        assert!(captured.iter().any(|a| a == "--no-context"));
        assert!(captured.windows(2).any(|w| w == ["-l", "ja"]));
        assert!(captured.windows(2).any(|w| w == ["-of", "-"]));
        assert!(captured.iter().any(|a| a == "-oj"));

        // Missing binary cleanly returns ServiceUnavailable
        let missing = WhisperCppAdapter::new(WhisperCppConfig::new(
            root.join("does_not_exist_whisper_cli.exe"),
            root.join("ggml-small.bin"),
            root.join("tmp"),
        ));
        let err = missing
            .warmup()
            .await
            .expect_err("missing cli should error");
        assert!(matches!(err, SubError::ServiceUnavailable { .. }));
    }

    #[tokio::test]
    async fn faster_whisper_model_resolution_and_runtime_cuda_fallback_handling() {
        let temp = TempTestDir::new("fw_fallback");
        let root = temp.path();
        let runtime_dir = root.join("runtime");
        let hf_hub = root.join("hf_hub");

        let ja_snap = hf_hub
            .join("models--kotoba-tech--kotoba-whisper-v2.0-faster")
            .join("snapshots")
            .join("rev_ja");
        let multi_snap = hf_hub
            .join("models--mobiuslabsgmbh--faster-whisper-large-v3-turbo")
            .join("snapshots")
            .join("rev_multi");
        std::fs::create_dir_all(&ja_snap).unwrap();
        std::fs::create_dir_all(&multi_snap).unwrap();
        std::fs::write(ja_snap.join("model.bin"), b"ct2").unwrap();
        std::fs::write(multi_snap.join("model.bin"), b"ct2").unwrap();

        let discovery = ModelDiscovery::discover_in(DiscoveryRoots {
            base_dir: root.to_path_buf(),
            runtime_dir: runtime_dir.clone(),
            hf_hub_dirs: vec![hf_hub],
            python_exe: None,
        });

        // Synthetic worker simulating runtime CUDA OOM fallback -> CPU int8
        let mock_worker = root.join("mock_asr_fallback_worker.py");
        let worker_py = r#"import json, sys
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    req = json.loads(line)
    cmd = req.get("cmd")
    rid = req.get("id")
    if cmd == "ping":
        sys.stdout.write(json.dumps({"id": rid, "ok": True, "pong": True, "cuda_device_count": 1, "default_device": "cuda"}) + "\n")
    elif cmd == "warmup":
        sys.stdout.write(json.dumps({
            "id": rid, "ok": True, "model": req.get("model"),
            "active_device": "cpu", "compute_type": "int8",
            "fallback_reason": "CUDA out of memory during model load"
        }) + "\n")
    elif cmd == "transcribe":
        sys.stdout.write(json.dumps({
            "id": rid, "ok": True, "language": "ja",
            "active_device": req.get("device"), "compute_type": req.get("compute_type"),
            "fallback_reason": None,
            "segments": [{
                "start_ms": 50, "end_ms": 800, "language": "ja",
                "text": "フォールバック成功。", "avg_logprob": -0.1,
                "no_speech_prob": 0.02, "compression_ratio": 1.0
            }]
        }) + "\n")
    elif cmd == "shutdown":
        sys.stdout.write(json.dumps({"id": rid, "ok": True, "shutdown": True}) + "\n")
        sys.stdout.flush()
        break
    sys.stdout.flush()
"#;
        std::fs::write(&mock_worker, worker_py).unwrap();

        let app_cfg = AppConfig {
            device: DevicePreference::Auto,
            runtime_dir: runtime_dir.clone(),
            ..AppConfig::default()
        };
        let dm = DeviceManager::with_backend(
            &app_cfg,
            Arc::new(MockProbeBackend {
                report: full_cuda_report(&runtime_dir),
            }),
        );
        assert_eq!(dm.active_device(), ActiveDevice::Cuda);

        let fw_cfg = FasterWhisperConfig {
            python_exe: app_cfg.python_exe.clone(),
            worker_script: mock_worker,
            model_ja: DEFAULT_ASR_MODEL_JA.to_string(),
            model_multi: DEFAULT_ASR_MODEL_MULTI.to_string(),
            model_fast: DEFAULT_ASR_MODEL_FAST.to_string(),
            use_fast_for_multi: false,
            model_discovery: discovery,
            request_timeout: Duration::from_secs(10),
            warmup_timeout: Duration::from_secs(10),
            max_restart_attempts: 2,
        };
        let adapter = FasterWhisperWorkerAdapter::new(fw_cfg, dm.clone());

        // Check language-based model resolution uses local HF snapshot paths
        let (ja_id, ja_path) = adapter.resolve_model_for_language("ja");
        assert_eq!(ja_id, DEFAULT_ASR_MODEL_JA);
        assert_eq!(PathBuf::from(ja_path), ja_snap);

        let (en_id, en_path) = adapter.resolve_model_for_language("en");
        assert_eq!(en_id, DEFAULT_ASR_MODEL_MULTI);
        assert_eq!(PathBuf::from(en_path), multi_snap);

        // Warmup triggers CUDA -> CPU fallback notification in DeviceManager
        adapter.warmup().await.expect("warmup with fallback");
        let status = dm.status();
        assert_eq!(status.active_device, ActiveDevice::Cpu);
        assert_eq!(
            status.fallback_reason.as_deref(),
            Some("CUDA out of memory during model load")
        );
        let asr_health = dm.engine_health(EngineKind::Asr);
        assert!(asr_health.ready);
        assert_eq!(asr_health.active_device, ActiveDevice::Cpu);

        // Subsequent transcribe uses CPU cleanly
        let pcm = vec![0.2_f32; 32_000];
        let segs = adapter
            .transcribe_chunk(&pcm, &[TimeRangeMs::new(0, 1_500)], 2_000, "ja")
            .await
            .expect("transcribe after fallback");
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].start_ms, 2_050);
        assert_eq!(segs[0].end_ms, 2_800);
        assert_eq!(segs[0].text, "フォールバック成功。");

        adapter.shutdown().await;
    }

    async fn decode_audio_file_to_16k_f32(path: &Path, config: &AppConfig) -> Option<Vec<f32>> {
        let mut ff_cmd = tokio::process::Command::new(&config.ffmpeg_exe);
        ff_cmd
            .args([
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
        ff_cmd.creation_flags(0x0800_0000);

        let ff_out = tokio::time::timeout(Duration::from_secs(15), ff_cmd.output())
            .await
            .ok()?
            .ok()?;
        if !ff_out.status.success() {
            return None;
        }
        let samples: Vec<f32> = ff_out
            .stdout
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        (!samples.is_empty()).then_some(samples)
    }

    async fn generate_windows_sapi_english_pcm(
        temp_dir: &Path,
        config: &AppConfig,
    ) -> Option<Vec<f32>> {
        let wav_path = temp_dir.join("sapi_en.wav");
        let ps_path = temp_dir.join("make_tts_en.ps1");
        let ps_script = format!(
            "Add-Type -AssemblyName System.Speech\r\n\
             $s = New-Object System.Speech.Synthesis.SpeechSynthesizer\r\n\
             $s.SetOutputToWaveFile(\"{}\")\r\n\
             $s.Speak(\"Hello, welcome to the subtitle translation pipeline test.\")\r\n\
             $s.Dispose()\r\n",
            wav_path.display()
        );
        std::fs::write(&ps_path, ps_script).ok()?;

        let mut ps_cmd = tokio::process::Command::new("powershell");
        ps_cmd
            .args([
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
        ps_cmd.creation_flags(0x0800_0000);

        let ps_out = tokio::time::timeout(Duration::from_secs(15), ps_cmd.output())
            .await
            .ok()?
            .ok()?;
        if !ps_out.status.success() || !wav_path.is_file() {
            return None;
        }
        decode_audio_file_to_16k_f32(&wav_path, config).await
    }

    #[tokio::test]
    async fn real_faster_whisper_small_and_kotoba_japanese_integration() {
        let mut config = AppConfig::default();
        if !config.runtime_dir.is_dir() {
            let workspace_runtime = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("..")
                .join("..")
                .join("runtime");
            if workspace_runtime.is_dir() {
                config.runtime_dir = workspace_runtime;
            }
        }
        let Some(base_fw_cfg) = FasterWhisperConfig::from_app_config(&config) else {
            panic!("expected workers/asr_worker.py to be discoverable");
        };

        // Ensure pre-cached models exist before running real model integration assertions
        let has_small = base_fw_cfg
            .model_discovery
            .resolve_ct2_model_path(DEFAULT_ASR_MODEL_FAST)
            .is_some();
        let has_kotoba = base_fw_cfg
            .model_discovery
            .resolve_ct2_model_path(DEFAULT_ASR_MODEL_JA)
            .is_some();
        assert!(
            has_small && has_kotoba,
            "expected cached HF models Systran/faster-whisper-small ({has_small}) and kotoba-tech/kotoba-whisper-v2.0-faster ({has_kotoba})"
        );

        let dm = DeviceManager::new(&config);
        let expected_device = dm.active_device();

        // 1. Test Systran/faster-whisper-small on real English SAPI speech + silence/noise
        let mut small_cfg = base_fw_cfg.clone();
        small_cfg.model_multi = DEFAULT_ASR_MODEL_FAST.to_string();
        let small_adapter = FasterWhisperWorkerAdapter::new(small_cfg, dm.clone());

        let ping = small_adapter.ping().await.expect("asr_worker ping");
        assert!(ping.default_device == "cuda" || ping.default_device == "cpu");

        let warmed_en_dev = small_adapter
            .warmup_language("en")
            .await
            .expect("faster-whisper-small warmup");
        assert!(
            warmed_en_dev == expected_device || warmed_en_dev == ActiveDevice::Cpu,
            "unexpected active device after warmup: {warmed_en_dev:?}"
        );
        assert!(small_adapter.is_healthy());
        assert!(dm.engine_health(EngineKind::Asr).ready);

        // Silence -> VAD yields [] -> ASR returns []
        let vad = EnergyVadDetector::default();
        let silence = vec![0.0_f32; 32_000];
        let (_clean_sil, sil_ranges) = isolate_and_detect_speech(&vad, &silence)
            .await
            .expect("VAD on silence");
        assert!(sil_ranges.is_empty());
        let sil_segs = small_adapter
            .transcribe_chunk(&silence, &sil_ranges, 0, "en")
            .await
            .expect("silence ASR");
        assert!(sil_segs.is_empty());

        // Real English TTS speech padded with 1.5s leading silence
        let temp = TempTestDir::new("real_asr_tts");
        let en_core = generate_windows_sapi_english_pcm(temp.path(), &config)
            .await
            .expect("generate Windows SAPI English WAV");
        let mut en_padded = vec![0.0_f32; 24_000];
        en_padded.extend_from_slice(&en_core);
        en_padded.extend_from_slice(&vec![0.0_f32; 16_000]);

        let (en_clean, en_ranges) = isolate_and_detect_speech(&vad, &en_padded)
            .await
            .expect("VAD on English TTS");
        assert!(
            !en_ranges.is_empty(),
            "expected VAD speech ranges on English TTS"
        );

        let en_segs = small_adapter
            .transcribe_chunk(&en_clean, &en_ranges, 5_000, "en")
            .await
            .expect("transcribe English TTS with faster-whisper-small");
        assert!(
            !en_segs.is_empty(),
            "expected non-empty English ASR segments"
        );
        let en_joined: String = en_segs
            .iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join(" ")
            .to_ascii_lowercase();
        assert!(
            en_joined.contains("hello")
                || en_joined.contains("subtitle")
                || en_joined.contains("translation")
                || en_joined.contains("pipeline"),
            "unexpected English transcription: {en_joined:?}"
        );
        assert!(
            en_segs[0].start_ms >= 5_500,
            "expected chunk_offset + leading silence alignment, got {:?}",
            en_segs
        );
        for seg in &en_segs {
            assert!(!has_repetition_loop(&seg.text));
        }

        // Crash / force-kill restart resilience
        small_adapter.force_kill_worker_for_test().await;
        assert!(!small_adapter.is_healthy());
        let after_restart = small_adapter
            .transcribe_chunk(&en_clean, &en_ranges, 0, "en")
            .await
            .expect("auto-restart transcription after kill");
        assert!(!after_restart.is_empty());
        assert!(small_adapter.is_healthy());
        small_adapter.shutdown().await;

        // 2. Test kotoba-tech/kotoba-whisper-v2.0-faster on Japanese speech fixture
        let dm_ja = DeviceManager::new(&config);
        let ja_adapter = FasterWhisperWorkerAdapter::new(base_fw_cfg, dm_ja);
        ja_adapter
            .warmup()
            .await
            .expect("kotoba-whisper-v2.0-faster warmup");

        let fixture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("fixtures")
            .join("ja_speech.mp3");
        assert!(
            fixture_path.is_file(),
            "missing Japanese fixture at {}",
            fixture_path.display()
        );
        let ja_core = decode_audio_file_to_16k_f32(&fixture_path, &config)
            .await
            .expect("decode ja_speech.mp3 via ffmpeg");
        let mut ja_padded = vec![0.0_f32; 16_000]; // 1.0s leading silence
        ja_padded.extend_from_slice(&ja_core);
        ja_padded.extend_from_slice(&vec![0.0_f32; 16_000]);

        let (ja_clean, ja_ranges) = isolate_and_detect_speech(&vad, &ja_padded)
            .await
            .expect("VAD on Japanese speech");
        assert!(
            !ja_ranges.is_empty(),
            "expected VAD speech ranges on Japanese fixture"
        );

        let ja_segs = ja_adapter
            .transcribe_chunk(&ja_clean, &ja_ranges, 10_000, "ja")
            .await
            .expect("transcribe Japanese speech with kotoba-whisper-v2.0-faster");
        assert!(
            !ja_segs.is_empty(),
            "expected non-empty Japanese ASR segments"
        );
        let ja_joined: String = ja_segs
            .iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join("");
        assert!(
            ja_joined.contains("おはよう") || ja_joined.contains("天気"),
            "expected Japanese transcription containing おはよう/天気, got {ja_joined:?}"
        );
        assert!(
            ja_segs[0].start_ms >= 10_500,
            "expected chunk_offset (10s) + leading silence alignment, got {:?}",
            ja_segs
        );
        for seg in &ja_segs {
            assert!(!has_repetition_loop(&seg.text));
        }

        ja_adapter.shutdown().await;

        // 3. Test forced CPU fallback mode (--device cpu -> int8) + low-energy noise anti-hallucination
        let mut cpu_config = config.clone();
        cpu_config.device = DevicePreference::Cpu;
        let cpu_dm = DeviceManager::new(&cpu_config);
        assert_eq!(cpu_dm.active_device(), ActiveDevice::Cpu);

        let cpu_fw_cfg =
            FasterWhisperConfig::with_single_model(&cpu_config, DEFAULT_ASR_MODEL_FAST)
                .expect("fast model config");
        let cpu_adapter = FasterWhisperWorkerAdapter::new(cpu_fw_cfg, cpu_dm.clone());
        let cpu_dev = cpu_adapter
            .warmup_language("en")
            .await
            .expect("CPU int8 warmup");
        assert_eq!(cpu_dev, ActiveDevice::Cpu);
        assert_eq!(
            cpu_dm.engine_health(EngineKind::Asr).active_device,
            ActiveDevice::Cpu
        );

        let cpu_en_segs = cpu_adapter
            .transcribe_chunk(&en_clean, &en_ranges, 0, "en")
            .await
            .expect("CPU int8 English transcription");
        assert!(!cpu_en_segs.is_empty());

        // Very quiet hiss passed directly with a manual range must produce zero hallucinated loops
        let quiet_hiss: Vec<f32> = (0..32_000)
            .map(|i| if i % 2 == 0 { 0.0005 } else { -0.0005 })
            .collect();
        let hiss_segs = cpu_adapter
            .transcribe_chunk(&quiet_hiss, &[TimeRangeMs::new(0, 2_000)], 0, "ja")
            .await
            .expect("quiet hiss transcription");
        assert!(
            hiss_segs.is_empty(),
            "expected quiet hiss to produce 0 segments after anti-hallucination filter, got {hiss_segs:?}"
        );

        cpu_adapter.shutdown().await;
    }
}
