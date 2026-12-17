pub mod dsp;
pub mod energy_vad;
pub mod silero;
pub mod vad;

pub use dsp::{
    frame_rms, preprocess_speech_pcm, MAX_SAFE_PEAK, SPEECH_HPF_CUTOFF_HZ, SPEECH_LPF_CUTOFF_HZ,
    TARGET_SAMPLE_RATE_HZ,
};
pub use energy_vad::EnergyVadDetector;
pub use silero::{
    discover_vad_worker_script, encode_f32le_base64, ActiveVadBackend, HybridVadDetector,
    SileroVadConfig, SileroVadWorker, DEFAULT_MAX_RESTART_ATTEMPTS, DEFAULT_VAD_REQUEST_TIMEOUT,
};
pub use vad::{
    isolate_and_detect_speech, postprocess_vad_ranges, samples_to_duration_ms, VadDetector,
    PCM_SAMPLE_RATE_HZ, VAD_MAX_SEGMENT_MS, VAD_MERGE_GAP_MS, VAD_PAD_MS,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;
    use std::path::{Path, PathBuf};
    use std::process::Stdio;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;
    use std::time::Duration;
    use sub_config::AppConfig;
    use sub_types::TimeRangeMs;

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

    struct TempTestDir {
        path: PathBuf,
    }

    impl TempTestDir {
        fn new(prefix: &str) -> Self {
            let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "sub_audio_{prefix}_{}_{}",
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

    fn sine_wave(freq_hz: f32, amp: f32, duration_ms: usize) -> Vec<f32> {
        let len = (duration_ms * 16_000) / 1000;
        (0..len)
            .map(|i| {
                let t = i as f32 / 16_000.0;
                amp * (2.0 * PI * freq_hz * t).sin()
            })
            .collect()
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

    #[test]
    fn dsp_filters_attenuate_rumble_dc_and_ultrasonic_while_preserving_speech() {
        // 1. 20 Hz sub-bass rumble (2s so steady-state dominates)
        let rumble_20hz = sine_wave(20.0, 0.5, 2_000);
        let clean_20hz = preprocess_speech_pcm(&rumble_20hz);
        let rms_20hz_steady = frame_rms(&clean_20hz[16_000..]);

        // 2. Pure DC offset (2s)
        let dc_only = vec![0.45_f32; 32_000];
        let clean_dc = preprocess_speech_pcm(&dc_only);
        let rms_dc_steady = frame_rms(&clean_dc[16_000..]);

        // 3. 7900 Hz ultrasonic / near-Nyquist hiss (2s)
        let hiss_7900hz = sine_wave(7_900.0, 0.5, 2_000);
        let clean_7900hz = preprocess_speech_pcm(&hiss_7900hz);
        let rms_7900hz_steady = frame_rms(&clean_7900hz[16_000..]);

        // 4. 1000 Hz speech-band sine (2s)
        let speech_1khz = sine_wave(1_000.0, 0.5, 2_000);
        let clean_1khz = preprocess_speech_pcm(&speech_1khz);
        let rms_1khz_steady = frame_rms(&clean_1khz[16_000..]);

        assert!(
            rms_1khz_steady > 0.30,
            "1000 Hz speech sine should be preserved/boosted, got rms={rms_1khz_steady}"
        );
        assert!(
            rms_20hz_steady < rms_1khz_steady * 0.15,
            "20 Hz rumble should be heavily attenuated (<15% of 1kHz), got 20Hz={rms_20hz_steady}, 1kHz={rms_1khz_steady}"
        );
        assert!(
            rms_dc_steady < 0.01,
            "DC offset should decay near zero, got {rms_dc_steady}"
        );
        assert!(
            rms_7900hz_steady < rms_1khz_steady * 0.15,
            "7900 Hz ultrasonic should be attenuated (<15% of 1kHz), got 7900Hz={rms_7900hz_steady}, 1kHz={rms_1khz_steady}"
        );

        // Peak limiting must keep hot clipping signals strictly within [-0.98, 0.98]
        let hot_1khz = sine_wave(1_000.0, 2.5, 500);
        let clean_hot = preprocess_speech_pcm(&hot_1khz);
        let max_abs = clean_hot.iter().fold(0.0_f32, |m, &x| m.max(x.abs()));
        assert!(
            max_abs <= MAX_SAFE_PEAK + 1e-6,
            "expected peak <= {MAX_SAFE_PEAK}, got {max_abs}"
        );
    }

    #[test]
    fn dsp_handles_empty_zeros_and_non_finite_samples_safely() {
        assert!(preprocess_speech_pcm(&[]).is_empty());
        assert_eq!(frame_rms(&[]), 0.0);

        let zeros = vec![0.0_f32; 1600];
        let out_zeros = preprocess_speech_pcm(&zeros);
        assert_eq!(out_zeros.len(), zeros.len());
        assert!(out_zeros.iter().all(|&x| x == 0.0));

        let mut dirty = sine_wave(1_000.0, 0.25, 200);
        dirty[10] = f32::NAN;
        dirty[11] = f32::INFINITY;
        dirty[12] = f32::NEG_INFINITY;
        assert!(frame_rms(&dirty).is_finite());

        let cleaned = preprocess_speech_pcm(&dirty);
        assert_eq!(cleaned.len(), dirty.len());
        assert!(cleaned
            .iter()
            .all(|x| x.is_finite() && x.abs() <= MAX_SAFE_PEAK));

        let all_nan = vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0];
        let cleaned_nan = preprocess_speech_pcm(&all_nan);
        assert_eq!(cleaned_nan, vec![0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn postprocess_vad_ranges_merges_pads_splits_and_preserves_empty() {
        assert!(postprocess_vad_ranges(Vec::new(), 10_000).is_empty());
        assert!(postprocess_vad_ranges(vec![TimeRangeMs::new(100, 500)], 0).is_empty());
        assert!(postprocess_vad_ranges(vec![TimeRangeMs::new(500, 500)], 10_000).is_empty());

        // Merge <= 350ms gap, keep > 350ms gap (even after 150ms pad each side when gap > 300ms + 350ms)
        let raw = vec![
            TimeRangeMs::new(1_000, 2_000),
            TimeRangeMs::new(2_350, 3_000), // gap = 350ms -> merged into [1000, 3000], padded [850, 3150]
            TimeRangeMs::new(3_500, 4_200), // gap = 500ms -> kept separate, padded [3350, 4350]
        ];
        let out = postprocess_vad_ranges(raw, 5_000);
        assert_eq!(
            out,
            vec![TimeRangeMs::new(850, 3_150), TimeRangeMs::new(3_350, 4_350),]
        );

        // Clamping at [0, total_ms]
        let edge = postprocess_vad_ranges(vec![TimeRangeMs::new(50, 4_950)], 5_000);
        assert_eq!(edge, vec![TimeRangeMs::new(0, 5_000)]);

        // Split segments > 25_000ms cleanly
        let long = postprocess_vad_ranges(vec![TimeRangeMs::new(0, 60_000)], 60_000);
        assert_eq!(
            long,
            vec![
                TimeRangeMs::new(0, 25_000),
                TimeRangeMs::new(25_000, 50_000),
                TimeRangeMs::new(50_000, 60_000),
            ]
        );
    }

    #[tokio::test]
    async fn energy_vad_rejects_silence_and_white_noise_and_detects_speech_bursts() {
        let vad = EnergyVadDetector::default();
        assert_eq!(vad.name(), "energy_zcr_vad");

        // 1. Silence
        let silence = vec![0.0_f32; 32_000];
        assert!(vad.detect_speech(&silence).await.unwrap().is_empty());

        // 2. Steady broadband white noise (raw and DSP-preprocessed)
        let noise = deterministic_white_noise(32_000, 0.25);
        assert!(
            vad.detect_speech(&noise).await.unwrap().is_empty(),
            "raw steady white noise must be rejected"
        );
        let clean_noise = preprocess_speech_pcm(&noise);
        assert!(
            vad.detect_speech(&clean_noise).await.unwrap().is_empty(),
            "preprocessed steady white noise must be rejected"
        );

        // 3. Modulated speech-band burst surrounded by silence (e.g. [1.0s .. 2.5s])
        let mut speech = vec![0.0_f32; 48_000]; // 3.0s
        for (idx, sample) in speech.iter_mut().enumerate().take(40_000).skip(16_000) {
            let t = idx as f32 / 16_000.0;
            let env = 0.5 * (1.0 - (2.0 * PI * 3.5 * t).cos());
            let formants = 0.55 * (2.0 * PI * 420.0 * t).sin()
                + 0.30 * (2.0 * PI * 1_150.0 * t).sin()
                + 0.15 * (2.0 * PI * 2_100.0 * t).sin();
            *sample = 0.35 * env * formants;
        }
        let (_clean, detected) = isolate_and_detect_speech(&vad, &speech).await.unwrap();
        assert!(
            !detected.is_empty(),
            "expected EnergyVadDetector to detect speech-band modulated burst"
        );
        assert!(
            detected[0].start_ms >= 800 && detected[0].end_ms <= 2_750,
            "unexpected detected speech bounds: {:?}",
            detected
        );
    }

    async fn generate_windows_sapi_speech_pcm(
        temp_dir: &Path,
        config: &AppConfig,
    ) -> Option<Vec<f32>> {
        let wav_path = temp_dir.join("sapi_speech.wav");
        let ps_path = temp_dir.join("make_tts.ps1");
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

        let mut ff_cmd = tokio::process::Command::new(&config.ffmpeg_exe);
        ff_cmd
            .args([
                "-y",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                wav_path.to_str()?,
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

    #[tokio::test]
    async fn real_silero_vad_worker_warmup_silence_noise_speech_and_restart() {
        let config = AppConfig::default();
        let Some(silero_cfg) = SileroVadConfig::from_app_config(&config) else {
            panic!("expected silero_vad_v6.onnx and workers/vad_worker.py to be discoverable");
        };

        let worker = Arc::new(SileroVadWorker::new(silero_cfg));

        // 1. Warmup / ping reports CPUExecutionProvider
        let provider = worker.warmup().await.expect("Silero warmup ping");
        assert_eq!(provider, "CPUExecutionProvider");
        assert!(worker.is_healthy());

        // 2. Silence -> empty []
        let silence = vec![0.0_f32; 32_000];
        let sil_ranges = worker
            .detect_speech(&silence)
            .await
            .expect("Silero silence detect");
        assert!(
            sil_ranges.is_empty(),
            "expected silence -> [], got {sil_ranges:?}"
        );

        // 3. Steady white noise -> empty []
        let noise = deterministic_white_noise(32_000, 0.15);
        let noise_ranges = worker
            .detect_speech(&noise)
            .await
            .expect("Silero white noise detect");
        assert!(
            noise_ranges.is_empty(),
            "expected white noise -> [], got {noise_ranges:?}"
        );

        // 4. Real TTS speech padded with 1s leading and 1s trailing silence
        let temp = TempTestDir::new("silero_tts");
        let speech_core = generate_windows_sapi_speech_pcm(temp.path(), &config)
            .await
            .expect("generate SAPI TTS fixture via Windows Speech + ffmpeg");
        let mut padded_speech = vec![0.0_f32; 16_000];
        padded_speech.extend_from_slice(&speech_core);
        padded_speech.extend_from_slice(&vec![0.0_f32; 16_000]);

        let hybrid = HybridVadDetector::with_silero(Some(Arc::clone(&worker)));
        assert_eq!(hybrid.active_backend(), ActiveVadBackend::SileroOnnx);
        assert_eq!(hybrid.name(), "silero_vad_onnx");

        let (_clean, detected) = isolate_and_detect_speech(&hybrid, &padded_speech)
            .await
            .expect("Silero speech detect");
        assert!(
            !detected.is_empty(),
            "expected Silero VAD to detect real speech segments"
        );
        assert!(
            detected[0].start_ms >= 500,
            "expected speech start after leading silence, got {:?}",
            detected
        );

        // 5. Worker crash/kill auto-restart resilience
        worker.force_kill_worker_for_test().await;
        assert!(!worker.is_healthy());
        let restarted_provider = worker.ping().await.expect("auto-restart ping");
        assert_eq!(restarted_provider, "CPUExecutionProvider");
        assert!(worker.is_healthy());

        let after_restart = worker
            .detect_speech(&preprocess_speech_pcm(&padded_speech))
            .await
            .expect("detect after restart");
        assert!(!after_restart.is_empty());

        worker.shutdown().await;
    }

    #[tokio::test]
    async fn hybrid_vad_falls_back_to_energy_when_silero_missing_or_broken() {
        // 1. No Silero configured -> EnergyFallback
        let no_silero = HybridVadDetector::with_silero(None);
        assert_eq!(no_silero.warmup().await, ActiveVadBackend::EnergyFallback);
        assert_eq!(no_silero.name(), "energy_zcr_vad");

        // 2. Broken Silero model path -> falls back cleanly without failing request
        let bad_cfg = SileroVadConfig {
            python_exe: AppConfig::default().python_exe,
            worker_script: discover_vad_worker_script().expect("worker script"),
            model_path: PathBuf::from("nonexistent_silero_model_does_not_exist.onnx"),
            request_timeout: Duration::from_secs(3),
            max_restart_attempts: 1,
        };
        let broken_worker = Arc::new(SileroVadWorker::new(bad_cfg));
        let hybrid = HybridVadDetector::with_silero(Some(broken_worker));
        assert_eq!(hybrid.warmup().await, ActiveVadBackend::EnergyFallback);

        // Empty / < 16-sample buffers after failed warmup MUST NOT flip silero_available back to true
        assert!(hybrid.detect_speech(&[]).await.unwrap().is_empty());
        assert_eq!(hybrid.active_backend(), ActiveVadBackend::EnergyFallback);
        assert!(hybrid
            .detect_speech(&[0.1_f32; 10])
            .await
            .unwrap()
            .is_empty());
        assert_eq!(hybrid.active_backend(), ActiveVadBackend::EnergyFallback);
        assert_eq!(hybrid.name(), "energy_zcr_vad");

        let mut speech = vec![0.0_f32; 32_000];
        for (idx, sample) in speech.iter_mut().enumerate().take(28_000).skip(8_000) {
            let t = idx as f32 / 16_000.0;
            let env = 0.5 * (1.0 - (2.0 * PI * 4.0 * t).cos());
            *sample = 0.35 * env * (2.0 * PI * 520.0 * t).sin();
        }
        let detected = hybrid
            .detect_speech(&preprocess_speech_pcm(&speech))
            .await
            .expect("hybrid fallback must not fail");
        assert!(!detected.is_empty());
        assert_eq!(hybrid.active_backend(), ActiveVadBackend::EnergyFallback);
        assert_eq!(hybrid.name(), "energy_zcr_vad");
    }
}
