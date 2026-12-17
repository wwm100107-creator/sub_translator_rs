pub mod config;
pub mod discovery;
pub mod validation;

pub use config::{
    AppConfig, CliArgs, CliDevicePreference, DEFAULT_GGUF_CONTEXT_SIZE,
    DEFAULT_GGUF_PARALLEL_SLOTS, DEFAULT_HOST, DEFAULT_PORT,
};
pub use discovery::{
    discover_python_exe, discover_tool_exe, hf_repo_dir_name, resolve_hf_hub_cache_dir,
    resolve_hf_hub_cache_dir_with, resolve_hf_snapshot, DiscoveredCt2Model, DiscoveredGguf,
    DiscoveryRoots, ModelDiscovery, DEFAULT_ASR_MODEL_FAST, DEFAULT_ASR_MODEL_JA,
    DEFAULT_ASR_MODEL_MULTI,
};
pub use validation::{
    canonicalize_clean, validate_host, validate_http_or_hls_url, validate_local_media_path,
    validate_port,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Mutex;
    use sub_types::{DevicePreference, SubError};

    static ENV_LOCK: Mutex<()> = Mutex::new(());
    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

    struct TempTestDir {
        path: PathBuf,
    }

    impl TempTestDir {
        fn new(prefix: &str) -> Self {
            let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "sub_config_{prefix}_{}_{}",
                std::process::id(),
                seq
            ));
            std::fs::create_dir_all(&path).expect("create temp test dir");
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

    fn write_nonempty_file(path: &Path, bytes: &[u8]) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("create parent dirs");
        }
        std::fs::write(path, bytes).expect("write fixture file");
    }

    #[test]
    fn cli_defaults_and_overrides() {
        let _guard = ENV_LOCK.lock().expect("env lock");
        let defaults = AppConfig::try_from_args_iter(["sub-server"]).expect("parse default CLI");
        assert_eq!(defaults.host, "127.0.0.1");
        assert_eq!(defaults.port, 8765);
        assert_eq!(defaults.device, DevicePreference::Auto);
        assert_eq!(defaults.gguf_context_size, 4096);
        assert_eq!(defaults.gguf_parallel_slots, 1);
        assert_eq!(
            defaults.asr_default_model_ja,
            "kotoba-tech/kotoba-whisper-v2.0-faster"
        );
        assert_eq!(
            defaults.asr_default_model_multi,
            "mobiuslabsgmbh/faster-whisper-large-v3-turbo"
        );
        assert_eq!(defaults.asr_fast_model, "Systran/faster-whisper-small");
        assert_eq!(defaults.web_ui_dir, PathBuf::from("web_ui"));
        assert!(defaults.warmup_on_start);

        let custom_data = PathBuf::from("custom_data_root");
        let custom_gguf = PathBuf::from("models/my-uncensored.gguf");
        let overridden = AppConfig::try_from_args_iter([
            "sub-server",
            "--host",
            "0.0.0.0",
            "--port",
            "9001",
            "--device",
            "cpu",
            "--data-dir",
            custom_data.to_str().unwrap(),
            "--gguf-path",
            custom_gguf.to_str().unwrap(),
            "--gguf-context-size",
            "8192",
            "--gguf-parallel-slots",
            "2",
            "--asr-model",
            "Systran/faster-whisper-small",
            "--web-ui-dir",
            "alt_web_ui",
            "--no-warmup",
        ])
        .expect("parse overridden CLI");

        assert_eq!(overridden.host, "0.0.0.0");
        assert_eq!(overridden.port, 9001);
        assert_eq!(overridden.device, DevicePreference::Cpu);
        assert_eq!(overridden.data_dir, custom_data);
        assert_eq!(
            overridden.cache_db_path,
            PathBuf::from("custom_data_root").join("cache.sqlite")
        );
        assert_eq!(
            overridden.uploads_dir,
            PathBuf::from("custom_data_root").join("uploads")
        );
        assert_eq!(
            overridden.tmp_dir,
            PathBuf::from("custom_data_root").join("tmp")
        );
        assert_eq!(overridden.gguf_model_path, Some(custom_gguf));
        assert_eq!(overridden.gguf_context_size, 8192);
        assert_eq!(overridden.gguf_parallel_slots, 2);
        assert_eq!(
            overridden.asr_default_model_ja,
            "Systran/faster-whisper-small"
        );
        assert_eq!(overridden.web_ui_dir, PathBuf::from("alt_web_ui"));
        assert!(!overridden.warmup_on_start);
    }

    #[test]
    fn env_var_overrides_and_invalid_port_rejected() {
        let _guard = ENV_LOCK.lock().expect("env lock");

        let vars = [
            ("SUB_HOST", "127.0.0.2"),
            ("SUB_PORT", "8899"),
            ("SUB_DEVICE", "cuda"),
            ("SUB_GGUF_PATH", "C:\\models\\abliterated.gguf"),
            ("SUB_ASR_MODEL", "custom/ja-asr"),
            ("SUB_DATA_DIR", "env_data_dir"),
            ("SUB_NO_WARMUP", "true"),
        ];

        for (k, v) in vars {
            std::env::set_var(k, v);
        }

        let parsed = AppConfig::try_from_args_iter(["sub-server"]);
        for (k, _) in vars {
            std::env::remove_var(k);
        }

        let cfg = parsed.expect("parse env config");
        assert_eq!(cfg.host, "127.0.0.2");
        assert_eq!(cfg.port, 8899);
        assert_eq!(cfg.device, DevicePreference::Cuda);
        assert_eq!(
            cfg.gguf_model_path,
            Some(PathBuf::from("C:\\models\\abliterated.gguf"))
        );
        assert_eq!(cfg.asr_default_model_ja, "custom/ja-asr");
        assert_eq!(cfg.data_dir, PathBuf::from("env_data_dir"));
        assert_eq!(
            cfg.cache_db_path,
            PathBuf::from("env_data_dir").join("cache.sqlite")
        );
        assert!(!cfg.warmup_on_start);

        let bad_port = AppConfig::try_from_args_iter(["sub-server", "--port", "0"]);
        assert!(matches!(bad_port, Err(SubError::InvalidInput { .. })));
    }

    #[test]
    fn hf_hub_cache_env_resolution_priority() {
        let mut map = HashMap::new();
        map.insert("USERPROFILE", "C:\\Users\\demo");
        assert_eq!(
            resolve_hf_hub_cache_dir_with(|k| map.get(k).map(|v| (*v).to_string())),
            Some(PathBuf::from("C:\\Users\\demo\\.cache\\huggingface\\hub"))
        );

        map.insert("HF_HOME", "D:\\hf_home");
        assert_eq!(
            resolve_hf_hub_cache_dir_with(|k| map.get(k).map(|v| (*v).to_string())),
            Some(PathBuf::from("D:\\hf_home\\hub"))
        );

        map.insert("HF_HUB_CACHE", "E:\\direct_hub");
        assert_eq!(
            resolve_hf_hub_cache_dir_with(|k| map.get(k).map(|v| (*v).to_string())),
            Some(PathBuf::from("E:\\direct_hub"))
        );
    }

    #[test]
    fn model_discovery_hf_cache_and_runtime_fixtures() {
        let temp = TempTestDir::new("discovery");
        let root = temp.path();
        let runtime_dir = root.join("runtime");
        let hf_hub = root.join("hf_hub");
        let py_dir = root.join("python312");
        let py_exe = py_dir.join("python.exe");

        // Runtime executables and CUDA DLLs
        write_nonempty_file(&py_exe, b"py");
        write_nonempty_file(
            &runtime_dir.join("llama_cuda").join("llama-server.exe"),
            b"cuda-server",
        );
        write_nonempty_file(
            &runtime_dir.join("llama_cpu").join("llama-server.exe"),
            b"cpu-server",
        );
        write_nonempty_file(&runtime_dir.join("cuda").join("cublas64_12.dll"), b"dll");

        // Silero VAD inside Python site-packages (fallback when not in runtime/models)
        let py_silero = py_dir
            .join("Lib")
            .join("site-packages")
            .join("faster_whisper")
            .join("assets")
            .join("silero_vad_v6.onnx");
        write_nonempty_file(&py_silero, b"onnx");

        // CT2 Whisper snapshots in HF cache (with refs/main and incomplete sibling snapshot)
        let ja_repo = hf_hub.join("models--kotoba-tech--kotoba-whisper-v2.0-faster");
        write_nonempty_file(&ja_repo.join("refs").join("main"), b"rev_ja_main\n");
        let ja_snap = ja_repo.join("snapshots").join("rev_ja_main");
        write_nonempty_file(&ja_snap.join("model.bin"), b"ct2");
        write_nonempty_file(&ja_snap.join("config.json"), b"{}");

        let multi_repo = hf_hub.join("models--mobiuslabsgmbh--faster-whisper-large-v3-turbo");
        let multi_snap = multi_repo.join("snapshots").join("rev_multi");
        write_nonempty_file(&multi_snap.join("model.bin"), b"ct2");

        let fast_repo = hf_hub.join("models--Systran--faster-whisper-small");
        // Snapshot without model.bin should be skipped in favor of complete snapshot
        write_nonempty_file(
            &fast_repo
                .join("snapshots")
                .join("000_incomplete")
                .join("config.json"),
            b"{}",
        );
        let fast_snap = fast_repo.join("snapshots").join("111_complete");
        write_nonempty_file(&fast_snap.join("model.bin"), b"ct2");

        // GGUF priority test: first test fallback to Qwen3-8B, then Qwen3-4B, then abliterated
        let qwen8_gguf = hf_hub
            .join("models--unsloth--Qwen3-8B-GGUF")
            .join("snapshots")
            .join("s8")
            .join("Qwen3-8B-IQ4_XS.gguf");
        write_nonempty_file(&qwen8_gguf, b"gguf8");
        // Zero-byte file should be ignored
        write_nonempty_file(&runtime_dir.join("models").join("empty.gguf"), b"");

        let disc_step1 = ModelDiscovery::discover_in(DiscoveryRoots {
            base_dir: root.to_path_buf(),
            runtime_dir: runtime_dir.clone(),
            hf_hub_dirs: vec![hf_hub.clone()],
            python_exe: Some(py_exe.clone()),
        });

        assert_eq!(disc_step1.preferred_gguf_path, Some(qwen8_gguf.clone()));
        assert_eq!(disc_step1.silero_vad_path, Some(py_silero.clone()));
        assert_eq!(
            disc_step1.llama_cuda_exe,
            Some(runtime_dir.join("llama_cuda").join("llama-server.exe"))
        );
        assert_eq!(
            disc_step1.llama_cpu_exe,
            Some(runtime_dir.join("llama_cpu").join("llama-server.exe"))
        );
        assert_eq!(disc_step1.cuda_dll_dir, Some(runtime_dir.join("cuda")));
        assert!(disc_step1.has_cuda_runtime_dlls());
        assert_eq!(
            disc_step1.resolve_ct2_model_path(DEFAULT_ASR_MODEL_JA),
            Some(ja_snap)
        );
        assert_eq!(
            disc_step1.resolve_ct2_model_path(DEFAULT_ASR_MODEL_MULTI),
            Some(multi_snap)
        );
        assert_eq!(
            disc_step1.resolve_ct2_model_path(DEFAULT_ASR_MODEL_FAST),
            Some(fast_snap)
        );

        // Add Qwen3-4B-Instruct-2507-Q4_K_M.gguf -> should beat Qwen3-8B-IQ4_XS.gguf
        let qwen4_gguf = hf_hub
            .join("models--unsloth--Qwen3-4B-Instruct-2507-GGUF")
            .join("snapshots")
            .join("s4")
            .join("Qwen3-4B-Instruct-2507-Q4_K_M.gguf");
        write_nonempty_file(&qwen4_gguf, b"gguf4");

        let disc_step2 = ModelDiscovery::discover_in(DiscoveryRoots {
            base_dir: root.to_path_buf(),
            runtime_dir: runtime_dir.clone(),
            hf_hub_dirs: vec![hf_hub.clone()],
            python_exe: Some(py_exe.clone()),
        });
        assert_eq!(disc_step2.preferred_gguf_path, Some(qwen4_gguf));

        // Add abliterated GGUF + runtime/models/silero_vad_v6.onnx -> both should win highest priority
        let abliterated_gguf = runtime_dir
            .join("models")
            .join("Qwen3-8B-abliterated-Q4_K_M.gguf");
        write_nonempty_file(&abliterated_gguf, b"abliterated");
        let runtime_silero = runtime_dir.join("models").join("silero_vad_v6.onnx");
        write_nonempty_file(&runtime_silero, b"runtime-onnx");

        let disc_step3 = ModelDiscovery::discover_in(DiscoveryRoots {
            base_dir: root.to_path_buf(),
            runtime_dir,
            hf_hub_dirs: vec![hf_hub],
            python_exe: Some(py_exe),
        });
        assert_eq!(disc_step3.preferred_gguf_path, Some(abliterated_gguf));
        assert_eq!(disc_step3.silero_vad_path, Some(runtime_silero));
    }

    #[test]
    fn validation_url_path_port_and_ensure_directories() {
        // Valid HTTP & HLS URLs
        let u1 = validate_http_or_hls_url("http://127.0.0.1:8080/live/stream.m3u8")
            .expect("valid http m3u8");
        assert_eq!(u1.scheme(), "http");

        let u2 = validate_http_or_hls_url("  https://cdn.example.com/video/master.m3u8?a=1  ")
            .expect("valid https m3u8");
        assert_eq!(u2.scheme(), "https");

        // Rejected URLs
        for bad in [
            "",
            "   ",
            "file:///C:/videos/test.mp4",
            "javascript:alert(1)",
            "data:text/plain;base64,SGVsbG8=",
            "ftp://example.com/video.mp4",
            "http://",
            "not a url",
            "https://example.com/bad\npath",
        ] {
            let res = validate_http_or_hls_url(bad);
            assert!(
                matches!(res, Err(SubError::InvalidInput { .. })),
                "expected InvalidInput for URL '{bad}', got {res:?}"
            );
        }

        // Port validation
        assert!(matches!(
            validate_port(0),
            Err(SubError::InvalidInput { .. })
        ));
        assert_eq!(validate_port(8765).expect("valid port"), 8765);

        // Path validation & ensure_directories
        let temp = TempTestDir::new("validation");
        let root = temp.path();

        let missing = root.join("does_not_exist.mp4");
        assert!(matches!(
            validate_local_media_path(missing.to_str().unwrap()),
            Err(SubError::InvalidInput { .. })
        ));
        assert!(matches!(
            validate_local_media_path(root.to_str().unwrap()),
            Err(SubError::InvalidInput { .. })
        ));
        assert!(matches!(
            validate_local_media_path("file:///C:/video.mp4"),
            Err(SubError::InvalidInput { .. })
        ));
        assert!(matches!(
            validate_local_media_path(""),
            Err(SubError::InvalidInput { .. })
        ));

        let valid_file = root.join("sample.mp4");
        write_nonempty_file(&valid_file, b"mp4");
        let validated_path =
            validate_local_media_path(valid_file.to_str().unwrap()).expect("valid local file");
        assert!(validated_path.is_file());

        let cfg = AppConfig {
            data_dir: root.join("data"),
            cache_db_path: root.join("data").join("nested").join("cache.sqlite"),
            uploads_dir: root.join("data").join("uploads"),
            tmp_dir: root.join("data").join("tmp"),
            runtime_dir: root.join("runtime"),
            ..AppConfig::default()
        };
        cfg.ensure_directories().expect("ensure directories");
        assert!(cfg.data_dir.is_dir());
        assert!(cfg.cache_db_path.parent().unwrap().is_dir());
        assert!(cfg.uploads_dir.is_dir());
        assert!(cfg.tmp_dir.is_dir());

        // Host validation & JSON roundtrip
        assert!(matches!(
            validate_host("   "),
            Err(SubError::InvalidInput { .. })
        ));
        assert!(matches!(
            validate_host("bad host"),
            Err(SubError::InvalidInput { .. })
        ));
        assert_eq!(validate_host(" 127.0.0.1 ").unwrap(), "127.0.0.1");

        let json = serde_json::to_string(&cfg).expect("serialize AppConfig");
        let back: AppConfig = serde_json::from_str(&json).expect("deserialize AppConfig");
        assert_eq!(back, cfg);
    }
}
