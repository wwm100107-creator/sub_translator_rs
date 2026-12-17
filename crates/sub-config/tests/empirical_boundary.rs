use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use sub_config::{
    discover_python_exe, resolve_hf_snapshot, validate_http_or_hls_url, validate_local_media_path,
    AppConfig, DiscoveryRoots, ModelDiscovery, DEFAULT_ASR_MODEL_JA,
};
use sub_types::SubError;

static ENV_MUTEX: Mutex<()> = Mutex::new(());
static SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "sub_config_empirical_{prefix}_{}_{}",
            std::process::id(),
            id
        ));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn write_file(path: &Path, data: &[u8]) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("create parent");
    }
    std::fs::write(path, data).expect("write file");
}

#[test]
fn boundary_validate_http_or_hls_url() {
    // Valid IPv6 loopback with port
    let ipv6 = validate_http_or_hls_url("http://[::1]:8765/live/master.m3u8")
        .expect("IPv6 URL should succeed");
    assert_eq!(ipv6.scheme(), "http");
    assert_eq!(ipv6.host_str(), Some("[::1]"));
    assert_eq!(ipv6.port(), Some(8765));

    // Leading/trailing whitespace is trimmed
    let trimmed = validate_http_or_hls_url(" \t https://[::1]:8443/stream.m3u8 \r\n ")
        .expect("trimmed URL should succeed");
    assert_eq!(trimmed.scheme(), "https");

    // Control characters inside URL rejected
    for ctrl in [
        "http://127.0.0.1:8765/a\nb.m3u8",
        "http://127.0.0.1:8765/a\rb.m3u8",
        "http://127.0.0.1:8765/a\tb.m3u8",
        "http://127.0.0.1:8765/a\0b.m3u8",
    ] {
        let err = validate_http_or_hls_url(ctrl).expect_err("control char URL must fail");
        assert!(matches!(err, SubError::InvalidInput { .. }), "got {err:?}");
    }

    // Disallowed schemes, empty/whitespace, missing host, malformed host whitespace
    for bad in [
        "",
        "   \t\n  ",
        "ftp://example.com/video.mp4",
        "javascript:alert(1)",
        "JAVASCRIPT:alert(1)",
        "http://",
        "https://",
        "http://?q=1",
        "http://#frag",
        "http://:8765/stream.m3u8",
        "http://bad host.example.com/stream.m3u8",
    ] {
        let res = validate_http_or_hls_url(bad);
        assert!(
            matches!(res, Err(SubError::InvalidInput { .. })),
            "expected InvalidInput for '{bad}', got {res:?}"
        );
    }
}

#[test]
fn boundary_validate_local_media_path() {
    let temp = TempDir::new("local_media");
    let dir = temp.path();

    // Directory instead of regular file
    let dir_err = validate_local_media_path(dir.to_str().unwrap());
    assert!(
        matches!(dir_err, Err(SubError::InvalidInput { ref code, .. }) if code == "MEDIA_PATH_NOT_A_FILE"),
        "expected MEDIA_PATH_NOT_A_FILE, got {dir_err:?}"
    );

    // Nonexistent path
    let missing = dir.join("missing_clip.mp4");
    let missing_err = validate_local_media_path(missing.to_str().unwrap());
    assert!(
        matches!(missing_err, Err(SubError::InvalidInput { ref code, .. }) if code == "MEDIA_PATH_NOT_FOUND"),
        "expected MEDIA_PATH_NOT_FOUND, got {missing_err:?}"
    );

    // Empty and whitespace-only strings
    for empty in ["", "   ", "\t\n"] {
        let empty_err = validate_local_media_path(empty);
        assert!(
            matches!(empty_err, Err(SubError::InvalidInput { ref code, .. }) if code == "EMPTY_MEDIA_PATH"),
            "expected EMPTY_MEDIA_PATH for '{empty}', got {empty_err:?}"
        );
    }

    // Valid regular file (with surrounding whitespace)
    let file = dir.join("clip with spaces.mp4");
    write_file(&file, b"ftypmp42");
    let padded = format!("  {}  ", file.display());
    let ok_path = validate_local_media_path(&padded).expect("valid local file should pass");
    assert!(ok_path.is_file());
    assert!(!ok_path.to_string_lossy().starts_with(r"\\?\"));
}

#[test]
fn boundary_uncensored_repo_dir_without_keyword_in_filename_and_snapshots_without_refs_main() {
    let temp = TempDir::new("hf_uncensored");
    let root = temp.path();
    let runtime_dir = root.join("runtime");
    let hf_hub = root.join("hf_hub");

    // Standard Qwen3-4B-Instruct-2507-Q4_K_M.gguf (rank 1)
    let qwen4_repo = hf_hub.join("models--unsloth--Qwen3-4B-Instruct-2507-GGUF");
    let qwen4_gguf = qwen4_repo
        .join("snapshots")
        .join("snap4b")
        .join("Qwen3-4B-Instruct-2507-Q4_K_M.gguf");
    write_file(&qwen4_gguf, b"qwen4");

    // Synthetic HF repo with "uncensored" ONLY in repo dir name, NOT in .gguf filename,
    // and NO refs/main file.
    let uncensored_repo = hf_hub.join("models--org--Qwen3-8B-uncensored-GGUF");
    let uncensored_gguf = uncensored_repo
        .join("snapshots")
        .join("abc123def456")
        .join("Qwen3-8B-Q4_K_M.gguf");
    write_file(&uncensored_gguf, b"uncensored-gguf");

    // Also verify CT2 snapshot resolution without refs/main
    let ct2_repo = hf_hub.join("models--kotoba-tech--kotoba-whisper-v2.0-faster");
    let ct2_snap_a = ct2_repo.join("snapshots").join("aaa_incomplete");
    write_file(&ct2_snap_a.join("config.json"), b"{}");
    let ct2_snap_b = ct2_repo.join("snapshots").join("bbb_valid");
    write_file(&ct2_snap_b.join("model.bin"), b"ct2-bin");

    // Direct resolve_hf_snapshot without refs/main
    let resolved_gguf_snap = resolve_hf_snapshot(&uncensored_repo, false)
        .expect("resolve_hf_snapshot should fall back to snapshots/ without refs/main");
    assert_eq!(
        resolved_gguf_snap,
        uncensored_repo.join("snapshots").join("abc123def456")
    );

    let resolved_ct2_snap = resolve_hf_snapshot(&ct2_repo, true).expect(
        "resolve_hf_snapshot(require_model_bin=true) should pick valid snapshot without refs/main",
    );
    assert_eq!(resolved_ct2_snap, ct2_snap_b);

    let disc = ModelDiscovery::discover_in(DiscoveryRoots {
        base_dir: root.to_path_buf(),
        runtime_dir,
        hf_hub_dirs: vec![hf_hub],
        python_exe: None,
    });

    // Uncensored repo dir GGUF must be flagged uncensored and beat Qwen3-4B-Instruct-2507-Q4_K_M.gguf
    assert_eq!(disc.preferred_gguf_path, Some(uncensored_gguf.clone()));
    let preferred_entry = disc
        .gguf_models
        .iter()
        .find(|g| g.path == uncensored_gguf)
        .expect("uncensored gguf listed");
    assert!(preferred_entry.is_abliterated_or_uncensored);
    assert_eq!(
        disc.resolve_ct2_model_path(DEFAULT_ASR_MODEL_JA),
        Some(ct2_snap_b)
    );
}

#[test]
fn boundary_ensure_directories_idempotency() {
    let temp = TempDir::new("ensure_dirs");
    let root = temp.path();

    let cfg = AppConfig {
        data_dir: root.join("data"),
        cache_db_path: root.join("data").join("db").join("cache.sqlite"),
        uploads_dir: root.join("data").join("uploads"),
        tmp_dir: root.join("data").join("tmp"),
        runtime_dir: root.join("runtime"),
        ..AppConfig::default()
    };

    cfg.ensure_directories().expect("first ensure_directories");
    let marker = cfg.uploads_dir.join("keep_me.txt");
    write_file(&marker, b"sentinel");

    // Second and third calls must succeed and preserve existing contents
    cfg.ensure_directories().expect("second ensure_directories");
    cfg.ensure_directories().expect("third ensure_directories");

    assert!(cfg.data_dir.is_dir());
    assert!(cfg.cache_db_path.parent().unwrap().is_dir());
    assert!(cfg.uploads_dir.is_dir());
    assert!(cfg.tmp_dir.is_dir());
    assert_eq!(std::fs::read(&marker).expect("read sentinel"), b"sentinel");
}

#[test]
fn boundary_python_skips_windowsapps_stub_even_when_first_in_path() {
    let _guard = ENV_MUTEX.lock().expect("env mutex");
    let temp = TempDir::new("winapps_stub");
    let root = temp.path();
    let stub_dir = root.join("Microsoft").join("WindowsApps");
    let real_dir = root.join("Python312");
    let stub_py = stub_dir.join("python.exe");
    let real_py = real_dir.join("python.exe");
    write_file(&stub_py, b"stub");
    write_file(&real_py, b"real");

    let old_path = std::env::var_os("PATH");
    let joined = std::env::join_paths([&stub_dir, &real_dir]).expect("join paths");
    std::env::set_var("PATH", &joined);
    let found = discover_python_exe(&root.join("empty_base"), &root.join("empty_runtime"));
    match old_path {
        Some(val) => std::env::set_var("PATH", val),
        None => std::env::remove_var("PATH"),
    }

    assert_eq!(found, Some(real_py));
}

#[test]
#[ignore = "live Windows host probe against runtime/ and %USERPROFILE%\\.cache\\huggingface\\hub"]
fn live_host_model_discovery_probe() {
    use sub_config::{DEFAULT_ASR_MODEL_FAST, DEFAULT_ASR_MODEL_MULTI};
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let runtime_dir = repo_root.join("runtime");

    let disc = ModelDiscovery::discover(&repo_root, &runtime_dir, None);
    println!("=== LIVE ModelDiscovery ===");
    println!("hf_hub_dirs: {:?}", disc.hf_hub_dirs);
    println!("preferred_gguf_path: {:?}", disc.preferred_gguf_path);
    println!("gguf_models count: {}", disc.gguf_models.len());
    for g in &disc.gguf_models {
        println!(
            "  gguf: {} (uncensored={}, source={})",
            g.path.display(),
            g.is_abliterated_or_uncensored,
            g.source
        );
    }
    println!("ct2_whisper_models: {:#?}", disc.ct2_whisper_models);
    println!("silero_vad_path: {:?}", disc.silero_vad_path);
    println!("llama_cuda_exe: {:?}", disc.llama_cuda_exe);
    println!("llama_cpu_exe: {:?}", disc.llama_cpu_exe);
    println!("cuda_dll_dir: {:?}", disc.cuda_dll_dir);
    println!("has_cuda_runtime_dlls: {}", disc.has_cuda_runtime_dlls());
    println!("python_exe: {:?}", disc.python_exe);
    println!("ffmpeg_exe: {:?}", disc.ffmpeg_exe);
    println!("ffprobe_exe: {:?}", disc.ffprobe_exe);

    // Verify all 3 Whisper models
    let ja = disc
        .resolve_ct2_model_path(DEFAULT_ASR_MODEL_JA)
        .expect("kotoba-whisper-v2.0-faster");
    assert!(ja.join("model.bin").is_file());

    let multi = disc
        .resolve_ct2_model_path(DEFAULT_ASR_MODEL_MULTI)
        .expect("faster-whisper-large-v3-turbo");
    assert!(multi.join("model.bin").is_file());

    let fast = disc
        .resolve_ct2_model_path(DEFAULT_ASR_MODEL_FAST)
        .expect("faster-whisper-small");
    assert!(fast.join("model.bin").is_file());

    // Verify preferred GGUF
    let gguf = disc
        .preferred_gguf_path
        .as_ref()
        .expect("preferred_gguf_path");
    assert!(
        gguf.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n == "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"),
        "expected Qwen3-4B-Instruct-2507-Q4_K_M.gguf, got {}",
        gguf.display()
    );
    assert!(gguf.is_file());

    // Verify Silero VAD
    let expected_silero = runtime_dir.join("models").join("silero_vad_v6.onnx");
    assert_eq!(disc.silero_vad_path.as_ref(), Some(&expected_silero));
    assert!(expected_silero.is_file());

    // Verify llama-server executables & cuda dir
    assert_eq!(
        disc.llama_cuda_exe,
        Some(runtime_dir.join("llama_cuda").join("llama-server.exe"))
    );
    assert_eq!(
        disc.llama_cpu_exe,
        Some(runtime_dir.join("llama_cpu").join("llama-server.exe"))
    );
    assert_eq!(disc.cuda_dll_dir, Some(runtime_dir.join("cuda")));
    assert!(disc.has_cuda_runtime_dlls());

    // Verify real python.exe (NOT WindowsApps stub)
    let py = disc.python_exe.as_ref().expect("python_exe");
    assert!(py.is_file());
    assert!(
        !py.to_string_lossy()
            .to_ascii_lowercase()
            .contains(r"\microsoft\windowsapps\"),
        "python_exe must not be WindowsApps stub, got {}",
        py.display()
    );

    // Verify ffmpeg & ffprobe
    let ffmpeg = disc.ffmpeg_exe.as_ref().expect("ffmpeg_exe");
    let ffprobe = disc.ffprobe_exe.as_ref().expect("ffprobe_exe");
    assert!(ffmpeg.is_file());
    assert!(ffprobe.is_file());
}
