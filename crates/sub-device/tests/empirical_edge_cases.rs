use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use sub_config::AppConfig;
use sub_device::{
    parse_nvidia_smi_csv, probe_cuda_runtime_dir, probe_nvidia_smi, CudaRuntimeProbe,
    DeviceManager, DeviceProbeBackend, EngineKind, GpuInfo, HardwareProbeReport, SystemDeviceProbe,
};
use sub_types::{ActiveDevice, DevicePreference, EngineHealth};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "sub_device_emp_{prefix}_{}_{}",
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

struct MockProbeBackend {
    report: HardwareProbeReport,
}

impl DeviceProbeBackend for MockProbeBackend {
    fn probe(&self, _runtime_dir: &Path) -> HardwareProbeReport {
        self.report.clone()
    }
}

fn workspace_runtime_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("runtime")
}

fn make_config(device: DevicePreference, runtime_dir: PathBuf) -> AppConfig {
    AppConfig {
        device,
        runtime_dir,
        ..AppConfig::default()
    }
}

#[test]
fn probe_1_real_windows_host_auto_detection() {
    let runtime_dir = workspace_runtime_dir();
    assert!(
        runtime_dir.join("cuda").is_dir(),
        "expected bootstrapped runtime/cuda at {}",
        runtime_dir.display()
    );

    let cfg = make_config(DevicePreference::Auto, runtime_dir.clone());
    let mgr = DeviceManager::new(&cfg);
    let status = mgr.status();
    let report = mgr.probe_report();

    assert_eq!(status.preference, DevicePreference::Auto);
    assert_eq!(status.active_device, ActiveDevice::Cuda);
    assert!(status.cuda_available);
    assert_eq!(
        status.gpu_name.as_deref(),
        Some("NVIDIA RTX 2000 Ada Generation Laptop GPU")
    );
    assert!(
        status.vram_mb.is_some_and(|v| v >= 8000),
        "expected vram_mb >= 8000, got {:?}",
        status.vram_mb
    );
    assert_eq!(status.fallback_reason, None);

    assert!(report.nvcuda_loadable);
    assert!(report.cuda_runtime.is_ready());
    assert_eq!(mgr.cuda_dll_dir(), Some(runtime_dir.join("cuda")));

    let expected_llama_cuda = runtime_dir.join("llama_cuda").join("llama-server.exe");
    assert!(
        expected_llama_cuda.is_file(),
        "expected {}",
        expected_llama_cuda.display()
    );
    assert_eq!(mgr.llama_server_exe(), Some(expected_llama_cuda));
}

#[test]
fn probe_2_forced_cpu_and_runtime_cuda_cpu_cuda_switching() {
    let runtime_dir = workspace_runtime_dir();
    assert!(runtime_dir.join("cuda").is_dir());

    // Forced Cpu at startup
    let cpu_cfg = make_config(DevicePreference::Cpu, runtime_dir.clone());
    let cpu_mgr = DeviceManager::new(&cpu_cfg);
    let cpu_status = cpu_mgr.status();
    assert_eq!(cpu_status.preference, DevicePreference::Cpu);
    assert_eq!(cpu_status.active_device, ActiveDevice::Cpu);
    assert!(cpu_status.cuda_available);
    assert_eq!(cpu_status.fallback_reason, None);
    assert_eq!(cpu_mgr.cuda_dll_dir(), None);
    assert_eq!(
        cpu_mgr.probed_cuda_dll_dir(),
        Some(runtime_dir.join("cuda"))
    );
    assert_eq!(
        cpu_mgr.llama_server_exe(),
        Some(runtime_dir.join("llama_cpu").join("llama-server.exe"))
    );

    // Runtime switching: Cuda -> Cpu -> Cuda
    let cuda_cfg = make_config(DevicePreference::Cuda, runtime_dir.clone());
    let mgr = DeviceManager::new(&cuda_cfg);
    assert_eq!(mgr.active_device(), ActiveDevice::Cuda);
    assert_eq!(
        mgr.llama_server_exe(),
        Some(runtime_dir.join("llama_cuda").join("llama-server.exe"))
    );

    let s_cpu = mgr.set_preference(DevicePreference::Cpu);
    assert_eq!(s_cpu.preference, DevicePreference::Cpu);
    assert_eq!(s_cpu.active_device, ActiveDevice::Cpu);
    assert_eq!(s_cpu.fallback_reason, None);
    assert_eq!(mgr.cuda_dll_dir(), None);
    assert_eq!(
        mgr.llama_server_exe(),
        Some(runtime_dir.join("llama_cpu").join("llama-server.exe"))
    );
    // Unready engines follow preference switch; VAD remains Cpu
    assert_eq!(
        mgr.engine_health(EngineKind::Asr).active_device,
        ActiveDevice::Cpu
    );
    assert_eq!(
        mgr.engine_health(EngineKind::Gguf).active_device,
        ActiveDevice::Cpu
    );
    assert_eq!(
        mgr.engine_health(EngineKind::Vad).active_device,
        ActiveDevice::Cpu
    );

    let s_cuda = mgr.set_preference(DevicePreference::Cuda);
    assert_eq!(s_cuda.preference, DevicePreference::Cuda);
    assert_eq!(s_cuda.active_device, ActiveDevice::Cuda);
    assert_eq!(s_cuda.fallback_reason, None);
    assert_eq!(mgr.cuda_dll_dir(), Some(runtime_dir.join("cuda")));
    assert_eq!(
        mgr.llama_server_exe(),
        Some(runtime_dir.join("llama_cuda").join("llama-server.exe"))
    );

    // If an engine is marked ready on Cuda, set_preference(Cpu) preserves its reported running device
    mgr.set_engine_health(
        EngineKind::Asr,
        EngineHealth {
            ready: true,
            active_device: ActiveDevice::Cuda,
            detail: Some("running".to_string()),
        },
    );
    let _ = mgr.set_preference(DevicePreference::Cpu);
    assert_eq!(
        mgr.engine_health(EngineKind::Asr).active_device,
        ActiveDevice::Cuda
    );
    assert_eq!(
        mgr.engine_health(EngineKind::Gguf).active_device,
        ActiveDevice::Cpu
    );
}

#[test]
fn probe_3_runtime_cuda_oom_fallback_and_recovery() {
    let runtime_dir = workspace_runtime_dir();
    assert!(runtime_dir.join("cuda").is_dir());

    let cfg = make_config(DevicePreference::Auto, runtime_dir.clone());
    let mgr = DeviceManager::new(&cfg);
    assert_eq!(mgr.active_device(), ActiveDevice::Cuda);

    // Trigger runtime OOM fallback
    let fb = mgr.record_runtime_fallback("CUDA out of memory");
    assert_eq!(fb.preference, DevicePreference::Auto);
    assert_eq!(fb.active_device, ActiveDevice::Cpu);
    assert!(fb.cuda_available);
    assert_eq!(fb.fallback_reason.as_deref(), Some("CUDA out of memory"));
    assert_eq!(mgr.active_device(), ActiveDevice::Cpu);
    assert_eq!(mgr.cuda_dll_dir(), None);
    assert_eq!(
        mgr.llama_server_exe(),
        Some(runtime_dir.join("llama_cpu").join("llama-server.exe"))
    );

    // Switching back to Auto re-probes and restores CUDA without stuck fallback_reason
    let restored_auto = mgr.set_preference(DevicePreference::Auto);
    assert_eq!(restored_auto.preference, DevicePreference::Auto);
    assert_eq!(restored_auto.active_device, ActiveDevice::Cuda);
    assert_eq!(restored_auto.fallback_reason, None);
    assert_eq!(mgr.cuda_dll_dir(), Some(runtime_dir.join("cuda")));
    assert_eq!(
        mgr.llama_server_exe(),
        Some(runtime_dir.join("llama_cuda").join("llama-server.exe"))
    );

    // Trigger fallback again, then recover via explicit Cuda preference
    let _ = mgr.record_runtime_fallback("CUDA out of memory");
    assert_eq!(mgr.active_device(), ActiveDevice::Cpu);
    let restored_cuda = mgr.set_preference(DevicePreference::Cuda);
    assert_eq!(restored_cuda.preference, DevicePreference::Cuda);
    assert_eq!(restored_cuda.active_device, ActiveDevice::Cuda);
    assert_eq!(restored_cuda.fallback_reason, None);

    // Empty/whitespace fallback reason gets a sensible default message
    let blank_fb = mgr.record_runtime_fallback("   ");
    assert_eq!(blank_fb.active_device, ActiveDevice::Cpu);
    assert!(blank_fb
        .fallback_reason
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty()));

    // Switching to Cpu clears fallback_reason
    let cpu = mgr.set_preference(DevicePreference::Cpu);
    assert_eq!(cpu.active_device, ActiveDevice::Cpu);
    assert_eq!(cpu.fallback_reason, None);
}

#[test]
fn probe_4_missing_or_corrupt_cuda_artifacts_and_missing_llama_cuda_exe() {
    let real_runtime = workspace_runtime_dir();
    assert!(real_runtime.join("cuda").is_dir());

    // 4a. Missing nvidia-smi executable on real probe helper
    let (gpu, smi_err) = probe_nvidia_smi("__nonexistent_nvidia_smi_xyz__", Duration::from_secs(1));
    assert!(gpu.is_none());
    assert!(smi_err.as_deref().is_some_and(|s| s.contains("not found")));

    // 4b. Real SystemDeviceProbe with empty runtime dir (missing cuda/ and llama_*)
    let empty_rt = TempDirGuard::new("empty_rt");
    let cfg_empty = make_config(DevicePreference::Auto, empty_rt.path().to_path_buf());
    let mgr_empty = DeviceManager::new(&cfg_empty);
    let st_empty = mgr_empty.status();
    assert_eq!(st_empty.active_device, ActiveDevice::Cpu);
    assert!(!st_empty.cuda_available);
    assert!(st_empty
        .fallback_reason
        .as_deref()
        .is_some_and(|r| r.contains("does not exist")));
    assert_eq!(mgr_empty.cuda_dll_dir(), None);
    assert_eq!(mgr_empty.llama_server_exe(), None);

    // 4c. Real LoadLibraryExW rejects corrupt 0-byte cublas64_12.dll / cudart64_12.dll
    let corrupt_rt = TempDirGuard::new("corrupt_dlls");
    let corrupt_cuda = corrupt_rt.path().join("cuda");
    std::fs::create_dir_all(&corrupt_cuda).unwrap();
    std::fs::write(corrupt_cuda.join("cublas64_12.dll"), b"").unwrap();
    std::fs::write(corrupt_cuda.join("cudart64_12.dll"), b"not-a-pe-dll").unwrap();
    let probe_corrupt = probe_cuda_runtime_dir(&corrupt_cuda);
    assert!(!probe_corrupt.cublas_loadable);
    assert!(!probe_corrupt.cudart_loadable);
    assert!(!probe_corrupt.is_ready());
    let mgr_corrupt = DeviceManager::new(&make_config(
        DevicePreference::Auto,
        corrupt_rt.path().to_path_buf(),
    ));
    assert_eq!(mgr_corrupt.active_device(), ActiveDevice::Cpu);
    assert!(!mgr_corrupt.status().cuda_available);
    assert_eq!(mgr_corrupt.cuda_dll_dir(), None);
    assert!(mgr_corrupt
        .status()
        .fallback_reason
        .as_deref()
        .is_some_and(|r| r.contains("cublas64_12.dll") && r.contains("cudart64_12.dll")));

    // 4d. Partial real DLLs: real cudart64_12.dll loadable, cublas64_12.dll missing
    let partial_rt = TempDirGuard::new("partial_dlls");
    let partial_cuda = partial_rt.path().join("cuda");
    std::fs::create_dir_all(&partial_cuda).unwrap();
    std::fs::copy(
        real_runtime.join("cuda").join("cudart64_12.dll"),
        partial_cuda.join("cudart64_12.dll"),
    )
    .unwrap();
    let probe_partial = SystemDeviceProbe.probe(partial_rt.path());
    assert!(probe_partial.cuda_runtime.cudart_loadable);
    assert!(!probe_partial.cuda_runtime.cublas_loadable);
    assert!(!probe_partial.cuda_available());
    let st_partial = DeviceManager::probe_with(
        &make_config(DevicePreference::Auto, partial_rt.path().to_path_buf()),
        &SystemDeviceProbe,
    );
    assert_eq!(st_partial.active_device, ActiveDevice::Cpu);
    assert!(st_partial
        .fallback_reason
        .as_deref()
        .is_some_and(|r| r.contains("cublas64_12.dll")));

    // 4e. cublas64_12.dll + cudart64_12.dll present, llama_cuda/llama-server.exe missing,
    //     llama_cpu/llama-server.exe present:
    //     Auto resolves ActiveDevice::Cuda (CUDA DLLs ready for ASR), llama_server_exe() is None,
    //     and record_runtime_fallback switches cleanly to llama_cpu/llama-server.exe.
    let missing_cuda_exe_report = HardwareProbeReport {
        gpu: Some(GpuInfo {
            name: "NVIDIA RTX 2000 Ada Generation Laptop GPU".to_string(),
            vram_mb: Some(8188),
            driver_version: Some("621.47".to_string()),
        }),
        nvidia_smi_detail: None,
        nvcuda_loadable: true,
        nvcuda_detail: None,
        cuda_runtime: CudaRuntimeProbe {
            cuda_dll_dir: Some(real_runtime.join("cuda")),
            cublas_loadable: true,
            cudart_loadable: true,
            detail: None,
        },
        llama_cuda_exe: None,
        llama_cpu_exe: Some(real_runtime.join("llama_cpu").join("llama-server.exe")),
    };
    let mgr_no_cuda_exe = DeviceManager::with_backend(
        &make_config(DevicePreference::Auto, real_runtime.clone()),
        Arc::new(MockProbeBackend {
            report: missing_cuda_exe_report,
        }),
    );
    assert_eq!(mgr_no_cuda_exe.active_device(), ActiveDevice::Cuda);
    assert_eq!(
        mgr_no_cuda_exe.cuda_dll_dir(),
        Some(real_runtime.join("cuda"))
    );
    assert_eq!(mgr_no_cuda_exe.llama_server_exe(), None);
    let fb = mgr_no_cuda_exe.record_runtime_fallback("llama_cuda/llama-server.exe missing");
    assert_eq!(fb.active_device, ActiveDevice::Cpu);
    assert_eq!(
        mgr_no_cuda_exe.llama_server_exe(),
        Some(real_runtime.join("llama_cpu").join("llama-server.exe"))
    );
}

#[test]
fn probe_5_parse_nvidia_smi_csv_edge_cases() {
    // CRLF + extra whitespace + MiB suffix
    let crlf = "  NVIDIA RTX 2000 Ada Generation Laptop GPU ,  8188 MiB ,  621.47  \r\n";
    let parsed_crlf = parse_nvidia_smi_csv(crlf);
    assert_eq!(parsed_crlf.len(), 1);
    assert_eq!(
        parsed_crlf[0].name,
        "NVIDIA RTX 2000 Ada Generation Laptop GPU"
    );
    assert_eq!(parsed_crlf[0].vram_mb, Some(8188));
    assert_eq!(parsed_crlf[0].driver_version.as_deref(), Some("621.47"));

    // [N/A], N/A, [Not Supported], negative/NaN VRAM, GPU name containing comma
    let mixed = concat!(
        "[N/A], 8188, 621.47\r\n",
        "NVIDIA Foo, Bar, [N/A], [Not Supported]\r\n",
        "NVIDIA Test, -10, N/A\r\n",
        "NVIDIA Float, 16384.6 MB, 555.12\r\n",
    );
    let parsed_mixed = parse_nvidia_smi_csv(mixed);
    assert_eq!(parsed_mixed.len(), 3);
    assert_eq!(parsed_mixed[0].name, "NVIDIA Foo, Bar");
    assert_eq!(parsed_mixed[0].vram_mb, None);
    assert_eq!(parsed_mixed[0].driver_version, None);
    assert_eq!(parsed_mixed[1].name, "NVIDIA Test");
    assert_eq!(parsed_mixed[1].vram_mb, None);
    assert_eq!(parsed_mixed[1].driver_version, None);
    assert_eq!(parsed_mixed[2].name, "NVIDIA Float");
    assert_eq!(parsed_mixed[2].vram_mb, Some(16385));
    assert_eq!(parsed_mixed[2].driver_version.as_deref(), Some("555.12"));

    // Empty & whitespace-only output
    assert!(parse_nvidia_smi_csv("").is_empty());
    assert!(parse_nvidia_smi_csv("   \r\n\t\r\n  ").is_empty());

    // Garbage output without 2 commas
    assert!(parse_nvidia_smi_csv("No devices were found").is_empty());
    assert!(parse_nvidia_smi_csv("Failed to initialize NVML\r\nsome detail, here").is_empty());
}
