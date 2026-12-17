pub mod manager;
pub mod probe;

pub use manager::{resolve_preference, DeviceManager, DeviceState, EngineKind, EnginesHealth};
pub use probe::{
    parse_nvidia_smi_csv, probe_cuda_runtime_dir, probe_nvidia_smi, CudaRuntimeProbe,
    DeviceProbeBackend, GpuInfo, HardwareProbeReport, SystemDeviceProbe,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::time::Duration;
    use sub_config::AppConfig;
    use sub_types::{ActiveDevice, DevicePreference, EngineHealth};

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

    fn make_config(device: DevicePreference, runtime_dir: PathBuf) -> AppConfig {
        AppConfig {
            device,
            runtime_dir,
            ..AppConfig::default()
        }
    }

    #[test]
    fn forced_cpu_preference_always_resolves_cpu() {
        let runtime_dir = PathBuf::from("mock_runtime");
        let cfg = make_config(DevicePreference::Cpu, runtime_dir.clone());
        let backend = Arc::new(MockProbeBackend {
            report: full_cuda_report(&runtime_dir),
        });

        let mgr = DeviceManager::with_backend(&cfg, backend.clone());
        let status = mgr.status();
        assert_eq!(status.preference, DevicePreference::Cpu);
        assert_eq!(status.active_device, ActiveDevice::Cpu);
        assert!(status.cuda_available);
        assert_eq!(status.fallback_reason, None);
        assert_eq!(mgr.cuda_dll_dir(), None);
        assert_eq!(
            mgr.llama_server_exe(),
            Some(runtime_dir.join("llama_cpu").join("llama-server.exe"))
        );

        let no_gpu_backend = Arc::new(MockProbeBackend {
            report: HardwareProbeReport {
                llama_cpu_exe: Some(runtime_dir.join("llama_cpu").join("llama-server.exe")),
                ..HardwareProbeReport::default()
            },
        });
        let status_no_gpu = DeviceManager::probe_with(&cfg, no_gpu_backend.as_ref());
        assert_eq!(status_no_gpu.active_device, ActiveDevice::Cpu);
        assert!(!status_no_gpu.cuda_available);
        assert_eq!(status_no_gpu.fallback_reason, None);
    }

    #[test]
    fn auto_fallback_when_cuda_dll_or_nvidia_smi_missing() {
        let runtime_dir = PathBuf::from("mock_runtime");
        let cfg = make_config(DevicePreference::Auto, runtime_dir.clone());

        // 1. Missing nvidia-smi / GPU
        let mut missing_gpu = full_cuda_report(&runtime_dir);
        missing_gpu.gpu = None;
        missing_gpu.nvidia_smi_detail = Some("nvidia-smi executable not found on PATH".to_string());
        let status1 = DeviceManager::probe_with(
            &cfg,
            &MockProbeBackend {
                report: missing_gpu,
            },
        );
        assert_eq!(status1.active_device, ActiveDevice::Cpu);
        assert!(!status1.cuda_available);
        assert!(status1
            .fallback_reason
            .as_deref()
            .is_some_and(|r| r.contains("nvidia-smi")));

        // 2. Missing nvcuda.dll
        let mut missing_nvcuda = full_cuda_report(&runtime_dir);
        missing_nvcuda.nvcuda_loadable = false;
        missing_nvcuda.nvcuda_detail = Some("Failed to load System32 nvcuda.dll".to_string());
        let status2 = DeviceManager::probe_with(
            &cfg,
            &MockProbeBackend {
                report: missing_nvcuda,
            },
        );
        assert_eq!(status2.active_device, ActiveDevice::Cpu);
        assert!(!status2.cuda_available);
        assert!(status2
            .fallback_reason
            .as_deref()
            .is_some_and(|r| r.contains("nvcuda.dll")));

        // 3. Missing runtime/cuda DLL dir
        let mut missing_dlls = full_cuda_report(&runtime_dir);
        missing_dlls.cuda_runtime = CudaRuntimeProbe {
            cuda_dll_dir: None,
            cublas_loadable: false,
            cudart_loadable: false,
            detail: Some("CUDA runtime directory does not exist: mock_runtime/cuda".to_string()),
        };
        let mgr3 = DeviceManager::with_backend(
            &cfg,
            Arc::new(MockProbeBackend {
                report: missing_dlls,
            }),
        );
        let status3 = mgr3.status();
        assert_eq!(status3.active_device, ActiveDevice::Cpu);
        assert!(!status3.cuda_available);
        assert!(status3
            .fallback_reason
            .as_deref()
            .is_some_and(|r| !r.is_empty()));
        assert_eq!(mgr3.cuda_dll_dir(), None);
        assert_eq!(
            mgr3.llama_server_exe(),
            Some(runtime_dir.join("llama_cpu").join("llama-server.exe"))
        );

        // 4. Partial DLLs (cublas loadable, cudart missing)
        let mut partial_dlls = full_cuda_report(&runtime_dir);
        partial_dlls.cuda_runtime.cudart_loadable = false;
        partial_dlls.cuda_runtime.detail = Some("cudart64_12.dll missing".to_string());
        let status4 = DeviceManager::probe_with(
            &cfg,
            &MockProbeBackend {
                report: partial_dlls,
            },
        );
        assert_eq!(status4.active_device, ActiveDevice::Cpu);
        assert!(!status4.cuda_available);
        assert!(status4
            .fallback_reason
            .as_deref()
            .is_some_and(|r| r.contains("cudart64_12.dll")));

        // 5. Real probe helpers against missing executable & missing directory
        let (gpu, smi_detail) = probe_nvidia_smi(
            "__definitely_missing_nvidia_smi_binary__",
            Duration::from_secs(1),
        );
        assert!(gpu.is_none());
        assert!(smi_detail.is_some_and(|d| !d.is_empty()));

        let missing_dir_probe =
            probe_cuda_runtime_dir(&std::env::temp_dir().join("sub_device_nonexistent_cuda_dir"));
        assert!(!missing_dir_probe.is_ready());
        assert!(missing_dir_probe.detail.is_some());
    }

    #[test]
    fn cuda_preference_falls_back_cleanly_when_unavailable() {
        let runtime_dir = PathBuf::from("mock_runtime");
        let cfg = make_config(DevicePreference::Cuda, runtime_dir.clone());
        let mut unavailable = full_cuda_report(&runtime_dir);
        unavailable.cuda_runtime.cublas_loadable = false;
        unavailable.cuda_runtime.detail = Some("cublas64_12.dll missing".to_string());

        let status = DeviceManager::probe_with(
            &cfg,
            &MockProbeBackend {
                report: unavailable,
            },
        );
        assert_eq!(status.preference, DevicePreference::Cuda);
        assert_eq!(status.active_device, ActiveDevice::Cpu);
        assert!(!status.cuda_available);
        assert!(status
            .fallback_reason
            .as_deref()
            .is_some_and(|r| r.contains("CUDA requested") && r.contains("cublas64_12.dll")));
    }

    #[test]
    fn runtime_fallback_switches_cuda_to_cpu_and_llama_exe() {
        let runtime_dir = PathBuf::from("mock_runtime");
        let cfg = make_config(DevicePreference::Auto, runtime_dir.clone());
        let mgr = DeviceManager::with_backend(
            &cfg,
            Arc::new(MockProbeBackend {
                report: full_cuda_report(&runtime_dir),
            }),
        );

        assert_eq!(mgr.active_device(), ActiveDevice::Cuda);
        assert_eq!(mgr.cuda_dll_dir(), Some(runtime_dir.join("cuda")));
        assert_eq!(
            mgr.llama_server_exe(),
            Some(runtime_dir.join("llama_cuda").join("llama-server.exe"))
        );

        let fallback_status = mgr.record_runtime_fallback("CUDA out of memory");
        assert_eq!(fallback_status.preference, DevicePreference::Auto);
        assert_eq!(fallback_status.active_device, ActiveDevice::Cpu);
        assert_eq!(
            fallback_status.fallback_reason.as_deref(),
            Some("CUDA out of memory")
        );
        assert_eq!(mgr.active_device(), ActiveDevice::Cpu);
        assert_eq!(mgr.cuda_dll_dir(), None);
        assert_eq!(
            mgr.llama_server_exe(),
            Some(runtime_dir.join("llama_cpu").join("llama-server.exe"))
        );

        // Switching preference to Auto re-probes and restores CUDA when available
        let restored = mgr.set_preference(DevicePreference::Auto);
        assert_eq!(restored.active_device, ActiveDevice::Cuda);
        assert_eq!(restored.fallback_reason, None);
        assert_eq!(
            mgr.llama_server_exe(),
            Some(runtime_dir.join("llama_cuda").join("llama-server.exe"))
        );

        // Switching preference to Cpu disables CUDA cleanly
        let cpu_status = mgr.set_preference(DevicePreference::Cpu);
        assert_eq!(cpu_status.active_device, ActiveDevice::Cpu);
        assert_eq!(cpu_status.fallback_reason, None);
        assert_eq!(
            mgr.llama_server_exe(),
            Some(runtime_dir.join("llama_cpu").join("llama-server.exe"))
        );
    }

    #[test]
    fn engine_health_and_concurrent_access() {
        let runtime_dir = PathBuf::from("mock_runtime");
        let cfg = make_config(DevicePreference::Auto, runtime_dir.clone());
        let mgr = DeviceManager::with_backend(
            &cfg,
            Arc::new(MockProbeBackend {
                report: full_cuda_report(&runtime_dir),
            }),
        );

        assert!(!mgr.is_warmed_up());
        assert!(!mgr.engine_health(EngineKind::Asr).ready);
        assert_eq!(
            mgr.engine_health(EngineKind::Vad).active_device,
            ActiveDevice::Cpu
        );

        let handles: Vec<_> = [EngineKind::Asr, EngineKind::Vad, EngineKind::Gguf]
            .into_iter()
            .map(|kind| {
                let cloned = mgr.clone();
                std::thread::spawn(move || {
                    let dev = match kind {
                        EngineKind::Vad => ActiveDevice::Cpu,
                        _ => cloned.active_device(),
                    };
                    cloned.set_engine_health(
                        kind,
                        EngineHealth {
                            ready: true,
                            active_device: dev,
                            detail: Some(format!("{kind:?} ready")),
                        },
                    );
                })
            })
            .collect();

        for h in handles {
            h.join().expect("join health thread");
        }
        mgr.set_warmed_up(true);

        assert!(mgr.is_warmed_up());
        let engines = mgr.engines_health();
        assert!(engines.asr.ready);
        assert_eq!(engines.asr.active_device, ActiveDevice::Cuda);
        assert!(engines.vad.ready);
        assert_eq!(engines.vad.active_device, ActiveDevice::Cpu);
        assert!(engines.gguf.ready);
        assert_eq!(engines.gguf.active_device, ActiveDevice::Cuda);
    }

    #[test]
    fn parse_nvidia_smi_csv_cases() {
        let single = "NVIDIA RTX 2000 Ada Generation Laptop GPU, 8188, 621.47\n";
        let parsed = parse_nvidia_smi_csv(single);
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].name, "NVIDIA RTX 2000 Ada Generation Laptop GPU");
        assert_eq!(parsed[0].vram_mb, Some(8188));
        assert_eq!(parsed[0].driver_version.as_deref(), Some("621.47"));

        let multi = "\nNVIDIA T1000, 4096, 550.0\nNVIDIA RTX 4090, 24564.0, [N/A]\n";
        let parsed_multi = parse_nvidia_smi_csv(multi);
        assert_eq!(parsed_multi.len(), 2);
        assert_eq!(parsed_multi[1].name, "NVIDIA RTX 4090");
        assert_eq!(parsed_multi[1].vram_mb, Some(24564));
        assert_eq!(parsed_multi[1].driver_version, None);
    }

    #[test]
    fn real_host_auto_detects_rtx_2000_ada_and_runtime_cuda() {
        let workspace_runtime = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("runtime");
        if !workspace_runtime.join("cuda").is_dir() {
            // Skip hardware assertion only if runtime/cuda has not been bootstrapped in this tree
            return;
        }

        let cfg = make_config(DevicePreference::Auto, workspace_runtime.clone());
        let mgr = DeviceManager::new(&cfg);
        let status = mgr.status();

        assert_eq!(status.preference, DevicePreference::Auto);
        assert_eq!(status.active_device, ActiveDevice::Cuda);
        assert!(status.cuda_available);
        assert!(
            status
                .gpu_name
                .as_deref()
                .is_some_and(|n| n.contains("NVIDIA RTX 2000 Ada")),
            "expected RTX 2000 Ada GPU name, got {:?}",
            status.gpu_name
        );
        assert!(
            status.vram_mb.is_some_and(|v| v > 0),
            "expected positive vram_mb, got {:?}",
            status.vram_mb
        );
        assert_eq!(status.fallback_reason, None);
        assert_eq!(mgr.cuda_dll_dir(), Some(workspace_runtime.join("cuda")));
        assert_eq!(
            mgr.llama_server_exe(),
            Some(
                workspace_runtime
                    .join("llama_cuda")
                    .join("llama-server.exe")
            )
        );

        // Verify runtime fallback switches to CPU and llama_cpu/llama-server.exe
        let fallback = mgr.record_runtime_fallback("CUDA out of memory");
        assert_eq!(fallback.active_device, ActiveDevice::Cpu);
        assert_eq!(
            fallback.fallback_reason.as_deref(),
            Some("CUDA out of memory")
        );
        assert_eq!(mgr.cuda_dll_dir(), None);
        assert_eq!(
            mgr.llama_server_exe(),
            Some(workspace_runtime.join("llama_cpu").join("llama-server.exe"))
        );
    }
}
