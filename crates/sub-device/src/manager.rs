use std::path::PathBuf;
use std::sync::{Arc, RwLock};

use serde::{Deserialize, Serialize};
use sub_config::AppConfig;
use sub_types::{ActiveDevice, DevicePreference, DeviceStatus, EngineHealth};
use tracing::{info, warn};

use crate::probe::{DeviceProbeBackend, HardwareProbeReport, SystemDeviceProbe};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineKind {
    Asr,
    Vad,
    Gguf,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnginesHealth {
    pub asr: EngineHealth,
    pub vad: EngineHealth,
    pub gguf: EngineHealth,
}

impl EnginesHealth {
    pub fn initial(active_device: ActiveDevice) -> Self {
        Self {
            asr: EngineHealth {
                ready: false,
                active_device,
                detail: None,
            },
            vad: EngineHealth {
                ready: false,
                active_device: ActiveDevice::Cpu,
                detail: None,
            },
            gguf: EngineHealth {
                ready: false,
                active_device,
                detail: None,
            },
        }
    }

    pub fn get(&self, kind: EngineKind) -> &EngineHealth {
        match kind {
            EngineKind::Asr => &self.asr,
            EngineKind::Vad => &self.vad,
            EngineKind::Gguf => &self.gguf,
        }
    }

    pub fn get_mut(&mut self, kind: EngineKind) -> &mut EngineHealth {
        match kind {
            EngineKind::Asr => &mut self.asr,
            EngineKind::Vad => &mut self.vad,
            EngineKind::Gguf => &mut self.gguf,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DeviceState {
    pub runtime_dir: PathBuf,
    pub status: DeviceStatus,
    pub probe_report: HardwareProbeReport,
    pub warmed_up: bool,
    pub engines: EnginesHealth,
}

/// Pure preference-to-status resolution given a hardware probe report.
pub fn resolve_preference(
    preference: DevicePreference,
    report: &HardwareProbeReport,
) -> DeviceStatus {
    let cuda_available = report.cuda_available();
    let gpu_name = report.gpu.as_ref().map(|g| g.name.clone());
    let vram_mb = report.gpu.as_ref().and_then(|g| g.vram_mb);

    match preference {
        DevicePreference::Cpu => DeviceStatus {
            preference,
            active_device: ActiveDevice::Cpu,
            cuda_available,
            gpu_name,
            vram_mb,
            fallback_reason: None,
        },
        DevicePreference::Auto => {
            if cuda_available {
                DeviceStatus {
                    preference,
                    active_device: ActiveDevice::Cuda,
                    cuda_available: true,
                    gpu_name,
                    vram_mb,
                    fallback_reason: None,
                }
            } else {
                let reason = report
                    .unavailability_reason()
                    .unwrap_or_else(|| "CUDA runtime unavailable; falling back to CPU".to_string());
                DeviceStatus {
                    preference,
                    active_device: ActiveDevice::Cpu,
                    cuda_available: false,
                    gpu_name,
                    vram_mb,
                    fallback_reason: Some(reason),
                }
            }
        }
        DevicePreference::Cuda => {
            if cuda_available {
                DeviceStatus {
                    preference,
                    active_device: ActiveDevice::Cuda,
                    cuda_available: true,
                    gpu_name,
                    vram_mb,
                    fallback_reason: None,
                }
            } else {
                let detail = report
                    .unavailability_reason()
                    .unwrap_or_else(|| "CUDA probe failed".to_string());
                DeviceStatus {
                    preference,
                    active_device: ActiveDevice::Cpu,
                    cuda_available: false,
                    gpu_name,
                    vram_mb,
                    fallback_reason: Some(format!(
                        "CUDA requested but unavailable ({detail}); falling back to CPU"
                    )),
                }
            }
        }
    }
}

/// Thread-safe hardware & device manager shared across `sub-asr`, `sub-translate`,
/// `sub-scheduler`, and `sub-server`.
#[derive(Clone)]
pub struct DeviceManager {
    inner: Arc<RwLock<DeviceState>>,
    backend: Arc<dyn DeviceProbeBackend>,
}

impl std::fmt::Debug for DeviceManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
        f.debug_struct("DeviceManager")
            .field("status", &guard.status)
            .field("warmed_up", &guard.warmed_up)
            .field("engines", &guard.engines)
            .finish()
    }
}

impl DeviceManager {
    /// Probes the local host once against `config` and returns the resolved `DeviceStatus`.
    pub fn probe(config: &AppConfig) -> DeviceStatus {
        Self::probe_with(config, &SystemDeviceProbe)
    }

    /// Probes against an explicit `DeviceProbeBackend` (useful for tests).
    pub fn probe_with(config: &AppConfig, backend: &dyn DeviceProbeBackend) -> DeviceStatus {
        let report = backend.probe(&config.runtime_dir);
        resolve_preference(config.device, &report)
    }

    /// Creates a thread-safe `DeviceManager` initialized from `config` and host hardware probe.
    pub fn new(config: &AppConfig) -> Self {
        Self::with_backend(config, Arc::new(SystemDeviceProbe))
    }

    /// Creates a thread-safe `DeviceManager` using a custom `DeviceProbeBackend`.
    pub fn with_backend(config: &AppConfig, backend: Arc<dyn DeviceProbeBackend>) -> Self {
        let report = backend.probe(&config.runtime_dir);
        let status = resolve_preference(config.device, &report);

        if let Some(reason) = &status.fallback_reason {
            warn!(
                preference = ?status.preference,
                active_device = ?status.active_device,
                reason = %reason,
                "Device probe resolved with fallback to CPU"
            );
        } else {
            info!(
                preference = ?status.preference,
                active_device = ?status.active_device,
                gpu_name = ?status.gpu_name,
                vram_mb = ?status.vram_mb,
                "Device probe completed"
            );
        }

        let engines = EnginesHealth::initial(status.active_device);
        let state = DeviceState {
            runtime_dir: config.runtime_dir.clone(),
            status,
            probe_report: report,
            warmed_up: false,
            engines,
        };

        Self {
            inner: Arc::new(RwLock::new(state)),
            backend,
        }
    }

    pub fn status(&self) -> DeviceStatus {
        self.inner
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .status
            .clone()
    }

    pub fn probe_report(&self) -> HardwareProbeReport {
        self.inner
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .probe_report
            .clone()
    }

    pub fn active_device(&self) -> ActiveDevice {
        self.inner
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .status
            .active_device
    }

    pub fn preference(&self) -> DevicePreference {
        self.inner
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .status
            .preference
    }

    /// Re-probes hardware and resolves the requested `DevicePreference`.
    pub fn set_preference(&self, pref: DevicePreference) -> DeviceStatus {
        let runtime_dir = {
            self.inner
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .runtime_dir
                .clone()
        };
        let report = self.backend.probe(&runtime_dir);
        let next_status = resolve_preference(pref, &report);

        let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
        guard.probe_report = report;
        guard.status = next_status.clone();
        if !guard.engines.asr.ready {
            guard.engines.asr.active_device = next_status.active_device;
        }
        if !guard.engines.gguf.ready {
            guard.engines.gguf.active_device = next_status.active_device;
        }

        if let Some(reason) = &next_status.fallback_reason {
            warn!(
                preference = ?next_status.preference,
                active_device = ?next_status.active_device,
                reason = %reason,
                "Device preference switched with CPU fallback"
            );
        } else {
            info!(
                preference = ?next_status.preference,
                active_device = ?next_status.active_device,
                "Device preference updated"
            );
        }

        next_status
    }

    /// Re-runs hardware probe while keeping the current `DevicePreference`.
    pub fn refresh_probe(&self) -> DeviceStatus {
        let pref = self.preference();
        self.set_preference(pref)
    }

    /// Records a runtime CUDA failure (e.g., CUDA OOM or worker spawn failure),
    /// switching `active_device` to `ActiveDevice::Cpu` and populating `fallback_reason`.
    pub fn record_runtime_fallback(&self, reason: impl Into<String>) -> DeviceStatus {
        let raw_reason = reason.into();
        let trimmed = raw_reason.trim();
        let final_reason = if trimmed.is_empty() {
            "Runtime CUDA failure; falling back to CPU".to_string()
        } else {
            trimmed.to_string()
        };

        let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
        guard.status.active_device = ActiveDevice::Cpu;
        guard.status.fallback_reason = Some(final_reason.clone());
        let updated = guard.status.clone();
        drop(guard);

        warn!(
            preference = ?updated.preference,
            active_device = ?updated.active_device,
            reason = %final_reason,
            "Recorded runtime fallback from CUDA to CPU"
        );

        updated
    }

    /// Returns the verified `runtime/cuda` DLL directory when `active_device` is `Cuda`.
    pub fn cuda_dll_dir(&self) -> Option<PathBuf> {
        let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
        if guard.status.active_device == ActiveDevice::Cuda
            && guard.probe_report.cuda_runtime.is_ready()
        {
            guard.probe_report.cuda_runtime.cuda_dll_dir.clone()
        } else {
            None
        }
    }

    /// Returns the discovered `runtime/cuda` directory regardless of active device.
    pub fn probed_cuda_dll_dir(&self) -> Option<PathBuf> {
        self.inner
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .probe_report
            .cuda_runtime
            .cuda_dll_dir
            .clone()
    }

    /// Returns `runtime/llama_cuda/llama-server.exe` when `active_device == Cuda`,
    /// otherwise `runtime/llama_cpu/llama-server.exe`.
    pub fn llama_server_exe(&self) -> Option<PathBuf> {
        let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
        match guard.status.active_device {
            ActiveDevice::Cuda => guard.probe_report.llama_cuda_exe.clone(),
            ActiveDevice::Cpu => guard.probe_report.llama_cpu_exe.clone(),
        }
    }

    pub fn set_engine_health(&self, engine: EngineKind, health: EngineHealth) {
        let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
        *guard.engines.get_mut(engine) = health;
    }

    pub fn update_engine_health<F>(&self, engine: EngineKind, updater: F)
    where
        F: FnOnce(&mut EngineHealth),
    {
        let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
        updater(guard.engines.get_mut(engine));
    }

    pub fn engine_health(&self, engine: EngineKind) -> EngineHealth {
        self.inner
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .engines
            .get(engine)
            .clone()
    }

    pub fn engines_health(&self) -> EnginesHealth {
        self.inner
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .engines
            .clone()
    }

    pub fn set_warmed_up(&self, warmed_up: bool) {
        self.inner
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .warmed_up = warmed_up;
    }

    pub fn is_warmed_up(&self) -> bool {
        self.inner
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .warmed_up
    }
}
