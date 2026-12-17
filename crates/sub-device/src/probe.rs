use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

const NVIDIA_SMI_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuInfo {
    pub name: String,
    pub vram_mb: Option<u64>,
    pub driver_version: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct CudaRuntimeProbe {
    pub cuda_dll_dir: Option<PathBuf>,
    pub cublas_loadable: bool,
    pub cudart_loadable: bool,
    pub detail: Option<String>,
}

impl CudaRuntimeProbe {
    pub fn is_ready(&self) -> bool {
        self.cuda_dll_dir.is_some() && self.cublas_loadable && self.cudart_loadable
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct HardwareProbeReport {
    pub gpu: Option<GpuInfo>,
    pub nvidia_smi_detail: Option<String>,
    pub nvcuda_loadable: bool,
    pub nvcuda_detail: Option<String>,
    pub cuda_runtime: CudaRuntimeProbe,
    pub llama_cuda_exe: Option<PathBuf>,
    pub llama_cpu_exe: Option<PathBuf>,
}

impl HardwareProbeReport {
    pub fn cuda_available(&self) -> bool {
        self.gpu.is_some() && self.nvcuda_loadable && self.cuda_runtime.is_ready()
    }

    pub fn unavailability_reason(&self) -> Option<String> {
        if self.cuda_available() {
            return None;
        }
        if self.gpu.is_none() {
            return Some(
                self.nvidia_smi_detail
                    .clone()
                    .unwrap_or_else(|| "No NVIDIA GPU detected via nvidia-smi".to_string()),
            );
        }
        if !self.nvcuda_loadable {
            return Some(self.nvcuda_detail.clone().unwrap_or_else(|| {
                "NVIDIA CUDA driver library (nvcuda.dll) could not be loaded".to_string()
            }));
        }
        if !self.cuda_runtime.is_ready() {
            return Some(self.cuda_runtime.detail.clone().unwrap_or_else(|| {
                "CUDA runtime DLLs (cublas64_12.dll / cudart64_12.dll) unavailable in runtime/cuda"
                    .to_string()
            }));
        }
        None
    }
}

pub trait DeviceProbeBackend: Send + Sync {
    fn probe(&self, runtime_dir: &Path) -> HardwareProbeReport;
}

#[derive(Debug, Default, Clone, Copy)]
pub struct SystemDeviceProbe;

impl DeviceProbeBackend for SystemDeviceProbe {
    fn probe(&self, runtime_dir: &Path) -> HardwareProbeReport {
        let (gpu, nvidia_smi_detail) = probe_nvidia_smi("nvidia-smi", NVIDIA_SMI_TIMEOUT);
        let (nvcuda_loadable, nvcuda_detail) = probe_nvcuda_driver();
        let cuda_runtime = probe_cuda_runtime_dir(&runtime_dir.join("cuda"));
        let llama_cuda_exe = find_llama_server(&runtime_dir.join("llama_cuda"));
        let llama_cpu_exe = find_llama_server(&runtime_dir.join("llama_cpu"));

        HardwareProbeReport {
            gpu,
            nvidia_smi_detail,
            nvcuda_loadable,
            nvcuda_detail,
            cuda_runtime,
            llama_cuda_exe,
            llama_cpu_exe,
        }
    }
}

/// Parses CSV output from:
/// `nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits`
pub fn parse_nvidia_smi_csv(stdout: &str) -> Vec<GpuInfo> {
    let mut gpus = Vec::new();
    for raw_line in stdout.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let mut rev_parts = line.rsplitn(3, ',');
        let driver_part = rev_parts.next().map(str::trim).unwrap_or_default();
        let mem_part = rev_parts.next().map(str::trim).unwrap_or_default();
        let name_part = rev_parts.next().map(str::trim).unwrap_or_default();

        if name_part.is_empty() || is_na_token(name_part) {
            continue;
        }

        let vram_mb = parse_vram_mb(mem_part);
        let driver_version = if driver_part.is_empty() || is_na_token(driver_part) {
            None
        } else {
            Some(driver_part.to_string())
        };

        gpus.push(GpuInfo {
            name: name_part.to_string(),
            vram_mb,
            driver_version,
        });
    }
    gpus
}

fn is_na_token(s: &str) -> bool {
    let lower = s.trim().to_ascii_lowercase();
    lower == "n/a" || lower == "[n/a]" || lower == "[not supported]"
}

fn parse_vram_mb(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || is_na_token(trimmed) {
        return None;
    }
    let numeric = trimmed
        .trim_end_matches("MiB")
        .trim_end_matches("MB")
        .trim();
    if let Ok(v) = numeric.parse::<u64>() {
        return Some(v);
    }
    numeric
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v.round() as u64)
}

fn select_primary_gpu(gpus: Vec<GpuInfo>) -> Option<GpuInfo> {
    if gpus.is_empty() {
        return None;
    }
    // Prefer GPU with highest reported VRAM; tie-break by earliest index.
    let mut best_idx = 0usize;
    let mut best_vram = gpus[0].vram_mb.unwrap_or(0);
    for (idx, gpu) in gpus.iter().enumerate().skip(1) {
        let vram = gpu.vram_mb.unwrap_or(0);
        if vram > best_vram {
            best_idx = idx;
            best_vram = vram;
        }
    }
    gpus.into_iter().nth(best_idx)
}

pub fn probe_nvidia_smi(exe: &str, timeout: Duration) -> (Option<GpuInfo>, Option<String>) {
    let mut cmd = Command::new(exe);
    cmd.args([
        "--query-gpu=name,memory.total,driver_version",
        "--format=csv,noheader,nounits",
    ])
    .stdin(Stdio::null())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return (
                None,
                Some("nvidia-smi executable not found on PATH".to_string()),
            );
        }
        Err(err) => {
            return (None, Some(format!("Failed to launch nvidia-smi: {err}")));
        }
    };

    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();

    let stdout_handle = std::thread::spawn(move || -> String {
        let mut buf = String::new();
        if let Some(mut out) = stdout_pipe {
            let _ = out.read_to_string(&mut buf);
        }
        buf
    });

    let stderr_handle = std::thread::spawn(move || -> String {
        let mut buf = String::new();
        if let Some(mut err) = stderr_pipe {
            let _ = err.read_to_string(&mut buf);
        }
        buf
    });

    let deadline = Instant::now() + timeout;
    let exit_status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = stdout_handle.join();
                let _ = stderr_handle.join();
                return (None, Some(format!("Error waiting for nvidia-smi: {err}")));
            }
        }
    };

    let stdout = stdout_handle.join().unwrap_or_default();
    let stderr = stderr_handle.join().unwrap_or_default();

    let Some(status) = exit_status else {
        return (
            None,
            Some(format!(
                "nvidia-smi timed out after {} ms",
                timeout.as_millis()
            )),
        );
    };

    if !status.success() {
        let err_detail = stderr.trim();
        let detail = if err_detail.is_empty() {
            format!("nvidia-smi exited with status {status}")
        } else {
            format!("nvidia-smi exited with status {status}: {err_detail}")
        };
        return (None, Some(detail));
    }

    let gpus = parse_nvidia_smi_csv(&stdout);
    match select_primary_gpu(gpus) {
        Some(gpu) => (Some(gpu), None),
        None => (
            None,
            Some("nvidia-smi returned no valid NVIDIA GPU entries".to_string()),
        ),
    }
}

pub fn probe_cuda_runtime_dir(cuda_dir: &Path) -> CudaRuntimeProbe {
    if !cuda_dir.is_dir() {
        return CudaRuntimeProbe {
            cuda_dll_dir: None,
            cublas_loadable: false,
            cudart_loadable: false,
            detail: Some(format!(
                "CUDA runtime directory does not exist: {}",
                cuda_dir.display()
            )),
        };
    }

    let cublas_path = cuda_dir.join("cublas64_12.dll");
    let cudart_path = cuda_dir.join("cudart64_12.dll");

    let cublas_res = probe_dll_file_loadable(&cublas_path);
    let cudart_res = probe_dll_file_loadable(&cudart_path);

    let cublas_loadable = cublas_res.is_ok();
    let cudart_loadable = cudart_res.is_ok();

    let mut errors = Vec::new();
    if let Err(e) = cublas_res {
        errors.push(format!("cublas64_12.dll: {e}"));
    }
    if let Err(e) = cudart_res {
        errors.push(format!("cudart64_12.dll: {e}"));
    }

    let detail = if errors.is_empty() {
        None
    } else {
        Some(format!(
            "CUDA runtime DLL probe failed in {}: {}",
            cuda_dir.display(),
            errors.join("; ")
        ))
    };

    CudaRuntimeProbe {
        cuda_dll_dir: Some(cuda_dir.to_path_buf()),
        cublas_loadable,
        cudart_loadable,
        detail,
    }
}

fn find_llama_server(dir: &Path) -> Option<PathBuf> {
    if !dir.is_dir() {
        return None;
    }
    for name in ["llama-server.exe", "llama-server"] {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

#[cfg(windows)]
fn probe_nvcuda_driver() -> (bool, Option<String>) {
    match win_ffi::probe_system_dll("nvcuda.dll") {
        Ok(()) => (true, None),
        Err(err) => (
            false,
            Some(format!("Failed to load System32 nvcuda.dll: {err}")),
        ),
    }
}

#[cfg(not(windows))]
fn probe_nvcuda_driver() -> (bool, Option<String>) {
    (
        false,
        Some("nvcuda.dll driver probing is only supported on Windows".to_string()),
    )
}

#[cfg(windows)]
fn probe_dll_file_loadable(path: &Path) -> Result<(), String> {
    if !path.is_file() {
        return Err(format!("file not found at {}", path.display()));
    }
    win_ffi::probe_dll_at_path(path)
}

#[cfg(not(windows))]
fn probe_dll_file_loadable(path: &Path) -> Result<(), String> {
    if !path.is_file() {
        return Err(format!("file not found at {}", path.display()));
    }
    Err("Windows DLL loading is unavailable on non-Windows hosts".to_string())
}

#[cfg(windows)]
mod win_ffi {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;
    use std::ptr::null_mut;

    type HModule = *mut core::ffi::c_void;
    type Bool = i32;
    type Dword = u32;
    type Lpcwstr = *const u16;

    const LOAD_WITH_ALTERED_SEARCH_PATH: Dword = 0x0000_0008;
    const LOAD_LIBRARY_SEARCH_SYSTEM32: Dword = 0x0000_0800;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryExW(lp_lib_file_name: Lpcwstr, h_file: HModule, dw_flags: Dword) -> HModule;
        fn FreeLibrary(h_lib_module: HModule) -> Bool;
    }

    fn to_wide_null_terminated(s: &OsStr) -> Vec<u16> {
        s.encode_wide().chain(std::iter::once(0)).collect()
    }

    pub fn probe_system_dll(name: &str) -> Result<(), String> {
        let wide = to_wide_null_terminated(OsStr::new(name));
        let handle =
            unsafe { LoadLibraryExW(wide.as_ptr(), null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32) };
        if handle.is_null() {
            let err = std::io::Error::last_os_error();
            return Err(format!("{err}"));
        }
        unsafe {
            let _ = FreeLibrary(handle);
        }
        Ok(())
    }

    pub fn probe_dll_at_path(path: &Path) -> Result<(), String> {
        let abs = std::path::absolute(path).map_err(|e| format!("resolve path error: {e}"))?;
        let wide = to_wide_null_terminated(abs.as_os_str());
        let handle =
            unsafe { LoadLibraryExW(wide.as_ptr(), null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH) };
        if handle.is_null() {
            let err = std::io::Error::last_os_error();
            return Err(format!("{err}"));
        }
        unsafe {
            let _ = FreeLibrary(handle);
        }
        Ok(())
    }
}
